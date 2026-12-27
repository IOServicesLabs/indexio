//! indexio-ingest: git crawl (gix), global CAS, and delta re-indexing.
//!
//! Data dir layout:
//!   <data_dir>/shards/           immutable shard files (indexio-index)
//!   <data_dir>/cas/              global content-addressed store
//!   <data_dir>/repos/<name>.json RepoState (written atomically)
//!
//! Indexing is commit-deterministic: file contents are read from the HEAD
//! commit's tree via gix, never from the working directory.
//!
//! Delta semantics (`reindex_repo`): the trees of `last_commit` and HEAD are
//! diffed by path→oid maps. Added/modified files go through the extraction
//! pipeline (CAS first) into a new delta shard; docs for deleted files and
//! superseded old versions are tombstoned in the shards that contain them.
//!
//! Full re-index fallback: if `last_commit` is missing from the object
//! database (e.g. history was rewritten / force-pushed and the old commit
//! was GC'd) or is not an ancestor of HEAD (non-fast-forward), the delta is
//! meaningless, so `reindex_repo` re-indexes the whole HEAD tree and
//! tombstones all previously visible docs of the repo. The report reflects
//! this: `docs_added` = current doc count, `docs_deleted` = previous doc
//! count, `docs_unchanged` = 0.

#![allow(clippy::type_complexity)]

#![deny(unsafe_code)]

mod cas;
pub use cas::Cas;

pub mod org_sync;
pub mod sources;
pub mod team;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use indexio_core::grams::{self, CommonGrams, MAX_DOC_BYTES};
use indexio_index::{DocWriteOptions, ShardSet, ShardWriter};
use indexio_service_graph::{FileServiceDoc, ServiceDocLimits};
use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

/// Registered-repo bookkeeping, JSON at `<data_dir>/repos/<name>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RepoState {
    pub name: String,
    pub path: PathBuf,
    /// Hex of the commit whose tree was last indexed (None only for states
    /// written before any successful index — treated as "full re-index").
    pub last_commit: Option<String>,
    /// ISO-8601 UTC timestamp of the last successful index run.
    pub indexed_at: String,
    /// True for a plain directory (no git): indexed from the filesystem,
    /// delta by content hash instead of by commit.
    #[serde(default)]
    pub plain: bool,
    /// True when the visible docs were last taken from the WORKING TREE
    /// (`reindex_worktree`) and may differ from `last_commit`'s
    /// tree; the next HEAD-based `reindex_repo` then reconciles by content
    /// hash instead of by tree diff.
    #[serde(default)]
    pub worktree: bool,
    /// Plain folders: root-relative folders left out (a folder source's
    /// `--exclude`). Folders registered as repos of their own and nested git
    /// checkouts are left out without being listed here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skip: Vec<String>,
    /// Plain folders: index the text layer of PDFs instead of their name
    /// only (`indexio add <folder> --pdf-text`). Kept in the state so every
    /// process deltas the folder the same way.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pdf_text: bool,
    /// Plain folders: only files under a folder of one of these names are
    /// indexed (the Claude Code `memory` source: `projects/*/memory/**`, not
    /// the transcripts and tool output beside it).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub within: Vec<String>,
    /// [`indexio_symbols::GENERATION`] the repo's docs were extracted with
    /// (0 = before 0.1.15). The next unscoped delta re-extracts the files of
    /// every language whose generation is newer, unchanged or not.
    #[serde(default)]
    pub extract_gen: u32,
}

impl RepoState {
    /// Whether a doc at `path` was extracted by an older generation of its
    /// language's extractor than this build's.
    fn stale_extraction(&self, path: &str) -> bool {
        indexio_symbols::generation(Lang::from_path(path)) > self.extract_gen
    }
}

#[derive(Clone, Debug, Default)]
pub struct IndexReport {
    pub repo: String,
    pub commit: String,
    pub docs_added: u64,
    pub docs_deleted: u64,
    pub docs_unchanged: u64,
    pub cas_hits: u64,
    pub cas_misses: u64,
    pub bytes_indexed: u64,
    pub elapsed_ms: u64,
    /// Repo-relative paths whose docs were added, replaced or deleted by
    /// this run: what the semantic plane has to re-embed.
    pub changed_paths: Vec<String>,
}

/// Cap for [`Lang::Text`] files: a data dump or generated
/// document larger than this is noise, not something a session looks up.
pub const MAX_TEXT_BYTES: usize = 256 * 1024;

/// Cap for prose documents (Markdown, reStructuredText, AsciiDoc, Org):
/// unlike data dumps they are written to be read, and the big ones are the
/// ones agents keep coming back to (a 634 KB `WORK_STATE.md` drew 177
/// built-in reads in a week while it sat over the text cap). The heading
/// outline makes them cheap to navigate by section.
pub const MAX_PROSE_BYTES: usize = 2 * 1024 * 1024;

/// The size cap for a [`Lang::Text`] file at `path`.
pub fn text_cap(path: &str) -> usize {
    let ext = path.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "md" | "markdown" | "mdx" | "rst" | "adoc" | "org" => MAX_PROSE_BYTES,
        _ => MAX_TEXT_BYTES,
    }
}

/// Max commits walked when checking that last_commit is an ancestor of HEAD.
const ANCESTRY_WALK_LIMIT: usize = 100_000;

// ---------------------------------------------------------------------------
// gix helpers
// ---------------------------------------------------------------------------

/// One blob entry of a git tree (recursively walked).
#[derive(Clone)]
struct TreeFile {
    path: String,
    oid: gix::hash::ObjectId,
}

/// Recursively collect all blob entries of a tree, sorted by path for
/// deterministic shard doc order. Path = tree-relative, '/'-separated.
fn tree_files(repo: &gix::Repository, tree_id: gix::hash::ObjectId) -> anyhow::Result<Vec<TreeFile>> {
    let tree = repo.find_tree(tree_id)?;
    let records = tree.traverse().breadthfirst.files()?;
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        // Regular + executable files only: skips subdirs (if any were
        // recorded), symlinks and submodule gitlinks.
        if !r.mode.is_blob() {
            continue;
        }
        let path = String::from_utf8_lossy(&r.filepath).into_owned();
        if under_skipped_dir(&path) {
            continue; // tracked build output or a hidden folder: same rule as the working tree
        }
        out.push(TreeFile { path, oid: r.oid });
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

/// Read a blob's full contents from the object store.
fn read_blob(repo: &gix::Repository, oid: gix::hash::ObjectId) -> anyhow::Result<Vec<u8>> {
    let obj = repo.find_object(oid)?;
    let mut blob = obj
        .try_into_blob()
        .map_err(|e| anyhow!("object {oid} is not a blob: {e}"))?;
    Ok(std::mem::take(&mut blob.data))
}

/// (commit hex, tree id) of HEAD.
fn head(repo: &gix::Repository) -> anyhow::Result<(String, gix::hash::ObjectId)> {
    let commit_id = repo.head_id().context("repo has no HEAD commit")?;
    let tree_id = repo.head_tree_id().context("repo has no HEAD tree")?;
    Ok((commit_id.detach().to_string(), tree_id.detach()))
}

/// True if `old` is HEAD's ancestor (or HEAD itself), i.e. the history is
/// fast-forward from the indexed commit. False = history rewrite.
fn is_ancestor(repo: &gix::Repository, old: gix::hash::ObjectId, head_hex: &str) -> bool {
    let Ok(head_oid) = gix::hash::ObjectId::from_hex(head_hex.as_bytes()) else {
        return false;
    };
    if head_oid == old {
        return true;
    }
    let Ok(commit) = repo.find_commit(head_oid) else {
        return false;
    };
    let Ok(walk) = commit.ancestors().all() else {
        return false;
    };
    walk.take(ANCESTRY_WALK_LIMIT)
        .filter_map(|info| info.ok())
        .any(|info| info.id == old)
}

// ---------------------------------------------------------------------------
// extraction pipeline
// ---------------------------------------------------------------------------

/// A file that survived all skip rules, with its extracted artifact.
struct PreparedDoc {
    meta: DocMeta,
    content: Vec<u8>,
    art: ExtractedArtifact,
    cas_hit: bool,
}

fn is_binary(content: &[u8]) -> bool {
    let prefix = &content[..content.len().min(8192)];
    memchr::memchr(0, prefix).is_some()
}

/// Environment variable overriding ingest read/extraction pool threads with
/// a positive integer. Values that do not parse or are 0 are ignored (auto
/// sizing); explicit values are clamped to `1..=256` and to the item count.
pub const INGEST_THREADS_ENV: &str = "INDEXIO_INGEST_THREADS";
/// Cap on auto-sized thread count (explicit override can go up to 256).
const MAX_AUTO_THREADS: usize = 32;
const MAX_OVERRIDE_THREADS: usize = 256;
/// Auto sizing uses at most one thread per ~32 KiB of input (and never more
/// threads than items), so tiny edits and tiny files run on one thread instead
/// of oversubscribing while multi-megabyte files parallelize freely.
const MIN_BYTES_PER_THREAD: usize = 32 * 1024;
/// Target raw input bytes buffered in one streaming read/extract batch.
const BATCH_TARGET_BYTES: usize = 8 * 1024 * 1024;
const BATCH_MAX_ITEMS: usize = 512;

fn parse_thread_override(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .map(|n| n.min(MAX_OVERRIDE_THREADS))
}

fn configured_thread_override() -> Option<usize> {
    std::env::var(INGEST_THREADS_ENV)
        .ok()
        .and_then(|s| parse_thread_override(&s))
}

/// Pure pool sizing for `n_items` work items totalling `total_bytes` on a
/// machine with `hw_threads` logical CPUs. One item (or an override of 1)
/// yields 1 thread so callers run inline without spawning a pool.
fn pool_threads_for(
    n_items: usize,
    total_bytes: usize,
    hw_threads: usize,
    override_threads: Option<usize>,
) -> usize {
    if n_items <= 1 {
        return 1;
    }
    if let Some(t) = override_threads {
        return t.clamp(1, MAX_OVERRIDE_THREADS).min(n_items);
    }
    let cap = hw_threads.max(1).min(MAX_AUTO_THREADS);
    let by_bytes = (total_bytes / MIN_BYTES_PER_THREAD).max(1);
    cap.min(by_bytes).min(n_items).max(1)
}

/// Default native stack budget for ingest parser/read worker threads (4 MiB).
/// Rayon's default is 2 MiB (`RAYON_STACK_SIZE` unset); tree-sitter C queries
/// and graph/type recursion on complex inputs exceeded that on 32-thread pools.
const WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;
/// Upper bound on cached custom pools. Auto tiers use at most 5 sizes
/// (`{2, 4, 8, 16, 32}` -> at most 62 worker threads across all auto pools).
const MAX_CACHED_POOLS: usize = 6;

static INGEST_POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

/// Pure stack-size policy: 4 MiB floor, honoring `RAYON_STACK_SIZE` or
/// `RUST_MIN_STACK` when they request a larger positive byte count, so an
/// ambient small value never shrinks parser worker stacks below 4 MiB.
fn worker_stack_size_from(rayon_env: Option<&str>, rust_env: Option<&str>) -> usize {
    let parse = |s: &str| s.trim().parse::<usize>().ok().filter(|&n| n > 0);
    let env_max = rayon_env
        .and_then(parse)
        .into_iter()
        .chain(rust_env.and_then(parse))
        .max()
        .unwrap_or(0);
    WORKER_STACK_BYTES.max(env_max)
}

fn worker_stack_size() -> usize {
    worker_stack_size_from(
        std::env::var("RAYON_STACK_SIZE").ok().as_deref(),
        std::env::var("RUST_MIN_STACK").ok().as_deref(),
    )
}

/// Snap auto thread counts to power-of-two tiers so warm passes share the
/// same handful of pools instead of creating and evicting a new pool for
/// every slightly different batch size.
fn auto_tier_threads(t: usize) -> usize {
    if t <= 1 {
        1
    } else {
        t.next_power_of_two().min(MAX_AUTO_THREADS)
    }
}

fn adaptive_threads(n_items: usize, total_bytes: usize) -> usize {
    let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let ov = configured_thread_override();
    let t = pool_threads_for(n_items, total_bytes, hw, ov);
    if ov.is_some() {
        t
    } else {
        auto_tier_threads(t)
    }
}

/// Cached thread pools keyed by exact thread count. Auto tiers hit only
/// `{2, 4, 8, 16, 32}`; explicit `INDEXIO_INGEST_THREADS` overrides are kept
/// exact and bounded to `MAX_CACHED_POOLS` entries via single-entry eviction
/// (never flushing all warm pools at once).
fn ingest_pool(threads: usize) -> Arc<rayon::ThreadPool> {
    let cache = INGEST_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = guard.get(&threads) {
        return Arc::clone(p);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(worker_stack_size())
        .thread_name(move |i| format!("indexio-ingest-{threads}-{i}"))
        .build()
        .expect("rayon ingest thread pool");
    let pool = Arc::new(pool);
    if guard.len() >= MAX_CACHED_POOLS {
        // Evict one pool (largest thread count), keeping the rest warm.
        if let Some(&victim) = guard.keys().max() {
            guard.remove(&victim);
        }
    }
    guard.insert(threads, Arc::clone(&pool));
    pool
}

fn on_ingest_worker_thread() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|n| n.starts_with("indexio-ingest-"))
}

/// Run `f` on an adaptive pool of `threads` threads, or inline on the
/// calling thread when `threads <= 1` (zero thread/pool overhead for tiny edits).
/// When already on an `indexio-ingest-*` worker, runs `f` inline on that worker
/// so rayon parallel iterators inside `f` use the current pool instead of
/// cross-pool `install` (which blocks an outer worker and spawns extra threads).
fn run_in_pool<T: Send, F: FnOnce() -> T + Send>(threads: usize, f: F) -> T {
    if threads <= 1 || on_ingest_worker_thread() {
        f()
    } else {
        ingest_pool(threads).install(f)
    }
}

/// Batch item count from the previous batch's item/byte totals: aims for
/// `target_bytes` raw bytes per batch within `[1, max_items]`, never 0 for
/// `remaining > 0`.
fn next_batch_items(
    remaining: usize,
    prev: Option<(usize, usize)>,
    target_bytes: usize,
    max_items: usize,
) -> usize {
    if remaining == 0 {
        return 0;
    }
    let max_items = max_items.max(1);
    let n = match prev {
        Some((items, bytes)) if items > 0 => {
            let mean = (bytes / items).max(256) as u128;
            let est = (target_bytes as u128) / mean;
            est.clamp(1, max_items as u128) as usize
        }
        _ => (target_bytes / 8192).clamp(1, max_items),
    };
    n.min(remaining).max(1)
}

/// Extract one file (CAS first). Skip rules: unknown lang (unless a plain
/// name-only or PDF text marker), > MAX_DOC_BYTES, text over its cap, or binary.
fn extract_one(path: String, content: Vec<u8>, cas: &Cas) -> Option<PreparedDoc> {
    let mut lang = Lang::from_path(&path);
    // a plain folder's name-only entry (a document, or text over
    // the cap) is indexed as the text it is
    if content.starts_with(NAME_ONLY_MARKER.as_bytes()) || content.starts_with(PDF_TEXT_MARKER.as_bytes()) {
        lang = Lang::Text;
    }
    if lang == Lang::Unknown {
        debug!(%path, "skip: unknown language");
        return None;
    }
    if content.len() > MAX_DOC_BYTES {
        debug!(%path, "skip: >4MiB");
        return None;
    }
    if lang == Lang::Text && content.len() > text_cap(&path) {
        debug!(%path, "skip: text file over the cap");
        return None;
    }
    if is_binary(&content) {
        debug!(%path, "skip: binary");
        return None;
    }
    let blob = BlobId::from_content(&content);
    let raw_len = content.len() as u32;
    let (art, cas_hit) = match cas.get(&blob, lang) {
        Some(art) => (art, true),
        None => {
            let ngrams = grams::extract(&content, &CommonGrams::empty());
            let (symbols, calls, graph) = if indexio_symbols::supported(lang) {
                indexio_symbols::extract_with_graph(lang, &content)
            } else {
                (Vec::new(), Vec::new(), Default::default())
            };
            let art = ExtractedArtifact {
                ngrams,
                symbols,
                calls,
                raw_len,
                lang,
                graph,
            };
            // A failed put only costs a future CAS miss.
            if let Err(e) = cas.put(&blob, lang, &art) {
                warn!(%path, error = %e, "CAS put failed");
            }
            (art, false)
        }
    };
    Some(PreparedDoc {
        meta: DocMeta {
            blob,
            repo_id: 0,
            path,
            lang,
            raw_len,
        },
        content,
        art,
        cas_hit,
    })
}

/// Extract (CAS-first) candidate files with adaptive bounded parallelism.
/// Order of surviving docs matches input order.
fn extract_docs(files: Vec<(String, Vec<u8>)>, cas: &Cas) -> Vec<PreparedDoc> {
    let total_bytes = files.iter().fold(0usize, |acc, (_, c)| acc.saturating_add(c.len()));
    let threads = adaptive_threads(files.len(), total_bytes);
    extract_docs_with_threads(files, cas, threads)
}

fn extract_docs_with_threads(files: Vec<(String, Vec<u8>)>, cas: &Cas, threads: usize) -> Vec<PreparedDoc> {
    if threads <= 1 {
        return files
            .into_iter()
            .filter_map(|(path, content)| extract_one(path, content, cas))
            .collect();
    }
    run_in_pool(threads, || {
        files
            .into_par_iter()
            .map(|(path, content)| extract_one(path, content, cas))
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect()
    })
}

/// Controls new `SERVICE_DOC` extraction at ingest write time (default enabled).
/// Readers never consult it and continue serving stored slots.
pub const SERVICE_GRAPH_ENV: &str = "INDEXIO_SERVICE_GRAPH";

/// Explicit `0`/`false`/`off`/`no` disable; `1`/`true`/`on`/`yes` enable.
/// Unset, empty, or unrecognized values default to enabled. Case-insensitive.
pub fn service_graph_opt_enabled(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None => true,
        Some(v) => !matches!(
            v.to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

fn service_graph_env_enabled() -> bool {
    service_graph_opt_enabled(std::env::var(SERVICE_GRAPH_ENV).ok().as_deref())
}

/// Best-effort per-file service facts. Extraction/validation/UTF-8 failures never
/// fail source indexing, and config producer values are stripped by `extract`.
fn service_doc_json_for(
    repo_name: &str,
    meta: &DocMeta,
    content: &[u8],
    service_enabled: bool,
) -> Option<Vec<u8>> {
    if !service_enabled {
        return None;
    }
    let text = std::str::from_utf8(content).ok()?;
    let doc = match FileServiceDoc::extract(
        repo_name,
        &meta.path,
        &meta.blob.hex(),
        text,
        ServiceDocLimits::default(),
    ) {
        Ok(doc) if !doc.facts.is_empty() => doc,
        Ok(_) => return None,
        Err(e) => {
            debug!(path = %meta.path, error = %e, "service doc validation skipped");
            return None;
        }
    };
    match doc.to_bytes() {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            debug!(path = %meta.path, error = %e, "service doc serialization skipped");
            None
        }
    }
}

/// Single doc write with precomputed `service_json` (`None` = no service slot).
/// Never calls `add_doc*` twice for one doc. Extraction happens in parallel
/// via `precompute_service_json` rather than serially on the writer thread.
fn add_source_doc_with_json(
    writer: &mut ShardWriter,
    meta: &DocMeta,
    content: &[u8],
    art: &ExtractedArtifact,
    service_json: Option<Vec<u8>>,
) -> io::Result<u32> {
    let options = DocWriteOptions {
        has_graph: Some(true),
        service_json,
        ..DocWriteOptions::default()
    };
    writer.add_doc_with_options(meta, content, art, &options)
}

/// Reference helper computing service JSON inline (used by unit tests and
/// small single-doc callers).
#[cfg(test)]
fn add_source_doc(
    writer: &mut ShardWriter,
    repo_name: &str,
    meta: &DocMeta,
    content: &[u8],
    art: &ExtractedArtifact,
    service_enabled: bool,
) -> io::Result<u32> {
    let service_json = service_doc_json_for(repo_name, meta, content, service_enabled);
    add_source_doc_with_json(writer, meta, content, art, service_json)
}

/// Precompute `service_doc_json_for` bytes in parallel on the ingest pool so
/// `FileServiceDoc::extract` and serialization never run serially on the shard
/// writer thread (or under `RepoLock`). Byte-identical to per-doc inline calls.
/// Thread count for parallel service extraction: 1 for a single doc, else
/// 2..=8 threads with ~8 docs per thread minimum so small-byte source batches
/// do not collapse to 1 thread (unlike byte-based `adaptive_threads`).
fn service_prep_threads(n_docs: usize) -> usize {
    if n_docs <= 1 {
        1
    } else {
        (n_docs / 8).clamp(2, 8).min(n_docs)
    }
}

fn precompute_service_json(name: &str, docs: &[PreparedDoc], service_enabled: bool) -> Vec<Option<Vec<u8>>> {
    if !service_enabled || docs.is_empty() {
        return vec![None; docs.len()];
    }
    let threads = service_prep_threads(docs.len());
    if threads <= 1 {
        let d = &docs[0];
        return vec![service_doc_json_for(name, &d.meta, &d.content, true)];
    }
    run_in_pool(threads, || {
        docs.par_iter()
            .map(|d| service_doc_json_for(name, &d.meta, &d.content, true))
            .collect()
    })
}

/// Write `docs` as one shard (repo_id = 0, repos = [name]) and return its
/// path. No shard is written when there is nothing to add (delta with zero
/// indexable changes).
fn write_shard(shards_dir: &Path, name: &str, docs: &[PreparedDoc]) -> anyhow::Result<Option<PathBuf>> {
    if docs.is_empty() {
        return Ok(None);
    }
    let service_enabled = service_graph_env_enabled();
    let service_bytes = precompute_service_json(name, docs, service_enabled);
    let mut writer = ShardWriter::new(shards_dir)?;
    for (d, sj) in docs.iter().zip(service_bytes) {
        add_source_doc_with_json(&mut writer, &d.meta, &d.content, &d.art, sj)?;
    }
    let path = writer.finish(&[name.to_string()])?;
    debug!(?path, docs = docs.len(), "shard written");
    Ok(Some(path))
}

/// Read blob contents with adaptive parallel object-store reads, preserving
/// input order and returning the first error in input order (same context
/// `reading blob <path>` as the old sequential loop). Uses `ThreadSafeRepository`
/// handles converted to per-chunk thread-local repositories.
fn read_all(repo: &gix::Repository, files: Vec<TreeFile>) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let est_bytes = files.len().saturating_mul(16 * 1024);
    let threads = adaptive_threads(files.len(), est_bytes);
    read_blobs_with_threads(repo, files, threads)
}

fn read_blobs_with_threads(
    repo: &gix::Repository,
    files: Vec<TreeFile>,
    threads: usize,
) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    if threads <= 1 {
        let mut out = Vec::with_capacity(files.len());
        for f in files {
            let content = read_blob(repo, f.oid).with_context(|| format!("reading blob {}", f.path))?;
            out.push((f.path, content));
        }
        return Ok(out);
    }
    let threads = threads.min(files.len());
    let sync = repo.clone().into_sync();
    let chunk_len = (files.len() / threads.saturating_mul(4).max(1)).max(1);
    let nested: Vec<Vec<anyhow::Result<(String, Vec<u8>)>>> = run_in_pool(threads, || {
        files
            .par_chunks(chunk_len)
            .map(|chunk| {
                let local = sync.to_thread_local();
                chunk
                    .iter()
                    .map(|f| {
                        let content =
                            read_blob(&local, f.oid).with_context(|| format!("reading blob {}", f.path))?;
                        Ok((f.path.clone(), content))
                    })
                    .collect()
            })
            .collect()
    });
    nested.into_iter().flatten().collect()
}

/// Parallel blob read + CAS-first extraction for one batch of git blobs,
/// without ever building a batch-wide `Vec<Vec<u8>>` of raw file contents:
/// each worker reads and extracts its own blob before moving on. Returns
/// total raw bytes read and the indexable docs in input order.
fn read_extract_git_chunk(
    sync: &gix::ThreadSafeRepository,
    chunk: Vec<TreeFile>,
    cas: &Cas,
    threads: usize,
) -> anyhow::Result<(usize, Vec<PreparedDoc>)> {
    if chunk.is_empty() {
        return Ok((0, Vec::new()));
    }
    if threads <= 1 {
        let local = sync.to_thread_local();
        let mut total_bytes = 0usize;
        let mut docs = Vec::new();
        for f in chunk {
            let content =
                read_blob(&local, f.oid).with_context(|| format!("reading blob {}", f.path))?;
            total_bytes = total_bytes.saturating_add(content.len());
            if let Some(d) = extract_one(f.path.clone(), content, cas) {
                docs.push(d);
            }
        }
        return Ok((total_bytes, docs));
    }
    let threads = threads.min(chunk.len());
    let chunk_len = (chunk.len() / threads.saturating_mul(4).max(1)).max(1);
    let nested: Vec<Vec<anyhow::Result<(usize, Option<PreparedDoc>)>>> = run_in_pool(threads, || {
        chunk
            .par_chunks(chunk_len)
            .map(|part| {
                let local = sync.to_thread_local();
                part.iter()
                    .map(|f| {
                        let content =
                            read_blob(&local, f.oid).with_context(|| format!("reading blob {}", f.path))?;
                        let raw = content.len();
                        Ok((raw, extract_one(f.path.clone(), content, cas)))
                    })
                    .collect()
            })
            .collect()
    });
    let mut total_bytes = 0usize;
    let mut docs = Vec::new();
    for r in nested.into_iter().flatten() {
        let (raw, doc) = r?;
        total_bytes = total_bytes.saturating_add(raw);
        if let Some(d) = doc {
            docs.push(d);
        }
    }
    Ok((total_bytes, docs))
}

/// Streaming batches of git blob extraction. Holds only `files` metadata and
/// one bounded batch of `PreparedDoc`s at a time (bounded by `target_bytes` of
/// raw input as estimated from previous batches), so full passes do not
/// materialize whole-corpus raw content and artifact vectors before writing.
fn git_batches<'a>(
    repo: &gix::Repository,
    files: Vec<TreeFile>,
    cas: &'a Cas,
    target_bytes: usize,
) -> impl Iterator<Item = anyhow::Result<Vec<PreparedDoc>>> + 'a {
    let sync = repo.clone().into_sync();
    let mut iter = files.into_iter();
    let mut prev: Option<(usize, usize)> = None; // (items, raw bytes)
    let mut failed = false;
    std::iter::from_fn(move || {
        if failed || iter.as_slice().is_empty() {
            return None;
        }
        let take = next_batch_items(iter.as_slice().len(), prev, target_bytes, BATCH_MAX_ITEMS);
        let n_items = take.min(iter.as_slice().len());
        let chunk: Vec<TreeFile> = iter.by_ref().take(n_items).collect();
        let est_bytes = match prev {
            Some((n, b)) if n > 0 => (b / n).saturating_mul(chunk.len()),
            _ => chunk.len().saturating_mul(16 * 1024),
        };
        let threads = adaptive_threads(chunk.len(), est_bytes);
        match read_extract_git_chunk(&sync, chunk, cas, threads) {
            Ok((bytes, docs)) => {
                prev = Some((n_items, bytes));
                Some(Ok(docs))
            }
            Err(e) => {
                failed = true;
                Some(Err(e))
            }
        }
    })
}

#[cfg(test)]
static TEST_PEAK_BATCH_DOC_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Debug)]
struct BuildSummary {
    docs_added: u64,
    cas_hits: u64,
    bytes_indexed: u64,
    changed_paths: Vec<String>,
}

/// Write extracted batches into one shard (created lazily on the first doc;
/// no shard or leftover temp file when nothing is indexable). Each doc is fed
/// straight into `ShardWriter` and its `PreparedDoc` (content + unpacked gram
/// vectors + artifact) dropped immediately, instead of retaining a whole
/// corpus `Vec<PreparedDoc>` alongside the writer's own storage.
fn write_batches<I>(
    shards_dir: &Path,
    name: &str,
    batches: I,
) -> anyhow::Result<BuildSummary>
where
    I: Iterator<Item = anyhow::Result<Vec<PreparedDoc>>>,
{
    let service_enabled = service_graph_env_enabled();
    let mut writer: Option<ShardWriter> = None;
    let mut summary = BuildSummary {
        docs_added: 0,
        cas_hits: 0,
        bytes_indexed: 0,
        changed_paths: Vec::new(),
    };
    let mut it = batches;
    let mut next_batch_ms = 0.0f64;
    let mut service_prep_ms = 0.0f64;
    let mut add_doc_ms = 0.0f64;
    loop {
        let t_next = Instant::now();
        let next = it.next();
        next_batch_ms += phase_ms(t_next.elapsed());
        let Some(batch) = next else { break };
        let batch = batch?;
        let t_svc = Instant::now();
        let service_bytes = precompute_service_json(name, &batch, service_enabled);
        service_prep_ms += phase_ms(t_svc.elapsed());
        for (doc, sj) in batch.iter().zip(service_bytes) {
            let t_add = Instant::now();
            if writer.is_none() {
                fs::create_dir_all(shards_dir)?;
                writer = Some(ShardWriter::new(shards_dir)?);
            }
            let w = writer.as_mut().expect("writer just created");
            add_source_doc_with_json(w, &doc.meta, &doc.content, &doc.art, sj)?;
            add_doc_ms += phase_ms(t_add.elapsed());
            summary.docs_added += 1;
            summary.cas_hits += u64::from(doc.cas_hit);
            summary.bytes_indexed += doc.content.len() as u64;
            summary.changed_paths.push(doc.meta.path.clone());
        }
    }
    let t_finish = Instant::now();
    if let Some(w) = writer {
        let path = w.finish(&[name.to_string()])?;
        debug!(?path, docs = summary.docs_added, next_batch_ms, service_prep_ms, add_doc_ms, finish_shard_ms = phase_ms(t_finish.elapsed()), "write_batches shard written");
    } else {
        debug!(docs = 0u64, next_batch_ms, service_prep_ms, add_doc_ms, "write_batches no shard (empty)");
    }
    Ok(summary)
}

// ---------------------------------------------------------------------------
// RepoState persistence
// ---------------------------------------------------------------------------

fn repos_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("repos")
}

fn state_path(data_dir: &Path, name: &str) -> PathBuf {
    repos_dir(data_dir).join(format!("{name}.json"))
}

fn load_state(data_dir: &Path, name: &str) -> io::Result<RepoState> {
    let bytes = fs::read(state_path(data_dir, name))?;
    serde_json::from_slice(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Read a registered repo's state (surfaces resolve a repo name
/// to its working-tree path for `impact --diff`).
pub fn repo_state(data_dir: &Path, name: &str) -> io::Result<RepoState> {
    load_state(data_dir, name)
}

/// Atomic write: tmp file in the same directory + rename.
fn save_state(data_dir: &Path, state: &RepoState) -> io::Result<()> {
    let dir = repos_dir(data_dir);
    fs::create_dir_all(&dir)?;
    let path = state_path(data_dir, &state.name);
    let tmp = dir.join(format!(".{}.json.tmp", state.name));
    let bytes = serde_json::to_vec_pretty(state)?;
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// time (no chrono/time dep: minimal unix -> ISO-8601 UTC)
// ---------------------------------------------------------------------------

fn unix_to_iso(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    if mo <= 2 {
        y += 1;
    }
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// `YYYY-MM-DD` (UTC) of a unix timestamp.
pub fn unix_to_iso_date(secs: u64) -> String {
    unix_to_iso(secs).chars().take(10).collect()
}

fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    unix_to_iso(secs)
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

/// Full index of a local git repo at HEAD (commit-deterministic: blobs are
/// read from the HEAD tree, not the working directory).
///
/// Errors if `<data_dir>/repos/<name>.json` already exists — use
/// `reindex_repo` for registered repos.
pub fn index_repo(
    repo_path: &Path,
    name: &str,
    data_dir: &Path,
    cas: &Cas,
) -> anyhow::Result<IndexReport> {
    let t0 = Instant::now();
    if state_path(data_dir, name).exists() {
        bail!("repo '{name}' is already registered; use reindex_repo");
    }
    let shards_dir = data_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;
    fs::create_dir_all(repos_dir(data_dir))?;

    let repo = match gix::open(repo_path) {
        Ok(r) => r,
        // Not a git repository: index the directory tree as-is.
        Err(_) if repo_path.is_dir() && !repo_path.join(".git").exists() => {
            return index_dir(repo_path, name, data_dir, cas)
        }
        Err(e) => return Err(e).with_context(|| format!("opening {}", repo_path.display())),
    };
    // a fresh `git init` with no commit yet: there is no tree, only the
    // working tree (a 1,667-file project failed to index, and its sessions
    // fell back to the shell)
    if is_unborn(&repo) {
        save_state(
            data_dir,
            &RepoState {
                name: name.to_string(),
                path: repo_path.to_path_buf(),
                last_commit: None,
                indexed_at: iso_now(),
                plain: false,
                worktree: true,
                skip: Vec::new(),
                pdf_text: false,
                within: Vec::new(),
                extract_gen: 0,
            },
        )?;
        return reindex_worktree(name, data_dir, cas);
    }
    let (commit, tree_id) = head(&repo)?;
    let files = tree_files(&repo, tree_id)?;
    let summary = write_batches(
        &shards_dir,
        name,
        git_batches(&repo, files, cas, BATCH_TARGET_BYTES),
    )?;
    let report = IndexReport {
        repo: name.to_string(),
        commit,
        docs_added: summary.docs_added,
        docs_deleted: 0,
        docs_unchanged: 0,
        cas_hits: summary.cas_hits,
        cas_misses: summary.docs_added - summary.cas_hits,
        bytes_indexed: summary.bytes_indexed,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths: summary.changed_paths,
    };
    save_state(
        data_dir,
        &RepoState {
            name: name.to_string(),
            path: repo_path.to_path_buf(),
            last_commit: Some(report.commit.clone()),
            indexed_at: iso_now(),
            plain: false,
            worktree: false,
            skip: Vec::new(),
            pdf_text: false,
            within: Vec::new(),
            extract_gen: indexio_symbols::GENERATION,
        },
    )?;
    Ok(report)
}

impl RepoState {
    /// Indexed from the filesystem rather than git: a plain folder, or a
    /// `within` folder (stored with `plain: false` so that binaries without
    /// the `within` rule take it for a git repo they cannot open and leave
    /// it alone, instead of indexing the whole tree around the notes).
    pub fn is_plain(&self) -> bool {
        self.plain || !self.within.is_empty()
    }
}

/// Whether HEAD names a branch with no commit yet (a fresh `git init`).
fn is_unborn(repo: &gix::Repository) -> bool {
    repo.head().is_ok_and(|h| h.is_unborn())
}

// ---------------------------------------------------------------------------
// Plain directories (no git)
// ---------------------------------------------------------------------------

/// Directory names never descended into when indexing a plain tree (build
/// output, dependency caches, VCS internals). Hidden directories are skipped
/// too.
pub const SKIP_DIRS: &[&str] = &[
    "node_modules", "target", "dist", "build", "out", "vendor", "__pycache__",
    "venv", ".venv", "env", "site-packages", "bower_components", "coverage",
    "obj", "bin", "Pods", "DerivedData",
];

/// Hidden directories that hold what an agent asks about — CI workflows,
/// cargo and editor configuration, dev containers — and are indexed like
/// any other folder. Every other dot-directory (`.git`,
/// `.venv`, `.idea`, `.next`, `.cache` …) is skipped.
pub const KEEP_DOT_DIRS: &[&str] = &[
    ".github", ".gitlab", ".circleci", ".cargo", ".devcontainer", ".vscode", ".config",
    ".husky", ".changeset", ".storybook", ".well-known",
];

/// Whether a directory entry should be skipped by the plain-tree walker.
pub fn skip_dir_name(name: &str) -> bool {
    SKIP_DIRS.contains(&name) || (name.starts_with('.') && !KEEP_DOT_DIRS.contains(&name))
}

/// Whether a repo-relative path lies under a skipped directory: the same
/// rule for a HEAD tree, a working tree and a plain folder, so a delta
/// between any two of them never adds and tombstones the same file.
pub fn under_skipped_dir(rel: &str) -> bool {
    let mut segs = rel.split('/').peekable();
    while let Some(seg) = segs.next() {
        if segs.peek().is_some() && skip_dir_name(seg) {
            return true;
        }
    }
    false
}

/// Whether `dir` is a cache/build-output directory by its own declaration
///: cargo stamps every target directory — `target/`,
/// `--target-dir target-bench-B`, `CARGO_TARGET_DIR=…` — with a
/// `CACHEDIR.TAG` file, as do pip, pytest, Gradle and other cache writers.
/// [`SKIP_DIRS`] only knows the conventional names: one checkout had
/// 1,034 cargo dep-info `.d` files from `target-bench-B/` indexed as D
/// source, 55 % of the repo's docs.
pub fn is_cache_dir(dir: &Path) -> bool {
    dir.join("CACHEDIR.TAG").is_file()
}

/// Whether the file at `rel` (a '/'-separated path under `root`) lies
/// under a directory that [`is_cache_dir`]; `memo` caches the answer per
/// directory across one pass so a tree costs one stat per directory.
pub fn under_cache_dir(root: &Path, rel: &str, memo: &mut HashMap<String, bool>) -> bool {
    let mut prefix = String::new();
    let mut segs = rel.split('/').peekable();
    while let Some(seg) = segs.next() {
        if segs.peek().is_none() {
            break; // the file itself
        }
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(seg);
        let cached = match memo.get(&prefix) {
            Some(&b) => b,
            None => {
                let b = is_cache_dir(&root.join(&prefix));
                memo.insert(prefix.clone(), b);
                b
            }
        };
        if cached {
            return true;
        }
    }
    false
}

/// Every regular file under `root` (relative '/'-separated paths, sorted),
/// skipping [`SKIP_DIRS`] and hidden directories; symlinks are not followed.
pub fn walk_plain_tree(root: &Path) -> anyhow::Result<Vec<String>> {
    walk_plain_tree_skipping(root, &[])
}

/// Whether `dir` is a git checkout of its own: a `.git` directory, or the
/// `.git` file of a linked worktree. It is indexed as its own repo, never as
/// part of an enclosing folder.
pub fn is_git_checkout(dir: &Path) -> bool {
    dir.join(".git").exists()
}

/// [`walk_plain_tree`] that also leaves out nested git checkouts and the
/// root-relative folders in `skip` (excluded paths, folders registered as
/// repos of their own), compared case-insensitively.
pub fn walk_plain_tree_skipping(root: &Path, skip: &[String]) -> anyhow::Result<Vec<String>> {
    fn walk(root: &Path, dir: &Path, skip: &[String], out: &mut Vec<String>) -> anyhow::Result<()> {
        for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let entry = entry?;
            let ft = entry.file_type()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if ft.is_dir() {
                let path = entry.path();
                let rel = path.strip_prefix(root).map(|p| p.to_string_lossy().replace('\\', "/").to_lowercase()).unwrap_or_default();
                if !skip_dir_name(&name) && !is_cache_dir(&path) && !is_git_checkout(&path) && !skip.contains(&rel) {
                    walk(root, &path, skip, out)?;
                }
            } else if ft.is_file() {
                let rel = entry
                    .path()
                    .strip_prefix(root)
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or(name);
                out.push(rel);
            }
        }
        Ok(())
    }
    let skip: Vec<String> = skip.iter().map(|s| s.trim_matches('/').replace('\\', "/").to_lowercase()).collect();
    let mut out = Vec::new();
    walk(root, root, &skip, &mut out)?;
    out.sort();
    Ok(out)
}

/// First line of a name-only entry: a plain-folder file whose contents are
/// not indexed (a document format, or text over the size cap) but whose
/// name is, so `list_files` and a search for words of its name find it.
pub const NAME_ONLY_MARKER: &str = "indexio name-only entry";

/// The indexed text standing in for a file whose contents are not indexed.
fn name_only_entry(rel: &str, len: u64, why: &str) -> Vec<u8> {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    // the words of the name, so `Q3_ReportDraft.pdf` matches "report draft"
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in stem.chars() {
        if (!c.is_alphanumeric() || (c.is_uppercase() && prev_lower)) && !cur.is_empty() {
            words.push(std::mem::take(&mut cur).to_lowercase());
        }
        if c.is_alphanumeric() {
            cur.push(c);
        }
        prev_lower = c.is_lowercase();
    }
    if !cur.is_empty() {
        words.push(cur.to_lowercase());
    }
    let dir = rel.rsplit_once('/').map_or("", |(d, _)| d);
    format!(
        "{NAME_ONLY_MARKER}: {why}\nfile: {rel}\nfolder: {dir}\nname: {name}\nwords: {}\nsize: {len} bytes\n",
        words.join(" ")
    )
    .into_bytes()
}

/// First line of the indexed text of a PDF (a plain folder with
/// `pdf_text`): the text layer, extracted.
pub const PDF_TEXT_MARKER: &str = "indexio pdf text";

/// PDFs larger than this keep their name-only entry even with `pdf_text`.
const PDF_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Longest a single PDF may take to extract before it keeps its name-only
/// entry (a pathological file must not stall a background pass).
const PDF_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

/// The text layer of a PDF, or `None` (no text, malformed, too slow). The
/// parser runs on its own thread, behind a panic guard and a timeout.
fn pdf_text_layer(bytes: Vec<u8>) -> Option<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("pdf-text".into())
        .stack_size(worker_stack_size())
        .spawn(move || {
            let r = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem(&bytes).ok());
            let _ = tx.send(r.ok().flatten());
        })
        .ok()?;
    let text = rx.recv_timeout(PDF_TIMEOUT).ok().flatten()?;
    // a scan has no text layer; a few stray glyphs are not one either
    (text.chars().filter(|c| c.is_alphanumeric()).count() >= 20).then_some(text)
}

/// The indexed text of a PDF: its text layer under a header, capped like
/// any text file, or its name-only entry when it has none.
fn pdf_entry(rel: &str, bytes: Vec<u8>) -> Vec<u8> {
    let len = bytes.len() as u64;
    let Some(text) = pdf_text_layer(bytes) else {
        return name_only_entry(rel, len, "no text layer found (a scan, or unreadable); open the file itself to read it");
    };
    // collapse the layout's runs of blank lines; NULs would read as binary
    let mut body = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.replace('\0', "").lines() {
        let l = line.trim_end();
        blank = if l.is_empty() { blank + 1 } else { 0 };
        if blank <= 1 {
            body.push_str(l);
            body.push('\n');
        }
    }
    let mut out = format!("{PDF_TEXT_MARKER}: extracted from {rel} ({len} bytes); open the file itself for layout and images\n\n");
    let room = MAX_TEXT_BYTES.saturating_sub(out.len() + 64);
    if body.len() > room {
        let mut cut = room;
        while !body.is_char_boundary(cut) {
            cut -= 1;
        }
        out.push_str(&body[..cut]);
        out.push_str("\n[… text truncated at the size cap]\n");
    } else {
        out.push_str(&body);
    }
    out.into_bytes()
}

/// What a plain folder indexes for one file.
enum PlainFile {
    /// Not indexed at all (an image, an archive, an unknown type).
    Skip,
    /// Indexed by name only, with this entry as its text.
    NameOnly(Vec<u8>),
    /// Indexed by contents: read the file.
    Read,
    /// A PDF whose text layer is indexed: read it and extract.
    Pdf,
}

/// Text files up to their cap are indexed by contents; documents
/// ([`Lang::is_name_only`]) and text over the cap by name — PDFs by their
/// text layer when the folder has `pdf_text`.
fn plain_file(rel: &str, len: u64, pdf_text: bool) -> PlainFile {
    let lang = Lang::from_path(rel);
    if lang == Lang::Unknown {
        if pdf_text && len <= PDF_MAX_BYTES && rel.to_ascii_lowercase().ends_with(".pdf") && !Lang::is_secret_path(rel) {
            return PlainFile::Pdf;
        }
        return if Lang::is_name_only(rel) {
            PlainFile::NameOnly(name_only_entry(rel, len, "the contents are not indexed (not a text file); open the file itself to read it"))
        } else {
            PlainFile::Skip
        };
    }
    let cap = if lang == Lang::Text { text_cap(rel) } else { MAX_DOC_BYTES };
    if len as usize > cap {
        return PlainFile::NameOnly(name_only_entry(rel, len, "the contents are not indexed (over the size cap); open the file itself to read it"));
    }
    PlainFile::Read
}

/// The indexed bytes of one plain-folder file: its contents or its name-only
/// entry; `None` when it is not indexed or unreadable.
fn plain_bytes(root: &Path, rel: &str, pdf_text: bool) -> Option<Vec<u8>> {
    let path = root.join(rel);
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let read = || match fs::read(&path) {
        Ok(c) => Some(c),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "skip: unreadable");
            None
        }
    };
    match plain_file(rel, meta.len(), pdf_text) {
        PlainFile::Skip => None,
        PlainFile::NameOnly(e) => Some(e),
        PlainFile::Read => read(),
        PlainFile::Pdf => read().map(|b| pdf_entry(rel, b)),
    }
}

/// Group items into ordered batches of at most `max_items` items and
/// `target_bytes` total size (a single item larger than `target_bytes` still
/// forms its own batch).
fn group_by_bytes<T>(
    items: Vec<T>,
    mut size_of: impl FnMut(&T) -> u64,
    target_bytes: usize,
    max_items: usize,
) -> Vec<Vec<T>> {
    let target = (target_bytes as u64).max(1);
    let max_items = max_items.max(1);
    let mut groups = Vec::new();
    let mut cur = Vec::new();
    let mut bytes = 0u64;
    for item in items {
        let sz = size_of(&item);
        if !cur.is_empty() && (cur.len() >= max_items || bytes.saturating_add(sz) > target) {
            groups.push(std::mem::take(&mut cur));
            bytes = 0;
        }
        bytes = bytes.saturating_add(sz);
        cur.push(item);
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    groups
}

/// Streaming batches of plain-folder extraction: each batch reads (and for
/// PDFs extracts text) and symbol/gram-extracts its files in parallel and
/// yields `PreparedDoc`s in sorted path order, dropping each batch's buffers
/// after the caller writes it. Order and skip behavior match the old
/// `read_plain_tree` -> `extract_docs` sequence.
fn plain_batches<'a>(
    root: &'a Path,
    skip: &[String],
    pdf_text: bool,
    within: &[String],
    cas: &'a Cas,
    target_bytes: usize,
) -> anyhow::Result<Box<dyn Iterator<Item = anyhow::Result<Vec<PreparedDoc>>> + 'a>> {
    let rels: Vec<String> = walk_plain_tree_skipping(root, skip)?
        .into_iter()
        .filter(|rel| is_within(rel, within))
        .collect();
    let groups = group_by_bytes(
        rels,
        |rel| fs::metadata(root.join(rel)).map(|m| m.len()).unwrap_or(0),
        target_bytes,
        BATCH_MAX_ITEMS,
    );
    Ok(Box::new(groups.into_iter().map(move |rels_chunk| {
        if rels_chunk.is_empty() {
            return Ok(Vec::new());
        }
        let threads = adaptive_threads(rels_chunk.len(), rels_chunk.len().saturating_mul(16 * 1024));
        if threads <= 1 {
            return Ok(rels_chunk
                .iter()
                .filter_map(|rel| {
                    let content = plain_bytes(root, rel, pdf_text)?;
                    extract_one(rel.clone(), content, cas)
                })
                .collect());
        }
        let inner_chunk = (rels_chunk.len() / threads.saturating_mul(4).max(1)).max(1);
        let nested: Vec<Vec<PreparedDoc>> = run_in_pool(threads, || {
            rels_chunk
                .par_chunks(inner_chunk)
                .map(|part| {
                    part.iter()
                        .filter_map(|rel| {
                            let content = plain_bytes(root, rel, pdf_text)?;
                            extract_one(rel.clone(), content, cas)
                        })
                        .collect()
                })
                .collect()
        });
        Ok(nested.into_iter().flatten().collect())
    })))
}

/// One stat'ed, walk-filtered file of a worktree or plain tree, with the
/// cached blob only when `WorktreeCache` matched `(mtime, len)`. Holds no
/// file content; uncached contents are read in bounded batches later.
#[derive(Clone)]
struct WtCandidate {
    rel: String,
    stamp: (Option<SystemTime>, u64),
    cached_blob: Option<BlobId>,
}

fn candidate_stamp_cache(
    rel: &str,
    stamp: (Option<SystemTime>, u64),
    cache: Option<&WorktreeCache>,
) -> Option<BlobId> {
    let c = cache?;
    let (m, l, blob) = c.files.get(rel)?;
    ((*m, *l) == stamp).then_some(*blob)
}

/// Stat + filter the plain tree into sorted [`WtCandidate`]s with the exact
/// skip/`within`/cache-match rules the old `read_plain_tree_cached` used.
fn scan_plain_candidates(
    root: &Path,
    skip: &[String],
    pdf_text: bool,
    within: &[String],
    cache: Option<&WorktreeCache>,
) -> anyhow::Result<Vec<WtCandidate>> {
    let mut out = Vec::new();
    for rel in walk_plain_tree_skipping(root, skip)?.into_iter().filter(|rel| is_within(rel, within)) {
        let path = root.join(&rel);
        let Ok(meta) = fs::metadata(&path) else { continue };
        if !meta.is_file() {
            continue;
        }
        if matches!(plain_file(&rel, meta.len(), pdf_text), PlainFile::Skip) {
            continue;
        }
        let stamp = (meta.modified().ok(), meta.len());
        let cached_blob = candidate_stamp_cache(&rel, stamp, cache);
        out.push(WtCandidate { rel, stamp, cached_blob });
    }
    Ok(out)
}

/// Stat + filter a git working tree (`git ls-files` tracked + untracked-not-ignored,
/// skipped/cache dirs and unknown languages filtered) into sorted [`WtCandidate`]s.
fn scan_worktree_candidates(
    root: &Path,
    cache: Option<&WorktreeCache>,
) -> anyhow::Result<Vec<WtCandidate>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
        .output()
        .with_context(|| format!("running git ls-files in {}", root.display()))?;
    if !out.status.success() {
        bail!(
            "git ls-files failed in {}: {}",
            root.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let mut rels: Vec<String> = out
        .stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).into_owned())
        .collect();
    rels.sort();
    rels.dedup();
    let mut cache_dirs: HashMap<String, bool> = HashMap::new();
    let mut candidates = Vec::new();
    for rel in rels {
        if under_skipped_dir(&rel) || under_cache_dir(root, &rel, &mut cache_dirs) {
            continue;
        }
        if Lang::from_path(&rel) == Lang::Unknown {
            continue;
        }
        let path = root.join(&rel);
        let Ok(meta) = fs::metadata(&path) else { continue };
        if !meta.is_file() || meta.len() as usize > MAX_DOC_BYTES {
            continue;
        }
        let stamp = (meta.modified().ok(), meta.len());
        let cached_blob = candidate_stamp_cache(&rel, stamp, cache);
        candidates.push(WtCandidate { rel, stamp, cached_blob });
    }
    Ok(candidates)
}

/// Legacy sequential uncached read (reference for equivalence tests): builds
/// the old whole-`Vec<WtFile>` list from scan candidates and updates `cache`.
#[cfg(test)]
fn legacy_wt_files_from_scan(
    root: &Path,
    candidates: Vec<WtCandidate>,
    plain: Option<bool>, // Some(pdf_text) for plain tree, None for worktree
    mut cache: Option<&mut WorktreeCache>,
) -> Vec<WtFile> {
    let mut files = Vec::new();
    for c in candidates {
        let WtCandidate { rel, stamp, cached_blob } = c;
        if let Some(blob) = cached_blob {
            files.push(WtFile { rel, blob, content: None });
            continue;
        }
        let path = root.join(&rel);
        let read = match plain {
            Some(pdf_text) => match plain_file(&rel, stamp.1, pdf_text) {
                PlainFile::NameOnly(entry) => Ok(entry),
                PlainFile::Pdf => fs::read(&path).map(|b| pdf_entry(&rel, b)),
                _ => fs::read(&path),
            },
            None => fs::read(&path),
        };
        match read {
            Ok(content) => {
                let blob = match normalize_crlf(&content) {
                    Some(lf) => BlobId::from_content(&lf),
                    None => BlobId::from_content(&content),
                };
                if let Some(c) = cache.as_deref_mut() {
                    c.insert(rel.clone(), stamp, blob);
                }
                files.push(WtFile { rel, blob, content: Some(content) });
            }
            Err(e) => warn!(path = %path.display(), error = %e, "skip: unreadable"),
        }
    }
    if let Some(c) = cache {
        c.retain_listed(&files);
    }
    files
}

/// Whether `rel` lies under a folder named one of `within` (always, when
/// `within` is empty).
fn is_within(rel: &str, within: &[String]) -> bool {
    within.is_empty() || rel.split('/').rev().skip(1).any(|dir| within.iter().any(|w| w.eq_ignore_ascii_case(dir)))
}

/// Index a plain directory (no git) as repo `name`. Files are read from the
/// filesystem; the state records `plain: true` and no commit.
pub fn index_dir(
    dir: &Path,
    name: &str,
    data_dir: &Path,
    cas: &Cas,
) -> anyhow::Result<IndexReport> {
    index_dir_skipping(dir, name, data_dir, cas, Vec::new(), false)
}

/// [`index_dir`] of only the files under folders named one of `within`
/// (remembered in the repo state for every later delta).
pub fn index_dir_within(dir: &Path, name: &str, data_dir: &Path, cas: &Cas, within: Vec<String>) -> anyhow::Result<IndexReport> {
    index_dir_inner(dir, name, data_dir, cas, Vec::new(), false, within)
}

/// The folders a plain folder at `root` leaves out: its own `skip` list
/// plus every other registered repo whose folder lies under `root` (a
/// folder source's loose files never re-index a repo of its own).
fn plain_skips(data_dir: &Path, root: &Path, name: &str, skip: &[String]) -> Vec<String> {
    let mut out: Vec<String> = skip.to_vec();
    let norm = |p: &Path| {
        fs::canonicalize(p)
            .map(|c| c.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/").to_lowercase())
            .unwrap_or_else(|_| p.to_string_lossy().replace('\\', "/").to_lowercase())
    };
    let base = norm(root);
    if let Ok(rd) = fs::read_dir(repos_dir(data_dir)) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") || p.file_stem().and_then(|s| s.to_str()) == Some(name) {
                continue;
            }
            let Ok(st) = fs::read(&p).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<RepoState>(&b)?)) else { continue };
            let other = norm(&st.path);
            if let Some(rel) = other.strip_prefix(&format!("{base}/")) {
                out.push(rel.to_string());
            }
        }
    }
    out
}

/// Whether a plain tree at `root` (registered, or to be registered, as
/// `name`, leaving out `skip`, nested checkouts and other registered repos)
/// holds at least one file it would index: the guard that keeps a folder
/// whose every file sits in its repos from becoming an empty repo.
pub fn plain_tree_has_files(data_dir: &Path, root: &Path, name: &str, skip: &[String]) -> bool {
    let skip = plain_skips(data_dir, root, name, skip);
    walk_plain_tree_skipping(root, &skip).is_ok_and(|files| {
        files.iter().any(|rel| {
            fs::metadata(root.join(rel)).is_ok_and(|m| m.is_file() && !matches!(plain_file(rel, m.len(), false), PlainFile::Skip))
        })
    })
}

/// Write a repo's bookkeeping (a folder source updating its excludes).
pub fn save_repo_state(data_dir: &Path, state: &RepoState) -> anyhow::Result<()> {
    Ok(save_state(data_dir, state)?)
}

/// [`index_dir`] that leaves out the root-relative folders in `skip`
/// (remembered in the repo state for every later delta).
pub fn index_dir_skipping(
    dir: &Path,
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    skip: Vec<String>,
    pdf_text: bool,
) -> anyhow::Result<IndexReport> {
    index_dir_inner(dir, name, data_dir, cas, skip, pdf_text, Vec::new())
}

fn index_dir_inner(
    dir: &Path,
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    skip: Vec<String>,
    pdf_text: bool,
    within: Vec<String>,
) -> anyhow::Result<IndexReport> {
    let t0 = Instant::now();
    if state_path(data_dir, name).exists() {
        bail!("repo '{name}' is already registered; use reindex_repo");
    }
    anyhow::ensure!(dir.is_dir(), "{} is not a directory", dir.display());
    let shards_dir = data_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;
    fs::create_dir_all(repos_dir(data_dir))?;
    let skips = plain_skips(data_dir, dir, name, &skip);
    let batches = plain_batches(dir, &skips, pdf_text, &within, cas, BATCH_TARGET_BYTES)?;
    let summary = write_batches(&shards_dir, name, batches)?;
    save_state(
        data_dir,
        &RepoState {
            name: name.to_string(),
            path: dir.to_path_buf(),
            last_commit: None,
            indexed_at: iso_now(),
            plain: within.is_empty(),
            worktree: false,
            skip,
            pdf_text,
            within,
            extract_gen: indexio_symbols::GENERATION,
        },
    )?;
    Ok(IndexReport {
        repo: name.to_string(),
        commit: String::new(),
        docs_added: summary.docs_added,
        docs_deleted: 0,
        docs_unchanged: 0,
        cas_hits: summary.cas_hits,
        cas_misses: summary.docs_added - summary.cas_hits,
        bytes_indexed: summary.bytes_indexed,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths: summary.changed_paths,
    })
}

/// Delta re-index of a plain directory: files whose content hash equals
/// the indexed doc's blob are unchanged; changed/added files go into a new
/// shard; deleted and superseded docs are tombstoned.
fn reindex_dir(
    state: &RepoState,
    data_dir: &Path,
    cas: &Cas,
    cache: Option<&mut WorktreeCache>,
) -> anyhow::Result<IndexReport> {
    reindex_dir_with_target(state, data_dir, cas, cache, BATCH_TARGET_BYTES)
}

fn reindex_dir_with_target(
    state: &RepoState,
    data_dir: &Path,
    cas: &Cas,
    cache: Option<&mut WorktreeCache>,
    target_bytes: usize,
) -> anyhow::Result<IndexReport> {
    let t_pre = Instant::now();
    let skip = plain_skips(data_dir, &state.path, &state.name, &state.skip);
    let candidates = {
        let cref = cache.as_deref();
        scan_plain_candidates(&state.path, &skip, state.pdf_text, &state.within, cref)?
    };
    let pre_ms = t_pre.elapsed();
    let next = RepoState {
        indexed_at: iso_now(),
        ..state.clone()
    };
    delta_by_wt_batches(state, next, data_dir, cas, String::new(), candidates, cache, target_bytes, pre_ms)
}

/// One current file for [`delta_by_content`]: either its bytes, or just
/// the blake3 of its (LF-normalised) content when a [`WorktreeCache`] says
/// the file is unchanged on disk since it was last read.
pub struct WtFile {
    rel: String,
    blob: BlobId,
    content: Option<Vec<u8>>,
}

impl WtFile {
    fn from_bytes((rel, content): (String, Vec<u8>)) -> WtFile {
        WtFile {
            rel,
            blob: BlobId::from_content(&content),
            content: Some(content),
        }
    }
}

/// Per-file `(mtime, len, blob)` remembered between working-tree passes of
/// one long-lived process (the MCP server's auto-refresh): a file
/// whose mtime and length are unchanged is not re-read or re-hashed.
#[derive(Clone, Default)]
pub struct WorktreeCache {
    files: HashMap<String, (Option<SystemTime>, u64, BlobId)>,
    /// The saved cache was read in (or there was none): never again.
    loaded: bool,
    /// Entries changed since the last save.
    dirty: bool,
}

/// On-disk form of a [`WorktreeCache`]: (path, mtime ns since the epoch or
/// 0, length, blob).
type CacheRows = Vec<(String, u64, u64, [u8; 16])>;

impl WorktreeCache {
    /// Keep only the entries of files the pass just listed (a hash set:
    /// the pairwise scan this replaces was quadratic in the repo's files).
    #[cfg(test)]
    fn retain_listed(&mut self, files: &[WtFile]) {
        let listed: HashSet<String> = files.iter().map(|f| f.rel.clone()).collect();
        self.retain_rels(&listed);
    }

    fn retain_rels(&mut self, listed: &HashSet<String>) {
        let before = self.files.len();
        self.files.retain(|rel, _| listed.contains(rel.as_str()));
        self.dirty |= self.files.len() != before;
    }

    fn insert(&mut self, rel: String, stamp: (Option<SystemTime>, u64), blob: BlobId) {
        self.files.insert(rel, (stamp.0, stamp.1, blob));
        self.dirty = true;
    }

    fn remove(&mut self, rel: &str) -> bool {
        let gone = self.files.remove(rel).is_some();
        self.dirty |= gone;
        gone
    }

    /// Read the saved cache in once, when this one is still empty (a new
    /// process), and save it after a pass that changed it.
    pub fn load_once(&mut self, data_dir: &Path, repo: &str) {
        if !self.loaded && self.files.is_empty() {
            *self = WorktreeCache::load(data_dir, repo);
        }
        self.loaded = true;
    }

    pub fn save_if_dirty(&mut self, data_dir: &Path, repo: &str) {
        if self.dirty && self.save(data_dir, repo).is_ok() {
            self.dirty = false;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// `<data_dir>/wtcache/<repo>.bin`: the cache a later process starts
    /// from, so its first pass stats the tree instead of re-hashing it
    /// (5.4 s on a 900-file repo, paid by every new session and every
    /// Bash-hook freshen).
    pub fn path_for(data_dir: &Path, repo: &str) -> PathBuf {
        data_dir.join("wtcache").join(format!("{repo}.bin"))
    }

    /// The saved cache of `repo`, empty when there is none or it is unreadable.
    pub fn load(data_dir: &Path, repo: &str) -> WorktreeCache {
        let Ok(bytes) = fs::read(Self::path_for(data_dir, repo)) else {
            return WorktreeCache::default();
        };
        let Ok(rows) = bincode::deserialize::<CacheRows>(&bytes) else {
            return WorktreeCache::default();
        };
        let files = rows
            .into_iter()
            .map(|(rel, ns, len, blob)| {
                let m = (ns > 0).then(|| SystemTime::UNIX_EPOCH + Duration::from_nanos(ns));
                (rel, (m, len, BlobId(blob)))
            })
            .collect();
        WorktreeCache { files, loaded: true, dirty: false }
    }

    /// Write the cache (tmp + rename; several processes may save the same
    /// repo's, and any of their versions is a valid cache).
    pub fn save(&self, data_dir: &Path, repo: &str) -> anyhow::Result<()> {
        let rows: CacheRows = self
            .files
            .iter()
            .map(|(rel, (m, len, blob))| {
                let ns = m
                    .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos() as u64);
                (rel.clone(), ns, *len, blob.0)
            })
            .collect();
        let path = Self::path_for(data_dir, repo);
        fs::create_dir_all(path.parent().expect("wtcache dir"))?;
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        fs::write(&tmp, bincode::serialize(&rows)?)?;
        if let Err(e) = fs::rename(&tmp, &path) {
            fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        Ok(())
    }
}

/// Delta re-index against whatever `current` files say (plain
/// folders, working trees and post-worktree reconciliation): a file
/// whose blake3 hash equals the visible doc's blob is unchanged; changed
/// and added files go into a new shard; deleted and superseded docs are
/// tombstoned. `next` is the state to save on success.
fn delta_by_content(
    state: &RepoState,
    next: RepoState,
    data_dir: &Path,
    cas: &Cas,
    current: Vec<WtFile>,
    commit: String,
) -> anyhow::Result<IndexReport> {
    delta_by_content_in(state, next, data_dir, cas, current, commit, None)
}

/// [`delta_by_content`] limited to `scope`: only docs at those paths are
/// compared, re-indexed or tombstoned; `current` lists the scoped paths
/// that exist (a scoped path missing from it is deleted).
fn delta_by_content_in(
    state: &RepoState,
    next: RepoState,
    data_dir: &Path,
    cas: &Cas,
    current: Vec<WtFile>,
    commit: String,
    scope: Option<&HashSet<String>>,
) -> anyhow::Result<IndexReport> {
    let t0 = Instant::now();
    let name = state.name.as_str();
    // One writer per repo at a time: a session's auto-refresh,
    // the Bash hook's freshen and the CLI can all delta the same repo
    // within the same second; two concurrent passes would each add the
    // changed doc and leave a duplicate live. A writer still busy when the
    // wait runs out is doing this very work: report a no-op.
    let t_lock = Instant::now();
    let Some(_lock) = RepoLock::acquire(data_dir, name, REPO_LOCK_WAIT) else {
        debug!(repo = %name, lock_timeout = true, lock_wait_ms = phase_ms(t_lock.elapsed()), "another process is re-indexing this repo; skipping");
        return Ok(noop_lock_report(name, &commit, t0));
    };
    let lock_wait = t_lock.elapsed();
    let shards_dir = data_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;
    let t_open = Instant::now();
    let mut set = ShardSet::open_dir(&shards_dir)?;
    let open_ms = t_open.elapsed();
    let t_prev = Instant::now();
    let prev_docs: Vec<(usize, u32, DocMeta)> = visible_docs_for_repo(&set, name, scope);
    let prev_blob: HashMap<&str, BlobId> =
        prev_docs.iter().map(|(_, _, dm)| (dm.path.as_str(), dm.blob)).collect();
    let prev_docs_ms = t_prev.elapsed();

    // A full pass re-extracts the docs an older extractor generation wrote
    // (a scoped pass leaves them, and the generation, to the next full one).
    let mut next = next;
    if scope.is_none() {
        next.extract_gen = indexio_symbols::GENERATION;
    }
    let mut to_index: Vec<(String, Vec<u8>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut doomed: HashSet<String> = HashSet::new();
    let t_plan_start = t0.elapsed();
    for f in current {
        let rel = f.rel;
        seen.insert(rel.clone());
        let old = prev_blob.get(rel.as_str()).copied();
        // an unchanged file is still re-indexed when its doc is stale
        let stale = scope.is_none() && state.stale_extraction(&rel);
        let content = match f.content {
            Some(c) => c,
            None => {
                if old == Some(f.blob) && !stale {
                    continue; // unchanged on disk and still the visible doc
                }
                // unchanged on disk but its doc is gone (a HEAD sync from
                // another process tombstoned it): read it after all — a
                // plain folder's way, so a document gets its name-only entry
                match reread_current_file(&state.path, state.is_plain(), state.pdf_text, &rel) {
                    Some(c) => c,
                    None => continue,
                }
            }
        };
        let Some(content) = prepare_delta_content(content, old, stale) else {
            continue; // byte-identical
        };
        if old.is_some() {
            doomed.insert(rel.clone());
        }
        to_index.push((rel, content));
    }
    add_deleted_and_secret_doomed(&seen, state, &prev_blob, &prev_docs, &mut doomed);
    let mut changed_paths: Vec<String> = to_index.iter().map(|(p, _)| p.clone()).collect();
    changed_paths.extend(doomed.iter().cloned());
    changed_paths.sort();
    changed_paths.dedup();
    let t_plan = t0.elapsed();
    let docs = extract_docs(to_index, cas);
    let t_extract = t0.elapsed();
    let cas_hits = docs.iter().filter(|d| d.cas_hit).count() as u64;
    let docs_added = docs.len() as u64;
    let bytes_indexed = docs.iter().map(|d| d.content.len() as u64).sum();
    if !docs.is_empty() {
        // a no-op pass must not leave an empty delta shard behind
        write_shard(&shards_dir, name, &docs)?;
    }
    let t_write = t0.elapsed();
    let docs_deleted = tombstone_matching(&mut set, &prev_docs, &|p| doomed.contains(p))?;
    let t_tomb = t0.elapsed();
    let docs_unchanged = (prev_docs.len() as u64).saturating_sub(docs_deleted);
    save_state(data_dir, &next)?;
    debug!(
        repo = %name,
        lock_wait_ms = phase_ms(lock_wait),
        open_ms = phase_ms(open_ms),
        prev_docs_ms = phase_ms(prev_docs_ms),
        plan_ms = phase_ms(t_plan - t_plan_start),
        extract_ms = phase_ms(t_extract - t_plan),
        write_ms = phase_ms(t_write - t_extract),
        tomb_ms = phase_ms(t_tomb - t_write),
        save_ms = phase_ms(t0.elapsed() - t_tomb),
        inner_total_ms = phase_ms(t0.elapsed()),
        "delta by content"
    );
    Ok(IndexReport {
        repo: name.to_string(),
        commit,
        docs_added,
        docs_deleted,
        docs_unchanged,
        cas_hits,
        cas_misses: docs_added - cas_hits,
        bytes_indexed,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths,
    })
}

/// Shared deletion (`prev` path not in `seen`) and credential-purge doomed
/// collection for `delta_by_content_in` and `delta_by_wt_batches`.
fn add_deleted_and_secret_doomed(
    seen: &HashSet<String>,
    state: &RepoState,
    prev_blob: &HashMap<&str, BlobId>,
    prev_docs: &[(usize, u32, DocMeta)],
    doomed: &mut HashSet<String>,
) {
    for old_path in prev_blob.keys() {
        if seen.contains(*old_path) {
            continue;
        }
        // A doc this binary's walker does not recognise (a file type a
        // newer binary indexed) is not a deleted file: leave it to the
        // binary that knows it, or two versions serving one data dir
        // add and tombstone the same docs in turns. Outside `within` it is
        // never wanted, whatever its type.
        if !Lang::is_secret_path(old_path)
            && is_within(old_path, &state.within)
            && Lang::from_path(old_path) == Lang::Unknown
            && state.path.join(old_path).is_file()
        {
            continue;
        }
        doomed.insert((*old_path).to_string());
    }
    // credentials indexed by an earlier build are purged, present or not
    for (_, _, dm) in prev_docs {
        if Lang::is_secret_path(&dm.path) {
            doomed.insert(dm.path.clone());
        }
    }
}

/// Zeroed report for a pass skipped because another writer holds `RepoLock`.
/// Milliseconds with 3-decimal (microsecond) precision for phase logs.
fn phase_ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1_000_000.0).round() / 1000.0
}

fn noop_lock_report(name: &str, commit: &str, t0: Instant) -> IndexReport {
    IndexReport {
        repo: name.to_string(),
        commit: commit.to_string(),
        docs_added: 0,
        docs_deleted: 0,
        docs_unchanged: 0,
        cas_hits: 0,
        cas_misses: 0,
        bytes_indexed: 0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths: Vec::new(),
    }
}

/// Fallback read for a file `WorktreeCache` called unchanged on disk whose
/// visible doc is missing or stale (`plain_bytes` keeps name-only/PDF entries).
fn reread_current_file(root: &Path, is_plain: bool, pdf_text: bool, rel: &str) -> Option<Vec<u8>> {
    if is_plain { plain_bytes(root, rel, pdf_text) } else { fs::read(root.join(rel)).ok() }
}

/// Shared byte/CRLF/LF-hash unchanged filter for delta content. Returns the
/// bytes to index (`LF`-normalised when CRLF is present) when the file changed
/// or is stale; `None` when unchanged. `stale` is `scope.is_none() && stale_extraction`.
fn prepare_delta_content(content: Vec<u8>, old: Option<BlobId>, stale: bool) -> Option<Vec<u8>> {
    let unchanged = |blob: BlobId| old == Some(blob) && !stale;
    if unchanged(BlobId::from_content(&content)) {
        return None;
    }
    match normalize_crlf(&content) {
        Some(lf) => {
            if unchanged(BlobId::from_content(&lf)) {
                None
            } else {
                Some(lf)
            }
        }
        None => Some(content),
    }
}

struct WtOutcome {
    rel: String,
    /// Whether the file appeared in the legacy `current`/`seen` list (and so
    /// is kept by `WorktreeCache::retain_rels`).
    listed: bool,
    cache_insert: Option<((Option<SystemTime>, u64), BlobId)>,
    /// Whether the legacy code would push `(rel, content)` to `to_index`.
    planned: bool,
    read_err: Option<(PathBuf, io::Error)>,
    doc: Option<PreparedDoc>,
}

fn process_wt_candidate(
    root: &Path,
    is_plain: bool,
    pdf_text: bool,
    prev_blob: &HashMap<&str, BlobId>,
    state: &RepoState,
    cas: &Cas,
    c: &WtCandidate,
) -> WtOutcome {
    let rel = c.rel.as_str();
    let old = prev_blob.get(rel).copied();
    let stale = state.stale_extraction(rel);
    if let Some(cached_blob) = c.cached_blob {
        if old == Some(cached_blob) && !stale {
            return WtOutcome { rel: c.rel.clone(), listed: true, cache_insert: None, planned: false, read_err: None, doc: None };
        }
        // Cache stamp matched, but the doc is missing or extracted by an older
        // generation: reread via the legacy path (no cache update on reread).
        let content = reread_current_file(root, is_plain, pdf_text, rel);
        let nc = content.and_then(|raw| prepare_delta_content(raw, old, stale));
        let planned = nc.is_some();
        let doc = nc.and_then(|nc| extract_one(rel.to_string(), nc, cas));
        return WtOutcome { rel: c.rel.clone(), listed: true, cache_insert: None, planned, read_err: None, doc };
    }

    let path = root.join(rel);
    let read = if is_plain {
        match plain_file(rel, c.stamp.1, pdf_text) {
            PlainFile::Skip => None,
            PlainFile::NameOnly(entry) => Some(Ok(entry)),
            PlainFile::Pdf => Some(fs::read(&path).map(|b| pdf_entry(rel, b))),
            PlainFile::Read => Some(fs::read(&path)),
        }
    } else {
        Some(fs::read(&path))
    };
    let raw = match read {
        Some(Ok(raw)) => raw,
        Some(Err(e)) => {
            return WtOutcome { rel: c.rel.clone(), listed: false, cache_insert: None, planned: false, read_err: Some((path, e)), doc: None };
        }
        None => {
            return WtOutcome { rel: c.rel.clone(), listed: false, cache_insert: None, planned: false, read_err: None, doc: None };
        }
    };
    // Cache remembers the LF-normalised hash (same as `read_worktree` and
    // `read_plain_tree_cached`). Compute raw hash once and normalise CRLF once
    // (previously cache hash + prepare_delta_content hashed twice and copied
    // CRLF buffers twice per uncached file). Filter decision is identical to
    // `prepare_delta_content`.
    let raw_hash = BlobId::from_content(&raw);
    let lf = normalize_crlf(&raw);
    let lf_hash = lf.as_ref().map(|b| BlobId::from_content(b));
    let cache_blob = lf_hash.unwrap_or(raw_hash);
    let unchanged = |b: BlobId| old == Some(b) && !stale;
    let nc = if unchanged(raw_hash) {
        None
    } else if let (Some(lf_bytes), Some(lh)) = (lf, lf_hash) {
        if unchanged(lh) { None } else { Some(lf_bytes) }
    } else {
        Some(raw)
    };
    let planned = nc.is_some();
    let doc = nc.and_then(|nc| extract_one(c.rel.clone(), nc, cas));
    WtOutcome {
        rel: c.rel.clone(),
        listed: true,
        cache_insert: Some((c.stamp, cache_blob)),
        planned,
        read_err: None,
        doc,
    }
}

/// Run one bounded group of candidates with adaptive parallelism (inline
/// sequential iterators when sized 1 thread), returning outcomes in input order.
fn run_wt_candidate_group(
    state: &RepoState,
    prev_blob: &HashMap<&str, BlobId>,
    cas: &Cas,
    group: &[WtCandidate],
) -> Vec<WtOutcome> {
    let is_plain = state.is_plain();
    let root = state.path.as_path();
    let pdf_text = state.pdf_text;
    let total_bytes = group.iter().fold(0usize, |acc, c| acc.saturating_add(c.stamp.1 as usize));
    let threads = adaptive_threads(group.len(), total_bytes);
    if threads <= 1 {
        return group.iter().map(|c| process_wt_candidate(root, is_plain, pdf_text, prev_blob, state, cas, c)).collect();
    }
    let chunk_len = (group.len() / threads.saturating_mul(4).max(1)).max(1);
    run_in_pool(threads, || {
        group
            .par_chunks(chunk_len)
            .map(|part| part.iter().map(|c| process_wt_candidate(root, is_plain, pdf_text, prev_blob, state, cas, c)).collect::<Vec<_>>())
            .collect::<Vec<Vec<WtOutcome>>>()
            .into_iter()
            .flatten()
            .collect()
    })
}

/// Bounded-memory unscoped content delta for worktrees and plain folders.
///
/// Lock ordering matches `delta_by_content_in`: `RepoLock` acquired once per
/// repo, held continuously across `ShardSet` open and `prev_docs` read, batch
/// read/extract and delta shard write, old-doc tombstoning and `save_state`,
/// and released on return. Uncached files are read and extracted in bounded
/// batches (only changed contents are materialised, one batch at a time), so
/// whole-corpus `Vec<WtFile>` and `to_index` content vectors are never built.
fn delta_by_wt_batches(
    state: &RepoState,
    next: RepoState,
    data_dir: &Path,
    cas: &Cas,
    commit: String,
    candidates: Vec<WtCandidate>,
    mut cache: Option<&mut WorktreeCache>,
    target_bytes: usize,
    pre_ms: Duration,
) -> anyhow::Result<IndexReport> {
    let t0 = Instant::now();
    let name = state.name.as_str();
    let t_lock = Instant::now();
    let Some(_lock) = RepoLock::acquire(data_dir, name, REPO_LOCK_WAIT) else {
        debug!(repo = %name, lock_timeout = true, lock_wait_ms = phase_ms(t_lock.elapsed()), "another process is re-indexing this repo; skipping");
        return Ok(noop_lock_report(name, &commit, t0));
    };
    let lock_wait = t_lock.elapsed();
    let shards_dir = data_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;
    let t_open = Instant::now();
    let mut set = ShardSet::open_dir(&shards_dir)?;
    let open_ms = t_open.elapsed();
    let t_prev = Instant::now();
    let prev_docs: Vec<(usize, u32, DocMeta)> = visible_docs_for_repo(&set, name, None);
    let prev_blob: HashMap<&str, BlobId> =
        prev_docs.iter().map(|(_, _, dm)| (dm.path.as_str(), dm.blob)).collect();
    let prev_docs_ms = t_prev.elapsed();

    let mut next = next;
    next.extract_gen = indexio_symbols::GENERATION;

    let groups = group_by_bytes(candidates, |c| c.stamp.1, target_bytes, BATCH_MAX_ITEMS);
    let mut seen: HashSet<String> = HashSet::new();
    let mut doomed: HashSet<String> = HashSet::new();
    let mut planned_paths: Vec<String> = Vec::new();
    let service_enabled = service_graph_env_enabled();
    let mut writer: Option<ShardWriter> = None;
    let mut docs_added = 0u64;
    let mut cas_hits = 0u64;
    let mut bytes_indexed = 0u64;
    let mut batch_work_ms = 0.0f64;
    let mut service_prep_ms = 0.0f64;
    let mut add_doc_ms = 0.0f64;

    #[cfg(test)]
    TEST_PEAK_BATCH_DOC_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
    for group in groups {
        let t_batch = Instant::now();
        let outcomes = run_wt_candidate_group(state, &prev_blob, cas, &group);
        batch_work_ms += phase_ms(t_batch.elapsed());
        #[cfg(test)]
        {
            use std::sync::atomic::Ordering;
            let bytes: usize = outcomes.iter().filter_map(|o| o.doc.as_ref().map(|d| d.content.len())).sum();
            TEST_PEAK_BATCH_DOC_BYTES.fetch_max(bytes, Ordering::Relaxed);
        }
        let mut group_docs: Vec<PreparedDoc> = Vec::new();
        for out in outcomes {
            let WtOutcome { rel, listed, cache_insert, planned, read_err, doc } = out;
            if listed {
                seen.insert(rel.clone());
            }
            if let (Some(c), Some((stamp, blob))) = (cache.as_deref_mut(), cache_insert) {
                c.insert(rel.clone(), stamp, blob);
            }
            if let Some((p, e)) = read_err {
                warn!(path = %p.display(), error = %e, "skip: unreadable");
            }
            if planned {
                planned_paths.push(rel.clone());
                if prev_blob.contains_key(rel.as_str()) {
                    doomed.insert(rel);
                }
            }
            if let Some(doc) = doc {
                group_docs.push(doc);
            }
        }
        let t_svc = Instant::now();
        let service_bytes = precompute_service_json(name, &group_docs, service_enabled);
        service_prep_ms += phase_ms(t_svc.elapsed());
        for (doc, sj) in group_docs.iter().zip(service_bytes) {
            let t_add = Instant::now();
            if writer.is_none() {
                writer = Some(ShardWriter::new(&shards_dir)?);
            }
            let w = writer.as_mut().expect("writer just created");
            add_source_doc_with_json(w, &doc.meta, &doc.content, &doc.art, sj)?;
            add_doc_ms += phase_ms(t_add.elapsed());
            docs_added += 1;
            cas_hits += u64::from(doc.cas_hit);
            bytes_indexed += doc.content.len() as u64;
        }
    }
    if let Some(c) = cache.as_deref_mut() {
        c.retain_rels(&seen);
    }
    add_deleted_and_secret_doomed(&seen, state, &prev_blob, &prev_docs, &mut doomed);
    let t_finish = Instant::now();
    if let Some(w) = writer {
        w.finish(&[name.to_string()])?;
    }
    let finish_shard = t_finish.elapsed();
    let t_write = t0.elapsed();

    let docs_deleted = tombstone_matching(&mut set, &prev_docs, &|p| doomed.contains(p))?;
    let t_tomb = t0.elapsed();
    let docs_unchanged = (prev_docs.len() as u64).saturating_sub(docs_deleted);
    save_state(data_dir, &next)?;

    let mut changed_paths = planned_paths;
    changed_paths.extend(doomed.iter().cloned());
    changed_paths.sort();
    changed_paths.dedup();
    debug!(
        repo = %name,
        pre_scan_ms = phase_ms(pre_ms),
        lock_wait_ms = phase_ms(lock_wait),
        open_ms = phase_ms(open_ms),
        prev_docs_ms = phase_ms(prev_docs_ms),
        batch_work_ms,
        service_prep_ms,
        add_doc_ms,
        finish_shard_ms = phase_ms(finish_shard),
        tomb_ms = phase_ms(t_tomb - t_write),
        save_ms = phase_ms(t0.elapsed() - t_tomb),
        inner_total_ms = phase_ms(t0.elapsed()),
        "delta by content (batched)"
    );
    Ok(IndexReport {
        repo: name.to_string(),
        commit,
        docs_added,
        docs_deleted,
        docs_unchanged,
        cas_hits,
        cas_misses: docs_added - cas_hits,
        bytes_indexed,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths,
    })
}

/// Whether a registered repo is due a background sync pass: its git HEAD
/// differs from the commit its index was built from (a ref resolve, no tree
/// walk), or its docs were extracted by an older generation than
/// `indexio_symbols::GENERATION` (`extract_gen` staleness).
///
/// Dispatch by state, not by this flag alone: plain folders
/// ([`RepoState::is_plain`]) and worktree-derived repos (`worktree == true`)
/// flagged here must be synced with [`reindex_worktree_cached`] (an unscoped
/// content pass that backfills stale code files and advances `extract_gen`
/// while preserving working-tree state), not [`reindex_repo`] — the latter
/// re-indexes git HEAD and flips a worktree repo back to `worktree = false`,
/// hiding uncommitted edits. [`reindex_repo`] is for committed HEAD-based
/// repos (`worktree == false`, not plain); plain folders already covered by
/// a plain-folder pass need no separate `moved` pass.
pub fn head_moved(data_dir: &Path, name: &str) -> bool {
    let Ok(state) = load_state(data_dir, name) else { return false };
    let stale_gen = state.extract_gen < indexio_symbols::GENERATION;
    if state.is_plain() || state.worktree {
        return stale_gen;
    }
    let Ok(repo) = gix::open(&state.path) else { return false };
    match head(&repo) {
        Ok((commit, _)) => state.last_commit.as_deref() != Some(commit.as_str()) || stale_gen,
        Err(_) => false,
    }
}

/// Cross-process lock for the background sync of every registered repo
///: `<data_dir>/sync.lock`, created exclusively; a lock older
/// than [`SYNC_LOCK_STALE_SECS`] is assumed abandoned. Dropping releases it.
pub struct SyncLock {
    path: PathBuf,
}

pub const SYNC_LOCK_STALE_SECS: u64 = 30 * 60;

impl SyncLock {
    /// `None` when another live process is syncing.
    pub fn try_acquire(data_dir: &Path) -> Option<SyncLock> {
        let path = data_dir.join("sync.lock");
        for _ in 0..2 {
            match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    use std::io::Write as _;
                    let _ = write!(f, "{}", std::process::id());
                    return Some(SyncLock { path });
                }
                Err(_) => {
                    let stale = fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .is_none_or(|age| age.as_secs() > SYNC_LOCK_STALE_SECS);
                    if !stale {
                        return None;
                    }
                    warn!(path = %path.display(), "taking over a stale sync lock");
                    let _ = fs::remove_file(&path);
                }
            }
        }
        None
    }
}

impl Drop for SyncLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// How long a delta pass waits for another writer of the same repo.
const REPO_LOCK_WAIT: Duration = Duration::from_secs(5);
/// Age past which a repo lock is assumed abandoned (a killed process).
const REPO_LOCK_STALE_SECS: u64 = 120;

/// Cross-process per-repo write lock: `<data_dir>/repos/<name>.lock`,
/// created exclusively; dropping releases it.
pub struct RepoLock {
    path: PathBuf,
}

impl RepoLock {
    /// Wait up to `wait` for the lock; `None` if it is still held.
    pub fn acquire(data_dir: &Path, repo: &str, wait: Duration) -> Option<RepoLock> {
        let dir = data_dir.join("repos");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join(format!("{repo}.lock"));
        let deadline = Instant::now() + wait;
        // immediate retries after a lock went away; past these every retry
        // waits, so a lock that can be neither created nor removed (a held
        // handle, a name the filesystem refuses) ends at the deadline
        // instead of spinning on the call path for good
        let mut retries_now = 2u8;
        // Adaptive backoff (1ms -> 2 -> 4 -> ... -> 25ms cap) so brief holds by a
        // background sync hand off in a few ms instead of a fixed 25ms quantum,
        // while still sleeping rather than spinning. Never sleeps past deadline.
        let mut backoff = Duration::from_millis(1);
        loop {
            if let Ok(mut f) = fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                use std::io::Write as _;
                let _ = write!(f, "{}", std::process::id());
                return Some(RepoLock { path });
            }
            let stale = fs::metadata(&path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_none_or(|age| age.as_secs() > REPO_LOCK_STALE_SECS);
            let gone = stale
                && match fs::remove_file(&path) {
                    Ok(()) => {
                        warn!(path = %path.display(), "took over a stale repo lock");
                        true
                    }
                    // released between the two looks
                    Err(e) => e.kind() == io::ErrorKind::NotFound,
                };
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            if gone && retries_now > 0 {
                retries_now -= 1;
                continue;
            }
            std::thread::sleep(backoff.min(left));
            backoff = (backoff * 2).min(Duration::from_millis(25));
        }
    }
}

impl Drop for RepoLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// `content` with every CRLF turned into LF; `None` when it has no CR
/// (the common case, no copy made).
fn normalize_crlf(content: &[u8]) -> Option<Vec<u8>> {
    if !content.contains(&CR) {
        return None;
    }
    let mut out = Vec::with_capacity(content.len());
    let mut i = 0;
    while i < content.len() {
        if content[i] == CR && content.get(i + 1) == Some(&LF) {
            i += 1;
            continue;
        }
        out.push(content[i]);
        i += 1;
    }
    Some(out)
}

const CR: u8 = 13;
const LF: u8 = 10;

/// The files of a git WORKING TREE as a whole `Vec<WtFile>` (reference
/// implementation for equivalence tests; production unscoped passes use
/// `scan_worktree_candidates` + `delta_by_wt_batches` instead).
#[cfg(test)]
fn read_worktree(root: &Path, cache: Option<&mut WorktreeCache>) -> anyhow::Result<Vec<WtFile>> {
    let candidates = scan_worktree_candidates(root, cache.as_deref())?;
    Ok(legacy_wt_files_from_scan(root, candidates, None, cache))
}

/// Re-index a registered repo from its WORKING TREE: what the
/// agent is editing right now, uncommitted changes included, delta by
/// content hash against the visible docs. The saved state keeps
/// `last_commit` and sets `worktree: true` so a later HEAD-based
/// `reindex_repo` reconciles by content instead of trusting the tree diff.
/// Plain folders take their usual path.
pub fn reindex_worktree(name: &str, data_dir: &Path, cas: &Cas) -> anyhow::Result<IndexReport> {
    // through the repo's saved stat cache (a stat pass when nothing changed)
    reindex_worktree_cached(name, data_dir, cas, Some(&mut WorktreeCache::default()))
}

/// [`reindex_worktree`] with a [`WorktreeCache`] carried between calls so
/// unchanged files are only stat'ed, not read.
pub fn reindex_worktree_cached(
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    cache: Option<&mut WorktreeCache>,
) -> anyhow::Result<IndexReport> {
    reindex_worktree_cached_with_target(name, data_dir, cas, cache, BATCH_TARGET_BYTES)
}

fn reindex_worktree_cached_with_target(
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    cache: Option<&mut WorktreeCache>,
    target_bytes: usize,
) -> anyhow::Result<IndexReport> {
    // a fresh cache starts from the one the last process saved, and a pass
    // that changed it saves it for the next (stat caches were
    // per process: every new server re-hashed whole trees, 65 MB of
    // transcripts included)
    let mut cache = cache;
    if let Some(c) = cache.as_deref_mut() {
        c.load_once(data_dir, name);
    }
    let r = reindex_worktree_inner(name, data_dir, cas, cache.as_deref_mut(), target_bytes);
    if let (Ok(_), Some(c)) = (&r, cache) {
        c.save_if_dirty(data_dir, name);
    }
    r
}

fn reindex_worktree_inner(
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    cache: Option<&mut WorktreeCache>,
    target_bytes: usize,
) -> anyhow::Result<IndexReport> {
    let state = load_state(data_dir, name)
        .map_err(|e| anyhow!("repo '{name}' is not registered (run index_repo first): {e}"))?;
    if state.is_plain() {
        return reindex_dir_with_target(&state, data_dir, cas, cache, target_bytes);
    }
    let t_pre = Instant::now();
    let candidates = {
        let cref = cache.as_deref();
        scan_worktree_candidates(&state.path, cref)?
    };
    let pre_ms = t_pre.elapsed();
    let next = RepoState {
        indexed_at: iso_now(),
        worktree: true,
        ..state.clone()
    };
    delta_by_wt_batches(&state, next, data_dir, cas, "worktree".to_string(), candidates, cache, target_bytes, pre_ms)
}

/// [`reindex_worktree_cached`] for a known set of changed paths (the MCP
/// server's file watch names them): only those files are stat'ed, read and
/// compared, with no `git ls-files` and no tree walk. A path the cache does
/// not list may be new, and only the full listing knows whether git ignores
/// it, so such a set (or an empty cache, a plain folder, a directory path)
/// returns `None` and the caller runs the full pass. A set that changed
/// nothing on disk (an mtime-only touch, an identical rewrite) returns a
/// no-op report without opening the shards at all.
pub fn reindex_worktree_paths(
    name: &str,
    data_dir: &Path,
    cas: &Cas,
    cache: &mut WorktreeCache,
    paths: &HashSet<String>,
) -> anyhow::Result<Option<IndexReport>> {
    let t0 = Instant::now();
    if cache.files.is_empty() {
        return Ok(None);
    }
    let state = load_state(data_dir, name)
        .map_err(|e| anyhow!("repo '{name}' is not registered (run index_repo first): {e}"))?;
    if state.is_plain() {
        return Ok(None);
    }
    let mut current: Vec<WtFile> = Vec::new();
    let mut scope: HashSet<String> = HashSet::new();
    for rel in paths {
        let path = state.path.join(rel);
        match fs::metadata(&path) {
            Ok(meta) if meta.is_file() => {
                let Some(&(m, l, blob)) = cache.files.get(rel) else {
                    return Ok(None); // new file: ignore rules unknown here
                };
                if meta.len() as usize > MAX_DOC_BYTES {
                    // grew past the cap: the listing would drop it
                    cache.remove(rel);
                    scope.insert(rel.clone());
                    continue;
                }
                let stamp = (meta.modified().ok(), meta.len());
                if (m, l) == stamp {
                    continue;
                }
                let content = match fs::read(&path) {
                    Ok(c) => c,
                    Err(_) => return Ok(None),
                };
                let now = match normalize_crlf(&content) {
                    Some(lf) => BlobId::from_content(&lf),
                    None => BlobId::from_content(&content),
                };
                cache.insert(rel.clone(), stamp, now);
                if now == blob {
                    continue; // touched, not changed
                }
                scope.insert(rel.clone());
                current.push(WtFile { rel: rel.clone(), blob: now, content: Some(content) });
            }
            Ok(_) => return Ok(None), // a directory: leave it to the listing
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if cache.remove(rel) {
                    scope.insert(rel.clone()); // deleted
                }
            }
            Err(_) => return Ok(None),
        }
    }
    if scope.is_empty() {
        return Ok(Some(IndexReport {
            repo: name.to_string(),
            commit: "worktree".to_string(),
            docs_added: 0,
            docs_deleted: 0,
            docs_unchanged: 0,
            cas_hits: 0,
            cas_misses: 0,
            bytes_indexed: 0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            changed_paths: Vec::new(),
        }));
    }
    let next = RepoState {
        indexed_at: iso_now(),
        worktree: true,
        ..state.clone()
    };
    delta_by_content_in(&state, next, data_dir, cas, current, "worktree".to_string(), Some(&scope)).map(Some)
}

/// Delta re-index of a registered repo: tree-diff `last_commit..HEAD`.
/// Added/modified files are extracted (CAS first) into a delta shard;
/// deleted files and superseded old doc versions are tombstoned.
///
/// Falls back to a full re-index (all previous docs tombstoned) when
/// `last_commit` is missing or is not an ancestor of HEAD
/// (non-fast-forward / rewritten history).
pub fn reindex_repo(name: &str, data_dir: &Path, cas: &Cas) -> anyhow::Result<IndexReport> {
    let t0 = Instant::now();
    let state = load_state(data_dir, name)
        .map_err(|e| anyhow!("repo '{name}' is not registered (run index_repo first): {e}"))?;
    if state.is_plain() {
        return reindex_dir(&state, data_dir, cas, None);
    }
    let shards_dir = data_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;

    let repo = gix::open(&state.path).with_context(|| format!("opening {}", state.path.display()))?;
    if is_unborn(&repo) {
        return reindex_worktree(name, data_dir, cas); // still no commit
    }
    let (commit, tree_id) = head(&repo)?;
    let head_files = tree_files(&repo, tree_id)?;
    if state.worktree {
        // The visible docs came from the working tree: the tree diff since
        // last_commit says nothing about them. Reconcile by content hash.
        debug!(repo = %name, "docs are worktree-derived; reconciling HEAD by content");
        let current = read_all(&repo, head_files)?
            .into_iter()
            .map(WtFile::from_bytes)
            .collect();
        let next = RepoState {
            last_commit: Some(commit.clone()),
            indexed_at: iso_now(),
            worktree: false,
            ..state.clone()
        };
        return delta_by_content(&state, next, data_dir, cas, current, commit);
    }
    let head_map: HashMap<String, gix::hash::ObjectId> =
        head_files.iter().map(|f| (f.path.clone(), f.oid)).collect();

    // Previously visible docs of this repo: (shard idx, docid, meta).
    let mut set = ShardSet::open_dir(&shards_dir)?;
    let prev_docs: Vec<(usize, u32, DocMeta)> = visible_docs_for_repo(&set, name, None);

    // Resolve the previously indexed commit. Full re-index if it is gone
    // from the object store or the history is not fast-forward.
    let old_tree = state
        .last_commit
        .as_deref()
        .and_then(|hex| gix::hash::ObjectId::from_hex(hex.as_bytes()).ok())
        .filter(|oid| is_ancestor(&repo, *oid, &commit))
        .and_then(|oid| repo.find_commit(oid).ok())
        .and_then(|c| c.tree_id().ok())
        .map(|id| id.detach());

    // Plan: which files to (re-)index, and which previous docs to tombstone.
    enum Tombstones {
        /// Delta: tombstone previous docs at these paths (deleted files +
        /// superseded versions of modified files).
        Paths(HashSet<String>),
        /// Full re-index: tombstone every previously visible doc.
        All,
    }

    let (to_index, tombstones): (Vec<TreeFile>, Tombstones) = match old_tree {
        Some(old_tree_id) => {
            let old_files = tree_files(&repo, old_tree_id)?;
            let old_map: HashMap<String, gix::hash::ObjectId> =
                old_files.into_iter().map(|f| (f.path, f.oid)).collect();

            // added + modified (old doc versions are superseded)
            let mut to_index: Vec<TreeFile> = Vec::new();
            let mut doomed_paths: HashSet<String> = HashSet::new();
            for f in head_files {
                match old_map.get(&f.path) {
                    None => to_index.push(f),
                    // modified, or unchanged but extracted by an older
                    // generation of its language's extractor
                    Some(old_oid) if *old_oid != f.oid || state.stale_extraction(&f.path) => {
                        doomed_paths.insert(f.path.clone());
                        to_index.push(f);
                    }
                    _ => {} // unchanged
                }
            }
            // deleted
            for old_path in old_map.keys() {
                if !head_map.contains_key(old_path) {
                    doomed_paths.insert(old_path.clone());
                }
            }
            // credentials indexed by an earlier build are purged
            for (_, _, dm) in &prev_docs {
                if Lang::is_secret_path(&dm.path) {
                    doomed_paths.insert(dm.path.clone());
                }
            }
            (to_index, Tombstones::Paths(doomed_paths))
        }
        None => {
            debug!(repo = %name, "last_commit missing or non-fast-forward; full re-index");
            (head_files, Tombstones::All)
        }
    };

    // Write the delta shard first, then tombstone the superseded/deleted old
    // docs (a crash in between leaves the old doc merely shadowed by the
    // newer shard — newest-wins — instead of losing the old doc entirely).
    let summary = write_batches(
        &shards_dir,
        name,
        git_batches(&repo, to_index, cas, BATCH_TARGET_BYTES),
    )?;
    let docs_deleted = match &tombstones {
        Tombstones::Paths(paths) => {
            tombstone_matching(&mut set, &prev_docs, &|p| paths.contains(p))?
        }
        Tombstones::All => tombstone_matching(&mut set, &prev_docs, &|_| true)?,
    };
    let docs_unchanged = (prev_docs.len() as u64).saturating_sub(docs_deleted);
    let docs_added = summary.docs_added;
    let cas_hits = summary.cas_hits;
    let mut changed_paths: Vec<String> = summary.changed_paths;
    match &tombstones {
        Tombstones::Paths(paths) => changed_paths.extend(paths.iter().cloned()),
        Tombstones::All => changed_paths.extend(prev_docs.iter().map(|(_, _, dm)| dm.path.clone())),
    }
    changed_paths.sort();
    changed_paths.dedup();

    let report = IndexReport {
        repo: name.to_string(),
        commit: commit.clone(),
        docs_added,
        docs_deleted,
        docs_unchanged,
        cas_hits,
        cas_misses: docs_added - cas_hits,
        bytes_indexed: summary.bytes_indexed,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        changed_paths,
    };
    save_state(
        data_dir,
        &RepoState {
            name: name.to_string(),
            path: state.path.clone(),
            last_commit: Some(report.commit.clone()),
            indexed_at: iso_now(),
            plain: false,
            worktree: false,
            skip: Vec::new(),
            pdf_text: false,
            within: Vec::new(),
            extract_gen: indexio_symbols::GENERATION,
        },
    )?;
    Ok(report)
}

/// Per-repo visible docs of `set` for `repo`: all live docs in `visible_docs`
/// order when `paths` is `None` (`ShardSet::visible_in_repo`), or only live
/// docs at `paths` (`ShardSet::visible_at`). Delegates to
/// `ShardSet::visible_for_repo` so delta passes avoid filtering/scanning other
/// repos' `DocMeta` on every `prev_docs` lookup.
pub fn visible_docs_for_repo(
    set: &ShardSet,
    repo: &str,
    paths: Option<&HashSet<String>>,
) -> Vec<(usize, u32, DocMeta)> {
    #[cfg(test)]
    VISIBLE_FOR_REPO_CALLS.with(|c| c.set(c.get() + 1));
    set.visible_for_repo(repo, paths)
}

#[cfg(test)]
thread_local! {
    // Thread-local so parallel unit tests never perturb each other's counters.
    static VISIBLE_FOR_REPO_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPO_NAME_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn vfr_calls() -> usize { VISIBLE_FOR_REPO_CALLS.with(|c| c.get()) }
#[cfg(test)]
fn rn_calls() -> usize { REPO_NAME_CALLS.with(|c| c.get()) }
#[cfg(test)]
fn reset_rn_calls() { REPO_NAME_CALLS.with(|c| c.set(0)); }

/// Repo name for a doc (repo_id is shard-local). Test-only reference helper
/// for comparing legacy whole-view filters against `visible_docs_for_repo`.
#[cfg(test)]
fn repo_name(set: &ShardSet, shard_idx: usize, repo_id: u32) -> String {
    REPO_NAME_CALLS.with(|c| c.set(c.get() + 1));
    set.shard(shard_idx)
        .and_then(|s| s.meta().repos.get(repo_id as usize).cloned())
        .unwrap_or_default()
}

/// Tombstone all docs in `prev_docs` whose path matches `pred`.
/// Returns the number of docs tombstoned.
fn tombstone_matching(
    set: &mut ShardSet,
    prev_docs: &[(usize, u32, DocMeta)],
    pred: &dyn Fn(&str) -> bool,
) -> anyhow::Result<u64> {
    let mut by_shard: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut count = 0u64;
    for (si, docid, dm) in prev_docs {
        if pred(&dm.path) {
            by_shard.entry(*si).or_default().push(*docid);
            count += 1;
        }
    }
    for (si, docids) in by_shard {
        set.delete_docs(si, &docids)?;
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// tests (fixtures use the git CLI)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("HOME", dir)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// A repo lock that cannot be created at all gives up at the deadline:
    /// with nothing to stat it looked stale, the takeover removed nothing,
    /// and the retry used to loop without a sleep or a look at the clock —
    /// on the tool-call path, since the auto-refresh takes this lock.
    #[test]
    fn a_repo_lock_that_cannot_be_created_gives_up_at_the_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let data_dir = dir.path().to_path_buf();
        std::thread::spawn(move || {
            // `repos/missing/` does not exist: the create fails and so do the stat and the remove
            let got = RepoLock::acquire(&data_dir, "missing/repo", Duration::from_millis(150));
            let _ = tx.send(got.is_some());
        });
        let held = rx.recv_timeout(Duration::from_secs(10)).expect("RepoLock::acquire never returned");
        assert!(!held, "a lock file that was never created cannot be held");
    }

    /// A released lock is taken at once, and one left by a dead process
    /// (older than the stale age) is taken over.
    #[test]
    fn a_repo_lock_is_reacquired_after_release_and_taken_over_when_stale() {
        let dir = tempfile::tempdir().unwrap();
        let first = RepoLock::acquire(dir.path(), "r", Duration::from_millis(50)).expect("free lock");
        assert!(RepoLock::acquire(dir.path(), "r", Duration::from_millis(60)).is_none(), "held by `first`");
        drop(first);
        let again = RepoLock::acquire(dir.path(), "r", Duration::from_millis(50)).expect("released lock");
        // a holder that died: its file stays, and ages
        let path = dir.path().join("repos").join("r.lock");
        std::mem::forget(again);
        let old = std::time::SystemTime::now() - Duration::from_secs(REPO_LOCK_STALE_SECS + 60);
        fs::File::options().write(true).open(&path).unwrap().set_modified(old).unwrap();
        assert!(RepoLock::acquire(dir.path(), "r", Duration::from_millis(50)).is_some(), "stale lock taken over");
    }

    /// A repo lock released after a brief hold hands off in a few ms (adaptive
    /// 1ms..25ms backoff, not a fixed 25ms sleep).
    #[test]
    fn repo_lock_short_hold_hands_off_quickly() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().to_path_buf();
        let held = RepoLock::acquire(&data_dir, "r", Duration::from_millis(50)).expect("free lock");
        let t0 = Instant::now();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(4));
            drop(held);
        });
        let acquired = RepoLock::acquire(&data_dir, "r", Duration::from_secs(2)).expect("reacquired after release");
        let waited_ms = t0.elapsed().as_millis();
        drop(acquired);
        handle.join().unwrap();
        assert!(waited_ms < 22, "handoff after ~4ms hold took {waited_ms}ms (fixed 25ms sleep would take >=25ms)");
        let t1 = Instant::now();
        let free = RepoLock::acquire(&data_dir, "r2", Duration::from_secs(1)).expect("free r2 lock");
        assert!(t1.elapsed() < Duration::from_millis(50));
        drop(free);
    }

    /// A valid one-page PDF whose page shows `text` (Helvetica), or an empty
    /// page — the shape of a scan, which has no text layer — for `None`.
    fn tiny_pdf(text: Option<&str>) -> Vec<u8> {
        let stream = match text {
            Some(t) => format!("BT /F1 12 Tf 72 720 Td ({t}) Tj ET"),
            None => String::new(),
        };
        let objs = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
            format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).as_bytes());
        out
    }

    /// `pdf_text`: a PDF with a text layer is indexed by its text; one
    /// without (a scan) or a corrupt one keeps its name-only entry, and the
    /// pass neither hangs nor fails. Without `pdf_text`, names only.
    #[test]
    fn pdf_text_layer_is_indexed_when_the_folder_asks() {
        let data = tempfile::tempdir().unwrap();
        let cas = Cas::open(&data.path().join("cas")).unwrap();
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("plan.pdf"), tiny_pdf(Some("Quarterly revenue grew because of the new pricing plan"))).unwrap();
        fs::write(root.path().join("scan.pdf"), tiny_pdf(None)).unwrap();
        fs::write(root.path().join("broken.pdf"), b"%PDF-1.4\n\x00\x01 not really a pdf").unwrap();
        let doc = |name: &str| -> String {
            let set = ShardSet::open_dir(&data.path().join("shards")).unwrap();
            let (si, id, _) = set.visible_docs().into_iter().find(|(_, _, dm)| dm.path == name).unwrap();
            String::from_utf8_lossy(&set.content(si, id).unwrap()).into_owned()
        };
        let r = index_dir_skipping(root.path(), "docs", data.path(), &cas, Vec::new(), true).unwrap();
        assert_eq!(r.docs_added, 3);
        let plan = doc("plan.pdf");
        assert!(plan.starts_with(PDF_TEXT_MARKER) && plan.contains("Quarterly revenue grew"), "{plan}");
        assert!(doc("scan.pdf").contains("no text layer found"), "{}", doc("scan.pdf"));
        assert!(doc("broken.pdf").starts_with(NAME_ONLY_MARKER));
        // the same folder without pdf_text: names only
        let data2 = tempfile::tempdir().unwrap();
        let cas2 = Cas::open(&data2.path().join("cas")).unwrap();
        index_dir(root.path(), "docs", data2.path(), &cas2).unwrap();
        let set2 = ShardSet::open_dir(&data2.path().join("shards")).unwrap();
        let (si, id, _) = set2.visible_docs().into_iter().find(|(_, _, dm)| dm.path == "plan.pdf").unwrap();
        assert!(String::from_utf8_lossy(&set2.content(si, id).unwrap()).starts_with(NAME_ONLY_MARKER));
    }

    /// Init a git repo in a fresh tempdir with the given files committed.
    fn make_repo(files: &[(&str, &[u8])]) -> tempfile::TempDir {
        let td = tempfile::tempdir().unwrap();
        git(td.path(), &["init", "-q"]);
        git(td.path(), &["config", "user.email", "t@example.com"]);
        git(td.path(), &["config", "user.name", "t"]);
        git(td.path(), &["config", "commit.gpgsign", "false"]);
        write_files(td.path(), files);
        commit_all(td.path(), "init");
        td
    }

    fn write_files(repo: &Path, files: &[(&str, &[u8])]) {
        for (path, content) in files {
            let p = repo.join(path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, content).unwrap();
        }
    }

    fn commit_all(repo: &Path, msg: &str) {
        git(repo, &["add", "-A"]);
        git(repo, &["commit", "-q", "-m", msg]);
    }

    fn head_hex(repo: &Path) -> String {
        git(repo, &["rev-parse", "HEAD"])
    }

    fn shard_files(data_dir: &Path) -> Vec<PathBuf> {
        let dir = data_dir.join("shards");
        let mut out: Vec<PathBuf> = fs::read_dir(&dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("cidx"))
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }

    fn load_repo_state(data_dir: &Path, name: &str) -> RepoState {
        load_state(data_dir, name).unwrap()
    }

    /// Paths of the currently visible docs of `repo`.
    fn visible_paths(data_dir: &Path, repo: &str) -> Vec<String> {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        let mut out: Vec<String> = set
            .visible_docs()
            .into_iter()
            .filter(|(si, _, dm)| repo_name(&set, *si, dm.repo_id) == repo)
            .map(|(_, _, dm)| dm.path)
            .collect();
        out.sort();
        out
    }

    /// Is `needle` present in any visible doc of `repo`?
    fn content_contains(data_dir: &Path, repo: &str, needle: &[u8]) -> bool {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        for (si, docid, dm) in set.visible_docs() {
            if repo_name(&set, si, dm.repo_id) != repo {
                continue;
            }
            let content = set.content(si, docid).unwrap();
            if content
                .windows(needle.len())
                .any(|w| w == needle)
            {
                return true;
            }
        }
        false
    }

    /// Live docs listing a single gram across all shards.
    fn gram_posting_count(data_dir: &Path, gram: &[u8]) -> usize {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        set.posting_doc_ids(gram).len()
    }

    fn open_cas(data_dir: &Path) -> Cas {
        Cas::open(&data_dir.join("cas")).unwrap()
    }

    /// Two binaries with different extension maps share one data dir: the
    /// one that does not know a type must not tombstone the other's docs.
    #[test]
    fn delta_keeps_docs_of_file_types_this_walker_does_not_know() {
        let dir = tempfile::tempdir().unwrap();
        write_files(dir.path(), &[("util.py", UTIL_PY), ("notes.zzz", b"ZZZ_TOKEN = 1\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_dir(dir.path(), "p1", data.path(), &cas).unwrap();
        assert_eq!(visible_paths(data.path(), "p1"), vec!["util.py"], "zzz is unknown to this build");

        // a newer binary indexed notes.zzz: the same doc under that path
        let mut docs = extract_docs(vec![("notes.py".to_string(), b"ZZZ_TOKEN = 1\n".to_vec())], &cas);
        docs[0].meta.path = "notes.zzz".to_string();
        write_shard(&data.path().join("shards"), "p1", &docs).unwrap();
        assert_eq!(visible_paths(data.path(), "p1"), vec!["notes.zzz", "util.py"]);

        // this build's delta walks past notes.zzz but the file exists: kept
        let state = load_state(data.path(), "p1").unwrap();
        let r = reindex_dir(&state, data.path(), &cas, None).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (0, 0), "{r:?}");
        assert_eq!(visible_paths(data.path(), "p1"), vec!["notes.zzz", "util.py"]);

        // the file is deleted: now it goes
        fs::remove_file(dir.path().join("notes.zzz")).unwrap();
        let r = reindex_dir(&state, data.path(), &cas, None).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (0, 1), "{r:?}");
        assert_eq!(visible_paths(data.path(), "p1"), vec!["util.py"]);
    }

    #[test]
    fn a_repo_without_commits_is_indexed_from_its_working_tree() {
        let dir = tempfile::tempdir().unwrap();
        assert!(std::process::Command::new("git").arg("-C").arg(dir.path()).args(["init", "-q"]).status().unwrap().success());
        write_files(dir.path(), &[("src/main.rs", MAIN_RS), ("util.py", UTIL_PY)]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let r = index_repo(dir.path(), "fresh", data.path(), &cas).unwrap();
        assert_eq!(r.docs_added, 2, "{r:?}");
        assert_eq!(visible_paths(data.path(), "fresh"), vec!["src/main.rs", "util.py"]);
        // a later HEAD pass (still no commit) is the working tree again
        write_files(dir.path(), &[("more.py", UTIL_PY)]);
        let r = reindex_repo("fresh", data.path(), &cas).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 0), "{r:?}");
    }

    #[test]
    fn a_within_folder_keeps_only_files_under_those_folders() {
        let dir = tempfile::tempdir().unwrap();
        write_files(
            dir.path(),
            &[
                ("p1/memory/MEMORY.md", b"# index\n"),
                ("p1/memory/deploy.md", b"# deploy\nsteps\n"),
                ("p1/tool-results/out.txt", b"big tool output\n"),
                ("p1/tool-results/page.pdf", b"%PDF-1.4 not really\n"),
                ("p1/notes.md", b"# not memory\n"),
                ("p2/memory/x.md", b"# x\n"),
            ],
        );
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_dir_within(dir.path(), "memory", data.path(), &cas, vec!["memory".into()]).unwrap();
        assert_eq!(visible_paths(data.path(), "memory"), vec!["p1/memory/MEMORY.md", "p1/memory/deploy.md", "p2/memory/x.md"]);
        // a delta keeps the rule: a new note is added, other files stay out
        write_files(dir.path(), &[("p2/memory/y.md", b"# y\n"), ("p2/other.md", b"# no\n")]);
        let state = load_state(data.path(), "memory").unwrap();
        // stored as not-plain so older binaries (no `within`) skip it
        assert!(!state.plain && state.is_plain());
        let r = reindex_repo("memory", data.path(), &cas).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 0), "{r:?}");
        // an older binary indexed the whole tree under that name: the next
        // pass drops everything outside `within`, PDFs it cannot read included
        let old = tempfile::tempdir().unwrap();
        index_dir_within(dir.path(), "memory", old.path(), &cas, Vec::new()).unwrap();
        assert!(visible_paths(old.path(), "memory").contains(&"p1/tool-results/out.txt".to_string()));
        let mut st = load_state(old.path(), "memory").unwrap();
        st.within = vec!["memory".into()];
        save_state(old.path(), &st).unwrap();
        reindex_repo("memory", old.path(), &cas).unwrap();
        assert_eq!(visible_paths(old.path(), "memory"), visible_paths(data.path(), "memory"));
        assert!(is_within("a/memory/b.md", &["memory".into()]) && !is_within("memory.md", &["memory".into()]));
    }

    #[test]
    fn configs_opened_by_name_are_text() {
        for p in ["Caddyfile", "deploy/Dockerfile.backend", ".gitignore", "web/.dockerignore", ".env.local.example", "drv/x.inf", "fix.patch"] {
            assert_eq!(Lang::from_path(p), Lang::Text, "{p}");
        }
        for p in [".npmrc", ".env", "x.out", "a.comp", "Dockerfile.bak.png"] {
            assert_eq!(Lang::from_path(p), Lang::Unknown, "{p}");
        }
    }

    #[test]
    fn credential_files_are_never_indexed_and_old_ones_are_purged() {
        assert!(Lang::is_secret_path("prod.env"));
        assert!(Lang::is_secret_path("app/.env"));
        assert!(Lang::is_secret_path(".env.production"));
        assert!(Lang::is_secret_path("certs/server.pem"));
        assert!(Lang::is_secret_path("infra/terraform.tfstate"));
        assert!(!Lang::is_secret_path(".env.example"));
        assert!(!Lang::is_secret_path("id_rsa.pub"));
        assert!(!Lang::is_secret_path("src/config/secrets.ts"), "code that reads secrets is code");
        assert_eq!(Lang::from_path("prod.env"), Lang::Unknown);
        let dir = tempfile::tempdir().unwrap();
        write_files(dir.path(), &[("util.py", UTIL_PY), ("prod.env", b"API_KEY=sk-live-0000\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_dir(dir.path(), "p1", data.path(), &cas).unwrap();
        assert_eq!(visible_paths(data.path(), "p1"), vec!["util.py"]);
        // an earlier build indexed it: the next delta purges it, though the file exists
        let mut docs = extract_docs(vec![("prod.py".to_string(), b"API_KEY=sk-live-0000\n".to_vec())], &cas);
        docs[0].meta.path = "prod.env".to_string();
        write_shard(&data.path().join("shards"), "p1", &docs).unwrap();
        assert_eq!(visible_paths(data.path(), "p1"), vec!["prod.env", "util.py"]);
        let state = load_state(data.path(), "p1").unwrap();
        let r = reindex_dir(&state, data.path(), &cas, None).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (0, 1), "{r:?}");
        assert_eq!(visible_paths(data.path(), "p1"), vec!["util.py"]);
        assert!(!content_contains(data.path(), "p1", b"sk-live-0000"));
    }

    #[test]
    fn hidden_folders_with_configuration_are_indexed_and_the_rest_skipped() {
        assert!(!skip_dir_name(".github"));
        assert!(!skip_dir_name(".cargo"));
        assert!(skip_dir_name(".git"));
        assert!(skip_dir_name(".venv"));
        assert!(skip_dir_name("node_modules"));
        assert!(!under_skipped_dir(".github/workflows/ci.yml"));
        assert!(under_skipped_dir(".idea/workspace.xml"));
        assert!(under_skipped_dir("src/target/x.rs"));
        assert!(!under_skipped_dir(".gitignore"), "a hidden file at the root is a file, not a folder");
        // a git repo: the workflow is indexed from HEAD and survives a worktree pass
        let repo = make_repo(&[("src/main.rs", MAIN_RS), (".github/workflows/ci.yml", b"name: ci\non: push\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        assert_eq!(visible_paths(data.path(), "r1"), vec![".github/workflows/ci.yml", "src/main.rs"]);
        let r = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (0, 0), "{r:?}");
        assert_eq!(visible_paths(data.path(), "r1"), vec![".github/workflows/ci.yml", "src/main.rs"]);
    }

    #[test]
    fn head_moved_only_for_committed_git_repos_whose_head_changed() {
        let data_td = tempfile::tempdir().unwrap();
        let data = data_td.path();
        // a plain folder: never
        let plain = tempfile::tempdir().unwrap();
        write_files(plain.path(), &[("a.rs", MAIN_RS)]);
        index_dir(plain.path(), "plain", data, &open_cas(data)).unwrap();
        assert!(!head_moved(data, "plain"));
        // a git repo indexed at HEAD: not moved until a new commit lands
        let repo = make_repo(&[("src/main.rs", MAIN_RS)]);
        index_repo(repo.path(), "repo", data, &open_cas(data)).unwrap();
        assert!(!head_moved(data, "repo"));
        write_files(repo.path(), &[("src/lib.rs", LIB_RS)]);
        commit_all(repo.path(), "lib");
        assert!(head_moved(data, "repo"));
        reindex_repo("repo", data, &open_cas(data)).unwrap();
        assert!(!head_moved(data, "repo"));
        // a worktree-derived state belongs to the auto-refresh: skipped
        reindex_worktree("repo", data, &open_cas(data)).unwrap();
        write_files(repo.path(), &[("src/x.rs", b"fn x() {}
")]);
        commit_all(repo.path(), "x");
        assert!(!head_moved(data, "repo"));
        assert!(!head_moved(data, "no-such-repo"));
    }

    /// A repo indexed by an older extractor generation: its next unscoped
    /// pass re-extracts the unchanged code files (all code languages are
    /// generation 2 with graph facts), leaves prose (generation 0) alone,
    /// and advances `extract_gen`, for git repos and plain folders alike.
    #[test]
    fn stale_extraction_generation_reindexes_unchanged_code_files() {
        const PAGE_TSX: &[u8] = b"export type Status = 'a' | 'b';\nexport default function Page() { return <Board />; }\n";
        let data_td = tempfile::tempdir().unwrap();
        let data = data_td.path();
        let age = |name: &str, gen: u32| {
            let mut st = load_repo_state(data, name);
            st.extract_gen = gen;
            save_state(data, &st).unwrap();
        };

        let repo = make_repo(&[
            ("src/main.rs", MAIN_RS),
            ("web/page.tsx", PAGE_TSX),
            ("README.md", b"# readme\n"),
        ]);
        index_repo(repo.path(), "repo", data, &open_cas(data)).unwrap();
        assert_eq!(
            load_repo_state(data, "repo").extract_gen,
            indexio_symbols::GENERATION
        );
        // Generation-1 index (0.1.15): Rust and TS/JS are both newer now.
        age("repo", 1);
        assert!(head_moved(data, "repo"), "a stale index is due a pass");
        let r = reindex_repo("repo", data, &open_cas(data)).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (2, 2), "{r:?}");
        assert_eq!(
            r.changed_paths,
            vec!["src/main.rs".to_string(), "web/page.tsx".to_string()]
        );
        assert_eq!(
            load_repo_state(data, "repo").extract_gen,
            indexio_symbols::GENERATION
        );
        assert!(!head_moved(data, "repo"));
        let r = reindex_repo("repo", data, &open_cas(data)).unwrap();
        assert_eq!(r.docs_added, 0, "up to date: {r:?}");

        let plain = tempfile::tempdir().unwrap();
        write_files(
            plain.path(),
            &[
                ("a.rs", MAIN_RS),
                ("b.ts", PAGE_TSX),
                ("notes.md", b"# notes\n"),
            ],
        );
        index_dir(plain.path(), "plain", data, &open_cas(data)).unwrap();
        age("plain", 0);
        assert!(head_moved(data, "plain"), "stale plain folder flagged once");
        let r = reindex_worktree("plain", data, &open_cas(data)).unwrap();
        assert_eq!(
            r.changed_paths,
            vec!["a.rs".to_string(), "b.ts".to_string()],
            "{r:?}"
        );
        assert_eq!(
            load_repo_state(data, "plain").extract_gen,
            indexio_symbols::GENERATION
        );
        assert!(!head_moved(data, "plain"));
        assert_eq!(
            reindex_worktree("plain", data, &open_cas(data))
                .unwrap()
                .docs_added,
            0
        );
    }

    /// Full refresh (`reindex_repo` on a HEAD-indexed repo) backfills
    /// graph-bearing artifacts for unchanged generation-1 code files, and
    /// the CAS v3 entries it reads/writes carry those graph facts.
    #[test]
    fn full_refresh_backfills_unchanged_legacy_code_with_graph() {
        let repo = make_repo(&[
            ("src/lib.rs", b"pub fn lib_fn(a: u32) -> u32 { a + 1 }\n"),
            ("util.py", UTIL_PY),
            ("README.md", b"# docs\n"),
        ]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "repo", data.path(), &cas).unwrap();
        let cached = cas
            .get(
                &BlobId::from_content(b"pub fn lib_fn(a: u32) -> u32 { a + 1 }\n"),
                Lang::Rust,
            )
            .expect("CAS v3 entry");
        assert!(!cached.graph.nodes.is_empty(), "one-parse graph cached");

        let mut st = load_repo_state(data.path(), "repo");
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();

        let r = reindex_repo("repo", data.path(), &cas).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (2, 2), "{r:?}");
        assert_eq!(
            r.changed_paths,
            vec!["src/lib.rs".to_string(), "util.py".to_string()]
        );
        assert_eq!(r.cas_hits, 2, "same content is served from CAS v3");
        assert_eq!(
            load_repo_state(data.path(), "repo").extract_gen,
            indexio_symbols::GENERATION
        );
        let again = reindex_repo("repo", data.path(), &cas).unwrap();
        assert_eq!(again.docs_added, 0, "{again:?}");
        assert!(!head_moved(data.path(), "repo"));
    }

    /// Scoped auto-refresh re-indexes only the edited paths and leaves
    /// `extract_gen` (and thus mixed graph coverage) to the next unscoped pass.
    #[test]
    fn scoped_refresh_preserves_stale_generation_until_full_pass() {
        let repo = make_repo(&[
            ("src/main.rs", MAIN_RS),
            ("util.py", UTIL_PY),
            ("other.py", b"def other():\n    return 1\n"),
        ]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "repo", data.path(), &cas).unwrap();
        let mut cache = WorktreeCache::default();
        reindex_worktree_cached("repo", data.path(), &cas, Some(&mut cache)).unwrap();
        let mut st = load_repo_state(data.path(), "repo");
        assert!(st.worktree);
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();

        let set = |ps: &[&str]| {
            ps.iter()
                .map(|s| s.to_string())
                .collect::<HashSet<String>>()
        };
        write_files(
            repo.path(),
            &[("util.py", b"def util_function():\n    return 'edited'\n")],
        );
        let r = reindex_worktree_paths("repo", data.path(), &cas, &mut cache, &set(&["util.py"]))
            .unwrap()
            .unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 1), "{r:?}");
        assert_eq!(r.changed_paths, vec!["util.py".to_string()]);
        assert_eq!(
            load_repo_state(data.path(), "repo").extract_gen,
            1,
            "scoped pass must not advance extract_gen"
        );
        assert!(
            head_moved(data.path(), "repo"),
            "unscoped backfill still pending"
        );

        let noop =
            reindex_worktree_paths("repo", data.path(), &cas, &mut cache, &set(&["other.py"]))
                .unwrap()
                .unwrap();
        assert_eq!(noop.docs_added, 0);
        assert_eq!(load_repo_state(data.path(), "repo").extract_gen, 1);

        // Unscoped worktree refresh backfills the remaining stale code files
        // and converges; a second pass is a no-op.
        let full = reindex_worktree("repo", data.path(), &cas).unwrap();
        assert_eq!(full.docs_added, 3, "{full:?}");
        assert_eq!(
            load_repo_state(data.path(), "repo").extract_gen,
            indexio_symbols::GENERATION
        );
        assert!(!head_moved(data.path(), "repo"));
        assert_eq!(
            reindex_worktree("repo", data.path(), &cas)
                .unwrap()
                .docs_added,
            0
        );
    }

    /// Background-style backfill of a stale worktree-derived repo runs
    /// through `reindex_worktree_cached`: uncommitted edits and untracked
    /// files stay indexed, `worktree` and `last_commit` stay unchanged,
    /// `extract_gen` converges once, and `head_moved` clears.
    #[test]
    fn worktree_stale_backfill_preserves_uncommitted_files() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS), ("util.py", UTIL_PY)]);
        write_files(
            repo.path(),
            &[
                (
                    "util.py",
                    b"def util_function():\n    return 'UNCOMMITTED_EDIT_TOKEN'\n",
                ),
                (
                    "src/draft.py",
                    b"def draft_fn():\n    return 'UNTRACKED_DRAFT_TOKEN'\n",
                ),
            ],
        );
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "repo", data.path(), &cas).unwrap();
        let last_commit = load_repo_state(data.path(), "repo").last_commit.clone();
        let mut cache = WorktreeCache::default();
        reindex_worktree_cached("repo", data.path(), &cas, Some(&mut cache)).unwrap();
        assert!(content_contains(
            data.path(),
            "repo",
            b"UNCOMMITTED_EDIT_TOKEN"
        ));
        assert!(content_contains(
            data.path(),
            "repo",
            b"UNTRACKED_DRAFT_TOKEN"
        ));
        assert!(
            !head_moved(data.path(), "repo"),
            "up-to-date worktree not flagged"
        );

        let mut st = load_repo_state(data.path(), "repo");
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();
        assert!(
            head_moved(data.path(), "repo"),
            "stale worktree generation is flagged"
        );

        // Expected MCP dispatch for a flagged worktree repo:
        // reindex_worktree_cached, never reindex_repo.
        let r = reindex_worktree_cached("repo", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (3, 3), "{r:?}");
        assert!(content_contains(
            data.path(),
            "repo",
            b"UNCOMMITTED_EDIT_TOKEN"
        ));
        assert!(content_contains(
            data.path(),
            "repo",
            b"UNTRACKED_DRAFT_TOKEN"
        ));
        assert_eq!(
            visible_paths(data.path(), "repo"),
            vec!["src/draft.py", "src/main.rs", "util.py"]
        );
        let st = load_repo_state(data.path(), "repo");
        assert!(st.worktree, "backfill keeps worktree state");
        assert_eq!(st.last_commit, last_commit, "last_commit untouched");
        assert_eq!(st.extract_gen, indexio_symbols::GENERATION);
        assert!(!head_moved(data.path(), "repo"));
        assert_eq!(
            reindex_worktree_cached("repo", data.path(), &cas, Some(&mut cache))
                .unwrap()
                .docs_added,
            0
        );
    }

    /// A plain folder's stale backfill runs through a single
    /// `reindex_worktree_cached` (plain content pass), indexes filesystem
    /// bytes rather than git HEAD bytes, and never sets `last_commit` or
    /// switches the folder to git indexing.
    #[test]
    fn plain_stale_backfill_is_not_head_switched_and_needs_one_pass() {
        let plain = tempfile::tempdir().unwrap();
        write_files(
            plain.path(),
            &[("a.rs", b"fn main() { /* HEAD_VERSION_TOKEN */ }\n")],
        );
        git(plain.path(), &["init", "-q"]);
        git(plain.path(), &["config", "user.email", "t@example.com"]);
        git(plain.path(), &["config", "user.name", "t"]);
        git(plain.path(), &["config", "commit.gpgsign", "false"]);
        commit_all(plain.path(), "head-commit");
        write_files(
            plain.path(),
            &[("a.rs", b"fn main() { /* DISK_ONLY_PLAIN_TOKEN */ }\n")],
        );

        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_dir(plain.path(), "plain", data.path(), &cas).unwrap();
        let st = load_repo_state(data.path(), "plain");
        assert!(st.plain);
        assert_eq!(st.last_commit, None);

        let mut st = load_repo_state(data.path(), "plain");
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();
        assert!(head_moved(data.path(), "plain"));

        // One plain-branch worktree pass converges everything: no reindex_repo
        // first, no duplicate second pass needed to advance extract_gen.
        let mut cache = WorktreeCache::default();
        let r = reindex_worktree_cached("plain", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 1), "{r:?}");
        assert!(content_contains(
            data.path(),
            "plain",
            b"DISK_ONLY_PLAIN_TOKEN"
        ));
        assert!(!content_contains(
            data.path(),
            "plain",
            b"HEAD_VERSION_TOKEN"
        ));
        let st = load_repo_state(data.path(), "plain");
        assert!(st.is_plain() && st.plain);
        assert_eq!(
            st.last_commit, None,
            "plain folder never gets a HEAD commit"
        );
        assert!(!st.worktree);
        assert_eq!(st.extract_gen, indexio_symbols::GENERATION);
        assert!(!head_moved(data.path(), "plain"));
        let shards = shard_files(data.path()).len();
        assert_eq!(
            reindex_worktree_cached("plain", data.path(), &cas, Some(&mut cache))
                .unwrap()
                .docs_added,
            0
        );
        assert_eq!(
            shard_files(data.path()).len(),
            shards,
            "no extra delta shard"
        );
    }

    /// Empty-graph code docs written by ingest carry HAS_GRAPH (unlike legacy
    /// `add_doc` shards), both on initial indexing and after backfilling a
    /// legacy empty-graph code doc.
    #[test]
    fn empty_code_docs_are_has_graph_covered_on_index_and_backfill() {
        let code = b"// comment only, no definitions\n";
        let (_, _, g) = indexio_symbols::extract_with_graph(Lang::Rust, code);
        assert!(g.nodes.is_empty() && g.refs.is_empty() && g.imports.is_empty());

        // 1. Newly indexed empty code doc.
        let plain = tempfile::tempdir().unwrap();
        write_files(plain.path(), &[("empty.rs", code), ("notes.md", b"# n\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_dir(plain.path(), "fresh", data.path(), &cas).unwrap();
        let set = ShardSet::open_dir(&data.path().join("shards")).unwrap();
        let (si, id, dm) = set
            .visible_docs()
            .into_iter()
            .find(|(_, _, dm)| dm.path == "empty.rs")
            .unwrap();
        assert_eq!(dm.lang, Lang::Rust);
        assert!(set.shard(si).unwrap().doc_flags(id) & indexio_index::DOC_FLAG_HAS_GRAPH != 0);
        assert!(set.has_graph(si, id), "fresh empty code doc has HAS_GRAPH");
        assert!(set.file_graph(si, id).is_some());
        drop(set);

        // 2. Legacy empty code doc (HAS_GRAPH clear) gains coverage on backfill.
        let legacy_dir = tempfile::tempdir().unwrap();
        write_files(legacy_dir.path(), &[("empty.py", b"# comment only\n")]);
        let legacy_data = tempfile::tempdir().unwrap();
        fs::create_dir_all(legacy_data.path().join("shards")).unwrap();
        let content = b"# comment only\n";
        let art = ExtractedArtifact {
            raw_len: content.len() as u32,
            lang: Lang::Python,
            ..Default::default()
        };
        let meta = DocMeta {
            blob: BlobId::from_content(content),
            repo_id: 0,
            path: "empty.py".to_string(),
            lang: Lang::Python,
            raw_len: content.len() as u32,
        };
        let mut w = ShardWriter::new(&legacy_data.path().join("shards")).unwrap();
        w.add_doc(&meta, content, &art).unwrap();
        w.finish(&["legacy".to_string()]).unwrap();
        save_state(
            legacy_data.path(),
            &RepoState {
                name: "legacy".to_string(),
                path: legacy_dir.path().to_path_buf(),
                last_commit: None,
                indexed_at: iso_now(),
                plain: true,
                worktree: false,
                skip: Vec::new(),
                pdf_text: false,
                within: Vec::new(),
                extract_gen: 1,
            },
        )
        .unwrap();

        let set = ShardSet::open_dir(&legacy_data.path().join("shards")).unwrap();
        let (si, id, _) = set.visible_docs().into_iter().next().unwrap();
        assert!(
            !set.has_graph(si, id),
            "legacy empty code doc starts uncovered"
        );
        drop(set);

        let cas2 = open_cas(legacy_data.path());
        reindex_worktree("legacy", legacy_data.path(), &cas2).unwrap();
        let set = ShardSet::open_dir(&legacy_data.path().join("shards")).unwrap();
        let (si, id, _) = set
            .visible_docs()
            .into_iter()
            .find(|(_, _, dm)| dm.path == "empty.py")
            .unwrap();
        assert!(
            set.has_graph(si, id),
            "backfilled empty code doc gains HAS_GRAPH"
        );
        assert!(set.file_graph(si, id).unwrap().nodes.is_empty());
    }

    /// CAS v3 roundtrip (including graph facts and stats) and generation-keyed
    /// entry paths; pre-v2 hex fan-out is swept while `v2` is preserved for
    /// concurrently running 0.1.15 servers and never read or counted by v3.
    #[test]
    fn cas_v3_roundtrip_and_generation_keys() {
        let td = tempfile::tempdir().unwrap();
        fs::create_dir_all(td.path().join("v2/ab")).unwrap();
        fs::write(td.path().join("v2/ab/cdef"), b"old v2 bytes").unwrap();
        fs::create_dir_all(td.path().join("ab")).unwrap();
        fs::write(td.path().join("ab/cdef"), b"old v1").unwrap();
        let cas = Cas::open(td.path()).unwrap();
        assert!(td.path().join("v3").is_dir());
        assert!(
            td.path().join("v2/ab/cdef").is_file(),
            "v2 cache preserved for running 0.1.15 servers"
        );
        assert!(!td.path().join("ab").exists(), "pre-v2 hex fan-out swept");
        assert_eq!(cas.stats().0, 0, "stats count only v3 entries");

        let content = b"pub fn cached_fn(x: u32) -> u32 { x + 1 }\n";
        let id = BlobId::from_content(content);
        let lang = Lang::Rust;
        assert_eq!(indexio_symbols::generation(lang), 2);
        let path = cas.entry_path(&id, lang);
        assert_eq!(
            path.parent()
                .unwrap()
                .parent()
                .unwrap()
                .file_name()
                .unwrap(),
            "v3"
        );
        assert!(
            path.file_name().unwrap().to_string_lossy().ends_with(".g2"),
            "generation-keyed filename: {path:?}"
        );

        let (symbols, calls, graph) = indexio_symbols::extract_with_graph(lang, content);
        let art = ExtractedArtifact {
            ngrams: vec![b"abc".to_vec()],
            symbols,
            calls,
            raw_len: content.len() as u32,
            lang,
            graph,
        };
        cas.put(&id, lang, &art).unwrap();
        let got = cas.get(&id, lang).expect("roundtrip hit");
        assert_eq!(got.ngrams, art.ngrams);
        assert_eq!(got.symbols.len(), art.symbols.len());
        assert_eq!(got.calls.len(), art.calls.len());
        assert_eq!(got.raw_len, art.raw_len);
        assert!(!got.graph.nodes.is_empty(), "graph nodes cached");
        assert_eq!(got.graph.nodes.len(), art.graph.nodes.len());
        assert_eq!(got.graph.refs.len(), art.graph.refs.len());

        // Generation-0 languages use an unsuffixed key under v3; the two keys
        // for one blob id are distinct entries.
        assert_eq!(
            cas.entry_path(&id, Lang::Text)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .len(),
            30
        );
        cas.put(
            &id,
            Lang::Text,
            &ExtractedArtifact {
                raw_len: 7,
                lang: Lang::Text,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cas.stats().0, 2, "generation 0 and 2 keys are distinct");

        // A v2 copy of valid v3 bytes is not served from the old directory.
        let hex = id.hex();
        let v2_copy = td
            .path()
            .join("v2")
            .join(&hex[..2])
            .join(format!("{}.g2", &hex[2..]));
        fs::create_dir_all(v2_copy.parent().unwrap()).unwrap();
        fs::copy(&path, &v2_copy).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(cas.get(&id, lang).is_none(), "v2 directory is never read");
        cas.put(&id, lang, &art).unwrap();
        assert!(cas.get(&id, lang).is_some());
    }

    /// Concurrent `put`/`get` from rayon-style threads never exposes partial
    /// files and leaves a single deduplicated v3 entry.
    #[test]
    fn cas_v3_concurrent_put_get_single_entry() {
        let td = tempfile::tempdir().unwrap();
        let cas = std::sync::Arc::new(Cas::open(td.path()).unwrap());
        let content = b"pub fn concurrent_cached() -> u8 { 7 }\n";
        let id = BlobId::from_content(content);
        let (symbols, calls, graph) = indexio_symbols::extract_with_graph(Lang::Rust, content);
        let art = ExtractedArtifact {
            ngrams: vec![b"con".to_vec()],
            symbols,
            calls,
            raw_len: content.len() as u32,
            lang: Lang::Rust,
            graph,
        };
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let cas = std::sync::Arc::clone(&cas);
                let art = art.clone();
                std::thread::spawn(move || {
                    for _ in 0..20 {
                        cas.put(&id, Lang::Rust, &art).unwrap();
                        let got = cas.get(&id, Lang::Rust).expect("renamed entry readable");
                        assert_eq!(got.raw_len, art.raw_len);
                        assert_eq!(got.graph.nodes.len(), art.graph.nodes.len());
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(cas.stats().0, 1);
    }

    const MAIN_RS: &[u8] = b"fn main() {\n    println!(\"hello world\");\n}\n";
    const LIB_RS: &[u8] = b"pub fn library_function() -> i32 { 42 }\n";
    const UTIL_PY: &[u8] = b"def util_function():\n    return 'util'\n";

    #[test]
    fn index_repo_full() {
        let repo = make_repo(&[
            ("src/main.rs", MAIN_RS),
            ("src/lib.rs", LIB_RS),
            ("util.py", UTIL_PY),
            ("README.md", b"# readme\n"),              // text: indexed
            ("logo.png", b"PNG\n"),                    // unknown lang: skipped
            ("bin.py", b"def f():\x00 pass\n"),        // binary: skipped
        ]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());

        let report = index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        assert_eq!(report.repo, "r1");
        assert_eq!(report.commit, head_hex(repo.path()));
        assert_eq!(report.docs_added, 4, "{report:?}");
        assert_eq!(report.docs_deleted, 0);
        assert_eq!(report.docs_unchanged, 0);
        assert_eq!(report.cas_misses, 4);
        assert_eq!(report.cas_hits, 0);
        assert_eq!(
            report.bytes_indexed,
            (MAIN_RS.len() + LIB_RS.len() + UTIL_PY.len() + "# readme\n".len()) as u64
        );

        assert_eq!(shard_files(data.path()).len(), 1);
        let (entries, bytes) = cas.stats();
        assert_eq!(entries, 4);
        assert!(bytes > 0);

        let state = load_repo_state(data.path(), "r1");
        assert_eq!(state.name, "r1");
        assert_eq!(state.path, repo.path());
        assert_eq!(state.last_commit.as_deref(), Some(report.commit.as_str()));
        assert!(state.indexed_at.ends_with('Z'));

        assert_eq!(
            visible_paths(data.path(), "r1"),
            vec!["README.md", "src/lib.rs", "src/main.rs", "util.py"]
        );
    }

    #[test]
    fn index_repo_twice_errors() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS)]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        let err = index_repo(repo.path(), "r1", data.path(), &cas).unwrap_err();
        assert!(
            err.to_string().contains("already registered"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn targeted_worktree_pass_touches_only_the_named_paths() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS), ("util.py", UTIL_PY), ("b.py", b"B_TOKEN = 1\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        let mut cache = WorktreeCache::default();
        let set = |ps: &[&str]| ps.iter().map(|s| s.to_string()).collect::<HashSet<String>>();
        // an empty cache cannot vouch for anything
        assert!(reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &set(&["util.py"])).unwrap().is_none());
        reindex_worktree_cached("r1", data.path(), &cas, Some(&mut cache)).unwrap();
        // saved and loaded caches are the same cache
        cache.save(data.path(), "r1").unwrap();
        let mut cache = WorktreeCache::load(data.path(), "r1");
        assert_eq!(cache.files.len(), 3);
        let shards_before = shard_files(data.path()).len();

        // an mtime-only touch is a no-op that writes nothing
        let p = repo.path().join("util.py");
        let f = fs::File::options().write(true).open(&p).unwrap();
        f.set_modified(SystemTime::now() + Duration::from_secs(5)).unwrap();
        drop(f);
        let r = reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &set(&["util.py"])).unwrap().unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (0, 0), "{r:?}");
        assert_eq!(shard_files(data.path()).len(), shards_before);

        // an edit re-indexes that file only; a deletion tombstones it
        write_files(repo.path(), &[("util.py", b"TARGETED_EDIT_TOKEN = 2\n")]);
        fs::remove_file(repo.path().join("b.py")).unwrap();
        let r = reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &set(&["util.py", "b.py"])).unwrap().unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 2), "{r:?}");
        assert!(content_contains(data.path(), "r1", b"TARGETED_EDIT_TOKEN"));
        assert!(!content_contains(data.path(), "r1", b"B_TOKEN"));
        assert!(content_contains(data.path(), "r1", b"fn main"), "unnamed files are untouched");
        assert!(load_repo_state(data.path(), "r1").worktree);
        // a new file needs the listing (it may be ignored)
        write_files(repo.path(), &[("new.py", b"N = 1\n")]);
        assert!(reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &set(&["new.py"])).unwrap().is_none());
        // and the full pass agrees with the targeted ones
        let full = reindex_worktree_cached("r1", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!((full.docs_added, full.docs_deleted), (1, 0), "{full:?}");
    }

    #[test]
    fn reindex_worktree_sees_uncommitted_edits_then_head_reconciles() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS), ("util.py", UTIL_PY)]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();

        // Uncommitted: edit main.rs (CRLF, as a Windows checkout would have
        // it), add an untracked file, add an ignored one (and the .gitignore,
        // itself indexed).
        write_files(
            repo.path(),
            &[
                ("src/main.rs", b"fn main() {\r\n    println!(\"worktree_only_token\");\r\n}\r\n"),
                ("fresh.py", b"FRESH_UNTRACKED_TOKEN = 1\n"),
                (".gitignore", b"ignored.py\n"),
                ("ignored.py", b"IGNORED_TOKEN = 1\n"),
            ],
        );
        let r = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!(r.commit, "worktree");
        assert_eq!((r.docs_added, r.docs_deleted, r.docs_unchanged), (3, 1, 1), "{r:?}");
        assert!(content_contains(data.path(), "r1", b"worktree_only_token"));
        assert!(content_contains(data.path(), "r1", b"FRESH_UNTRACKED_TOKEN"));
        assert!(!content_contains(data.path(), "r1", b"IGNORED_TOKEN"));
        assert!(!content_contains(data.path(), "r1", b"hello world"));
        // stored LF-normalised
        assert!(!content_contains(data.path(), "r1", b"\r\n"));
        let st = load_repo_state(data.path(), "r1");
        assert!(st.worktree);

        // A second worktree pass is a no-op (CRLF on disk must not count).
        let r2 = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!((r2.docs_added, r2.docs_deleted, r2.docs_unchanged), (0, 0, 4), "{r2:?}");

        // HEAD-based reindex reconciles by content: the uncommitted edit and
        // the untracked file disappear again, util.py stays untouched.
        let r3 = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!(r3.commit, head_hex(repo.path()));
        assert_eq!((r3.docs_added, r3.docs_deleted, r3.docs_unchanged), (1, 3, 1), "{r3:?}");
        assert!(content_contains(data.path(), "r1", b"hello world"));
        assert!(!content_contains(data.path(), "r1", b"worktree_only_token"));
        assert!(!content_contains(data.path(), "r1", b"FRESH_UNTRACKED_TOKEN"));
        assert!(!load_repo_state(data.path(), "r1").worktree);

        // Commit the edits: a worktree pass then a HEAD pass agree.
        commit_all(repo.path(), "edits");
        let r4 = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!((r4.docs_added, r4.docs_deleted), (3, 1), "{r4:?}");
        let r5 = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!((r5.docs_added, r5.docs_deleted, r5.docs_unchanged), (0, 0, 4), "{r5:?}");
        assert_eq!(
            visible_paths(data.path(), "r1"),
            vec![".gitignore", "fresh.py", "src/main.rs", "util.py"]
        );
    }

    /// an untracked cargo target dir under a custom name is
    /// build output (it carries `CACHEDIR.TAG`), not source — for the
    /// working-tree listing and the plain-tree walk alike.
    #[test]
    fn cache_tagged_dirs_are_not_indexed() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS)]);
        write_files(
            repo.path(),
            &[
                ("target-bench-B/CACHEDIR.TAG", b"Signature: 8a477f597d28d172789f06886806bc55\n"),
                ("target-bench-B/debug/deps/anyhow-1.d", b"anyhow.rlib: src/lib.rs\n"),
                ("bench/keep.py", b"KEEP_TOKEN = 1\n"),
            ],
        );
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        let r = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!(r.docs_added, 1, "{r:?}");
        assert_eq!(visible_paths(data.path(), "r1"), vec!["bench/keep.py", "src/main.rs"]);
        let walked = walk_plain_tree(repo.path()).unwrap();
        assert!(walked.iter().any(|p| p == "bench/keep.py"));
        assert!(!walked.iter().any(|p| p.starts_with("target-bench-B")), "{walked:?}");
        let mut memo = HashMap::new();
        assert!(under_cache_dir(repo.path(), "target-bench-B/debug/deps/anyhow-1.d", &mut memo));
        assert!(!under_cache_dir(repo.path(), "bench/keep.py", &mut memo));
        assert_eq!(memo.len(), 2, "one stat per directory: {memo:?}");
    }

    #[test]
    fn reindex_delta_add_modify_delete() {
        let repo = make_repo(&[
            ("src/main.rs", MAIN_RS),
            ("src/lib.rs", LIB_RS),
            ("util.py", UTIL_PY),
        ]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();
        assert!(content_contains(data.path(), "r1", b"hello world"));

        // modify main.rs, delete lib.rs, add extra.py
        const NEW_MAIN: &[u8] = b"fn main() {\n    println!(\"brand new token xyz\");\n}\n";
        write_files(repo.path(), &[("src/main.rs", NEW_MAIN), ("extra.py", b"EXTRA_PYTHON_TOKEN = 1\n")]);
        fs::remove_file(repo.path().join("src/lib.rs")).unwrap();
        commit_all(repo.path(), "delta");

        let report = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!(report.commit, head_hex(repo.path()));
        assert_eq!(report.docs_added, 2, "{report:?}"); // new main.rs + extra.py
        assert_eq!(report.docs_deleted, 2, "{report:?}"); // old main.rs + lib.rs
        assert_eq!(report.docs_unchanged, 1, "{report:?}"); // util.py
        assert_eq!(report.cas_hits, 0);
        assert_eq!(report.cas_misses, 2);

        // one shard per run
        assert_eq!(shard_files(data.path()).len(), 2);

        // old content is unfindable (tombstoned)
        assert!(!content_contains(data.path(), "r1", b"hello world"));
        assert!(!content_contains(data.path(), "r1", b"library_function"));
        assert_eq!(gram_posting_count(data.path(), b"hel"), 0);
        assert_eq!(gram_posting_count(data.path(), b"lib"), 0);
        // new + unchanged content is findable
        assert!(content_contains(data.path(), "r1", b"brand new token xyz"));
        assert!(content_contains(data.path(), "r1", b"EXTRA_PYTHON_TOKEN"));
        assert!(content_contains(data.path(), "r1", b"util_function"));

        assert_eq!(
            visible_paths(data.path(), "r1"),
            vec!["extra.py", "src/main.rs", "util.py"]
        );

        // state moved to the new commit
        let state = load_repo_state(data.path(), "r1");
        assert_eq!(state.last_commit.as_deref(), Some(report.commit.as_str()));

        // no-op reindex: nothing changed
        let report = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!(report.docs_added, 0, "{report:?}");
        assert_eq!(report.docs_deleted, 0, "{report:?}");
        assert_eq!(report.docs_unchanged, 3, "{report:?}");
        assert_eq!(shard_files(data.path()).len(), 2, "no empty delta shard");
    }

    #[test]
    fn fork_dedup_all_cas_hits() {
        let files: &[(&str, &[u8])] = &[
            ("src/a.rs", b"pub fn alpha() -> i32 { 1 }\n"),
            ("src/b.rs", b"pub fn beta() -> i32 { 2 }\n"),
            ("tool.py", b"def tool():\n    return 3\n"),
        ];
        let repo_a = make_repo(files);
        let repo_b = make_repo(files); // separate git init, identical content
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());

        let ra = index_repo(repo_a.path(), "fork-a", data.path(), &cas).unwrap();
        assert_eq!(ra.docs_added, 3);
        assert_eq!(ra.cas_misses, 3);
        assert_eq!(ra.cas_hits, 0);

        // Headline feature: the fork pays zero extraction work.
        let rb = index_repo(repo_b.path(), "fork-b", data.path(), &cas).unwrap();
        assert_eq!(rb.docs_added, 3);
        assert_eq!(rb.cas_misses, 0, "{rb:?}");
        assert_eq!(rb.cas_hits, 3, "{rb:?}");

        // CAS not bloated by the fork.
        assert_eq!(cas.stats().0, 3);
    }

    #[test]
    fn reindex_missing_old_commit_falls_back_to_full() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS)]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();

        write_files(repo.path(), &[("src/new.rs", b"fn new_stuff() {}\n")]);
        commit_all(repo.path(), "second");

        // Simulate GC of the previously indexed commit.
        let mut state = load_repo_state(data.path(), "r1");
        state.last_commit = Some("deadbeef".repeat(5));
        save_state(data.path(), &state).unwrap();

        let report = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!(report.commit, head_hex(repo.path()));
        assert_eq!(report.docs_added, 2, "{report:?}");
        assert_eq!(report.docs_deleted, 1, "{report:?}"); // previous docs tombstoned
        assert_eq!(report.docs_unchanged, 0, "{report:?}");
        assert_eq!(
            visible_paths(data.path(), "r1"),
            vec!["src/main.rs", "src/new.rs"]
        );
        // main.rs content identical across commits -> CAS hit this time
        assert_eq!(report.cas_hits, 1, "{report:?}");
        assert_eq!(report.cas_misses, 1, "{report:?}");

        let state = load_repo_state(data.path(), "r1");
        assert_eq!(state.last_commit.as_deref(), Some(report.commit.as_str()));
    }

    #[test]
    fn reindex_non_fast_forward_falls_back_to_full() {
        let repo = make_repo(&[("src/main.rs", MAIN_RS)]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo.path(), "r1", data.path(), &cas).unwrap();

        // Rewrite history: amend replaces the indexed commit (old commit
        // still exists in the object store but is not a HEAD ancestor).
        write_files(repo.path(), &[("src/main.rs", b"fn main() {\n    println!(\"rewritten history\");\n}\n")]);
        git(repo.path(), &["add", "-A"]);
        git(repo.path(), &["commit", "-q", "--amend", "-m", "amended"]);

        let report = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!(report.commit, head_hex(repo.path()));
        assert_eq!(report.docs_added, 1, "{report:?}");
        assert_eq!(report.docs_deleted, 1, "{report:?}");
        assert_eq!(report.docs_unchanged, 0, "{report:?}");
        assert!(!content_contains(data.path(), "r1", b"hello world"));
        assert!(content_contains(data.path(), "r1", b"rewritten history"));
    }

    #[test]
    fn reindex_unregistered_repo_errors() {
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let err = reindex_repo("nope", data.path(), &cas).unwrap_err();
        assert!(
            err.to_string().contains("not registered"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn cas_corrupt_entry_is_a_miss() {
        let td = tempfile::tempdir().unwrap();
        let cas = Cas::open(td.path()).unwrap();
        let content = b"pub fn corrupt_me() {}\n";
        let id = BlobId::from_content(content);
        assert!(cas.get(&id, Lang::Rust).is_none());

        // write garbage at the v3 entry path
        let path = cas.entry_path(&id, Lang::Rust);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"not bincode").unwrap();
        assert!(
            cas.get(&id, Lang::Rust).is_none(),
            "corrupt entry must be a miss"
        );

        // put overwrites the corrupt entry
        let art = ExtractedArtifact {
            ngrams: vec![b"abc".to_vec()],
            ..Default::default()
        };
        cas.put(&id, Lang::Rust, &art).unwrap();
        let got = cas.get(&id, Lang::Rust).unwrap();
        assert_eq!(got.ngrams, art.ngrams);
        assert_eq!(cas.stats().0, 1);
    }

    #[test]
    fn iso_timestamp_format() {
        assert_eq!(unix_to_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(unix_to_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(unix_to_iso(951_782_399), "2000-02-28T23:59:59Z");
        assert_eq!(unix_to_iso(951_782_400), "2000-02-29T00:00:00Z"); // leap day
    }

    #[test]
    fn adaptive_pool_sizing_bounds_threads_and_tiny_edits() {
        // Tiny jobs and tiny byte totals never oversubscribe.
        assert_eq!(pool_threads_for(0, 1 << 20, 32, None), 1);
        assert_eq!(pool_threads_for(1, 1 << 20, 32, None), 1);
        assert_eq!(pool_threads_for(12, 4 * 1024, 32, None), 1);
        assert_eq!(pool_threads_for(100, 64 * 1024, 32, None), 2);
        assert_eq!(pool_threads_for(3, 10 << 20, 32, None), 3, "multi-MB files parallelize");
        assert_eq!(pool_threads_for(2, 8 << 20, 32, None), 2);

        // Large jobs scale with hardware up to MAX_AUTO_THREADS, and respect hw below it.
        assert_eq!(pool_threads_for(500, 16 << 20, 32, None), MAX_AUTO_THREADS);
        assert_eq!(pool_threads_for(500, 16 << 20, 128, None), MAX_AUTO_THREADS);
        assert_eq!(pool_threads_for(500, 16 << 20, 4, None), 4);
        assert_eq!(pool_threads_for(500, 16 << 20, 0, None), 1);

        // Explicit override wins over byte floors, but never exceeds item count or 256.
        assert_eq!(pool_threads_for(500, 1024, 32, Some(7)), 7);
        assert_eq!(pool_threads_for(3, 1 << 20, 32, Some(7)), 3);
        assert_eq!(pool_threads_for(500, 1 << 20, 32, Some(1)), 1);
        assert_eq!(pool_threads_for(500, 1 << 20, 32, Some(0)), 1);
        assert_eq!(pool_threads_for(1000, 1 << 20, 32, Some(9999)), 256);

        assert_eq!(parse_thread_override("4"), Some(4));
        assert_eq!(parse_thread_override(" 8 "), Some(8));
        assert_eq!(parse_thread_override("0"), None);
        assert_eq!(parse_thread_override("-2"), None);
        assert_eq!(parse_thread_override("abc"), None);
        assert_eq!(parse_thread_override("99999"), Some(256));

        // Single-thread path runs inline on the calling thread (no pool spawn).
        let tid = std::thread::current().id();
        assert_eq!(run_in_pool(1, || std::thread::current().id()), tid);

        // Multi-thread pools have the requested bounded size and are cached.
        assert_eq!(ingest_pool(4).current_num_threads(), 4);
        assert!(Arc::ptr_eq(&ingest_pool(4), &ingest_pool(4)));
        assert_eq!(run_in_pool(4, || rayon::current_num_threads()), 4);

        // Byte-bounded grouping and adaptive batch sizing.
        let groups = group_by_bytes(vec![100u64, 100, 500, 10, 10], |v| *v, 200, 10);
        assert_eq!(groups, vec![vec![100, 100], vec![500], vec![10, 10]]);
        assert_eq!(group_by_bytes(vec![1, 2, 3], |v| *v, 100, 1), vec![vec![1], vec![2], vec![3]]);
        assert!(group_by_bytes(Vec::<u64>::new(), |v| *v, 100, 1).is_empty());

        assert_eq!(next_batch_items(0, None, 1024, 512), 0);
        assert!(next_batch_items(10000, None, 8 << 20, 512) <= 512);
        assert_eq!(next_batch_items(1000, Some((10, 10_000_000)), 1 << 20, 512), 1);
        assert_eq!(next_batch_items(1000, Some((100, 102_400)), 64 * 1024, 512), 64);
        assert_eq!(next_batch_items(3, Some((100, 102_400)), 64 * 1024, 512), 3);
    }

    /// Snapshot of one shard's logical contents in docid order, for proving
    /// two index runs produced identical docs, order, flags, graphs and tombstones.
    type ShardSnapshot = (u64, Vec<u32>, Vec<(String, BlobId, Lang, u32, Vec<u8>, u16, Option<indexio_types::FileGraph>)>);

    fn shard_snapshots(data_dir: &Path) -> Vec<ShardSnapshot> {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        let mut out = Vec::new();
        for shard in set.all_shards() {
            let tomb: Vec<u32> = shard.tombstones().iter().collect();
            let mut docs = Vec::new();
            for docid in 0..shard.doc_count() as u32 {
                let dm = shard.doc(docid).unwrap();
                docs.push((
                    dm.path,
                    dm.blob,
                    dm.lang,
                    dm.raw_len,
                    shard.content(docid).unwrap(),
                    shard.doc_flags(docid),
                    shard.file_graph(docid),
                ));
            }
            out.push((shard.doc_count(), tomb, docs));
        }
        out
    }

    #[test]
    fn parallel_blob_reads_and_extraction_match_sequential_order_and_bytes() {
        let mut files_owned: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..120u32 {
            let rel = format!("src/mod_{i:03}/f_{:03}.{}", (120 - i) % 120, if i % 3 == 0 { "rs" } else if i % 3 == 1 { "py" } else { "md" });
            let body = match i % 3 {
                0 => format!("// file {i}\npub fn item_{i}(x: u32) -> u32 {{ x + {i} }}\n").repeat(1 + (i as usize % 40)),
                1 => format!("# file {i}\ndef item_{i}(x):\n    return x + {i}\n").repeat(1 + (i as usize % 35)),
                _ => format!("# doc {i}\n\nsome prose words and notes {i}\n").repeat(1 + (i as usize % 30)),
            };
            files_owned.push((rel, body.into_bytes()));
        }
        files_owned.push(("bin.py".into(), b"def f():\x00 pass\n".to_vec()));
        files_owned.push(("image.rs.unknownext".into(), b"pub fn hidden() {}\n".to_vec()));
        files_owned.push(("node_modules/skip.rs".into(), b"pub fn skipped() {}\n".to_vec()));
        let refs: Vec<(&str, &[u8])> = files_owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo = make_repo(&refs);

        let gix_repo = gix::open(repo.path()).unwrap();
        let (_, tree_id) = head(&gix_repo).unwrap();
        let tree = tree_files(&gix_repo, tree_id).unwrap();
        assert!(tree.windows(2).all(|w| w[0].path < w[1].path));
        assert!(!tree.iter().any(|f| f.path.starts_with("node_modules/")));

        let mut seq = Vec::new();
        for f in &tree {
            seq.push((f.path.clone(), read_blob(&gix_repo, f.oid).unwrap()));
        }
        let r1 = read_blobs_with_threads(&gix_repo, tree.clone(), 1).unwrap();
        let r8 = read_blobs_with_threads(&gix_repo, tree.clone(), 8).unwrap();
        assert_eq!(r1, seq, "sequential threads=1 read differs");
        assert_eq!(r8, seq, "parallel threads=8 read order/bytes differ");

        let data1 = tempfile::tempdir().unwrap();
        let data8 = tempfile::tempdir().unwrap();
        let cas1 = open_cas(data1.path());
        let cas8 = open_cas(data8.path());
        let cold1 = extract_docs_with_threads(r1.clone(), &cas1, 1);
        let cold8 = extract_docs_with_threads(r8.clone(), &cas8, 8);
        assert_eq!(cold1.len(), cold8.len());
        assert!(cold8.iter().all(|d| !d.cas_hit));
        for (a, b) in cold1.iter().zip(cold8.iter()) {
            assert_eq!((&a.meta.path, a.meta.blob, a.meta.lang, a.meta.raw_len), (&b.meta.path, b.meta.blob, b.meta.lang, b.meta.raw_len));
            assert_eq!(a.content, b.content);
            assert_eq!(bincode::serialize(&a.art).unwrap(), bincode::serialize(&b.art).unwrap(), "artifact mismatch for {}", a.meta.path);
        }

        // Warm pass on the populated CAS: all hits, identical artifacts and order.
        let warm = extract_docs(r8, &cas8);
        assert_eq!(warm.len(), cold8.len());
        assert!(warm.iter().all(|d| d.cas_hit));
        for (a, b) in cold8.iter().zip(warm.iter()) {
            assert_eq!(a.meta.path, b.meta.path);
            assert_eq!(bincode::serialize(&a.art).unwrap(), bincode::serialize(&b.art).unwrap());
        }
    }

    #[test]
    fn parallel_read_error_order_and_failed_stream_cleanup() {
        let mut owned: Vec<(String, Vec<u8>)> = (0..40u32)
            .map(|i| (format!("file_{i:02}.rs"), format!("pub fn f_{i}() {{}}\n").into_bytes()))
            .collect();
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &[u8])> = owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);
        let git_dir = gix::open(repo_dir.path()).unwrap().git_dir().to_path_buf();

        // Remove loose objects for two paths; sorted path order must win the error.
        let (first_missing, second_missing) = {
            let r = gix::open(repo_dir.path()).unwrap();
            let (_, tid) = head(&r).unwrap();
            let tf = tree_files(&r, tid).unwrap();
            assert_eq!(tf[5].path, "file_05.rs");
            assert_eq!(tf[30].path, "file_30.rs");
            let p5 = tf[5].oid.to_string();
            let p30 = tf[30].oid.to_string();
            let objects = git_dir.join("objects");
            (objects.join(&p5[..2]).join(&p5[2..]), objects.join(&p30[..2]).join(&p30[2..]))
        };
        assert!(fs::remove_file(&first_missing).is_ok(), "loose object 05 missing: {}", first_missing.display());
        assert!(fs::remove_file(&second_missing).is_ok(), "loose object 30 missing: {}", second_missing.display());

        let fresh_repo = gix::open(repo_dir.path()).unwrap();
        let (_, tid) = head(&fresh_repo).unwrap();
        let tf = tree_files(&fresh_repo, tid).unwrap();
        let err_seq = read_blobs_with_threads(&fresh_repo, tf.clone(), 1).unwrap_err();
        let err_par = read_blobs_with_threads(&fresh_repo, tf.clone(), 8).unwrap_err();
        let chain_seq: Vec<String> = err_seq.chain().map(|c| c.to_string()).collect();
        let chain_par: Vec<String> = err_par.chain().map(|c| c.to_string()).collect();
        assert_eq!(chain_par, chain_seq, "parallel read error must equal sequential first error");
        assert_eq!(chain_par.first().map(String::as_str), Some("reading blob file_05.rs"), "{chain_par:?}");

        // Mid-stream failure: ShardWriter temp file is cleaned, no visible shard remains.
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let one = extract_docs(vec![("ok.rs".to_string(), b"fn ok() {}\n".to_vec())], &cas);
        let batches: Vec<anyhow::Result<Vec<PreparedDoc>>> =
            vec![Ok(one), Err(anyhow!("simulated batch read failure"))];
        let err = write_batches(&data.path().join("shards"), "r", batches.into_iter()).unwrap_err();
        assert!(err.to_string().contains("simulated batch read failure"));
        assert!(shard_files(data.path()).is_empty(), "failed stream left a shard");
        if let Ok(rd) = fs::read_dir(data.path().join("shards")) {
            let leftovers: Vec<_> = rd.flatten().collect();
            assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
        }

        // Zero extracted docs across batches: no shard and no temp file at all.
        let summary = write_batches(&data.path().join("shards"), "r", vec![Ok(Vec::new()), Ok(Vec::new())].into_iter()).unwrap();
        assert_eq!(summary.docs_added, 0);
        assert!(shard_files(data.path()).is_empty());
    }

    #[test]
    fn batched_streaming_outputs_match_unbatched_pipeline() {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..90u32 {
            let src = match i % 3 {
                0 => format!("pub fn fn_{i}(v: usize) -> usize {{ helper(v + {i}) }}\nfn helper(x: usize) -> usize {{ x * 2 }}\n").repeat(1 + (i as usize % 9)),
                1 => format!("def py_{i}(v):\n    return v + {i}\n\n").repeat(1 + (i as usize % 7)),
                _ => format!("# Title {i}\n\nsection prose with words {i}\n\n").repeat(1 + (i as usize % 12)),
            };
            let ext = match i % 3 { 0 => "rs", 1 => "py", _ => "md" };
            owned.push((format!("dir{}/item_{i:03}.{ext}", i % 5), src.into_bytes()));
        }
        owned.push(("oversize.txt".into(), vec![b'a'; 300 * 1024])); // over text cap -> skipped
        owned.push(("blob.py".into(), b"def b():\x00\n".to_vec())); // binary -> skipped
        owned.push(("target/gen.rs".into(), b"pub fn target_fn() {}\n".to_vec())); // skipped dir
        let refs: Vec<(&str, &[u8])> = owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);

        // Legacy unbatched pipeline: sequential read_all-style loop + fixed 2 threads + write_shard.
        let ref_data = tempfile::tempdir().unwrap();
        let ref_cas = open_cas(ref_data.path());
        let gr = gix::open(repo_dir.path()).unwrap();
        let (_, tid) = head(&gr).unwrap();
        let tree = tree_files(&gr, tid).unwrap();
        let mut contents = Vec::new();
        for f in &tree {
            contents.push((f.path.clone(), read_blob(&gr, f.oid).unwrap()));
        }
        let ref_docs = extract_docs_with_threads(contents, &ref_cas, 2);
        let ref_bytes: u64 = ref_docs.iter().map(|d| d.content.len() as u64).sum();
        fs::create_dir_all(ref_data.path().join("shards")).unwrap();
        write_shard(&ref_data.path().join("shards"), "r1", &ref_docs).unwrap();

        // New streaming pipeline with an 8 KiB batch target to force many batches
        // (mean size is floored at 256 B, so each batch after the first has <= 32 items).
        let bat_data = tempfile::tempdir().unwrap();
        let bat_cas = open_cas(bat_data.path());
        let gr2 = gix::open(repo_dir.path()).unwrap();
        let batch_count = std::cell::Cell::new(0usize);
        let batches = git_batches(&gr2, tree, &bat_cas, 8 * 1024).inspect(|b| {
            if b.is_ok() {
                batch_count.set(batch_count.get() + 1);
            }
        });
        let summary = write_batches(&bat_data.path().join("shards"), "r1", batches).unwrap();
        assert!(batch_count.get() >= 3, "expected many batches, got {}", batch_count.get());
        assert_eq!(summary.docs_added, ref_docs.len() as u64);
        assert_eq!(summary.cas_hits, 0);
        assert_eq!(summary.bytes_indexed, ref_bytes);
        assert_eq!(
            summary.changed_paths,
            ref_docs.iter().map(|d| d.meta.path.clone()).collect::<Vec<_>>()
        );
        assert_eq!(shard_files(ref_data.path()).len(), 1);
        assert_eq!(shard_files(bat_data.path()).len(), 1);
        assert_eq!(
            shard_snapshots(bat_data.path()),
            shard_snapshots(ref_data.path()),
            "batched shard doc order/content/flags/graphs differ from unbatched"
        );

        // Plain folder end-to-end via index_dir vs legacy reference on the same tree.
        let plain = tempfile::tempdir().unwrap();
        write_files(
            plain.path(),
            &[
                ("src/a.rs", MAIN_RS),
                ("src/b.py", UTIL_PY),
                ("notes/Q3_ReportDraft.pdf", b"%PDF-1.4 broken"),
                ("docs/guide.md", b"# Guide\n\ntext\n"),
                ("node_modules/skip.js", b"const X = 1;\n"),
            ],
        );
        let pdata_ref = tempfile::tempdir().unwrap();
        let pcas_ref = open_cas(pdata_ref.path());
        let plain_contents: Vec<(String, Vec<u8>)> = walk_plain_tree_skipping(plain.path(), &[])
            .unwrap()
            .into_iter()
            .filter_map(|rel| plain_bytes(plain.path(), &rel, false).map(|c| (rel, c)))
            .collect();
        let plain_ref_docs = extract_docs_with_threads(plain_contents, &pcas_ref, 2);
        fs::create_dir_all(pdata_ref.path().join("shards")).unwrap();
        write_shard(&pdata_ref.path().join("shards"), "p1", &plain_ref_docs).unwrap();

        let pdata = tempfile::tempdir().unwrap();
        let pcas = open_cas(pdata.path());
        let r = index_dir(plain.path(), "p1", pdata.path(), &pcas).unwrap();
        assert_eq!(r.docs_added, plain_ref_docs.len() as u64);
        assert_eq!(r.cas_hits, 0);
        assert_eq!(r.cas_misses, r.docs_added);
        assert_eq!(shard_snapshots(pdata.path()), shard_snapshots(pdata_ref.path()));
        assert!(shard_snapshots(pdata.path())[0].2.iter().any(|d| d.0 == "notes/Q3_ReportDraft.pdf"));
    }

    #[test]
    fn streaming_deltas_noops_and_tiny_edits_preserve_reports_and_shards() {
        let mut owned: Vec<(String, Vec<u8>)> = (0..60u32)
            .map(|i| (format!("src/f_{i:02}.rs"), format!("pub fn f_{i}(x: i32) -> i32 {{ x + {i} }}\n").into_bytes()))
            .collect();
        owned.push(("README.md".into(), b"# project\n\nreadme body\n".to_vec()));
        let refs: Vec<(&str, &[u8])> = owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());

        let r0 = index_repo(repo_dir.path(), "r1", data.path(), &cas).unwrap();
        assert_eq!(r0.docs_added, 61);
        assert_eq!(shard_files(data.path()).len(), 1);

        // No-op HEAD delta: zero changes, unchanged count, no extra shard or temp files.
        let noop = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!((noop.docs_added, noop.docs_deleted, noop.docs_unchanged), (0, 0, 61), "{noop:?}");
        assert!(noop.changed_paths.is_empty());
        assert_eq!(shard_files(data.path()).len(), 1);

        // Tiny single-file edit.
        write_files(repo_dir.path(), &[("src/f_07.rs", b"pub fn f_7(x: i32) -> i32 { x + 999 }\n// EDITED_TINY_TOKEN\n")]);
        commit_all(repo_dir.path(), "tiny");
        let one = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!((one.docs_added, one.docs_deleted, one.docs_unchanged), (1, 1, 60), "{one:?}");
        assert_eq!(one.changed_paths, vec!["src/f_07.rs".to_string()]);
        assert_eq!(shard_files(data.path()).len(), 2);
        assert!(content_contains(data.path(), "r1", b"EDITED_TINY_TOKEN"));

        // Multi-file delta touching many files across subdirectories.
        let mut more = Vec::new();
        for i in 60..100u32 {
            more.push((format!("src/new_{i:03}.rs"), format!("pub fn new_{i}() -> usize {{ {i} }}\n").into_bytes()));
        }
        let more_refs: Vec<(&str, &[u8])> = more.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        write_files(repo_dir.path(), &more_refs);
        commit_all(repo_dir.path(), "many");
        let many = reindex_repo("r1", data.path(), &cas).unwrap();
        assert_eq!((many.docs_added, many.docs_deleted, many.docs_unchanged), (40, 0, 61), "{many:?}");
        assert_eq!(many.changed_paths.len(), 40);
        assert_eq!(shard_files(data.path()).len(), 3);
        assert_eq!(visible_paths(data.path(), "r1").len(), 101);

        // Worktree no-op and tiny worktree edit keep CAS/state semantics.
        let wt_noop = reindex_worktree("r1", data.path(), &cas).unwrap();
        assert_eq!((wt_noop.docs_added, wt_noop.docs_deleted), (0, 0), "{wt_noop:?}");
        assert_eq!(shard_files(data.path()).len(), 3);
    }

    /// Synthetic cold-index comparison: legacy sequential `read_all` + fixed
    /// 2-thread `extract_docs` + `write_shard` vs streaming `index_repo`.
    /// Run with:
    /// `cargo test -p indexio-ingest cold_index_benchmark --release -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark: run with --release --ignored --nocapture"]
    fn cold_index_benchmark() {
        const N_FILES: usize = 4000;
        let mut files = Vec::with_capacity(N_FILES);
        for i in 0..N_FILES {
            let mut src = format!("//! module {i}\nuse std::fmt;\n\n");
            for f in 0..8 {
                src.push_str(&format!(
                    "pub fn module_{i}_fn_{f}(x: usize) -> usize {{ helper_{i}(x + {f}) }}\n"
                ));
            }
            for f in 0..8 {
                src.push_str(&format!(
                    "fn helper_{i}_{f}(x: usize) -> usize {{ x.wrapping_mul({}) }}\n",
                    f + 3
                ));
            }
            src.push_str("// padding comment to give each module realistic body mass\n".repeat(12).as_str());
            files.push((format!("src/m_{i:04}.rs"), src.into_bytes()));
        }
        let refs: Vec<(&str, &[u8])> = files.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);
        let total_bytes: u64 = files.iter().map(|(_, b)| b.len() as u64).sum();
        println!("synthetic cold corpus: {N_FILES} files, {:.2} MiB, hw={:?}", total_bytes as f64 / (1u64 << 20) as f64, std::thread::available_parallelism());

        // Legacy: sequential blob read + fixed 2-thread extraction + write_shard.
        let t_legacy = Instant::now();
        let legacy_data = tempfile::tempdir().unwrap();
        let legacy_cas = open_cas(legacy_data.path());
        let t0 = Instant::now();
        let gr = gix::open(repo_dir.path()).unwrap();
        let (_, tid) = head(&gr).unwrap();
        let tree = tree_files(&gr, tid).unwrap();
        let t_list = t0.elapsed();
        let mut contents = Vec::new();
        for f in &tree {
            contents.push((f.path.clone(), read_blob(&gr, f.oid).unwrap()));
        }
        let t_read = t0.elapsed() - t_list;
        let docs = extract_docs_with_threads(contents, &legacy_cas, 2);
        let t_extract = t0.elapsed() - t_list - t_read;
        fs::create_dir_all(legacy_data.path().join("shards")).unwrap();
        write_shard(&legacy_data.path().join("shards"), "cold", &docs).unwrap();
        let legacy_total = t_legacy.elapsed();

        // New streaming `index_repo` (auto threads, env unset).
        std::env::remove_var(INGEST_THREADS_ENV);
        let auto_data = tempfile::tempdir().unwrap();
        let auto_cas = open_cas(auto_data.path());
        let t_auto = Instant::now();
        let r_auto = index_repo(repo_dir.path(), "cold", auto_data.path(), &auto_cas).unwrap();
        let auto_elapsed = t_auto.elapsed();

        assert_eq!(r_auto.docs_added, N_FILES as u64);
        assert_eq!(r_auto.docs_added, docs.len() as u64);
        assert_eq!(shard_snapshots(auto_data.path()), shard_snapshots(legacy_data.path()));
        drop(auto_cas);

        let mb = total_bytes as f64 / (1024.0 * 1024.0);
        println!("legacy (seq read, 2 extract threads): {:.3}s ({:.1} MiB/s) [list {:.3}s, read {:.3}s, extract {:.3}s]",
            legacy_total.as_secs_f64(), mb / legacy_total.as_secs_f64(), t_list.as_secs_f64(), t_read.as_secs_f64(), t_extract.as_secs_f64());
        println!("streaming auto (threads={}): {:.3}s ({:.1} MiB/s), speedup {:.2}x",
            adaptive_threads(N_FILES, total_bytes as usize), auto_elapsed.as_secs_f64(), mb / auto_elapsed.as_secs_f64(), legacy_total.as_secs_f64() / auto_elapsed.as_secs_f64());

        for override_threads in [2usize, 16] {
            std::env::set_var(INGEST_THREADS_ENV, override_threads.to_string());
            let ov_data = tempfile::tempdir().unwrap();
            let ov_cas = open_cas(ov_data.path());
            let t_ov = Instant::now();
            let r_ov = index_repo(repo_dir.path(), "cold", ov_data.path(), &ov_cas).unwrap();
            let ov_elapsed = t_ov.elapsed();
            std::env::remove_var(INGEST_THREADS_ENV);
            assert_eq!(r_ov.docs_added, r_auto.docs_added);
            assert_eq!(shard_snapshots(ov_data.path()), shard_snapshots(legacy_data.path()));
            println!("streaming override={override_threads}: {:.3}s ({:.1} MiB/s), speedup {:.2}x",
                ov_elapsed.as_secs_f64(), mb / ov_elapsed.as_secs_f64(), legacy_total.as_secs_f64() / ov_elapsed.as_secs_f64());
        }
    }

    // -----------------------------------------------------------------------
    // Streaming unscoped worktree/plain delta equivalence helpers & tests
    // -----------------------------------------------------------------------

    fn copy_dir_contents(src: &Path, dst: &Path) {
        if !src.exists() {
            return;
        }
        fs::create_dir_all(dst).unwrap();
        for e in fs::read_dir(src).unwrap() {
            let e = e.unwrap();
            let ft = e.file_type().unwrap();
            if ft.is_dir() {
                copy_dir_contents(&e.path(), &dst.join(e.file_name()));
            } else if ft.is_file() {
                fs::copy(e.path(), dst.join(e.file_name())).unwrap();
            }
        }
    }

    /// Copy index state (shards, repo states, stat cache and CAS entries, not
    /// `.lock` files) into a fresh data dir for isolated side-by-side passes.
    fn clone_data_state(src_data: &Path, repo_name: &str) -> tempfile::TempDir {
        let dst = tempfile::tempdir().unwrap();
        copy_dir_contents(&src_data.join("shards"), &dst.path().join("shards"));
        copy_dir_contents(&src_data.join("cas"), &dst.path().join("cas"));
        fs::create_dir_all(dst.path().join("repos")).unwrap();
        let src_repos = src_data.join("repos");
        for e in fs::read_dir(src_repos).unwrap().flatten() {
            let name = e.file_name();
            let name_str = name.to_string_lossy().into_owned();
            if name_str.ends_with(".lock") {
                continue;
            }
            if e.path().is_file() {
                fs::copy(e.path(), dst.path().join("repos").join(&name)).unwrap();
            }
        }
        copy_dir_contents(&src_data.join("wtcache"), &dst.path().join("wtcache"));
        let _ = repo_name;
        dst
    }

    /// Legacy sequential unscoped worktree/plain pass over `delta_by_content`
    /// (which still runs the original `delta_by_content_in` algorithm), with
    /// optional `WorktreeCache` load/save exactly like `reindex_worktree_cached`.
    fn legacy_wt_pass(
        name: &str,
        data_dir: &Path,
        cas: &Cas,
        mut cache: Option<&mut WorktreeCache>,
        load_disk_cache: bool,
    ) -> anyhow::Result<IndexReport> {
        if load_disk_cache {
            if let Some(c) = cache.as_deref_mut() {
                c.load_once(data_dir, name);
            }
        }
        let r = (|| {
            let state = load_state(data_dir, name)
                .map_err(|e| anyhow!("repo '{name}' is not registered: {e}"))?;
            let current = if state.is_plain() {
                let skip = plain_skips(data_dir, &state.path, &state.name, &state.skip);
                let candidates = scan_plain_candidates(&state.path, &skip, state.pdf_text, &state.within, cache.as_deref())?;
                legacy_wt_files_from_scan(&state.path, candidates, Some(state.pdf_text), cache.as_deref_mut())
            } else {
                read_worktree(&state.path, cache.as_deref_mut())?
            };
            let next = RepoState {
                indexed_at: iso_now(),
                worktree: if state.is_plain() { state.worktree } else { true },
                ..state.clone()
            };
            let commit = if state.is_plain() { String::new() } else { "worktree".to_string() };
            delta_by_content(&state, next, data_dir, cas, current, commit)
        })();
        if load_disk_cache {
            if let (Ok(_), Some(c)) = (&r, cache) {
                c.save_if_dirty(data_dir, name);
            }
        }
        r
    }

    type CanonDoc = (String, BlobId, Lang, u32, Vec<u8>, u16, Option<indexio_types::FileGraph>);

    /// Canonical shard snapshot insensitive to shard ULID filenames and
    /// created-second ties, but exact about shard grouping, per-shard docid
    /// order, doc metadata/flags/graphs and tombstone bitmaps.
    fn canonical_shards(data_dir: &Path) -> std::collections::BTreeMap<Vec<String>, (Vec<String>, Vec<u32>, Vec<CanonDoc>)> {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        let mut map = std::collections::BTreeMap::new();
        for shard in set.all_shards() {
            let mut paths_docid = Vec::new();
            let mut docs = Vec::new();
            for docid in 0..shard.doc_count() as u32 {
                let dm = shard.doc(docid).unwrap();
                paths_docid.push(dm.path.clone());
                docs.push((dm.path, dm.blob, dm.lang, dm.raw_len, shard.content(docid).unwrap(), shard.doc_flags(docid), shard.file_graph(docid)));
            }
            let mut key = paths_docid.clone();
            key.sort();
            key.push(format!("\0len={}", docs.len()));
            map.insert(key, (paths_docid, shard.tombstones().iter().collect(), docs));
        }
        map
    }

    fn assert_reports_eq(a: &IndexReport, b: &IndexReport) {
        assert_eq!(
            (a.repo.as_str(), a.commit.as_str(), a.docs_added, a.docs_deleted, a.docs_unchanged, a.cas_hits, a.cas_misses, a.bytes_indexed),
            (b.repo.as_str(), b.commit.as_str(), b.docs_added, b.docs_deleted, b.docs_unchanged, b.cas_hits, b.cas_misses, b.bytes_indexed),
            "report mismatch:\n{a:?}\n{b:?}"
        );
        assert_eq!(a.changed_paths, b.changed_paths, "changed_paths mismatch");
    }

    fn assert_repo_states_eq(a_dir: &Path, b_dir: &Path, repo: &str) {
        let mut a = load_repo_state(a_dir, repo);
        let mut b = load_repo_state(b_dir, repo);
        a.indexed_at = String::new();
        b.indexed_at = String::new();
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&b).unwrap(),
            "RepoState mismatch"
        );
    }

    fn assert_data_dirs_equiv(a_dir: &Path, b_dir: &Path, repo: &str) {
        assert_eq!(shard_files(a_dir).len(), shard_files(b_dir).len(), "shard file counts differ");
        assert_eq!(canonical_shards(a_dir), canonical_shards(b_dir), "shard snapshots differ");
        assert_eq!(visible_paths(a_dir, repo), visible_paths(b_dir, repo), "visible paths differ");
        assert_repo_states_eq(a_dir, b_dir, repo);
        for dir in [a_dir, b_dir] {
            if let Ok(rd) = fs::read_dir(dir.join("shards")) {
                assert!(rd.flatten().all(|e| e.path().extension().and_then(|x| x.to_str()) != Some("tmp")), "leftover .tmp shard");
            }
        }
    }

    fn assert_loaded_caches_eq(a_dir: &Path, b_dir: &Path, repo: &str) {
        let a = WorktreeCache::load(a_dir, repo);
        let b = WorktreeCache::load(b_dir, repo);
        assert_eq!(a.files, b.files, "loaded WorktreeCache maps differ");
        assert_eq!(a.dirty, b.dirty);
    }

    fn dir_file_bytes(dir: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        let mut out = std::collections::BTreeMap::new();
        if !dir.exists() {
            return out;
        }
        for e in fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            if e.path().is_file() {
                out.insert(e.path().strip_prefix(dir).unwrap().to_path_buf(), fs::read(e.path()).unwrap());
            }
        }
        out
    }

    #[test]
    fn worktree_batches_match_legacy_cold_warm_multi_batch_and_crlf() {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..180u32 {
            let ext = if i % 4 == 0 { "py" } else if i % 4 == 1 { "md" } else { "rs" };
            let body = match i % 4 {
                0 => format!("def func_{i}(x):\n    return x + {i}\n").repeat(4),
                1 => format!("# Heading {i}\n\nprose body for document {i}\n").repeat(4),
                _ => format!("pub fn rust_fn_{i}(x: u32) -> u32 {{ x + {i} }}\n").repeat(6),
            };
            owned.push((format!("src/d{}/m_{i:03}.{ext}", i % 6), body.into_bytes()));
        }
        owned.push(("crlf_same.py".into(), b"def crlf_fn():\n    return 'lf token'\n".to_vec()));
        owned.push(("crlf_edit.py".into(), b"def crlf_edit():\n    return 'before token'\n".to_vec()));
        owned.push(("to_binary.rs".into(), b"pub fn was_text() {}\n".to_vec()));
        owned.push(("deleted_0.rs".into(), b"pub fn gone_zero() {}\n".to_vec()));
        owned.push(("deleted_1.py".into(), b"def gone_one():\n    pass\n".to_vec()));
        owned.push((".gitignore".into(), b"ignored.py\nnode_modules/\n".to_vec()));
        let refs: Vec<(&str, &[u8])> = owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);

        let base_data = tempfile::tempdir().unwrap();
        let base_cas = open_cas(base_data.path());
        index_repo(repo_dir.path(), "r1", base_data.path(), &base_cas).unwrap();
        // Warm worktree pass populates disk WorktreeCache and marks worktree state.
        reindex_worktree("r1", base_data.path(), &base_cas).unwrap();

        // Mutations: pure CRLF rewrite (no content change after LF), CRLF edit
        // with new token, binary turn (extract skipped but path planned/changed),
        // deletions, ignored file, untracked additions, mtime-only touch.
        fs::write(repo_dir.path().join("crlf_same.py"), b"def crlf_fn():\r\n    return 'lf token'\r\n").unwrap();
        fs::write(repo_dir.path().join("crlf_edit.py"), b"def crlf_edit():\r\n    return 'after CRLF_TOKEN_99'\r\n").unwrap();
        fs::write(repo_dir.path().join("to_binary.rs"), b"pub fn was_text() {}\x00\n").unwrap();
        fs::remove_file(repo_dir.path().join("deleted_0.rs")).unwrap();
        fs::remove_file(repo_dir.path().join("deleted_1.py")).unwrap();
        fs::write(repo_dir.path().join("ignored.py"), b"IGNORED_SECRET_TOKEN = 1\n").unwrap();
        write_files(repo_dir.path(), &[
            ("fresh/new_a.rs", b"pub fn fresh_a() -> usize { 101 }\n"),
            ("fresh/new_b.py", b"def fresh_b():\n    return 'fresh_b_token'\n"),
            ("fresh/big.md", b"# big doc\n\nwords in big doc\n"),
        ]);
        for i in 0..40u32 {
            let p = repo_dir.path().join(format!("src/d{}/m_{i:03}.rs", i % 6));
            if let Ok(mut src) = fs::read(&p) {
                src.extend_from_slice(format!("\n// batch edit {i}\n").as_bytes());
                fs::write(&p, src).unwrap();
            }
        }
        // mtime-only touch on an unchanged file
        let touched = repo_dir.path().join("src/d0/m_000.py");
        if let Ok(f) = fs::OpenOptions::new().write(true).open(&touched) {
            let _ = f.set_modified(SystemTime::now() + Duration::from_secs(60));
        }

        let ref_data = clone_data_state(base_data.path(), "r1");
        let new_data = clone_data_state(base_data.path(), "r1");
        let pub_data = clone_data_state(base_data.path(), "r1");
        let cas_ref = open_cas(ref_data.path());
        let cas_new = open_cas(new_data.path());
        let cas_pub = open_cas(pub_data.path());

        // Legacy sequential pass on ref_data.
        let mut cache_ref = WorktreeCache::default();
        let legacy_r = legacy_wt_pass("r1", ref_data.path(), &cas_ref, Some(&mut cache_ref), true).unwrap();

        // New batched pass with tiny 4 KiB batch target to force many batches.
        let mut cache_new = WorktreeCache::default();
        let new_r = reindex_worktree_cached_with_target("r1", new_data.path(), &cas_new, Some(&mut cache_new), 4 * 1024).unwrap();
        assert_reports_eq(&new_r, &legacy_r);
        assert!(new_r.docs_added > 0, "expected changed/new docs indexed: {new_r:?}");
        // Verify binary turn planned path is reported even though not indexed.
        assert!(new_r.changed_paths.contains(&"to_binary.rs".to_string()));
        assert!(new_r.changed_paths.contains(&"crlf_edit.py".to_string()));
        assert!(!new_r.changed_paths.contains(&"crlf_same.py".to_string()));
        assert!(!new_r.changed_paths.contains(&"ignored.py".to_string()));
        assert!(!content_contains(new_data.path(), "r1", b"IGNORED_SECRET_TOKEN"));
        assert!(content_contains(new_data.path(), "r1", b"CRLF_TOKEN_99"));
        assert!(!content_contains(new_data.path(), "r1", b"\r\n"));
        assert_data_dirs_equiv(ref_data.path(), new_data.path(), "r1");
        assert_eq!(cache_ref.files, cache_new.files, "in-memory WorktreeCache differs");
        assert_eq!(cache_ref.dirty, cache_new.dirty);
        assert_loaded_caches_eq(ref_data.path(), new_data.path(), "r1");

        // Also exercise public default-target entry points on a third clone.
        let mut cache_pub = WorktreeCache::default();
        let pub_r = reindex_worktree_cached("r1", pub_data.path(), &cas_pub, Some(&mut cache_pub)).unwrap();
        assert_reports_eq(&pub_r, &legacy_r);
        assert_data_dirs_equiv(ref_data.path(), pub_data.path(), "r1");

        // Warm no-op pass carrying the same caches: stat-only cache hits.
        let noop_ref = legacy_wt_pass("r1", ref_data.path(), &cas_ref, Some(&mut cache_ref), true).unwrap();
        let noop_new = reindex_worktree_cached("r1", new_data.path(), &cas_new, Some(&mut cache_new)).unwrap();
        assert_reports_eq(&noop_new, &noop_ref);
        assert_eq!((noop_new.docs_added, noop_new.docs_deleted), (0, 0));
        assert!(!cache_new.dirty, "clean no-op should not dirty cache");
        assert_data_dirs_equiv(ref_data.path(), new_data.path(), "r1");
        assert_loaded_caches_eq(ref_data.path(), new_data.path(), "r1");
    }

    #[test]
    fn worktree_batches_stale_generation_missing_doc_and_repo_lock_order() {
        let repo_dir = make_repo(&[
            ("src/a.rs", b"pub fn a() -> i32 { 1 }\n"),
            ("src/b.rs", b"pub fn b() -> i32 { 2 }\n"),
            ("src/gone.rs", b"pub fn gone() -> i32 { 3 }\n"),
            ("py/c.py", b"def c():\n    return 1\n"),
            ("notes.md", b"# notes\n\nprose unchanged\n"),
        ]);
        let base_data = tempfile::tempdir().unwrap();
        let base_cas = open_cas(base_data.path());
        index_repo(repo_dir.path(), "r1", base_data.path(), &base_cas).unwrap();
        reindex_worktree("r1", base_data.path(), &base_cas).unwrap(); // warm disk cache

        // Age extraction generation on disk so cached stamps still match.
        let mut st = load_repo_state(base_data.path(), "r1");
        st.extract_gen = 1;
        save_state(base_data.path(), &st).unwrap();

        // Tombstone src/gone.rs directly in shards while leaving its cache entry intact.
        {
            let mut set = ShardSet::open_dir(&base_data.path().join("shards")).unwrap();
            let (si, docid) = set.locate("r1", "src/gone.rs").unwrap();
            set.delete_docs(si, &[docid]).unwrap();
        }
        // Edit one stale code file (uncached after mtime change) and leave another stale code file cached.
        write_files(repo_dir.path(), &[("src/a.rs", b"pub fn a() -> i32 { 101 }\n// STALE_EDIT_TOKEN\n")]);

        let ref_data = clone_data_state(base_data.path(), "r1");
        let new_data = clone_data_state(base_data.path(), "r1");
        let cas_ref = open_cas(ref_data.path());
        let cas_new = open_cas(new_data.path());
        let mut cache_ref = WorktreeCache::default();
        let mut cache_new = WorktreeCache::default();

        let legacy_r = legacy_wt_pass("r1", ref_data.path(), &cas_ref, Some(&mut cache_ref), true).unwrap();
        let new_r = reindex_worktree_cached_with_target("r1", new_data.path(), &cas_new, Some(&mut cache_new), 1024).unwrap();
        assert_reports_eq(&new_r, &legacy_r);
        assert!(content_contains(new_data.path(), "r1", b"STALE_EDIT_TOKEN"));
        assert!(visible_paths(new_data.path(), "r1").contains(&"src/gone.rs".to_string()), "missing doc backfilled from cache stamp path");
        assert_eq!(load_repo_state(new_data.path(), "r1").extract_gen, indexio_symbols::GENERATION);
        assert_data_dirs_equiv(ref_data.path(), new_data.path(), "r1");
        assert_eq!(cache_ref.files, cache_new.files);

        // RepoLock contention: pass must wait for the holder and then index the edit.
        write_files(repo_dir.path(), &[("src/b.rs", b"pub fn b() -> i32 { 202 }\n// AFTER_LOCK_TOKEN\n")]);
        let holder_data = new_data.path().to_path_buf();
        let held = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let held_flag = std::sync::Arc::clone(&held);
        let handle = std::thread::spawn(move || {
            let _l = RepoLock::acquire(&holder_data, "r1", Duration::from_millis(500)).expect("test lock");
            held_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(200));
        });
        while !held.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let after_lock = reindex_worktree_cached("r1", new_data.path(), &cas_new, None).unwrap();
        handle.join().unwrap();
        assert_eq!((after_lock.docs_added, after_lock.docs_deleted), (1, 1), "pass must run after lock release, not skip: {after_lock:?}");
        assert!(content_contains(new_data.path(), "r1", b"AFTER_LOCK_TOKEN"));
        assert!(!new_data.path().join("repos/r1.lock").exists(), "repo lock released");
    }

    #[test]
    fn plain_batches_delta_match_legacy_with_skips_within_and_purge() {
        for within in [Vec::<String>::new(), vec!["memory".to_string()]] {
            let plain = tempfile::tempdir().unwrap();
            write_files(plain.path(), &[
                ("a/memory/one.md", b"# one\n\nmemory note one\n"),
                ("a/memory/two.md", b"# two\n\nmemory note two\n"),
                ("a/other/skip.md", b"# skip\n\noutside within\n"),
                ("b/memory/three.py", b"def three():\n    return 3\n"),
                ("pdf/doc.pdf", b"%PDF-1.4 broken not a pdf"),
                ("node_modules/mod.py", b"def nm():\n    pass\n"),
                ("prod.env", b"API_KEY=sk-secret-purge\n"),
                ("nested_checkout/.git", b"gitdir: elsewhere\n"),
                ("nested_checkout/code.py", b"def nested():\n    pass\n"),
            ]);
            fs::write(plain.path().join("notes.zzz"), b"ZZZ_CONTENT = 1\n").unwrap();
            fs::write(plain.path().join("big.csv"), vec![b'a'; 260 * 1024]).unwrap(); // over text cap -> name-only

            let base_data = tempfile::tempdir().unwrap();
            let base_cas = open_cas(base_data.path());
            if within.is_empty() {
                index_dir_skipping(plain.path(), "p1", base_data.path(), &base_cas, Vec::new(), false).unwrap();
            } else {
                index_dir_within(plain.path(), "p1", base_data.path(), &base_cas, within.clone()).unwrap();
            }
            // Inject legacy unknown-type and secret docs that the purge/keep rules must handle.
            let mut extra = extract_docs(
                vec![("tmp_a.py".to_string(), b"ZZZ = 1\n".to_vec()), ("tmp_b.py".to_string(), b"API = 1\n".to_vec())],
                &base_cas,
            );
            extra[0].meta.path = "notes.zzz".to_string();
            extra[1].meta.path = "prod.env".to_string();
            write_shard(&base_data.path().join("shards"), "p1", &extra).unwrap();

            // Mutate inside and outside `within`, delete files, change a name-only file's size.
            write_files(plain.path(), &[
                ("a/memory/one.md", b"# one edited\n\nMEMORY_EDIT_TOKEN\n"),
                ("a/memory/new_note.md", b"# new note\n\ninside within\n"),
                ("b/memory/four.rs", b"pub fn four() {}\n"),
                ("a/other/new_outside.md", b"# outside new\n"),
            ]);
            fs::write(plain.path().join("big.csv"), vec![b'b'; 270 * 1024]).unwrap();
            fs::remove_file(plain.path().join("a/memory/two.md")).unwrap();
            fs::remove_file(plain.path().join("notes.zzz")).unwrap(); // deleted unknown doc -> tombstoned

            let ref_data = clone_data_state(base_data.path(), "p1");
            let new_data = clone_data_state(base_data.path(), "p1");
            let ref_def = clone_data_state(base_data.path(), "p1");
            let new_def = clone_data_state(base_data.path(), "p1");
            let cas_ref = open_cas(ref_data.path());
            let cas_new = open_cas(new_data.path());

            // Legacy with cache (like reindex_worktree on plain folder).
            let mut cache_ref = WorktreeCache::default();
            let legacy_r = legacy_wt_pass("p1", ref_data.path(), &cas_ref, Some(&mut cache_ref), true).unwrap();
            let mut cache_new = WorktreeCache::default();
            let new_r = reindex_worktree_cached_with_target("p1", new_data.path(), &cas_new, Some(&mut cache_new), 600).unwrap();
            assert_reports_eq(&new_r, &legacy_r);
            assert!(content_contains(new_data.path(), "p1", b"MEMORY_EDIT_TOKEN") || !within.is_empty() && visible_paths(new_data.path(), "p1").iter().any(|p| p == "a/memory/one.md"));
            assert!(!content_contains(new_data.path(), "p1", b"sk-secret-purge"));
            assert_data_dirs_equiv(ref_data.path(), new_data.path(), "p1");
            assert_eq!(cache_new.files, cache_ref.files);

            // Second pass (no further file changes): no-op, shard count unchanged.
            let noop_ref = legacy_wt_pass("p1", ref_data.path(), &cas_ref, Some(&mut cache_ref), true).unwrap();
            let noop_new = reindex_worktree_cached("p1", new_data.path(), &cas_new, Some(&mut cache_new)).unwrap();
            assert_reports_eq(&noop_new, &noop_ref);
            assert_eq!((noop_new.docs_added, noop_new.docs_deleted), (0, 0));
            assert_data_dirs_equiv(ref_data.path(), new_data.path(), "p1");

            // `reindex_repo` plain branch (cache = None) equivalence on fresh clones.
            let cas_def_r = open_cas(ref_def.path());
            let cas_def_n = open_cas(new_def.path());
            let legacy_none = legacy_wt_pass("p1", ref_def.path(), &cas_def_r, None, false).unwrap();
            let state_def = load_state(new_def.path(), "p1").unwrap();
            let new_none = reindex_dir(&state_def, new_def.path(), &cas_def_n, None).unwrap();
            assert_reports_eq(&new_none, &legacy_none);
            assert_data_dirs_equiv(ref_def.path(), new_def.path(), "p1");
            let after_second = reindex_dir(&state_def, new_def.path(), &cas_def_n, None).unwrap();
            assert_eq!((after_second.docs_added, after_second.docs_deleted), (0, 0));
            assert_eq!(shard_files(new_def.path()).len(), shard_files(ref_def.path()).len());
        }
    }

    #[test]
    fn worktree_and_plain_failure_cleanup_and_cache_safety_match_legacy() {
        let repo_dir = make_repo(&[("src/a.rs", b"pub fn a() {}\n"), ("src/b.py", b"def b():\n    pass\n")]);
        let base_data = tempfile::tempdir().unwrap();
        let base_cas = open_cas(base_data.path());
        index_repo(repo_dir.path(), "r1", base_data.path(), &base_cas).unwrap();
        reindex_worktree("r1", base_data.path(), &base_cas).unwrap();
        write_files(repo_dir.path(), &[("src/a.rs", b"pub fn a() { /* FAIL_EDIT */ }\n"), ("src/new.py", b"NEW_FAIL = 1\n")]);

        // Case A: corrupt shard header -> ShardSet::open_dir fails before any write.
        let ref_a = clone_data_state(base_data.path(), "r1");
        let new_a = clone_data_state(base_data.path(), "r1");
        for d in [ref_a.path(), new_a.path()] {
            let f = shard_files(d).into_iter().next().unwrap();
            let mut bytes = fs::read(&f).unwrap();
            bytes[0] = b'X';
            fs::write(&f, &bytes).unwrap();
        }
        let cas_ra = open_cas(ref_a.path());
        let cas_na = open_cas(new_a.path());
        let before_shards_a = dir_file_bytes(&ref_a.path().join("shards"));
        assert!(legacy_wt_pass("r1", ref_a.path(), &cas_ra, Some(&mut WorktreeCache::default()), true).is_err());
        assert!(reindex_worktree_cached("r1", new_a.path(), &cas_na, Some(&mut WorktreeCache::default())).is_err());
        assert_eq!(dir_file_bytes(&ref_a.path().join("shards")), before_shards_a, "shards untouched on open failure");
        assert_eq!(dir_file_bytes(&ref_a.path().join("shards")), dir_file_bytes(&new_a.path().join("shards")));
        assert_repo_states_eq(ref_a.path(), new_a.path(), "r1");
        assert_loaded_caches_eq(ref_a.path(), new_a.path(), "r1");

        // Case B: save_state fails (pre-created non-empty tmp dir at `.r1.json.tmp`)
        // after shard write and tombstones -> both pipelines leave the same state.
        let ref_b = clone_data_state(base_data.path(), "r1");
        let new_b = clone_data_state(base_data.path(), "r1");
        for d in [ref_b.path(), new_b.path()] {
            let block = d.join("repos/.r1.json.tmp");
            fs::create_dir_all(&block).unwrap();
            fs::write(block.join("blocker"), b"not empty").unwrap();
        }
        let cas_rb = open_cas(ref_b.path());
        let cas_nb = open_cas(new_b.path());
        let err_ref = legacy_wt_pass("r1", ref_b.path(), &cas_rb, Some(&mut WorktreeCache::default()), true).unwrap_err();
        let err_new = reindex_worktree_cached("r1", new_b.path(), &cas_nb, Some(&mut WorktreeCache::default())).unwrap_err();
        assert_eq!(err_ref.to_string(), err_new.to_string(), "same save_state error");
        assert_data_dirs_equiv(ref_b.path(), new_b.path(), "r1");
        // Shard written and old version superseded (newest-wins) even though state save failed:
        assert!(content_contains(new_b.path(), "r1", b"FAIL_EDIT"));
        assert_loaded_caches_eq(ref_b.path(), new_b.path(), "r1");
        assert!(shard_files(new_b.path()).iter().all(|p| p.extension().unwrap() != "tmp"));
    }

    #[test]
    fn scoped_refresh_remains_direct_and_preserves_scoped_staleness() {
        let repo_dir = make_repo(&[("a.py", b"def a():\n    return 1\n"), ("b.py", b"def b():\n    return 2\n")]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        index_repo(repo_dir.path(), "r1", data.path(), &cas).unwrap();
        let mut cache = WorktreeCache::default();
        reindex_worktree_cached("r1", data.path(), &cas, Some(&mut cache)).unwrap();
        let mut st = load_repo_state(data.path(), "r1");
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();
        let shards_before = shard_files(data.path()).len();

        // Scoped pass on b.py reindexes b.py only, leaves a.py stale and extract_gen at 1.
        write_files(repo_dir.path(), &[("b.py", b"def b():\n    return 'SCOPED_ONLY_B'\n")]);
        let mut paths = HashSet::new();
        paths.insert("b.py".to_string());
        let r = reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &paths).unwrap().unwrap();
        assert_eq!((r.docs_added, r.docs_deleted), (1, 1), "{r:?}");
        assert_eq!(r.changed_paths, vec!["b.py".to_string()]);
        assert_eq!(load_repo_state(data.path(), "r1").extract_gen, 1);
        assert_eq!(shard_files(data.path()).len(), shards_before + 1);
        let a_blob_before = cache.files.get("b.py").map(|(_, _, b)| *b);
        assert!(a_blob_before.is_some());

        // Scoped no-op without new disk content touches nothing.
        let r2 = reindex_worktree_paths("r1", data.path(), &cas, &mut cache, &paths).unwrap().unwrap();
        assert_eq!((r2.docs_added, r2.docs_deleted), (0, 0));
        assert_eq!(shard_files(data.path()).len(), shards_before + 1);
    }

    #[test]
    fn visible_docs_for_repo_integration_helper_matches_legacy_lookups() {
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let r1 = make_repo(&[("src/lib.rs", b"pub fn repo_a_fn() {}\n"), ("shared.py", b"X = 1\n")]);
        let r2 = make_repo(&[("src/lib.rs", b"pub fn repo_b_fn() {}\n"), ("other.py", b"Y = 2\n")]);
        index_repo(r1.path(), "repo_a", data.path(), &cas).unwrap();
        index_repo(r2.path(), "repo_b", data.path(), &cas).unwrap();
        // Add a second delta shard for repo_b with overlapping path names across repos.
        write_files(r2.path(), &[("src/lib.rs", b"pub fn repo_b_fn_v2() {}\n")]);
        commit_all(r2.path(), "v2");
        reindex_repo("repo_b", data.path(), &cas).unwrap();

        let set = ShardSet::open_dir(&data.path().join("shards")).unwrap();
        for repo in ["repo_a", "repo_b"] {
            let legacy: Vec<_> = set
                .visible_docs()
                .into_iter()
                .filter(|(si, _, dm)| repo_name(&set, *si, dm.repo_id) == repo)
                .map(|(si, d, dm)| (si, d, dm.path.clone(), dm.blob))
                .collect();
            let got: Vec<_> = visible_docs_for_repo(&set, repo, None)
                .into_iter()
                .map(|(si, d, dm)| (si, d, dm.path.clone(), dm.blob))
                .collect();
            assert_eq!(got, legacy, "all-live per-repo lookup must match legacy order and docs for {repo}");
        }
        let mut paths = HashSet::new();
        paths.insert("src/lib.rs".to_string());
        paths.insert("missing.rs".to_string());
        let got = visible_docs_for_repo(&set, "repo_b", Some(&paths));
        let direct = set.visible_at("repo_b", &paths);
        assert_eq!(got.len(), 1);
        assert_eq!(
            got.iter().map(|(si, d, dm)| (*si, *d, dm.path.clone(), dm.blob)).collect::<Vec<_>>(),
            direct.iter().map(|(si, d, dm)| (*si, *d, dm.path.clone(), dm.blob)).collect::<Vec<_>>()
        );
        // Path that exists only in repo_a is never leaked from repo_b.
        let mut a_only = HashSet::new();
        a_only.insert("shared.py".to_string());
        assert!(visible_docs_for_repo(&set, "repo_b", Some(&a_only)).is_empty());
        assert_eq!(visible_docs_for_repo(&set, "no_such_repo", None).len(), 0);
    }

    /// Measures peak ingest-side content bytes and timing of legacy unscoped
    /// worktree delta (`Vec<WtFile>` + `to_index`) vs streaming batches.
    /// `cargo test -p indexio-ingest worktree_streaming_memory_benchmark --release -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark: run with --release --ignored --nocapture"]
    fn worktree_streaming_memory_benchmark() {
        const N_FILES: usize = 4000;
        let mut files = Vec::with_capacity(N_FILES);
        for i in 0..N_FILES {
            let mut src = format!("// module {i}\n");
            for f in 0..60 {
                src.push_str(&format!("pub fn m{i}_f{f}(x: u64) -> u64 {{ x.wrapping_add({}) }}\n", i + f));
            }
            files.push((format!("src/m_{i:04}.rs"), src.into_bytes()));
        }
        let refs: Vec<(&str, &[u8])> = files.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
        let repo_dir = make_repo(&refs);
        let raw_total: usize = files.iter().map(|(_, b)| b.len()).sum();

        let base_data = tempfile::tempdir().unwrap();
        let base_cas = open_cas(base_data.path());
        index_repo(repo_dir.path(), "wt", base_data.path(), &base_cas).unwrap();

        // Modify every file so all uncached contents are changed (worst case for to_index).
        for (rel, bytes) in &files {
            let mut b = bytes.clone();
            b.extend_from_slice(b"// edit\n");
            fs::write(repo_dir.path().join(rel), b).unwrap();
        }

        // Exact peak of remaining current + accumulated to_index content bytes.
        let current = read_worktree(&repo_dir.path(), None).unwrap();
        let current_content_bytes: usize = current.iter().map(|f| f.content.as_ref().map_or(0, Vec::len)).sum();
        let mut per_file: Vec<(usize, usize)> = Vec::with_capacity(current.len());
        for f in &current {
            let c = f.content.as_ref().unwrap();
            let nc_len = prepare_delta_content(c.clone(), None, false).map_or(0, |v| v.len());
            per_file.push((c.len(), nc_len));
        }
        drop(current);
        let mut cum_raw = 0usize;
        let mut cum_idx = 0usize;
        let mut legacy_peak_live = current_content_bytes;
        for (raw_len, idx_len) in per_file {
            cum_raw += raw_len;
            cum_idx += idx_len;
            legacy_peak_live = legacy_peak_live.max(current_content_bytes - cum_raw + cum_idx);
        }

        // Legacy pass (sequential read + Vec<WtFile> + to_index + delta_by_content).
        let legacy_data = clone_data_state(base_data.path(), "wt");
        let legacy_cas = open_cas(legacy_data.path());
        let t_legacy = Instant::now();
        let r_legacy = legacy_wt_pass("wt", legacy_data.path(), &legacy_cas, None, false).unwrap();
        let legacy_elapsed = t_legacy.elapsed();

        // New streaming pass (public default 8 MiB batch target).
        let stream_data = clone_data_state(base_data.path(), "wt");
        let stream_cas = open_cas(stream_data.path());
        let t_stream = Instant::now();
        let r_stream = reindex_worktree_cached("wt", stream_data.path(), &stream_cas, None).unwrap();
        let stream_elapsed = t_stream.elapsed();
        let peak_default = TEST_PEAK_BATCH_DOC_BYTES.load(std::sync::atomic::Ordering::Relaxed);

        // Small-target run to demonstrate the cap is configurable internally.
        let small_data = clone_data_state(base_data.path(), "wt");
        let small_cas = open_cas(small_data.path());
        let t_small = Instant::now();
        let r_small = reindex_worktree_cached_with_target("wt", small_data.path(), &small_cas, None, 1 << 20).unwrap();
        let small_elapsed = t_small.elapsed();
        let peak_small = TEST_PEAK_BATCH_DOC_BYTES.load(std::sync::atomic::Ordering::Relaxed);

        assert_eq!((r_stream.docs_added, r_stream.docs_deleted), (r_legacy.docs_added, r_legacy.docs_deleted));
        assert_eq!(r_small.docs_added, r_legacy.docs_added);
        assert_eq!(r_legacy.docs_added, N_FILES as u64);
        let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
        println!("worktree worst-case pass (all {N_FILES} files modified, uncached cache=None): raw {:.2} MiB", mb(raw_total));
        println!("legacy current Vec<WtFile> content bytes: {:.2} MiB; legacy peak (current remaining + to_index): {:.2} MiB",
            mb(current_content_bytes), mb(legacy_peak_live));
        println!("streaming peak PreparedDoc batch content bytes: {:.2} MiB (8 MiB target) / {:.2} MiB (1 MiB target); ratio vs legacy peak: {:.1}x / {:.1}x smaller",
            mb(peak_default), mb(peak_small), legacy_peak_live as f64 / peak_default.max(1) as f64, legacy_peak_live as f64 / peak_small.max(1) as f64);
        println!("wall time (build profile dependent, shared machine): legacy {:.3}s, streaming(default) {:.3}s, streaming(1MiB) {:.3}s",
            legacy_elapsed.as_secs_f64(), stream_elapsed.as_secs_f64(), small_elapsed.as_secs_f64());
        assert!(peak_default <= (8 << 20) + 64 * 1024, "8 MiB target budget respected");
        assert!(peak_small <= (1 << 20) + 64 * 1024, "1 MiB target budget respected");
        assert!(peak_default < current_content_bytes, "peak live docs smaller than whole-corpus contents");
        assert!(peak_small < peak_default, "smaller target -> smaller peak");
    }

    fn reset_prev_docs_counters() {
        VISIBLE_FOR_REPO_CALLS.with(|c| c.set(0));
        REPO_NAME_CALLS.with(|c| c.set(0));
    }

    fn repo_visible_sorted(data_dir: &Path, repo: &str) -> Vec<(String, BlobId, Vec<u8>)> {
        let set = ShardSet::open_dir(&data_dir.join("shards")).unwrap();
        let mut v: Vec<(String, BlobId, Vec<u8>)> = set
            .visible_docs()
            .into_iter()
            .filter(|(si, _, dm)| repo_name(&set, *si, dm.repo_id) == repo)
            .map(|(si, id, dm)| (dm.path.clone(), dm.blob, set.content(si, id).unwrap()))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    #[test]
    fn multi_repo_prev_docs_instrumented_isolation_full_scoped_backfill_noop() {
        use std::sync::atomic::Ordering;
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let mut repo_dirs = Vec::new();
        for r in 0..5u32 {
            let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
            for f in 0..8u32 {
                owned.push((format!("src/f_{f}.rs"), format!("pub fn r{r}_fn_{f}() -> u32 {{ {r} * 10 + {f} }}\n").into_bytes()));
            }
            owned.push(("src/lib.rs".into(), format!("pub fn shared_lib_{r}() {{}}\n").into_bytes()));
            owned.push(("common.py".into(), format!("def common_{r}():\n    return {r}\n").into_bytes()));
            owned.push(("README.md".into(), format!("# repo {r} readme\n").into_bytes()));
            let refs: Vec<(&str, &[u8])> = owned.iter().map(|(p, b)| (p.as_str(), b.as_slice())).collect();
            let repo_dir = make_repo(&refs);
            index_repo(repo_dir.path(), &format!("r{r}"), data.path(), &cas).unwrap();
            repo_dirs.push(repo_dir);
        }
        // Second HEAD delta on r2 so r2 spans two shards with superseded versions.
        write_files(repo_dirs[2].path(), &[("src/lib.rs", b"pub fn shared_lib_2_v2() {}\n"), ("committed.py", b"COMMITTED_R2 = 1\n")]);
        commit_all(repo_dirs[2].path(), "r2 second");
        reindex_repo("r2", data.path(), &cas).unwrap();

        // Inject a secret doc owned by r4 that r2/r3 passes must never purge.
        let mut secret = extract_docs(vec![("tmp_secret.py".into(), b"KEY = 1\n".to_vec())], &cas);
        secret[0].meta.path = "prod.env".into();
        write_shard(&data.path().join("shards"), "r4", &secret).unwrap();

        let mut others_expected: std::collections::BTreeMap<String, Vec<(String, BlobId, Vec<u8>)>> =
            ["r0", "r1", "r3", "r4"].iter().map(|o| (o.to_string(), repo_visible_sorted(data.path(), o))).collect();
        assert!(others_expected["r4"].iter().any(|(p, _, _)| p == "prod.env"));
        reset_rn_calls();
        fn check_others(data_dir: &Path, expected: &std::collections::BTreeMap<String, Vec<(String, BlobId, Vec<u8>)>>) {
            for (o, exp) in expected {
                assert_eq!(&repo_visible_sorted(data_dir, o), exp, "other repo {o} docs changed");
            }
            reset_rn_calls();
        }

        // 1. Unscoped worktree pass on r2 (delta_by_wt_batches -> visible_docs_for_repo None).
        write_files(repo_dirs[2].path(), &[
            ("src/lib.rs", b"pub fn shared_lib_2_wt() { /* WT_ONLY_R2 */ }\n"),
            ("wt_new.py", b"def wt_new():\n    return 'wt_new_r2'\n"),
        ]);
        fs::remove_file(repo_dirs[2].path().join("common.py")).unwrap();
        let mut cache = WorktreeCache::default();
        reset_prev_docs_counters();
        let r_wt = reindex_worktree_cached("r2", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!((r_wt.docs_added, r_wt.docs_deleted), (2, 2), "{r_wt:?}");
        assert_eq!(r_wt.changed_paths, vec!["common.py".to_string(), "src/lib.rs".to_string(), "wt_new.py".to_string()]);
        assert_eq!(vfr_calls(), 1);
        assert_eq!(rn_calls(), 0);
        check_others(data.path(), &others_expected);

        // 2. Scoped pass on r2 (delta_by_content_in -> visible_docs_for_repo with Some(scope)).
        write_files(repo_dirs[2].path(), &[
            ("README.md", b"# repo 2 readme edited SCOPED_README_TOKEN\n"),
            ("wt_new.py", b"def wt_new():\n    return 'NOT_INDEXED_UNSCOPED_YET'\n"),
        ]);
        let mut scope = HashSet::new();
        scope.insert("README.md".to_string());
        reset_prev_docs_counters();
        let r_scoped = reindex_worktree_paths("r2", data.path(), &cas, &mut cache, &scope).unwrap().unwrap();
        assert_eq!((r_scoped.docs_added, r_scoped.docs_deleted), (1, 1), "{r_scoped:?}");
        assert_eq!(r_scoped.changed_paths, vec!["README.md".to_string()]);
        assert_eq!(vfr_calls(), 1, "scoped pass uses visible_docs_for_repo");
        assert_eq!(rn_calls(), 0);
        assert!(content_contains(data.path(), "r2", b"SCOPED_README_TOKEN"));
        assert!(!content_contains(data.path(), "r2", b"NOT_INDEXED_UNSCOPED_YET"));
        assert_eq!(load_repo_state(data.path(), "r2").extract_gen, indexio_symbols::GENERATION);
        check_others(data.path(), &others_expected);

        // 3. Stale-generation backfill and then no-op on r2.
        let mut st = load_repo_state(data.path(), "r2");
        st.extract_gen = 1;
        save_state(data.path(), &st).unwrap();
        reset_prev_docs_counters();
        let r_back = reindex_worktree_cached("r2", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!(vfr_calls(), 1);
        assert_eq!(rn_calls(), 0);
        assert!(r_back.docs_added >= 9, "code docs backfilled: {r_back:?}");
        assert_eq!(load_repo_state(data.path(), "r2").extract_gen, indexio_symbols::GENERATION);
        check_others(data.path(), &others_expected);

        let shards_before_noop = shard_files(data.path()).len();
        reset_prev_docs_counters();
        let r_noop = reindex_worktree_cached("r2", data.path(), &cas, Some(&mut cache)).unwrap();
        assert_eq!((r_noop.docs_added, r_noop.docs_deleted), (0, 0));
        assert_eq!(shard_files(data.path()).len(), shards_before_noop);
        assert_eq!(rn_calls(), 0);
        check_others(data.path(), &others_expected);

        // 4. HEAD tree-diff delta on r3 (worktree=false -> reindex_repo prev_docs block).
        write_files(repo_dirs[3].path(), &[("src/lib.rs", b"pub fn shared_lib_3_head() { /* HEAD_R3 */ }\n")]);
        fs::remove_file(repo_dirs[3].path().join("common.py")).unwrap();
        commit_all(repo_dirs[3].path(), "r3 head delta");
        reset_prev_docs_counters();
        let r_head = reindex_repo("r3", data.path(), &cas).unwrap();
        assert_eq!((r_head.docs_added, r_head.docs_deleted), (1, 2), "{r_head:?}");
        assert_eq!(vfr_calls(), 1);
        assert_eq!(rn_calls(), 0);
        assert!(content_contains(data.path(), "r3", b"HEAD_R3"));
        assert!(!visible_paths(data.path(), "r3").contains(&"common.py".to_string()));
        reset_rn_calls();
        others_expected.insert("r3".to_string(), repo_visible_sorted(data.path(), "r3"));
        check_others(data.path(), &others_expected);

        // 5. Worktree-derived r2 reconciled by reindex_repo (worktree branch -> delta_by_content_in).
        commit_all(repo_dirs[2].path(), "r2 commit worktree edits");
        write_files(repo_dirs[2].path(), &[("src/lib.rs", b"pub fn only_in_worktree() {}\n// UNCOMMITTED_WT_TOKEN\n")]);
        reset_prev_docs_counters();
        let r_rec = reindex_repo("r2", data.path(), &cas).unwrap();
        assert_eq!(r_rec.commit, head_hex(repo_dirs[2].path()));
        assert_eq!(vfr_calls(), 1);
        assert_eq!(rn_calls(), 0);
        assert!(!load_repo_state(data.path(), "r2").worktree, "reconciled back to HEAD");
        assert!(content_contains(data.path(), "r2", b"NOT_INDEXED_UNSCOPED_YET"), "committed worktree edit now indexed");
        assert!(!content_contains(data.path(), "r2", b"UNCOMMITTED_WT_TOKEN"), "post-commit worktree-only edit reconciled away");
        check_others(data.path(), &others_expected);
    }

    #[test]
    fn visible_docs_for_repo_on_layered_and_shared_base_overlays() {
        // Build base and upper layers with multi-repo shards, tombstones, hidden and ACL rules.
        let root = tempfile::tempdir().unwrap();
        let base_dir = root.path().join("base_shards");
        let upper_dir = root.path().join("upper_shards");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&upper_dir).unwrap();
        let cas = Cas::open(&root.path().join("cas")).unwrap();

        let write_layer = |dir: &Path, spec: &[(&str, Vec<(&str, &[u8])>)]| {
            let mut w = ShardWriter::new(dir).unwrap();
            let repos: Vec<String> = spec.iter().map(|(r, _)| r.to_string()).collect();
            for (ri, (_, files)) in spec.iter().enumerate() {
                for (path, content) in files {
                    let mut docs = extract_docs(vec![(path.to_string(), content.to_vec())], &cas);
                    for mut d in docs.drain(..) {
                        d.meta.repo_id = ri as u32;
                        d.meta.path = path.to_string();
                        w.add_doc_with_graph(&d.meta, &d.content, &d.art, true).unwrap();
                    }
                }
            }
            w.finish(&repos).unwrap();
        };

        write_layer(&base_dir, &[
            ("repo_a", vec![
                ("a.rs", b"pub fn a_base() {}\n"),
                ("gone.rs", b"pub fn gone_base() {}\n"),
                ("common.rs", b"pub fn common_a() {}\n"),
                ("hidden.rs", b"pub fn hidden_a() {}\n"),
            ]),
            ("repo_b", vec![
                ("common.rs", b"pub fn common_b() {}\n"),
                ("b.rs", b"pub fn b_base() {}\n"),
            ]),
        ]);
        // Tombstone gone.rs in base before overlaying.
        {
            let mut s = ShardSet::open_dir(&base_dir).unwrap();
            let (si, docid) = s.locate("repo_a", "gone.rs").unwrap();
            s.delete_docs(si, &[docid]).unwrap();
        }
        write_layer(&upper_dir, &[
            ("repo_a", vec![
                ("a.rs", b"pub fn a_upper_version() {}\n"),
                ("extra_upper.rs", b"pub fn extra_upper() {}\n"),
            ]),
            ("repo_b", vec![
                ("b.rs", b"pub fn b_upper_version() {}\n"),
            ]),
        ]);

        let mk_view = || indexio_index::Visibility {
            hidden: HashSet::from([("repo_a".to_string(), "hidden.rs".to_string())]),
            allow: Some(std::sync::Arc::new(|r: &str| r != "repo_blocked")),
        };

        let legacy_filter = |set: &ShardSet, repo: &str, paths: Option<&HashSet<String>>| {
            set.visible_docs()
                .into_iter()
                .filter(|(si, _, dm)| {
                    let r = repo_name(set, *si, dm.repo_id);
                    r == repo && paths.is_none_or(|p| p.contains(&dm.path))
                })
                .map(|(si, d, dm)| (si, d, dm.path, dm.blob))
                .collect::<Vec<_>>()
        };

        // open_layers view.
        let layered = ShardSet::open_layers(&[upper_dir.clone(), base_dir.clone()], mk_view()).unwrap();
        for repo in ["repo_a", "repo_b"] {
            let got: Vec<_> = visible_docs_for_repo(&layered, repo, None).into_iter().map(|(si, d, dm)| (si, d, dm.path, dm.blob)).collect();
            assert_eq!(got, legacy_filter(&layered, repo, None), "layered None for {repo}");
            let mut paths = HashSet::from(["a.rs".to_string(), "gone.rs".to_string(), "common.rs".to_string(), "hidden.rs".to_string()]);
            paths.insert("missing.rs".to_string());
            let got_s: Vec<_> = visible_docs_for_repo(&layered, repo, Some(&paths)).into_iter().map(|(si, d, dm)| (si, d, dm.path, dm.blob)).collect();
            assert_eq!(got_s, legacy_filter(&layered, repo, Some(&paths)), "layered Some for {repo}");
        }
        // hidden.rs hidden, a.rs upper wins, gone.rs tombstoned -> 3 live docs for repo_a.
        assert_eq!(visible_docs_for_repo(&layered, "repo_a", None).len(), 3);

        // Shared-base open_over view with ACL blocking repo_b.
        let base_set = std::sync::Arc::new(ShardSet::open_dir(&base_dir).unwrap());
        let mut acl_view = mk_view();
        acl_view.allow = Some(std::sync::Arc::new(|r: &str| r == "repo_a"));
        let over = ShardSet::open_over(&[upper_dir], base_set, acl_view).unwrap();
        for repo in ["repo_a", "repo_b"] {
            let got: Vec<_> = visible_docs_for_repo(&over, repo, None).into_iter().map(|(si, d, dm)| (si, d, dm.path, dm.blob)).collect();
            assert_eq!(got, legacy_filter(&over, repo, None), "open_over None for {repo}");
        }
        assert!(visible_docs_for_repo(&over, "repo_b", None).is_empty(), "ACL hidden repo has no live docs");
        assert!(visible_docs_for_repo(&over, "repo_b", Some(&HashSet::from(["b.rs".to_string()]))).is_empty());
    }

    /// Benchmarks the exact `prev_docs` + `prev_blob` planning block replaced by
    /// `visible_docs_for_repo` vs the legacy whole-view filter on a multi-repo
    /// ShardSet. `cargo test -p indexio-ingest multi_repo_prev_docs_planning_bench -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn multi_repo_prev_docs_planning_bench() {
        let root = tempfile::tempdir().unwrap();
        let shards_dir = root.path().join("shards");
        fs::create_dir_all(&shards_dir).unwrap();
        let cas = Cas::open(&root.path().join("cas")).unwrap();

        const REPOS: usize = 20;
        const PER_REPO: usize = 300;
        let target = "repo_07";
        for r in 0..REPOS {
            let mut files = Vec::new();
            for f in 0..PER_REPO {
                files.push((format!("src/f_{f:04}.rs"), format!("pub fn r{r}_fn_{f}(x: u32) -> u32 {{ x + {r} + {f} }}\n").into_bytes()));
            }
            let mut docs = extract_docs(files, &cas);
            let mut w = ShardWriter::new(&shards_dir).unwrap();
            for d in &mut docs {
                w.add_doc_with_graph(&d.meta, &d.content, &d.art, true).unwrap();
            }
            w.finish(&[format!("repo_{r:02}")]).unwrap();
        }
        // Extra delta shard for target with superseded versions (two shards carry target).
        {
            let mut files = Vec::new();
            for f in 0..120 {
                files.push((format!("src/f_{f:04}.rs"), format!("pub fn r7_new_fn_{f}() -> u32 {{ {f} + 999 }}\n").into_bytes()));
            }
            let docs = extract_docs(files, &cas);
            write_shard(&shards_dir, target, &docs).unwrap();
        }

        type PlanKey = (usize, u32, BlobId);
        let legacy_plan = |set: &ShardSet| -> (Duration, (usize, Vec<PlanKey>)) {
            let t = Instant::now();
            let prev_docs: Vec<(usize, u32, DocMeta)> = set
                .visible_docs()
                .into_iter()
                .filter(|(si, _, dm)| repo_name(&set, *si, dm.repo_id) == target)
                .collect();
            let prev_blob: HashMap<&str, BlobId> = prev_docs.iter().map(|(_, _, dm)| (dm.path.as_str(), dm.blob)).collect();
            let map_len = prev_blob.len();
            let dt = t.elapsed();
            assert_eq!(prev_docs.len(), map_len, "one prev_blob entry per prev_doc");
            (dt, (map_len, prev_docs.into_iter().map(|(si, d, dm)| (si, d, dm.blob)).collect()))
        };
        let new_plan = |set: &ShardSet| -> (Duration, (usize, Vec<PlanKey>)) {
            let t = Instant::now();
            let prev_docs: Vec<(usize, u32, DocMeta)> = visible_docs_for_repo(set, target, None);
            let prev_blob: HashMap<&str, BlobId> = prev_docs.iter().map(|(_, _, dm)| (dm.path.as_str(), dm.blob)).collect();
            let map_len = prev_blob.len();
            let dt = t.elapsed();
            (dt, (map_len, prev_docs.into_iter().map(|(si, d, dm)| (si, d, dm.blob)).collect()))
        };

        // Fresh ShardSet::open_dir per iteration (as ingest does), order-alternated pairs.
        let n = 40usize;
        let mut legacy_times = Vec::new();
        let mut new_times = Vec::new();
        for i in 0..n {
            if i % 2 == 0 {
                let s1 = ShardSet::open_dir(&shards_dir).unwrap();
                let l = legacy_plan(&s1);
                let s2 = ShardSet::open_dir(&shards_dir).unwrap();
                let nw = new_plan(&s2);
                assert_eq!(l.1, nw.1, "exact order and docs equality");
                assert_eq!(l.1.0, PER_REPO);
                legacy_times.push(l.0);
                new_times.push(nw.0);
            } else {
                let s1 = ShardSet::open_dir(&shards_dir).unwrap();
                let nw = new_plan(&s1);
                let s2 = ShardSet::open_dir(&shards_dir).unwrap();
                let l = legacy_plan(&s2);
                assert_eq!(l.1, nw.1);
                legacy_times.push(l.0);
                new_times.push(nw.0);
            }
        }

        // Paired lookups on a pre-opened set (warm caches, order-alternated).
        let set = ShardSet::open_dir(&shards_dir).unwrap();
        for _ in 0..3 {
            let _ = legacy_plan(&set);
            let _ = new_plan(&set);
        }
        let mut hot_legacy = Vec::new();
        let mut hot_new = Vec::new();
        for i in 0..60 {
            if i % 2 == 0 {
                hot_legacy.push(legacy_plan(&set).0);
                hot_new.push(new_plan(&set).0);
            } else {
                hot_new.push(new_plan(&set).0);
                hot_legacy.push(legacy_plan(&set).0);
            }
        }

        fn stats(mut v: Vec<Duration>) -> (f64, f64, f64) {
            v.sort_unstable_by(|a, b| a.cmp(b));
            let median = v[v.len() / 2].as_secs_f64() * 1e3;
            let mean = v.iter().map(|d| d.as_secs_f64()).sum::<f64>() / v.len() as f64 * 1e3;
            let min = v[0].as_secs_f64() * 1e3;
            (min, median, mean)
        }
        let (lmin, lmed, lmean) = stats(legacy_times);
        let (nmin, nmed, nmean) = stats(new_times);
        let (hlmin, hlmed, hlmean) = stats(hot_legacy);
        let (hnmin, hnmed, hnmean) = stats(hot_new);
        println!("multi-repo planning block (prev_docs + prev_blob): {REPOS} repos x {PER_REPO} docs = {} live docs, target repo = {PER_REPO} live docs", REPOS * PER_REPO);
        println!("fresh ShardSet per pass: legacy min/median/mean {:.3}/{:.3}/{:.3} ms; visible_for_repo {:.3}/{:.3}/{:.3} ms; speedup median {:.2}x, mean {:.2}x",
            lmin, lmed, lmean, nmin, nmed, nmean, lmed / nmed, lmean / nmean);
        println!("pre-opened hot ShardSet: legacy min/median/mean {:.3}/{:.3}/{:.3} ms; visible_for_repo {:.3}/{:.3}/{:.3} ms; speedup median {:.2}x, mean {:.2}x",
            hlmin, hlmed, hlmean, hnmin, hnmed, hnmean, hlmed / hnmed, hlmean / hnmean);

        // Decompose first-per-set lazy cache construction for visible_for_repo(None).
        let mut t_viscache = Vec::new();
        let mut t_keys_plus_lookup = Vec::new();
        for _ in 0..20 {
            let s = ShardSet::open_dir(&shards_dir).unwrap();
            let a = Instant::now();
            let _ = s.visible_docs(); // builds VisibleCache (and discards its Vec)
            t_viscache.push(a.elapsed());
            let b = Instant::now();
            let _ = s.visible_for_repo(target, None); // builds Keys (all repos' path maps) + clones repo docs
            t_keys_plus_lookup.push(b.elapsed());
        }
        let (_, vcmed, _) = stats(t_viscache);
        let (_, kmed, _) = stats(t_keys_plus_lookup);
        println!("first-call decomposition on fresh set (ms, median): VisibleCache build + clone-all {:.3} (vs legacy full lookup above); subsequent Keys build (all repos) + per-repo clone {:.3}",
            vcmed, kmed);
    }
    #[test]
    fn service_docs_attached_initial_delta_worktree_plain_and_team() {
        use indexio_service_graph::{FileServiceDoc, ServiceFact};

        fn assert_service_docs(data: &Path, repo: &str) -> usize {
            let set = ShardSet::open_dir(&data.join("shards")).unwrap();
            let mut count = 0;
            for (si, docid, dm) in set.visible_iter() {
                if repo_name(&set, si, dm.repo_id) != repo {
                    continue;
                }
                assert_eq!(
                    dm.blob,
                    BlobId::from_content(&set.content(si, docid).unwrap())
                );
                if let Some(bytes) = set.service_json(si, docid) {
                    let text = String::from_utf8(bytes.clone()).unwrap();
                    assert!(!text.contains("supersecretvalue123"), "config value leaked");
                    let doc = FileServiceDoc::from_bytes(&bytes).unwrap();
                    assert_eq!(doc.repo, repo);
                    assert_eq!(doc.path, dm.path);
                    assert_eq!(doc.content_id, dm.blob.hex());
                    assert!(doc.facts.iter().all(|f| match f {
                        ServiceFact::Config(c) => c.value.is_none(),
                        _ => true,
                    }));
                    count += 1;
                }
            }
            count
        }

        let git_root = make_repo(&[
            (
                "server.rs",
                b"fn app() { Router::new().route(\"/v1/users/{id}\", get(show)); }\n",
            ),
            (
                "client.py",
                b"import requests\nrequests.get('https://api.example.com/v1/users/1')\n",
            ),
            ("config.yaml", b"api:\n  token: supersecretvalue123\n"),
            ("plain.rs", b"fn untouched_only() -> u32 { 1 }\n"),
        ]);
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let initial = index_repo(git_root.path(), "svcgit", data.path(), &cas).unwrap();
        assert!(initial.docs_added >= 3, "{initial:?}");
        assert!(assert_service_docs(data.path(), "svcgit") >= 2);

        write_files(
            git_root.path(),
            &[(
                "server.rs",
                b"fn app() { Router::new().route(\"/v2/orders/{id}\", get(order)); }\n",
            )],
        );
        commit_all(git_root.path(), "routes-v2");
        let delta = reindex_repo("svcgit", data.path(), &cas).unwrap();
        assert_eq!(delta.docs_added, 1, "{delta:?}");
        assert!(assert_service_docs(data.path(), "svcgit") >= 2);

        write_files(
            git_root.path(),
            &[(
                "client.py",
                b"import requests\nrequests.post('https://api.example.com/v2/orders')\n",
            )],
        );
        let wt = reindex_worktree("svcgit", data.path(), &cas).unwrap();
        assert!(wt.docs_added >= 1, "{wt:?}");
        {
            let set = ShardSet::open_dir(&data.path().join("shards")).unwrap();
            let (si, id, dm) = set
                .visible_iter()
                .find(|(si, _, dm)| repo_name(&set, *si, dm.repo_id) == "svcgit" && dm.path == "client.py")
                .unwrap();
            let doc = FileServiceDoc::from_bytes(&set.service_json(si, id).unwrap()).unwrap();
            assert_eq!(doc.content_id, dm.blob.hex());
            assert!(doc.facts.iter().any(|f| matches!(
                f,
                ServiceFact::HttpRoute(h) if h.direction == indexio_service_graph::HttpDirection::Client && h.method == "POST"
            )));
        }

        let plain_root = tempfile::tempdir().unwrap();
        let plain_data = tempfile::tempdir().unwrap();
        let pcas = open_cas(plain_data.path());
        write_files(
            plain_root.path(),
            &[("srv.py", b"@app.get('/plain-a')\ndef a(): pass\n")],
        );
        let pr = index_dir(plain_root.path(), "plain-svc", plain_data.path(), &pcas).unwrap();
        assert_eq!(pr.docs_added, 1);
        assert_eq!(assert_service_docs(plain_data.path(), "plain-svc"), 1);
        write_files(
            plain_root.path(),
            &[("srv.py", b"@app.get('/plain-b')\ndef b(): pass\n")],
        );
        let pd = reindex_repo("plain-svc", plain_data.path(), &pcas).unwrap();
        assert_eq!(pd.docs_added, 1);
        assert_eq!(assert_service_docs(plain_data.path(), "plain-svc"), 1);

        let origin = tempfile::tempdir().unwrap();
        git(origin.path(), &["init", "-q"]);
        git(origin.path(), &["config", "user.email", "t@example.com"]);
        git(origin.path(), &["config", "user.name", "t"]);
        git(origin.path(), &["config", "commit.gpgsign", "false"]);
        write_files(
            origin.path(),
            &[("srv.py", b"@app.get('/base-team')\ndef t(): pass\n")],
        );
        commit_all(origin.path(), "base");
        let base = head_hex(origin.path());
        let team_data = tempfile::tempdir().unwrap();
        let tcas = open_cas(team_data.path());
        index_repo(origin.path(), "team-svc", team_data.path(), &tcas).unwrap();
        let dev_dir = team_data.path().join("dev-clone");
        git(
            team_data.path(),
            &[
                "clone",
                "-q",
                origin.path().to_str().unwrap(),
                dev_dir.to_str().unwrap(),
            ],
        );
        write_files(
            &dev_dir,
            &[("srv.py", b"@app.get('/team-overlay-route')\ndef t(): pass\n")],
        );
        let ix = dev_dir.join(".git/indexio-service-test-index");
        for args in [vec!["read-tree", &base], vec!["add", "-A"]] {
            let st = std::process::Command::new("git")
                .arg("-C")
                .arg(&dev_dir)
                .args(args)
                .env("GIT_INDEX_FILE", &ix)
                .status()
                .unwrap();
            assert!(st.success());
        }
        let patch = std::process::Command::new("git")
            .arg("-C")
            .arg(&dev_dir)
            .args(["diff", "--cached", "--binary", &base])
            .env("GIT_INDEX_FILE", &ix)
            .output()
            .unwrap();
        assert!(patch.status.success());
        team::apply_worktree_patch(
            team_data.path(),
            &tcas,
            "team-svc",
            "alice",
            &base,
            &patch.stdout,
        )
        .unwrap();
        let layer = team::user_layer(team_data.path(), "alice");
        let tset = ShardSet::open_dir(&layer.shards_dir.unwrap()).unwrap();
        let (si, id, tdm) = tset.visible_iter().next().expect("overlay doc visible");
        let tdoc = FileServiceDoc::from_bytes(&tset.service_json(si, id).unwrap()).unwrap();
        assert_eq!(tdoc.repo, "team-svc");
        assert_eq!(tdoc.content_id, tdm.blob.hex());
        assert!(tdoc.facts.iter().any(|f| matches!(
            f,
            ServiceFact::HttpRoute(h) if h.path == "/team-overlay-route"
        )));
    }

    #[test]
    fn service_doc_extraction_never_breaks_non_utf8_or_invalid_path_writes() {
        let bad_utf8 = [0xff, 0xfe, b'\0', b'a'];
        let m = DocMeta {
            blob: BlobId::from_content(&bad_utf8),
            repo_id: 0,
            path: "bad.py".into(),
            lang: Lang::Python,
            raw_len: bad_utf8.len() as u32,
        };
        assert!(service_doc_json_for("r", &m, &bad_utf8, true).is_none());

        let mut invalid_meta = m.clone();
        invalid_meta.path = "../escape.py".into();
        assert!(service_doc_json_for(
            "r",
            &invalid_meta,
            b"@app.get('/x')\ndef x(): pass\n",
            true,
        )
        .is_none());

        let shard_dir = tempfile::tempdir().unwrap();
        let mut writer = ShardWriter::new(shard_dir.path()).unwrap();
        let art = ExtractedArtifact::default();
        add_source_doc(&mut writer, "r", &m, &bad_utf8, &art, true).unwrap();
        let mut bad_path_doc = m.clone();
        bad_path_doc.path = "../escape.py".into();
        bad_path_doc.blob = BlobId::from_content(b"second");
        add_source_doc(&mut writer, "r", &bad_path_doc, b"second", &art, true).unwrap();
        writer.finish(&["r".to_string()]).unwrap();

        let set = ShardSet::open_dir(shard_dir.path()).unwrap();
        assert_eq!(
            set.visible_iter().count(),
            2,
            "each source written once, not double-added"
        );
        assert!(set.visible_iter().all(|(si, id, _)| !set.has_service(si, id)));
    }

    #[test]
    fn service_doc_storage_and_write_overhead_measured() {
        let warm_dir = tempfile::tempdir().unwrap();
        let warm_cas = Cas::open(&warm_dir.path().join("cas")).unwrap();
        let warm_docs = extract_docs(
            vec![("warm.rs".into(), b"fn app() { Router::new().route(\"/warm\", get(w)); }\n".to_vec())],
            &warm_cas,
        );
        for d in &warm_docs {
            let _ = service_doc_json_for("measure", &d.meta, &d.content, true);
        }

        let files: Vec<(String, Vec<u8>)> = (0..160)
            .map(|i| {
                (
                    format!("src/r{i}.rs"),
                    format!("fn app() {{ Router::new().route(\"/api/r{i}/{{id}}\", get(h)); }}\n").into_bytes(),
                )
            })
            .collect();
        let cas = Cas::open(&warm_dir.path().join("cas")).unwrap();
        let docs = extract_docs(files, &cas);

        let base_dir = tempfile::tempdir().unwrap();
        let sg_dir = tempfile::tempdir().unwrap();
        let base_ms;
        let sg_ms;
        {
            let t = Instant::now();
            let mut w = ShardWriter::new(base_dir.path()).unwrap();
            for d in &docs {
                add_source_doc(&mut w, "measure", &d.meta, &d.content, &d.art, false).unwrap();
            }
            w.finish(&["measure".to_string()]).unwrap();
            base_ms = t.elapsed().as_secs_f64() * 1000.0;
        }
        {
            let t = Instant::now();
            let mut w = ShardWriter::new(sg_dir.path()).unwrap();
            for d in &docs {
                add_source_doc(&mut w, "measure", &d.meta, &d.content, &d.art, true).unwrap();
            }
            w.finish(&["measure".to_string()]).unwrap();
            sg_ms = t.elapsed().as_secs_f64() * 1000.0;
        }
        let shard_bytes = |dir: &Path| -> u64 {
            fs::read_dir(dir)
                .unwrap()
                .flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cidx"))
                .map(|e| e.metadata().unwrap().len())
                .sum()
        };
        let base_bytes = shard_bytes(base_dir.path());
        let sg_bytes = shard_bytes(sg_dir.path());
        let bset = ShardSet::open_dir(base_dir.path()).unwrap();
        let sset = ShardSet::open_dir(sg_dir.path()).unwrap();
        assert!(bset.visible_iter().all(|(si, id, _)| !bset.has_service(si, id)));
        assert!(sset.visible_iter().all(|(si, id, _)| sset.has_service(si, id)));
        let ratio = sg_bytes as f64 / base_bytes as f64;
        println!(
            "SG_OVERHEAD files={} base_bytes={} service_bytes={} ratio={ratio:.3} base_ms={base_ms:.2} sg_ms={sg_ms:.2}",
            docs.len(), base_bytes, sg_bytes
        );
    }

    #[test]
    fn worker_stack_budget_policy_and_bounded_cached_pools() {
        const M: usize = 1024 * 1024;
        assert_eq!(worker_stack_size_from(None, None), 4 * M);
        assert_eq!(worker_stack_size_from(Some("2097152"), None), 4 * M, "2 MiB env cannot lower floor");
        assert_eq!(worker_stack_size_from(Some("bad"), None), 4 * M);
        assert_eq!(worker_stack_size_from(Some("8388608"), None), 8 * M, "larger RAYON_STACK_SIZE honored");
        assert_eq!(worker_stack_size_from(None, Some("6291456")), 6 * M, "larger RUST_MIN_STACK honored");
        assert_eq!(worker_stack_size_from(Some("8388608"), Some("6291456")), 8 * M);

        // Auto tiers are powers of two; explicit override stays exact.
        assert_eq!(auto_tier_threads(1), 1);
        assert_eq!(auto_tier_threads(2), 2);
        assert_eq!(auto_tier_threads(3), 4);
        assert_eq!(auto_tier_threads(5), 8);
        assert_eq!(auto_tier_threads(32), 32);
        assert_eq!(pool_threads_for(500, 16 << 20, 32, Some(6)), 6);

        // Exercise many distinct adaptive requests; auto cache uses only the 5 tiers.
        let mut sizes = Vec::new();
        for t in 2..=32usize {
            sizes.push(t);
            let p = ingest_pool(t);
            assert_eq!(p.current_num_threads(), t);
            assert!(worker_stack_size() >= 4 * M);
        }
        for t in [2, 3, 5, 8, 16, 32] {
            let p = ingest_pool(auto_tier_threads(t));
            assert!(p.current_num_threads().is_power_of_two());
        }
        let cache = INGEST_POOLS.get().unwrap().lock().unwrap();
        assert!(cache.len() <= MAX_CACHED_POOLS, "cached pool count bounded: {}", cache.len());
        assert_eq!(MAX_CACHED_POOLS, 6);
    }

    /// Regression for STATUS_STACK_OVERFLOW on `indexio-ingest-32-*` workers:
    /// deep multi-language parsing/extraction on the custom named pool WITHOUT
    /// setting or relying on RAYON_STACK_SIZE / RUST_MIN_STACK.
    #[test]
    fn deep_extraction_on_named_pool_without_stack_env() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Build representative deep (but fast-parsing) Rust, Python and TSX sources.
        let mut inputs: Vec<(String, Vec<u8>)> = Vec::new();
        for file_idx in 0..8 {
            // Rust: nested modules and nested functions/closures with generic types and calls.
            let mut rs = String::from("use std::collections::HashMap;
");
            for d in 0..48 {
                rs.push_str(&format!("mod m{d} {{
"));
            }
            for i in 0..25 {
                rs.push_str(&format!("pub fn deep_fn_{file_idx}_{i}(x: Vec<Option<HashMap<String, usize>>>) -> usize {{
    if x.len() > {i} {{
        helper_{i}(x)
    }} else {{
        0
    }}
}}
"));
            }
            for _ in 0..48 {
                rs.push_str("}
");
            }
            inputs.push((format!("src/deep_{file_idx}.rs"), rs.into_bytes()));

            // Python: nested classes/functions.
            let mut py = String::new();
            for d in 0..40 {
                py.push_str(&format!("{}class C{d}:
", "    ".repeat(d)));
                py.push_str(&format!("{}    def m_{d}(self, x):
{}        return self.call_{d}(x)
", "    ".repeat(d), "    ".repeat(d)));
            }
            inputs.push((format!("pkg/deep_{file_idx}.py"), py.into_bytes()));

            // TSX: nested component render sites and calls.
            let mut tsx = String::from("export function Tree() {
  return (
");
            for _ in 0..48 {
                tsx.push_str("    <Panel render={() => compute(1)}>
");
            }
            tsx.push_str("      <Leaf value={compute(2)} />
");
            for _ in 0..48 {
                tsx.push_str("    </Panel>
");
            }
            tsx.push_str("  );
}
");
            inputs.push((format!("web/deep_{file_idx}.tsx"), tsx.into_bytes()));
        }
        // Plus a large realistic source (>300 KB) akin to mcp.rs-sized modules.
        let mut big = String::new();
        for i in 0..900 {
            big.push_str(&format!(
                "pub struct Config{i} {{ pub map: std::collections::HashMap<String, Vec<Option<u64>>>, pub name: &'static str }}
pub fn handle_{i}(c: &mut Config{i}, v: u64) -> Option<u64> {{
    let mut acc = None;
    for k in 0..4 {{
        match k {{
            0 => {{ acc = Some(v + k); }}
            _ => {{ if let Some(prev) = acc {{ acc = Some(prev ^ v); }} }}
        }}
    }}
    acc
}}
"
            ));
        }
        assert!(big.len() > 200 * 1024);
        inputs.push(("src/big_module.rs".into(), big.into_bytes()));

        let dir = tempfile::tempdir().unwrap();
        let cas = Cas::open(&dir.path().join("cas")).unwrap();
        // Serial reference via direct extraction (not the pool under test).
        let serial: Vec<Option<PreparedDoc>> = inputs.iter().map(|(p, c)| extract_one(p.clone(), c.clone(), &cas)).collect();
        let expected: Vec<(String, Vec<u8>, usize)> = serial.iter().flatten().map(|d| (d.meta.path.clone(), bincode::serialize(&d.art).unwrap(), d.content.len())).collect();

        // Run on the 32-thread custom pool (the size implicated in the overflow).
        let pool = ingest_pool(32);
        let pool_for_inner = std::sync::Arc::clone(&pool);
        let ran_on_named_worker = AtomicUsize::new(0);
        let total_ran = AtomicUsize::new(0);
        let results: Vec<Option<PreparedDoc>> = pool.install(|| {
            inputs
                .par_iter()
                .map(|(p, c)| {
                    let name = std::thread::current().name().unwrap_or("").to_string();
                    total_ran.fetch_add(1, Ordering::Relaxed);
                    if name.starts_with("indexio-ingest-32-") {
                        ran_on_named_worker.fetch_add(1, Ordering::Relaxed);
                    }
                    // Also exercise our run_in_pool helper nested on a worker (must not spawn another pool).
                    if total_ran.load(Ordering::Relaxed) == 1 {
                        assert!(on_ingest_worker_thread());
                        assert_eq!(pool_for_inner.current_num_threads(), 32);
                    }
                    extract_one(p.clone(), c.clone(), &cas)
                })
                .collect()
        });
        let got: Vec<(String, Vec<u8>, usize)> = results.iter().flatten().map(|d| (d.meta.path.clone(), bincode::serialize(&d.art).unwrap(), d.content.len())).collect();
        assert_eq!(got, expected, "parallel deep extraction on named pool matches serial");
        assert!(ran_on_named_worker.load(Ordering::Relaxed) > 0, "work ran on indexio-ingest-32-* threads (ran {}/{} )", ran_on_named_worker.load(Ordering::Relaxed), total_ran.load(Ordering::Relaxed));

        // Also through run_in_pool adaptive path with INDEXIO_INGEST_THREADS unset.
        let adaptive_got: Vec<(String, Vec<u8>, usize)> = run_in_pool(16, || {
            inputs.par_iter().filter_map(|(p, c)| extract_one(p.clone(), c.clone(), &cas)).map(|d| (d.meta.path.clone(), bincode::serialize(&d.art).unwrap(), d.content.len())).collect()
        });
        assert_eq!(adaptive_got, expected);
    }

    #[test]
    fn precomputed_service_json_parallel_matches_inline_and_shard_slots() {
        let files: Vec<(String, Vec<u8>)> = vec![
            ("app1.py".into(), b"from flask import Flask
app = Flask(__name__)
@app.get('/users/<int:uid>')
def get_user(uid):
    return {'uid': uid}
".to_vec()),
            ("app2.py".into(), b"from flask import Flask
app = Flask(__name__)
@app.post('/orders')
def post_order():
    return 'ok'
".to_vec()),
            ("routes.ts".into(), b"import express from 'express';
const app = express();
app.get('/health', (req, res) => res.send('ok'));
".to_vec()),
            ("plain.rs".into(), b"pub fn no_route(x: u32) -> u32 { x + 1 }
".to_vec()),
        ];
        let d1 = tempfile::tempdir().unwrap();
        let d2 = tempfile::tempdir().unwrap();
        let cas1 = Cas::open(&d1.path().join("cas")).unwrap();
        let cas2 = Cas::open(&d2.path().join("cas")).unwrap();
        let docs = extract_docs(files.clone(), &cas1);
        assert_eq!(docs.len(), 4);

        let svc_bytes = precompute_service_json("svc_repo", &docs, true);
        for (d, sb) in docs.iter().zip(svc_bytes.iter()) {
            assert_eq!(sb, &service_doc_json_for("svc_repo", &d.meta, &d.content, true), "parallel precompute must be byte-identical to inline");
        }
        assert_eq!(svc_bytes.iter().filter(|b| b.is_some()).count(), 3, "3 service route files have slots, plain.rs none");
        assert_eq!(service_prep_threads(0), 1);
        assert_eq!(service_prep_threads(1), 1);
        assert_eq!(service_prep_threads(4), 2);
        assert_eq!(service_prep_threads(80), 8);
        assert_eq!(service_prep_threads(500), 8);
        assert!(precompute_service_json("svc_repo", &docs, false).iter().all(Option::is_none));

        // write_shard (precomputed path) vs inline reference writer -> identical service slots and content.
        let shards_a = d1.path().join("shards_a");
        let shards_b = d2.path().join("shards_b");
        fs::create_dir_all(&shards_a).unwrap();
        fs::create_dir_all(&shards_b).unwrap();
        write_shard(&shards_a, "svc_repo", &docs).unwrap();
        let service_enabled = true;
        let mut w = ShardWriter::new(&shards_b).unwrap();
        for d in &docs {
            add_source_doc(&mut w, "svc_repo", &d.meta, &d.content, &d.art, service_enabled).unwrap();
        }
        w.finish(&["svc_repo".to_string()]).unwrap();

        let sa = ShardSet::open_dir(&shards_a).unwrap();
        let sb = ShardSet::open_dir(&shards_b).unwrap();
        let collect_svc = |set: &ShardSet| -> Vec<(String, Option<Vec<u8>>)> {
            let mut v: Vec<_> = set.visible_iter().map(|(si, id, dm)| (dm.path.clone(), set.service_json(si, id))).collect();
            v.sort_by(|a, b| a.0.cmp(&b.0));
            v
        };
        assert_eq!(collect_svc(&sa), collect_svc(&sb), "shard service slots identical between parallel precompute and inline reference");

        // write_batches path also carries precomputed slots.
        let d3 = tempfile::tempdir().unwrap();
        let shards_c = d3.path().join("shards_c");
        let docs_b = extract_docs(files, &cas2);
        let batches: Vec<anyhow::Result<Vec<PreparedDoc>>> = vec![Ok(docs_b)];
        let summary = write_batches(&shards_c, "svc_repo", batches.into_iter()).unwrap();
        assert_eq!(summary.docs_added, 4);
        let sc = ShardSet::open_dir(&shards_c).unwrap();
        assert_eq!(collect_svc(&sc), collect_svc(&sa), "write_batches service slots match");
    }

    #[test]
    fn service_graph_switch_parser_default_on_and_explicit_values() {
        assert!(service_graph_opt_enabled(None));
        assert!(service_graph_opt_enabled(Some("")));
        assert!(service_graph_opt_enabled(Some("unrecognized")));
        for on in ["1", "true", "TRUE", "True", "on", "ON", "yes", "  true  ", " On "] {
            assert!(service_graph_opt_enabled(Some(on)), "expected on for {on:?}");
        }
        for off in ["0", "false", "FALSE", "False", "off", "OFF", "no", "NO", "  false  ", "\toff\n"] {
            assert!(!service_graph_opt_enabled(Some(off)), "expected off for {off:?}");
        }
        assert_eq!(SERVICE_GRAPH_ENV, "INDEXIO_SERVICE_GRAPH");
        assert_eq!(
            service_graph_env_enabled(),
            service_graph_opt_enabled(std::env::var(SERVICE_GRAPH_ENV).ok().as_deref())
        );
    }

    fn write_controlled_sg_shard(
        shards_dir: &Path,
        repo: &str,
        created_unix: u64,
        files: Vec<(String, Vec<u8>)>,
        cas: &Cas,
        enabled: bool,
    ) -> PathBuf {
        let docs = extract_docs(files, cas);
        fs::create_dir_all(shards_dir).unwrap();
        let mut writer = ShardWriter::new(shards_dir).unwrap();
        writer.set_created_unix(created_unix);
        for doc in &docs {
            add_source_doc(
                &mut writer,
                repo,
                &doc.meta,
                &doc.content,
                &doc.art,
                enabled,
            )
            .unwrap();
        }
        writer.finish(&[repo.to_string()]).unwrap()
    }

    #[test]
    fn service_graph_switch_on_off_non_service_and_existing_slot_reads() {
        use indexio_service_graph::ServiceFact;

        let cas_dir = tempfile::tempdir().unwrap();
        let cas = Cas::open(cas_dir.path()).unwrap();
        let base_dir = tempfile::tempdir().unwrap();
        let base_files = vec![
            ("edit.py".into(), b"@app.get('/old-a')\ndef a(): pass\n".to_vec()),
            ("keep.py".into(), b"@app.get('/keep/{id}')\ndef k(): pass\n".to_vec()),
            ("notes.txt".into(), b"plain prose notes without any route or config facts\n".to_vec()),
            ("plain.rs".into(), b"fn ordinary_function(x: u32) -> u32 { x + 1 }\n".to_vec()),
        ];
        let _base_shard = write_controlled_sg_shard(
            &base_dir.path().join("shards"),
            "r",
            1_000,
            base_files.clone(),
            &cas,
            true,
        );

        // Pre-extract non-service docs with the helper: enabled=true still produces None.
        let non_service_docs = extract_docs(
            vec![
                ("notes2.txt".into(), b"more plain prose without facts\n".to_vec()),
                ("plain2.rs".into(), b"fn another_plain_fn() {}\n".to_vec()),
            ],
            &cas,
        );
        for d in &non_service_docs {
            assert!(service_doc_json_for("r", &d.meta, &d.content, true).is_none());
        }

        let base_set = ShardSet::open_dir(&base_dir.path().join("shards")).unwrap();
        assert_eq!(base_set.visible_iter().count(), 4);
        let (base_a_si, base_a_id, base_a_meta) = {
            let (si, id, dm) = base_set
                .visible_iter()
                .find(|(_, _, dm)| dm.path == "edit.py")
                .unwrap();
            (si, id, dm.clone())
        };
        let old_a_bytes = base_set.service_json(base_a_si, base_a_id).unwrap();
        let (keep_si, keep_id, keep_meta) = {
            let (si, id, dm) = base_set
                .visible_iter()
                .find(|(_, _, dm)| dm.path == "keep.py")
                .unwrap();
            (si, id, dm.clone())
        };
        assert!(base_set.has_service(keep_si, keep_id));
        let keep_slot_before = base_set.service_json(keep_si, keep_id).unwrap();
        for (si, id, dm) in base_set.visible_iter() {
            if dm.path == "notes.txt" || dm.path == "plain.rs" {
                assert!(!base_set.has_service(si, id), "non-service file got a slot: {}", dm.path);
            }
        }
        drop(base_set);

        // OFF pass writes no SERVICE_DOC slots. Unchanged keep.py is not rewritten;
        // changed edit.py gets a newer slotless doc that never falls back to the old slot.
        write_controlled_sg_shard(
            &base_dir.path().join("shards"),
            "r",
            2_000,
            vec![("edit.py".into(), b"@app.get('/new-a')\ndef a(): pass\n".to_vec())],
            &cas,
            false,
        );
        let off_set = ShardSet::open_dir(&base_dir.path().join("shards")).unwrap();
        assert_eq!(off_set.visible_iter().count(), 4);
        let (a_si, a_id, a_meta) = off_set.visible_iter().find(|(_, _, dm)| dm.path == "edit.py").unwrap();
        assert_ne!(a_meta.blob, base_a_meta.blob);
        assert!(!off_set.has_service(a_si, a_id));
        assert!(off_set.service_json(a_si, a_id).is_none());

        // Unchanged file's existing slot is still served byte-for-byte and has facts.
        let (k_si, k_id, k_meta) = off_set.visible_iter().find(|(_, _, dm)| dm.path == "keep.py").unwrap();
        assert_eq!(k_meta.blob, keep_meta.blob);
        assert_eq!(off_set.service_json(k_si, k_id).unwrap(), keep_slot_before);
        let keep_doc = FileServiceDoc::from_bytes(&keep_slot_before).unwrap();
        assert!(keep_doc.facts.iter().any(|f| matches!(
            f,
            ServiceFact::HttpRoute(h) if h.path == "/keep/{}"
        )));

        // The superseded base shard's physical slot was not stripped either.
        let old_slot_still_on_disk = off_set.shards().iter().any(|shard| {
            (0..shard.doc_count() as u32).any(|id| shard.service_json(id).as_deref() == Some(old_a_bytes.as_slice()))
        });
        assert!(old_slot_still_on_disk, "existing stored slot was removed by off switch");

        // Non-service files remain indexed normally with no service slot.
        assert!(off_set.visible_iter().any(|(si, id, dm)| dm.path == "notes.txt" && !off_set.has_service(si, id)));
        assert!(off_set.visible_iter().any(|(si, id, dm)| dm.path == "plain.rs" && !off_set.has_service(si, id)));
        drop(off_set);

        // Explicit ON again writes a fresh slot for the edited doc.
        write_controlled_sg_shard(
            &base_dir.path().join("shards"),
            "r",
            3_000,
            vec![("edit.py".into(), b"@app.get('/re-enabled-a')\ndef a(): pass\n".to_vec())],
            &cas,
            true,
        );
        let on_set = ShardSet::open_dir(&base_dir.path().join("shards")).unwrap();
        let (a2_si, a2_id, _) = on_set.visible_iter().find(|(_, _, dm)| dm.path == "edit.py").unwrap();
        assert!(on_set.has_service(a2_si, a2_id));
        assert!(FileServiceDoc::from_bytes(&on_set.service_json(a2_si, a2_id).unwrap())
            .unwrap()
            .facts
            .iter()
            .any(|f| matches!(f, ServiceFact::HttpRoute(h) if h.path == "/re-enabled-a")));

        // Explicit off helper never extracts or returns JSON even for a route file.
        assert!(service_doc_json_for("r", &base_a_meta, b"@app.get('/anything')\ndef x(): pass\n", false).is_none());
    }

    #[test]
    fn service_graph_switch_normal_index_reports_cas_and_slots_follow_config() {
        let root_a = tempfile::tempdir().unwrap();
        let root_b = tempfile::tempdir().unwrap();
        let files: &[(&str, &[u8])] = &[
            ("src/server.rs", b"fn app() { Router::new().route(\"/api/items/{id}\", get(show)); }\n"),
            ("web.py", b"import requests\nrequests.get('https://example.test/api/items/1')\n"),
            ("docs/notes.txt", b"ordinary text notes with no routes, SQL, or settings\n"),
        ];
        write_files(root_a.path(), files);
        write_files(root_b.path(), files);
        let data_a = tempfile::tempdir().unwrap();
        let data_b = tempfile::tempdir().unwrap();
        let cas_a = open_cas(data_a.path());
        let cas_b = open_cas(data_b.path());
        let ra = index_dir(root_a.path(), "cfg-test", data_a.path(), &cas_a).unwrap();
        let rb = index_dir(root_b.path(), "cfg-test", data_b.path(), &cas_b).unwrap();

        assert_eq!(ra.docs_added, 3, "{ra:?}");
        assert_eq!(ra.docs_added, rb.docs_added);
        assert_eq!(ra.docs_deleted, rb.docs_deleted);
        assert_eq!(ra.docs_unchanged, rb.docs_unchanged);
        assert_eq!(ra.cas_hits, rb.cas_hits);
        assert_eq!(ra.cas_misses, rb.cas_misses);
        assert_eq!(ra.bytes_indexed, rb.bytes_indexed);
        assert_eq!(ra.commit, rb.commit);
        assert_eq!(ra.changed_paths, rb.changed_paths);
        assert_eq!(cas_a.stats(), cas_b.stats(), "CAS content semantics unchanged");

        let ambient = std::env::var(SERVICE_GRAPH_ENV).ok();
        let expected_enabled = service_graph_opt_enabled(ambient.as_deref());
        let snapshot = |data: &Path| -> Vec<(String, BlobId, u32, Vec<u8>, bool)> {
            let set = ShardSet::open_dir(&data.join("shards")).unwrap();
            let mut rows: Vec<_> = set
                .visible_iter()
                .map(|(si, id, dm)| {
                    let content = set.content(si, id).unwrap();
                    (dm.path.clone(), dm.blob, dm.raw_len, content, set.has_graph(si, id))
                })
                .collect();
            rows.sort_by(|a, b| a.0.cmp(&b.0));
            rows
        };
        let sa = snapshot(data_a.path());
        let sb = snapshot(data_b.path());
        assert_eq!(sa, sb, "source paths/blobs/content/has_graph unchanged by switch");
        assert_eq!(sa.len(), 3);
        let set_a = ShardSet::open_dir(&data_a.path().join("shards")).unwrap();
        for (si, id, dm) in set_a.visible_iter() {
            let service_expected = expected_enabled && dm.path != "docs/notes.txt";
            assert_eq!(set_a.has_service(si, id), service_expected, "slot mismatch for {}", dm.path);
        }
        // Non-service files never get a slot even in explicit enabled mode.
        for d in extract_docs(
            files.iter().map(|(p, b)| ((*p).to_string(), b.to_vec())).collect(),
            &cas_a,
        )
        .iter()
        .filter(|d| d.meta.path == "docs/notes.txt")
        {
            assert!(service_doc_json_for("cfg-test", &d.meta, &d.content, true).is_none());
        }
    }

    #[test]
    fn service_graph_process_env_controls_normal_index_run() {
        let raw = std::env::var(SERVICE_GRAPH_ENV).ok();
        let expected_service = service_graph_opt_enabled(raw.as_deref());
        let root = tempfile::tempdir().unwrap();
        write_files(
            root.path(),
            &[
                ("route.py", b"@app.get('/env-switch')\ndef r(): pass\n"),
                ("note.txt", b"plain prose note without service facts\n"),
            ],
        );
        let data = tempfile::tempdir().unwrap();
        let cas = open_cas(data.path());
        let report = index_dir(root.path(), "env-switch", data.path(), &cas).unwrap();
        assert_eq!(report.docs_added, 2, "{report:?}");
        assert_eq!(report.docs_deleted, 0);
        assert_eq!(report.bytes_indexed, 77, "{report:?}");
        let set = ShardSet::open_dir(&data.path().join("shards")).unwrap();
        for (si, id, dm) in set.visible_iter() {
            if dm.path == "route.py" {
                assert_eq!(set.has_service(si, id), expected_service, "env={raw:?}");
                assert_eq!(set.service_json(si, id).is_some(), expected_service);
            } else if dm.path == "note.txt" {
                assert!(!set.has_service(si, id));
            } else {
                panic!("unexpected indexed path {}", dm.path);
            }
        }
    }
}
