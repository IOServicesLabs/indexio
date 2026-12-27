//! MCP server over stdio: hand-rolled JSON-RPC 2.0 with serde_json only.
//!
//! Transport: newline-delimited JSON — each stdin line is one complete
//! JSON-RPC message (a single object, or an array for batch requests).
//! Content-Length framing is intentionally NOT supported.
//!
//! Harness integration: the `initialize` result carries `instructions` that tell
//! the harness to prefer these tools over its own grep/glob/read, the tool
//! descriptions say which built-in they replace, `list_files` covers glob,
//! `refresh_index` lets the model repair staleness itself, and
//! `index_stats` reports per-repo freshness.
//!
//! SECURITY NOTE: the MCP stdio channel is the TRUSTED local
//! interface — it runs as the invoking user over a pipe, so it is
//! intentionally NOT authenticated and NOT repo-ACL filtered. HTTP auth
//! and ACLs live only in `indexio serve`. Do not expose this handler over a
//! network transport.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use serde_json::{json, Value};

use indexio_embed::embed::Embedder;
use indexio_embed::rerank::Reranker;
use indexio_query::{Engine, FusionAlgo, SearchMode};

use crate::mcp_text;

mod bounded;
mod idle;
pub(crate) mod maintain;

const PARSE_ERROR: i64 = -32700;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

const DEFAULT_LIMIT: usize = 50;

/// `code_grep` lists this many matching lines per file by default
/// (`grep -n` semantics); `code_search` lists 1 (the densest
/// line) unless asked with `lines`.
const GREP_LINES_PER_FILE: usize = 20;
/// Upper bound for `lines`.
const MAX_LINES_PER_FILE: usize = 100;

/// `find_symbol` hits that get a definition end line (a cached
/// tree-sitter parse per distinct file).
const RANGE_HITS: usize = 20;

/// `refresh_index` merges shards once more than this many exist…
const COMPACT_ABOVE: usize = indexio_index::COMPACT_ABOVE;
/// …down to this many, or fewer (the merge policy of indexio-index sets
/// both and says why).
const COMPACT_TO: usize = indexio_index::COMPACT_TO;

/// How tool results are rendered: `Text` is the token-dense
/// default for models; `Json` the compact JSON envelope for scripts/tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
}

impl OutputFormat {
    /// `INDEXIO_MCP_FORMAT=json|text` (default text).
    pub fn from_env() -> OutputFormat {
        match std::env::var("INDEXIO_MCP_FORMAT").as_deref() {
            Ok("json") | Ok("JSON") => OutputFormat::Json,
            _ => OutputFormat::Text,
        }
    }

    fn parse(s: &str) -> Option<OutputFormat> {
        match s {
            "json" => Some(OutputFormat::Json),
            "text" => Some(OutputFormat::Text),
            _ => None,
        }
    }
}

/// One MCP server instance: the engine (reloadable after `refresh_index`),
/// the embedder for the semantic plane and the reranker stage.
pub struct McpServer {
    engine: RwLock<Engine>,
    embedder: Arc<dyn Embedder>,
    reranker: Arc<dyn Reranker>,
    format: OutputFormat,
    /// The registered repo this session works in: its hits are
    /// listed first and its impact call sites are shown in full. `None`
    /// until the working directory is under a registered repo — resolved
    /// at start and, while still `None`, again once a minute
    /// (a session started before its folder was registered).
    current_repo: RwLock<Option<String>>,
    /// Filesystem watch on the current repo: when it reports changes, the
    /// next tool call re-indexes the working tree first (auto-refresh).
    watch: Mutex<Option<crate::watch::RepoWatch>>,
    /// Last late-resolution attempt (see `current_repo`).
    repo_checked: Mutex<Option<std::time::Instant>>,
    /// Last periodic shard-count check.
    compact_checked: Mutex<Option<std::time::Instant>>,
    /// The model save running off the call path, joined
    /// before the next one starts and at shutdown.
    saver: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Stat cache for the current repo's working tree so a refresh only
    /// reads files that changed.
    wt_cache: Mutex<indexio_ingest::WorktreeCache>,
    /// A background shard compaction is running.
    compacting: Arc<AtomicBool>,
    /// A background compaction finished: reopen the engine on the next call.
    reload_needed: Arc<AtomicBool>,
    /// The compaction thread, joined on graceful shutdown so a merge is
    /// never abandoned between writing the merged segment and removing
    /// its inputs.
    compactor: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The maintenance process this server started for a due pass (see
    /// [`maintain`]); `compacting` stays set until it has exited, so a
    /// second one is never started beside it. Not waited for at shutdown:
    /// it is detached and finishes on its own.
    maint_child: Arc<Mutex<Option<std::process::Child>>>,
    /// No new maintenance child before this time: the last one failed.
    maint_retry: Mutex<Option<std::time::Instant>>,
    /// Engine whose sidecars were opened by `prewarm_sidecars`, waiting
    /// to be adopted.
    warm: Arc<Mutex<Option<Engine>>>,
    /// Warm-ups in flight (see `prewarm_sidecars`): a semantic call waits
    /// for one instead of parsing the same sidecars beside it.
    warming: Arc<(Mutex<usize>, std::sync::Condvar)>,
    /// Paths of the current repo whose semantic rows still need embedding:
    /// drained by the background embed thread; what it
    /// could not embed (another server mid-append) stays queued for the
    /// next refresh.
    pending_embed: Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// (repo, path) the coverage repair already tried in this process
    /// (the most recent [`REPAIR_TRIED_MAX`] to twice that many).
    repair_tried: Arc<Mutex<bounded::RecentSet<(String, String)>>>,
    /// Per plain folder (not the session's own): file stamps of the last
    /// background pass, so the next one only stats unchanged files.
    plain_caches: Arc<Mutex<HashMap<String, indexio_ingest::WorktreeCache>>>,
    /// The background embed of the current repo's changed files is running.
    embed_busy: Arc<AtomicBool>,
    /// Serialises this process's embeds (the auto-refresh thread and the
    /// other-repos sync), so two never append to the plane at once.
    embed_lock: Arc<Mutex<()>>,
    /// The embed thread, joined at shutdown so an append is never left
    /// half-written.
    embedder_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// (count, total bytes, newest mtime) of the shard files at which the live
    /// engine was last successfully opened/adopted (published only after swap).
    shards_seen: Arc<Mutex<ShardsStamp>>,
    /// Serialises the complete check-open/adopt-swap-publish reload sequence
    /// and coordinates engine swaps from `auto_refresh` and `refresh_index`.
    /// Never held across query execution; never acquires `watch`/`wt_cache`
    /// while held (lock order: watch/wt_cache -> reload_lock -> engine).
    reload_lock: Mutex<()>,
    /// Test-only hook around reload `Engine::open` (runs inside `reload_lock`).
    #[cfg(test)]
    reload_open_hook: Option<Arc<dyn Fn() -> Result<(), String> + Send + Sync>>,
    /// An engine opened (and its doc views built) off the call path after
    /// the shards dir changed, with the stamp it was opened at: a call that
    /// sees that stamp adopts it instead of reopening (another session's
    /// import or a hook's freshen used to cost the next call ~25 ms).
    prepared: Arc<Mutex<Option<(ShardsStamp, Engine)>>>,
    prepare_busy: Arc<AtomicBool>,
    prepare_again: Arc<AtomicBool>,
    /// Watch on `<data_dir>/shards` that triggers the preparation.
    shards_watch: Mutex<Option<notify::RecommendedWatcher>>,
    /// When calls were made (see [`idle`]): the shards watch prepares an
    /// engine only for a server that was called within `prepare_window`,
    /// and the idle timer trims one that was not called for `idle_after`.
    activity: Arc<idle::Activity>,
    prepare_window: std::time::Duration,
    /// `None` = no idle trim.
    idle_after: Option<std::time::Duration>,
    /// Ask the allocator to return freed memory after a trim.
    release_heap: bool,
    /// Idle trims so far.
    trims: std::sync::atomic::AtomicU64,
    /// A trim is running (checked by every call in debug builds: the two
    /// must never overlap).
    trimming: AtomicBool,
    /// Last transcript import; throttled to
    /// [`SESSIONS_IMPORT_EVERY`] and run on a background thread.
    sessions_last: Mutex<Option<std::time::Instant>>,
    sessions_busy: Arc<AtomicBool>,
    /// Stat cache for the `sessions` folder: only rewritten
    /// transcript parts are re-read by the periodic import.
    sessions_cache: Arc<Mutex<indexio_ingest::WorktreeCache>>,
    /// The same for the `runs` folder.
    runs_cache: Arc<Mutex<indexio_ingest::WorktreeCache>>,
    /// The `memory` source's stat cache (see `sessions::index_memory`).
    memory_cache: Arc<Mutex<indexio_ingest::WorktreeCache>>,
    /// Last background sync of the other registered repos;
    /// throttled to [`SYNC_EVERY`], one server at a time across the data dir.
    sync_last: Mutex<Option<std::time::Instant>>,
    sync_busy: Arc<AtomicBool>,
    /// The binary this server was started from and its (len, mtime) then:
    /// a newer install is noticed on a later call and reported once
    /// (sessions kept running week-old servers for days).
    exe: Option<(std::path::PathBuf, (u64, Option<std::time::SystemTime>))>,
    exe_checked: Mutex<Option<std::time::Instant>>,
    stale_noted: AtomicBool,
    /// Files this session has already been charged a whole-file read for
    ///: only the first `read_span` of a file is measured
    /// against the harness reading it whole.
    read_seen: ReadSeen,
    /// Recent `read_span` answers by content id (see `elide_repeat_span`).
    span_seen: Mutex<HashMap<indexio_types::BlobId, std::time::SystemTime>>,
    /// Request gate: read calls run concurrently up to `max_readers`;
    /// `refresh_index` runs exclusively. `batch_lock` bounds batch fan-out
    /// to one batch's helper threads at a time.
    gate: RequestGate,
    batch_lock: Mutex<()>,
    /// Test-only hook invoked inside a gate permit (see `handle_probed`).
    #[cfg(test)]
    call_probe: Option<Arc<CallProbe>>,
}

struct GateState {
    next_ticket: u64,
    /// Reserved tickets not yet completed (inserted at ticket allocation under
    /// one lock, so lower tickets are never "not yet registered").
    incomplete: std::collections::BTreeSet<u64>,
    /// Tickets of writes reserved and not yet completed.
    pending_writes: std::collections::BTreeSet<u64>,
    readers: usize,
    writer_active: bool,
}

/// Ticketed read/write request gate that also bounds concurrent readers to
/// `max_readers`. Callers classify read vs write from the parsed JSON message
/// and reserve atomically with the `incomplete` and (for writes) `pending_writes`
/// entries in one lock, so later reads block behind a queued write from the
/// moment it is reserved regardless of thread scheduling at `enter`.
///
/// A read enters once all earlier writes have completed (never waiting on
/// earlier reads, so independent reads still run concurrently under
/// `engine.read()`). A write (`refresh_index`) enters only after ALL earlier
/// tickets have completed and excludes every other ticket until it drops.
struct RequestGate {
    state: Mutex<GateState>,
    cv: std::sync::Condvar,
    max_readers: usize,
}

impl RequestGate {
    fn new(max_readers: usize) -> Self {
        Self {
            state: Mutex::new(GateState {
                next_ticket: 0,
                incomplete: std::collections::BTreeSet::new(),
                pending_writes: std::collections::BTreeSet::new(),
                readers: 0,
                writer_active: false,
            }),
            cv: std::sync::Condvar::new(),
            max_readers: max_readers.max(1),
        }
    }

    /// `write` is the exact classification from the parsed JSON message; it
    /// seeds `pending_writes` atomically at reservation time so later reads block
    /// behind this queued write even before `enter` is called.
    fn reserve(&self, write: bool) -> TicketReservation<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = st.next_ticket;
        st.next_ticket += 1;
        st.incomplete.insert(ticket);
        if write {
            st.pending_writes.insert(ticket);
        }
        TicketReservation { gate: self, ticket, write, active: true }
    }

    #[cfg(test)]
    fn read(&self) -> GatePermit<'_> {
        self.reserve(false).enter()
    }

    #[cfg(test)]
    fn write(&self) -> GatePermit<'_> {
        self.reserve(true).enter()
    }
}

struct TicketReservation<'a> {
    gate: &'a RequestGate,
    ticket: u64,
    write: bool,
    active: bool,
}

impl<'a> TicketReservation<'a> {
    /// Never holds another permit while entering, so waiting on lower tickets
    /// cannot cycle into a deadlock.
    fn enter(mut self) -> GatePermit<'a> {
        let gate = self.gate;
        let ticket = self.ticket;
        let write = self.write;
        let mut st = gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if write {
            while st.writer_active || st.incomplete.first().is_some_and(|&x| x < ticket) {
                st = gate.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.writer_active = true;
        } else {
            while st.writer_active || st.pending_writes.first().is_some_and(|&w| w < ticket) || st.readers >= gate.max_readers {
                st = gate.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.readers += 1;
        }
        self.active = false;
        GatePermit { gate, ticket, write }
    }
}

impl Drop for TicketReservation<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.incomplete.remove(&self.ticket);
        st.pending_writes.remove(&self.ticket);
        drop(st);
        self.gate.cv.notify_all();
    }
}

struct GatePermit<'a> {
    gate: &'a RequestGate,
    ticket: u64,
    write: bool,
}

impl Drop for GatePermit<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.incomplete.remove(&self.ticket);
        if self.write {
            st.pending_writes.remove(&self.ticket);
            st.writer_active = false;
        } else {
            st.readers -= 1;
        }
        drop(st);
        self.gate.cv.notify_all();
    }
}

/// `tools/call` for `refresh_index`, notification or not: a notification has
/// no reply but still runs the write, so it takes the write permit too.
fn is_refresh_call(msg: &Value) -> bool {
    msg.get("method").and_then(Value::as_str) == Some("tools/call")
        && msg
            .get("params")
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            == Some("refresh_index")
}

/// Default number of stdio request workers and max concurrent read calls.
/// `INDEXIO_MCP_WORKERS` overrides (clamped to 1..=64; `1` = serial calls).
/// Bounded so pipelined input never creates a thread per request.
pub fn default_worker_count() -> usize {
    if let Some(n) = std::env::var("INDEXIO_MCP_WORKERS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        return n.clamp(1, 64);
    }
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    cpus.clamp(2, 8)
}

#[cfg(test)]
pub(crate) type CallProbe =
    dyn Fn(&Value, bool, &dyn Fn() -> Option<Value>) -> Option<Value> + Send + Sync;

/// The tools whose repeated answers are elided (see `elide_repeat`); the
/// rest answer in a few hundred chars.
const ELIDE_REPEATS: [&str; 4] = ["read_span", "code_grep", "code_search", "file_outline"];

/// Answers shorter than this are cheaper to repeat than to explain.
const ELIDE_MIN_CHARS: usize = 400;

/// How long an answer counts as still in the session's view.
const SPAN_REPEAT_WINDOW: std::time::Duration = std::time::Duration::from_secs(20 * 60);

/// The files this session has read by span, with the content id it read:
/// the whole-file `Read` baseline is charged on the first span of a file
/// and again whenever the file changed since (an agent re-reads a file it
/// edited, so a session that keeps coming back to the same files is not
/// scored as if the harness had read them once).
type ReadSeen = Mutex<bounded::RecentMap<(String, String), [u8; 16]>>;

/// Files per generation of [`ReadSeen`]: a session that reads more distinct
/// files by span than this is charged a whole-file read again for the ones
/// it has not touched for longest.
const READ_SEEN_MAX: usize = 4096;

/// Docs per generation the coverage repair remembers having tried. Every
/// pass asks again for every doc that still has no vector rows, so the ones
/// that cannot be embedded stay remembered; past twice this many a doc is
/// tried again, which costs one chunking.
const REPAIR_TRIED_MAX: usize = 32 * 1024;

fn new_read_seen() -> ReadSeen {
    Mutex::new(bounded::RecentMap::new(READ_SEEN_MAX))
}

/// How often the running server re-imports session transcripts.
const SESSIONS_IMPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(180);
/// How often a server probes the other registered repos for moved HEADs.
const SYNC_EVERY: std::time::Duration = std::time::Duration::from_secs(600);
/// How often a server without a current repo looks for one.
const ADOPT_EVERY: std::time::Duration = std::time::Duration::from_secs(60);
/// How often a server counts the shards for a compaction it did not cause.
const COMPACT_CHECK_EVERY: std::time::Duration = std::time::Duration::from_secs(60);
/// How long a server waits after a maintenance child that failed before it
/// starts another.
const MAINT_RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(900);

/// Guidance block for a harness's project/user instructions file
/// (`indexio setup claude` prints/appends it).
pub const HARNESS_GUIDANCE: &str = "\
## indexio (code index MCP server)

When the `indexio` MCP tools are available, use them BEFORE the built-in Grep / Glob /
Read / find tools for anything inside an indexed repo — they answer in milliseconds from
a pre-built index of every repo (source AND docs, configs, scripts, SQL, markup), ranked,
with symbols and call graph:

- `code_search` (mode \"hybrid\" for questions, \"lexical\" for exact identifiers or regex)
  instead of grep/rg
- `find_symbol` / `who_calls` for definitions and call sites instead of grepping for them; `resolve_symbol` for an exact
  id/ref before `find_references` or `graph_traverse` when same-named symbols would collide
- `list_files` instead of Glob/find
- `file_outline` then `read_span` instead of reading whole files: outline first, then only
  the lines you need
- `impact_of_symbol` BEFORE changing a function or type; `impact_of_diff` AFTER editing
  (it reads the uncommitted working tree) to find every caller and importer to update
- `recall` to find earlier decisions, findings and commands from this or any other
  session (all transcripts are indexed) instead of re-deriving them — especially after a
  context compaction; keep pointers (repo:path:lines, session ids) in context, not content

The repo you are working in is re-indexed automatically from its working tree before each
call whenever files changed, so your own edits (uncommitted, untracked) are searchable
without any refresh. Call `refresh_index` only for other repos or when results look
stale. Use the local tools only for repos that are not indexed.
";

#[derive(Debug, Default, PartialEq, Eq)]
struct BackgroundSyncPlan {
    head: Vec<String>,
    worktree: Vec<String>,
    plain: Vec<String>,
}

/// Partition non-current repos for the background pass. Plain folders always
/// get exactly one content/worktree pass (never `reindex_repo` beside it);
/// worktree-derived repos due a generation backfill re-index their working
/// tree (preserving uncommitted edits and `worktree: true`), never git HEAD;
/// only committed HEAD-indexed git repos go through `reindex_repo`.
fn background_sync_plan(data_dir: &std::path::Path, others: &[String]) -> BackgroundSyncPlan {
    let mut plan = BackgroundSyncPlan::default();
    for n in others {
        let Ok(st) = indexio_ingest::repo_state(data_dir, n) else { continue };
        if st.is_plain() {
            plan.plain.push(n.clone());
        } else if st.worktree {
            if indexio_ingest::head_moved(data_dir, n) {
                plan.worktree.push(n.clone());
            }
        } else if indexio_ingest::head_moved(data_dir, n) {
            plan.head.push(n.clone());
        }
    }
    plan
}

impl McpServer {
    pub fn new(engine: Engine, embedder: Arc<dyn Embedder>, reranker: Arc<dyn Reranker>) -> Self {
        Self::with_format(engine, embedder, reranker, OutputFormat::from_env())
    }

    pub fn with_format(
        engine: Engine,
        embedder: Arc<dyn Embedder>,
        reranker: Arc<dyn Reranker>,
        format: OutputFormat,
    ) -> Self {
        McpServer {
            engine: RwLock::new(engine),
            embedder,
            reranker,
            format,
            current_repo: RwLock::new(None),
            watch: Mutex::new(None),
            repo_checked: Mutex::new(None),
            compact_checked: Mutex::new(None),
            saver: Mutex::new(None),
            wt_cache: Mutex::new(indexio_ingest::WorktreeCache::default()),
            compacting: Arc::new(AtomicBool::new(false)),
            reload_needed: Arc::new(AtomicBool::new(false)),
            compactor: Mutex::new(None),
            maint_child: Arc::new(Mutex::new(None)),
            maint_retry: Mutex::new(None),
            warm: Arc::new(Mutex::new(None)),
            warming: Arc::new((Mutex::new(0), std::sync::Condvar::new())),
            pending_embed: Arc::new(Mutex::new(std::collections::BTreeSet::new())),
            repair_tried: Arc::new(Mutex::new(bounded::RecentSet::new(REPAIR_TRIED_MAX))),
            plain_caches: Arc::new(Mutex::new(HashMap::new())),
            embed_busy: Arc::new(AtomicBool::new(false)),
            embed_lock: Arc::new(Mutex::new(())),
            embedder_thread: Mutex::new(None),
            sessions_last: Mutex::new(None),
            sessions_busy: Arc::new(AtomicBool::new(false)),
            sessions_cache: Arc::new(Mutex::new(indexio_ingest::WorktreeCache::default())),
            runs_cache: Arc::new(Mutex::new(indexio_ingest::WorktreeCache::default())),
            memory_cache: Arc::new(Mutex::new(indexio_ingest::WorktreeCache::default())),
            shards_seen: Arc::new(Mutex::new((0, 0, None))),
            reload_lock: Mutex::new(()),
            #[cfg(test)]
            reload_open_hook: None,
            prepared: Arc::new(Mutex::new(None)),
            prepare_busy: Arc::new(AtomicBool::new(false)),
            prepare_again: Arc::new(AtomicBool::new(false)),
            shards_watch: Mutex::new(None),
            activity: Arc::new(idle::Activity::new()),
            prepare_window: idle::prepare_window(),
            idle_after: idle::idle_trim_after(),
            release_heap: std::env::var("INDEXIO_IDLE_HEAP_RELEASE").map_or(true, |v| v != "0"),
            trims: std::sync::atomic::AtomicU64::new(0),
            trimming: AtomicBool::new(false),
            exe: std::env::current_exe().ok().and_then(|p| {
                let m = std::fs::metadata(&p).ok()?;
                Some((p, (m.len(), m.modified().ok())))
            }),
            exe_checked: Mutex::new(None),
            stale_noted: AtomicBool::new(false),
            sync_last: Mutex::new(None),
            sync_busy: Arc::new(AtomicBool::new(false)),
            read_seen: new_read_seen(),
            span_seen: Mutex::new(HashMap::new()),
            gate: RequestGate::new(default_worker_count()),
            batch_lock: Mutex::new(()),
            #[cfg(test)]
            call_probe: None,
        }
    }

    /// Maximum concurrent read calls (also the stdio worker pool size).
    pub(crate) fn max_readers(&self) -> usize {
        self.gate.max_readers
    }

    #[cfg(test)]
    pub(crate) fn with_max_readers(mut self, n: usize) -> Self {
        self.gate = RequestGate::new(n);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_call_probe(mut self, probe: Arc<CallProbe>) -> Self {
        self.call_probe = Some(probe);
        self
    }

    /// Keep the repos this session is NOT working in current:
    /// every [`SYNC_EVERY`], on a background thread, the registered
    /// git repos whose HEAD moved since they were indexed get a HEAD-based
    /// delta and an embed. The session's own repo is the auto-refresh's
    /// (working tree, per call); plain folders and repos another server
    /// indexes from a working tree are skipped; one server across the data
    /// dir does it at a time. A pass with nothing changed costs one ref
    /// resolve per repo.
    fn maybe_sync_others(&self) {
        {
            let mut last = self.sync_last.lock().expect("sync_last poisoned");
            if last.is_some_and(|t| t.elapsed() < SYNC_EVERY) {
                return;
            }
            *last = Some(std::time::Instant::now());
        }
        if self.sync_busy.swap(true, Ordering::AcqRel) {
            return;
        }
        let data_dir: Option<std::path::PathBuf> =
            self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf());
        let Some(data_dir) = data_dir else {
            self.sync_busy.store(false, Ordering::Release);
            return;
        };
        let current = self.current();
        let embedder = Arc::clone(&self.embedder);
        let busy = Arc::clone(&self.sync_busy);
        let reload = Arc::clone(&self.reload_needed);
        let embed_lock = Arc::clone(&self.embed_lock);
        let tried = Arc::clone(&self.repair_tried);
        let plain_caches = Arc::clone(&self.plain_caches);
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let Some(_lock) = indexio_ingest::SyncLock::try_acquire(&data_dir) else {
                busy.store(false, Ordering::Release);
                return;
            };
            // one pass per SYNC_EVERY across every server on this data dir
            // (each of 17 servers used to run its own: ~100 passes an hour)
            let stamp = data_dir.join("sync.last");
            let fresh = std::fs::metadata(&stamp)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age < SYNC_EVERY);
            if fresh {
                busy.store(false, Ordering::Release);
                return;
            }
            let names = indexio_ingest::sources::registered_repo_names(&data_dir).unwrap_or_default();
            let others: Vec<String> = names
                .into_iter()
                // (sessions, runs and memory are refreshed by the import cycle)
                .filter(|n| current.as_deref() != Some(n.as_str()) && ![crate::sessions::REPO, crate::runs::REPO, crate::sessions::MEMORY_REPO].contains(&n.as_str()))
                .collect();
            let plan = background_sync_plan(&data_dir, &others);
            let mut changed: Vec<String> = Vec::new();
            if !plan.head.is_empty() || !plan.worktree.is_empty() || !plan.plain.is_empty() {
                if let Ok(cas) = indexio_ingest::Cas::open(&data_dir.join("cas")) {
                    for n in &plan.head {
                        match indexio_ingest::reindex_repo(n, &data_dir, &cas) {
                            Ok(r) if r.docs_added > 0 || r.docs_deleted > 0 => changed.push(n.clone()),
                            Ok(_) => {}
                            Err(e) => tracing::warn!(repo = %n, error = %e, "background sync failed"),
                        }
                    }
                    for n in &plan.worktree {
                        match indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, None) {
                            Ok(r) if r.docs_added > 0 || r.docs_deleted > 0 => changed.push(n.clone()),
                            Ok(_) => {}
                            Err(e) => tracing::warn!(repo = %n, error = %e, "background worktree sync failed"),
                        }
                    }
                    // plain folders have no HEAD to watch: delta each one by content,
                    // with a per-folder stamp cache so unchanged files are only
                    // stat'ed after this server's first pass
                    let plain = &plan.plain;
                    // (a folder that is no longer registered keeps no stamps here)
                    plain_caches.lock().unwrap_or_else(|e| e.into_inner()).retain(|n, _| plain.contains(n));
                    for n in plain {
                        let mut caches = plain_caches.lock().unwrap_or_else(|e| e.into_inner());
                        let cache = caches.entry(n.clone()).or_default();
                        match indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, Some(cache)) {
                            Ok(r) if r.docs_added > 0 || r.docs_deleted > 0 => changed.push(n.clone()),
                            Ok(_) => {}
                            Err(e) => tracing::warn!(repo = %n, error = %e, "background sync of a plain folder failed"),
                        }
                    }
                }
            }
            if !changed.is_empty() {
                let _serial = embed_lock.lock().unwrap_or_else(|e| e.into_inner());
                if let Ok(set) = indexio_index::ShardSet::open_dir(&data_dir.join("shards")) {
                    if let Err(e) = indexio_embed::pipeline::embed_repos_with(
                        &set,
                        &data_dir,
                        &changed,
                        embedder.as_ref(),
                        indexio_embed::pipeline::MAX_CHARS,
                    ) {
                        tracing::warn!(error = %e, "background sync: embed failed");
                    }
                }
                reload.store(true, Ordering::Release);
            }
            // coverage repair: docs a lexical-only writer indexed (the Bash
            // hook's pre-deny reindex, a CLI reindex, an older server) have
            // no vector rows, and no later pass sees them as changed. Each
            // doc is tried once per process (some chunk to nothing).
            let repaired = {
                let _serial = embed_lock.lock().unwrap_or_else(|e| e.into_inner());
                indexio_index::ShardSet::open_dir(&data_dir.join("shards")).map_err(anyhow::Error::from).and_then(|set| {
                    let missing = indexio_embed::pipeline::unembedded_docs(&set, &data_dir, embedder.model_id())?;
                    let todo: Vec<(String, String)> = {
                        let mut t = tried.lock().unwrap_or_else(|e| e.into_inner());
                        missing.into_iter().filter(|d| t.insert(d.clone())).collect()
                    };
                    if !todo.is_empty() {
                        indexio_embed::pipeline::embed_docs(&set, &data_dir, &todo, embedder.as_ref(), indexio_embed::pipeline::MAX_CHARS)?;
                    }
                    Ok(todo.len())
                })
            };
            match repaired {
                Ok(0) => {}
                Ok(n) => {
                    tracing::info!(docs = n, "coverage repair: embedded docs without vector rows");
                    reload.store(true, Ordering::Release);
                }
                Err(e) => tracing::warn!(error = %e, "coverage repair failed"),
            }
            tracing::info!(
                probed = plan.head.len() + plan.worktree.len(),
                changed = changed.len(),
                ms = t0.elapsed().as_millis() as u64,
                "background sync of other repos"
            );
            // content changes every time, so the mtime always moves
            std::fs::write(&stamp, format!("{}", std::process::id())).ok();
            if let Ok(f) = std::fs::File::options().write(true).open(&stamp) {
                f.set_modified(std::time::SystemTime::now()).ok();
            }
            busy.store(false, Ordering::Release);
        });
    }

    /// Whether a different indexio binary now sits at this server's exe
    /// path (a deploy renamed ours aside and copied a new one in). Checked
    /// at most once a minute; `true` is returned once, so the note lands
    /// on exactly one tool result.
    fn binary_updated_once(&self) -> bool {
        let Some((path, stamp)) = &self.exe else { return false };
        if self.stale_noted.load(Ordering::Relaxed) {
            return false;
        }
        {
            let mut last = self.exe_checked.lock().expect("exe_checked poisoned");
            if last.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(60)) {
                return false;
            }
            *last = Some(std::time::Instant::now());
        }
        let now = std::fs::metadata(path).ok().map(|m| (m.len(), m.modified().ok()));
        match now {
            Some(n) if n != *stamp => {
                self.stale_noted.store(true, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Re-import this project's transcripts (and index + embed what
    /// changed) on a background thread, at most every few minutes and
    /// never on the request path. The next call adopts the result through
    /// `reload_needed`.
    fn maybe_import_sessions(&self) {
        {
            let mut last = self.sessions_last.lock().expect("sessions_last poisoned");
            if last.is_some_and(|t| t.elapsed() < SESSIONS_IMPORT_EVERY) {
                return;
            }
            *last = Some(std::time::Instant::now());
        }
        if self.sessions_busy.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(claude) = crate::sessions::default_claude_dir() else {
            self.sessions_busy.store(false, Ordering::Release);
            return;
        };
        let data_dir: Option<std::path::PathBuf> = {
            let guard = self.engine.read().expect("engine lock poisoned");
            guard.data_dir().map(|d| d.to_path_buf())
        };
        let Some(data_dir) = data_dir else {
            self.sessions_busy.store(false, Ordering::Release);
            return;
        };
        let slug = std::env::current_dir().ok().map(|d| crate::sessions::project_slug(&d));
        let embedder = Arc::clone(&self.embedder);
        let busy = Arc::clone(&self.sessions_busy);
        let reload = Arc::clone(&self.reload_needed);
        let cache = Arc::clone(&self.sessions_cache);
        let runs_cache = Arc::clone(&self.runs_cache);
        let memory_cache = Arc::clone(&self.memory_cache);
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            // the command-output source rides the same cycle —
            // roll off old logs, delta-index the folder, embed what changed
            let rolled = crate::runs::retain(&data_dir, crate::runs::retain_days());
            if data_dir.join(crate::runs::REPO).is_dir() {
                let indexed = indexio_ingest::Cas::open(&data_dir.join("cas"))
                    .map_err(anyhow::Error::from)
                    .and_then(|cas| {
                        let mut c = runs_cache.lock().expect("runs_cache poisoned");
                        crate::runs::index_runs(&data_dir, &cas, Some(&mut c))
                    });
                match indexed {
                    Ok(ir) if ir.docs_added > 0 || ir.docs_deleted > 0 => {
                        if !ir.changed_paths.is_empty() {
                            if let Ok(set) = indexio_index::ShardSet::open_dir(&data_dir.join("shards")) {
                                if let Err(e) = indexio_embed::pipeline::embed_paths(
                                    &set,
                                    &data_dir,
                                    crate::runs::REPO,
                                    &ir.changed_paths,
                                    embedder.as_ref(),
                                    indexio_embed::pipeline::MAX_CHARS,
                                ) {
                                    tracing::warn!(error = %e, "runs: embed failed");
                                }
                            }
                        }
                        tracing::info!(added = ir.docs_added, deleted = ir.docs_deleted, rolled, "runs indexed");
                        reload.store(true, Ordering::Release);
                    }
                    Ok(_) => {}
                    Err(e) => tracing::warn!(error = %e, "runs: index failed"),
                }
            }
            let out = data_dir.join("sessions");
            match crate::sessions::import(&claude, &out, slug.as_deref()) {
                Ok(r) if r.sessions_imported > 0 || r.sessions_rolled_off > 0 => {
                    let indexed = indexio_ingest::Cas::open(&data_dir.join("cas"))
                        .map_err(anyhow::Error::from)
                        .and_then(|cas| {
                            let mut c = cache.lock().expect("sessions_cache poisoned");
                            crate::sessions::index_sessions(&data_dir, &cas, Some(&mut c))
                        });
                    match indexed {
                        Ok(ir) => {
                            if !ir.changed_paths.is_empty() {
                                if let Ok(set) = indexio_index::ShardSet::open_dir(&data_dir.join("shards")) {
                                    if let Err(e) = indexio_embed::pipeline::embed_paths(
                                        &set,
                                        &data_dir,
                                        crate::sessions::REPO,
                                        &ir.changed_paths,
                                        embedder.as_ref(),
                                        indexio_embed::pipeline::MAX_CHARS,
                                    ) {
                                        tracing::warn!(error = %e, "sessions: embed failed");
                                    }
                                }
                            }
                            tracing::info!(
                                imported = r.sessions_imported,
                                parts = r.parts_written,
                                added = ir.docs_added,
                                ms = t0.elapsed().as_millis() as u64,
                                "sessions imported"
                            );
                            reload.store(true, Ordering::Release);
                        }
                        Err(e) => tracing::warn!(error = %e, "sessions: index failed"),
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::warn!(error = %e, "sessions: import failed"),
            }
            let memory = indexio_ingest::Cas::open(&data_dir.join("cas"))
                .map_err(anyhow::Error::from)
                .and_then(|cas| crate::sessions::index_memory(&claude, &data_dir, &cas, Some(&mut memory_cache.lock().expect("memory_cache poisoned"))));
            match memory {
                Ok(ir) if ir.docs_added > 0 || ir.docs_deleted > 0 => {
                    tracing::info!(added = ir.docs_added, deleted = ir.docs_deleted, "memory indexed");
                    reload.store(true, Ordering::Release);
                }
                Ok(_) => {}
                Err(e) => tracing::debug!(error = %e, "memory: index skipped"),
            }
            busy.store(false, Ordering::Release);
        });
    }

    /// Queue `paths` of the current repo for the semantic plane and embed
    /// them on a background thread: the call that triggered
    /// the refresh needed the lexical index, which is already fresh; the
    /// vectors follow within a few hundred milliseconds and the next call
    /// adopts them through `reload_needed`. One thread at a time; a batch
    /// that fails (another server mid-append) stays queued for the next
    /// refresh.
    fn embed_current_paths(&self, repo: &str, data_dir: &std::path::Path, paths: &[String]) {
        {
            let mut queue = self.pending_embed.lock().expect("pending embed poisoned");
            queue.extend(paths.iter().cloned());
            if queue.is_empty() {
                return;
            }
        }
        if self.embed_busy.swap(true, Ordering::AcqRel) {
            return; // the running thread drains the queue
        }
        let repo = repo.to_string();
        let data_dir = data_dir.to_path_buf();
        let pending = Arc::clone(&self.pending_embed);
        let busy = Arc::clone(&self.embed_busy);
        let lock = Arc::clone(&self.embed_lock);
        let embedder = Arc::clone(&self.embedder);
        let handle = std::thread::spawn(move || {
            loop {
                let batch: Vec<String> = pending.lock().map(|q| q.iter().cloned().collect()).unwrap_or_default();
                if batch.is_empty() {
                    break;
                }
                let t0 = std::time::Instant::now();
                let _serial = lock.lock().unwrap_or_else(|e| e.into_inner());
                let done = indexio_index::ShardSet::open_dir(&data_dir.join("shards")).map_err(anyhow::Error::from).and_then(|set| {
                    indexio_embed::pipeline::embed_paths_with_sets(
                        &set,
                        &data_dir,
                        &repo,
                        &batch,
                        None,
                        embedder.as_ref(),
                        indexio_embed::pipeline::MAX_CHARS,
                    )
                });
                match done {
                    Ok(_) => {
                        if let Ok(mut q) = pending.lock() {
                            for p in &batch {
                                q.remove(p);
                            }
                        }
                        // no engine reopen: the vector/BM25 sidecars are
                        // re-validated against their segment stamps on every
                        // use, and the shards did not change (a reopen here
                        // cost the call after every edit another ~12 ms)
                        tracing::debug!(paths = batch.len(), ms = t0.elapsed().as_millis() as u64, "auto-refresh: semantic plane updated");
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, pending = batch.len(), "auto-refresh: embed deferred");
                        break;
                    }
                }
            }
            busy.store(false, Ordering::Release);
        });
        if let Ok(mut slot) = self.embedder_thread.lock() {
            if let Some(prev) = slot.replace(handle) {
                let _ = prev.join(); // finished (busy was false); reap it
            }
        }
    }

    /// Wait for a running background compaction and persist embedder state
    /// (graceful shutdown).
    pub fn finish_background_work(&self) {
        if let Some(h) = self.embedder_thread.lock().expect("embed thread lock poisoned").take() {
            let _ = h.join();
        }
        // the targeted refreshes since the last full pass updated stamps too
        let data_dir = self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf());
        if let (Some(d), Some(repo)) = (data_dir, self.current()) {
            let cache = self.wt_cache.lock().expect("worktree cache poisoned");
            if !cache.is_empty() {
                cache.save(&d, &repo).ok();
            }
        }
        if let Some(h) = self.compactor.lock().expect("compactor lock poisoned").take() {
            let _ = h.join();
        }
        if let Some(h) = self.saver.lock().expect("saver lock poisoned").take() {
            let _ = h.join();
        }
        if let Err(e) = self.embedder.persist() {
            tracing::warn!(error = %e, "model save at shutdown failed");
        }
        if let Err(e) = self.embedder.flush() {
            tracing::warn!(error = %e, "embedder flush at shutdown failed");
        }
    }

    /// Save the semantic model on a background thread once its lazy
    /// interval has passed. The save holds the model's
    /// write lock for its duration, so a hybrid query in that window waits
    /// for it; every other tool is unaffected, and no tool call carries it.
    fn maybe_save_model(&self) {
        if !self.embedder.save_due() {
            return;
        }
        let mut slot = self.saver.lock().expect("saver lock poisoned");
        if slot.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        if let Some(prev) = slot.take() {
            let _ = prev.join();
        }
        let embedder = Arc::clone(&self.embedder);
        *slot = Some(std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            match embedder.persist() {
                Ok(()) => tracing::info!(ms = t0.elapsed().as_millis() as u64, "semantic model saved in the background"),
                Err(e) => tracing::warn!(error = %e, "background model save failed"),
            }
        }));
    }

    /// Fold the oldest shards together in the background once more than
    /// [`COMPACT_ABOVE`] exist: every refresh that changed
    /// something adds a delta shard and every lookup probes each shard.
    /// The same pass compacts the semantic segments and re-embeds the plane
    /// after model drift. None of it blocks a tool call, and none of it
    /// runs in this process unless it has to: the pass is handed to a
    /// short-lived `indexio maintain` child (see [`maintain`]), whose
    /// results the next call finds like any other process's writes. Shards
    /// this or another process still has mapped are parked by the merge and
    /// reaped by later opens.
    fn maybe_compact(&self) {
        let data_dir: Option<std::path::PathBuf> = {
            let guard = self.engine.read().expect("engine lock poisoned");
            guard.data_dir().map(|d| d.to_path_buf())
        };
        let Some(data_dir) = data_dir else { return };
        // a pass this server handed to a child: one at a time, and not
        // again for a while after one that failed
        if !self.maint_child_exited() {
            return;
        }
        if self.maint_retry.lock().is_ok_and(|t| t.is_some_and(|t| std::time::Instant::now() < t)) {
            return;
        }
        let model_id = self.embedder.model_id().to_string();
        // a directory listing and segment stats, not an open of every shard;
        // re-embed: the model has learned a lot since the rows were
        // embedded — rebuild the plane whole (30 s for 218k rows)
        let due = maintain::due(&data_dir, &model_id, self.embedder.texts_seen());
        if !due.any() || self.compacting.swap(true, Ordering::AcqRel) {
            return;
        }
        let compacting = Arc::clone(&self.compacting);
        let reload = Arc::clone(&self.reload_needed);
        let embedder = Arc::clone(&self.embedder);
        let child_slot = Arc::clone(&self.maint_child);
        let in_process = maintain::in_process();
        let handle = std::thread::spawn(move || {
            if !in_process {
                // another process is at it already: look again in a minute
                if indexio_embed::pipeline::CompactLock::is_held(&data_dir) {
                    tracing::debug!("compaction skipped: another process holds the lock");
                    compacting.store(false, Ordering::Release);
                    return;
                }
                // the child reads the model from disk: what this server has
                // learned must be there before a re-embed
                if due.reembed {
                    if let Err(e) = embedder.persist() {
                        tracing::warn!(error = %e, "model save before the re-embed failed");
                    }
                }
                match maintain::spawn_child(&data_dir, &model_id) {
                    Ok(child) => {
                        tracing::info!(pid = child.id(), ?due, "maintenance handed to a child process");
                        // `compacting` stays set until the child is seen to have exited
                        *child_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
                        return;
                    }
                    Err(e) => tracing::warn!(error = %e, "cannot start the maintenance process; compacting in this one"),
                }
            }
            // one compaction at a time across every server sharing the data dir
            if let maintain::Outcome::Done(_) = maintain::run(&data_dir, embedder.as_ref(), &model_id) {
                reload.store(true, Ordering::Release);
            }
            compacting.store(false, Ordering::Release);
        });
        let mut slot = self.compactor.lock().expect("compactor lock poisoned");
        if let Some(prev) = slot.take() {
            let _ = prev.join(); // finished already (the flag was clear)
        }
        *slot = Some(handle);
    }

    /// Whether no maintenance child of this server is running: `true` when
    /// there is none, or when the one there was has exited (it is reaped and
    /// `compacting` cleared). What it wrote is picked up by
    /// [`reload_if_needed`](Self::reload_if_needed) and the sidecar stamps.
    fn maint_child_exited(&self) -> bool {
        let mut slot = self.maint_child.lock().unwrap_or_else(|e| e.into_inner());
        let Some(child) = slot.as_mut() else { return true };
        match child.try_wait() {
            Ok(None) => false,
            done => {
                let failed = match done {
                    Ok(Some(status)) if status.code() == Some(maintain::EXIT_BUSY) => {
                        tracing::debug!("maintenance child found the lock taken");
                        false
                    }
                    Ok(Some(status)) if status.success() => {
                        tracing::info!("maintenance child finished");
                        false
                    }
                    Ok(Some(status)) => {
                        tracing::warn!(%status, "maintenance child failed");
                        true
                    }
                    Ok(None) => false,
                    Err(e) => {
                        tracing::warn!(error = %e, "cannot wait for the maintenance child");
                        true
                    }
                };
                // whatever made it fail is likely still there: a process a
                // minute, from every server, would only add to it
                if let Ok(mut retry) = self.maint_retry.lock() {
                    *retry = failed.then(|| std::time::Instant::now() + MAINT_RETRY_AFTER);
                }
                *slot = None;
                self.compacting.store(false, Ordering::Release);
                true
            }
        }
    }

    /// [`maybe_compact`](Self::maybe_compact) once a minute regardless of
    /// who wrote the shards: the Bash hook, `indexio sync`,
    /// the background sync and other sessions' servers all add delta
    /// shards, and a server whose own repo is idle never refreshed — the
    /// data dir reached 30 shards with every lookup probing each one.
    fn maybe_compact_periodic(&self) {
        {
            let mut last = self.compact_checked.lock().expect("compact_checked poisoned");
            if last.is_some_and(|t| t.elapsed() < COMPACT_CHECK_EVERY) {
                return;
            }
            *last = Some(std::time::Instant::now());
        }
        self.maybe_compact();
    }

    fn open_engine_for_reload(&self, data_dir: &std::path::Path) -> anyhow::Result<Engine> {
        #[cfg(test)]
        if let Some(hook) = &self.reload_open_hook {
            hook().map_err(anyhow::Error::msg)?;
        }
        Ok(Engine::open(data_dir)?)
    }

    fn install_engine(&self, fresh: Engine) {
        let mut guard = self.engine.write().expect("engine lock poisoned");
        fresh.inherit_sidecars(&guard);
        let old = std::mem::replace(&mut *guard, fresh);
        // unmap the old shards after readers are let back in (~2 ms)
        drop(guard);
        drop(old);
    }

    /// Replace the engine with a fresh open of `data_dir`, handing over the
    /// parsed semantic sidecars so they are reused, not re-parsed. Caller must
    /// hold `reload_lock` (`_guard`).
    fn swap_engine(&self, data_dir: &std::path::Path, _guard: &std::sync::MutexGuard<'_, ()>) -> anyhow::Result<()> {
        let fresh = self.open_engine_for_reload(data_dir)?;
        self.install_engine(fresh);
        Ok(())
    }

    /// Reopen and publish `shards_seen` under `reload_lock` for our own shard
    /// writes (`auto_refresh`/`refresh_index`). Stamp is sampled before open so
    /// writes landing during the open still show as changed; published only on
    /// success. On failure `reload_needed` is set so the next call retries.
    fn reload_swap_and_mark_seen(&self, data_dir: &std::path::Path) -> anyhow::Result<()> {
        let serial = self.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = shards_stamp(&data_dir.join("shards"));
        self.reload_needed.store(false, Ordering::Release);
        match self.swap_engine(data_dir, &serial) {
            Ok(()) => {
                *self.shards_seen.lock().unwrap_or_else(|e| e.into_inner()) = stamp;
                Ok(())
            }
            Err(e) => {
                self.reload_needed.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    /// Reopen the engine if a background compaction finished, or if the
    /// shard directory changed under us: another session's
    /// auto-refresh, the CLI, the Bash hook or a sync may have written new
    /// shards for repos this session reads.
    ///
    /// The complete check-open/adopt-swap-publish sequence runs under
    /// `reload_lock` (released before queries run). `shards_seen` is published
    /// only after successful adoption; `reload_needed` is cleared before open
    /// so concurrent background flags survive a success and restored on
    /// failure so a failed open is retried. Only `prepared` entries stamped at
    /// exactly the current shard stamp are adopted.
    fn reload_if_needed(&self) {
        let serial = self.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
        let data_dir: Option<std::path::PathBuf> = {
            let guard = self.engine.read().expect("engine lock poisoned");
            guard.data_dir().map(|d| d.to_path_buf())
        };
        let Some(data_dir) = data_dir else { return };
        let stamp = shards_stamp(&data_dir.join("shards"));
        let changed = *self.shards_seen.lock().unwrap_or_else(|e| e.into_inner()) != stamp;
        if !self.reload_needed.load(Ordering::Acquire) && !changed {
            return;
        }
        self.reload_needed.store(false, Ordering::Release);

        // An engine the shards watch opened at exactly this shard stamp. Leave
        // mismatched prepared entries in the slot rather than dropping them.
        let ready = {
            let mut slot = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|(st, _)| *st == stamp) {
                slot.take()
            } else {
                None
            }
        };
        if let Some((_, fresh)) = ready {
            self.install_engine(fresh);
            *self.shards_seen.lock().unwrap_or_else(|e| e.into_inner()) = stamp;
            return;
        }

        match self.swap_engine(&data_dir, &serial) {
            Ok(()) => {
                *self.shards_seen.lock().unwrap_or_else(|e| e.into_inner()) = stamp;
            }
            Err(e) => {
                self.reload_needed.store(true, Ordering::Release);
                tracing::warn!(error = %e, "reopen after compaction failed");
            }
        }
    }

    #[cfg(test)]
    fn with_reload_open_hook(mut self, hook: Arc<dyn Fn() -> Result<(), String> + Send + Sync>) -> Self {
        self.reload_open_hook = Some(hook);
        self
    }

    /// Watch `<data_dir>/shards` (once per process): a change there
    /// (another session's refresh or import, a hook's freshen, a sync, a
    /// compaction) prepares a reopened, warmed engine on a background
    /// thread for [`reload_if_needed`](Self::reload_if_needed) to adopt,
    /// provided this server was called within `prepare_window`. One that was
    /// not reopens on its next call instead: with a server per session,
    /// every write used to make every idle one open and warm an engine
    /// nobody was waiting for, and park it beside the live one.
    fn ensure_shards_watch(&self) {
        let mut slot = self.shards_watch.lock().expect("shards watch poisoned");
        if slot.is_some() {
            return;
        }
        let Some(data_dir) = self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf()) else {
            return;
        };
        let shards = data_dir.join("shards");
        let (prepared, busy, again) = (Arc::clone(&self.prepared), Arc::clone(&self.prepare_busy), Arc::clone(&self.prepare_again));
        let (activity, window, seen) = (Arc::clone(&self.activity), self.prepare_window, Arc::clone(&self.shards_seen));
        let watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            let relevant = match &res {
                Ok(ev) => ev.paths.iter().any(|p| p.extension().and_then(|e| e.to_str()) == Some("cidx")),
                Err(_) => true,
            };
            if !relevant {
                return;
            }
            if activity.recent(window) {
                prepare_engine(&data_dir, &prepared, &busy, &again, &seen);
            } else {
                // idle: the next call reopens; an engine prepared for an
                // earlier state is of no use to it
                drop(prepared.lock().unwrap_or_else(|e| e.into_inner()).take());
            }
        });
        match watcher {
            Ok(mut w) => {
                use notify::Watcher as _;
                if w.watch(&shards, notify::RecursiveMode::NonRecursive).is_ok() {
                    *slot = Some(w);
                }
            }
            Err(e) => tracing::debug!(error = %e, "cannot watch the shards dir; reloads stay on the call path"),
        }
    }

    /// Open the semantic sidecars on a background thread so the first
    /// hybrid query of a session does not pay the parse (~100-200 ms on a
    /// 1.6 GB plane). The warmed engine is adopted by the next tool call.
    pub fn prewarm_sidecars(&self) {
        let Some(dir) = self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf()) else {
            return;
        };
        let model = self.embedder.model_id().to_string();
        let slot = Arc::clone(&self.warm);
        *self.warming.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        let done = WarmDone(Arc::clone(&self.warming));
        std::thread::spawn(move || {
            let _done = done;
            if let Ok(e) = Engine::open(&dir) {
                let _ = e.vec_index(&model);
                let _ = e.bm25_index(&model);
                *slot.lock().expect("warm slot poisoned") = Some(e);
            }
        });
    }

    /// Let a warm-up in flight finish (bounded by [`WARM_WAIT`]) before a
    /// semantic call goes on: it would otherwise parse the very sidecars the
    /// warm-up is parsing, for the same wait and twice the memory. Happens
    /// to the first semantic call of a session and to the first after an
    /// idle trim when another call came just before it.
    fn wait_for_warm(&self) {
        let (count, done) = &*self.warming;
        let deadline = std::time::Instant::now() + WARM_WAIT;
        let mut n = count.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break;
            }
            n = done.wait_timeout(n, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Append one JSON line per tool call to `<data_dir>/usage/<date>.jsonl`
    /// (telemetry): what the sessions sharing this index actually
    /// ask for, how big the answers are and how long they take. `indexio
    /// usage` aggregates it. Never fails a call.
    /// One usage line per call: what was returned, how long it took and,
    /// when the call has a mechanical built-in equivalent, what that would
    /// have returned (`indexio usage`, `index_stats`).
    fn log_usage(&self, tool: &str, ms: u64, bytes: usize, builtin: Option<u64>, ok: bool) {
        let Some(data_dir) = self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf()) else {
            return;
        };
        log_usage_line(&data_dir, self.current().as_deref(), tool, ms, bytes, builtin, ok, None);
    }

    /// Take over the pre-warmed sidecars if the background open finished.
    fn adopt_warm(&self) {
        if let Some(w) = self.warm.lock().expect("warm slot poisoned").take() {
            self.engine.read().expect("engine lock poisoned").inherit_sidecars(&w);
        }
    }

    /// Set the session's repo (see [`resolve_current_repo`]) and start
    /// watching its folder for the auto-refresh.
    pub fn with_current_repo(self, repo: Option<String>) -> Self {
        self.set_current_repo(repo);
        self
    }

    /// The session's repo, if any (a short clone; the lock is never held
    /// across a call).
    pub fn current(&self) -> Option<String> {
        self.current_repo.read().expect("current_repo poisoned").clone()
    }

    fn set_current_repo(&self, repo: Option<String>) {
        let mut watch = None;
        if let Some(name) = &repo {
            let root = self
                .engine
                .read()
                .expect("engine lock poisoned")
                .data_dir()
                .and_then(|d| indexio_ingest::repo_state(d, name).ok())
                .map(|st| st.path);
            if let Some(root) = root {
                match crate::watch::RepoWatch::start(&root) {
                    Ok(w) => watch = Some(w),
                    Err(e) => tracing::warn!(error = %e, root = %root.display(), "cannot watch repo; auto-refresh off"),
                }
            }
            // start from the last process's stamps (no whole-tree re-hash)
            let data_dir = self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf());
            if let Some(d) = data_dir {
                *self.wt_cache.lock().expect("worktree cache poisoned") = indexio_ingest::WorktreeCache::load(&d, name);
            }
        }
        *self.watch.lock().expect("watch poisoned") = watch;
        *self.current_repo.write().expect("current_repo poisoned") = repo;
    }

    /// A server that started outside any registered repo looks again, at
    /// most once a minute: the folder is often registered
    /// (`indexio add`) after the session that works in it has started,
    /// and until then that session gets no auto-refresh, no repo-first
    /// ranking and no per-repo usage. Costs one `repos/` listing per
    /// minute while unresolved, nothing once resolved.
    fn maybe_adopt_repo(&self) {
        if self.current_repo.read().expect("current_repo poisoned").is_some() {
            return;
        }
        {
            let mut last = self.repo_checked.lock().expect("repo_checked poisoned");
            if last.is_some_and(|t| t.elapsed() < ADOPT_EVERY) {
                return;
            }
            *last = Some(std::time::Instant::now());
        }
        let Ok(cwd) = std::env::current_dir() else { return };
        self.adopt_repo_at(&cwd);
    }

    /// [`maybe_adopt_repo`](Self::maybe_adopt_repo) for an explicit
    /// working directory.
    fn adopt_repo_at(&self, cwd: &std::path::Path) {
        let data_dir: Option<std::path::PathBuf> =
            self.engine.read().expect("engine lock poisoned").data_dir().map(|d| d.to_path_buf());
        let Some(data_dir) = data_dir else { return };
        if let Some(name) = repo_containing(&data_dir, cwd) {
            tracing::info!(repo = %name, "working directory is now under a registered repo; adopting it");
            self.set_current_repo(Some(name));
            return;
        }
        // a new checkout next to registered ones: index it in the background;
        // the next look (a minute on) adopts it
        if let Some(root) = auto_add_candidate(&data_dir, cwd) {
            if !AUTO_ADD_TRIED.swap(true, Ordering::AcqRel) {
                std::thread::spawn(move || {
                    let t0 = std::time::Instant::now();
                    let added = indexio_ingest::sources::parse_source(&root.to_string_lossy())
                        .and_then(|src| {
                            indexio_ingest::sources::add_source(&data_dir, src.clone())?;
                            let cas = indexio_ingest::Cas::open(&data_dir.join("cas"))?;
                            indexio_ingest::sources::sync_source(&src, &data_dir, &cas, &indexio_ingest::sources::SyncOptions::default())
                        });
                    match added {
                        Ok(r) => tracing::info!(root = %root.display(), repos = r.indexed.len(), ms = t0.elapsed().as_millis() as u64, "auto-added the session's checkout"),
                        Err(e) => tracing::warn!(error = %e, "auto-add failed"),
                    }
                });
            }
        }
    }

    /// Re-index the current repo's working tree if the watcher saw a
    /// change since the last call (auto-refresh): stat-cached
    /// delta, lexical plane only, engine reopened when docs moved. Never
    /// fails the caller's tool call.
    fn auto_refresh(&self) {
        let Some(repo) = self.current() else { return };
        let repo = repo.as_str();
        let watch = self.watch.lock().expect("watch poisoned");
        let Some(w) = watch.as_ref() else { return };
        let data_dir: Option<std::path::PathBuf> = {
            let guard = self.engine.read().expect("engine lock poisoned");
            guard.data_dir().map(|d| d.to_path_buf())
        };
        let Some(data_dir) = data_dir else { return };
        let Some(changes) = w.take_changes() else {
            // nothing new on disk, but a deferred embed may be waiting
            let pending = !self.pending_embed.lock().expect("pending embed poisoned").is_empty();
            if pending {
                self.embed_current_paths(repo, &data_dir, &[]);
            }
            return;
        };
        let t0 = std::time::Instant::now();
        let cas = match indexio_ingest::Cas::open(&data_dir.join("cas")) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "auto-refresh: cannot open cas");
                return;
            }
        };
        let mut cache = self.wt_cache.lock().expect("worktree cache poisoned");
        // the watch named the changed files: stat and hash only those; a
        // set it could not name (or a new file) takes the full listing
        let targeted = if changes.full {
            Ok(None)
        } else {
            indexio_ingest::reindex_worktree_paths(repo, &data_dir, &cas, &mut cache, &changes.paths)
        };
        let was_targeted = matches!(targeted, Ok(Some(_)));
        let result = match targeted {
            Ok(Some(r)) => Ok(r),
            // (the full pass saves the stamps for the next process itself)
            Ok(None) => indexio_ingest::reindex_worktree_cached(repo, &data_dir, &cas, Some(&mut cache)),
            Err(e) => Err(e),
        };
        match result {
            Ok(r) if r.docs_added > 0 || r.docs_deleted > 0 => {
                // the lexical plane is what this call needs: reopen now under
                // reload_lock, publishing our pre-open stamp only on success
                let reindex_ms = t0.elapsed().as_millis() as u64;
                if let Err(e) = self.reload_swap_and_mark_seen(&data_dir) {
                    tracing::warn!(error = %e, "auto-refresh: reopen failed");
                }
                // Semantic plane too (incremental embed): only the
                // changed paths are chunked, diffed and appended — on a
                // background thread, off this call.
                self.embed_current_paths(repo, &data_dir, &r.changed_paths);
                drop(cache);
                drop(watch);
                self.maybe_compact();
                tracing::debug!(
                    repo,
                    targeted = was_targeted,
                    added = r.docs_added,
                    deleted = r.docs_deleted,
                    reindex_ms,
                    ms = t0.elapsed().as_millis() as u64,
                    "auto-refresh"
                );
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(error = %e, "auto-refresh failed"),
        }
    }

    /// Handle one input line; `None` means "no response" (notifications,
    /// empty lines, all-notification batches).
    pub fn handle(&self, line: &str) -> Option<String> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        // Classify read vs write ONLY from parsed JSON (serde decodes JSON-escaped
        // method/tool names such as "refresh\u005findex" / "tools\u002fcall"),
        // then reserve+enter atomically with that exact kind.
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(
                    error_response(Value::Null, PARSE_ERROR, &format!("parse error: {e}"))
                        .to_string(),
                )
            }
        };
        if let Value::Array(batch) = msg {
            let responses = self.handle_batch(&batch);
            if responses.is_empty() {
                None
            } else {
                Some(Value::Array(responses).to_string())
            }
        } else {
            let write = is_refresh_call(&msg);
            let _permit = self.gate.reserve(write).enter();
            self.handle_probed(&msg, write).map(|r| r.to_string())
        }
    }

    /// Run a batch's messages with bounded fan-out, returning responses in
    /// input order (valid per JSON-RPC 2.0 and deterministic). Each message
    /// acquires its own gate permit, so reads overlap and a `refresh_index`
    /// inside the batch excludes concurrent reads (here and from pipelined
    /// lines). At most `batch_lock`'s single batch's helpers exist at once.
    fn handle_batch(&self, batch: &[Value]) -> Vec<Value> {
        if batch.is_empty() {
            return Vec::new();
        }
        let fanout = batch.len().min(self.gate.max_readers);
        if fanout <= 1 {
            return batch.iter().filter_map(|m| self.handle_one_gated(m)).collect();
        }
        let _serial = self.batch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::OnceLock<Value>> = batch.iter().map(|_| std::sync::OnceLock::new()).collect();
        std::thread::scope(|scope| {
            for _ in 0..fanout {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = batch.get(i) else { break };
                    if let Some(resp) = self.handle_one_gated(item) {
                        let _ = slots[i].set(resp);
                    }
                });
            }
        });
        slots.into_iter().filter_map(|s| s.into_inner()).collect()
    }

    fn handle_one_gated(&self, msg: &Value) -> Option<Value> {
        let write = is_refresh_call(msg);
        let _permit = self.gate.reserve(write).enter();
        self.handle_probed(msg, write)
    }

    #[cfg(not(test))]
    fn handle_probed(&self, msg: &Value, _write: bool) -> Option<Value> {
        self.handle_one(msg)
    }

    #[cfg(test)]
    fn handle_probed(&self, msg: &Value, write: bool) -> Option<Value> {
        match &self.call_probe {
            Some(p) => p(msg, write, &|| self.handle_one(msg)),
            None => self.handle_one(msg),
        }
    }

    /// Handle one JSON-RPC message object. `None` = notification (no reply).
    fn handle_one(&self, msg: &Value) -> Option<Value> {
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let is_notification = id.is_none();
        let reply = |result: Value| {
            if is_notification {
                None
            } else {
                Some(result_response(id.clone().unwrap_or(Value::Null), result))
            }
        };
        let reply_err = |code: i64, message: &str| {
            if is_notification {
                None
            } else {
                Some(error_response(id.clone().unwrap_or(Value::Null), code, message))
            }
        };

        match method {
            "notifications/initialized" => None,
            "initialize" => {
                let engine = self.engine.read().expect("engine lock poisoned");
                reply(json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "indexio", "version": "0.1.0" },
                    "instructions": server_instructions(&engine, self.current().as_deref()),
                }))
            }
            "ping" => reply(json!({})),
            "tools/list" => reply(tools_list()),
            "tools/call" => {
                let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
                let t0 = std::time::Instant::now();
                let tool = params.get("name").and_then(Value::as_str).unwrap_or("?").to_string();
                match self.call_tool(&params) {
                    Ok((mut result, builtin)) => {
                        if self.binary_updated_once() {
                            if let Some(t) = result["content"][0]["text"].as_str() {
                                let noted = format!("{t}\n\n[indexio: a newer indexio binary was installed since this session's server started; restart the session to use it]");
                                result["content"][0]["text"] = json!(noted);
                            }
                        }
                        let bytes = result["content"]
                            .as_array()
                            .map(|c| c.iter().filter_map(|x| x["text"].as_str()).map(str::len).sum())
                            .unwrap_or(0);
                        self.log_usage(&tool, t0.elapsed().as_millis() as u64, bytes, builtin, true);
                        reply(result)
                    }
                    Err((code, message)) => {
                        self.log_usage(&tool, t0.elapsed().as_millis() as u64, message.len(), None, false);
                        reply_err(code, &message)
                    }
                }
            }
            _ => reply_err(METHOD_NOT_FOUND, &format!("method not found: {method}")),
        }
    }

    /// The tool result and, when the call has one, the size of the
    /// built-in tool's output for it.
    fn call_tool(&self, params: &Value) -> Result<(Value, Option<u64>), (i64, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("missing 'name' parameter"))?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let format = opt_format(&args, self.format)?;
        // a call in flight until this returns: the idle trim stands back
        let (_active, after_trim) = self.activity.begin();
        debug_assert!(!self.trimming.load(Ordering::Acquire), "a call is running into an idle trim");
        if after_trim && !wants_semantic(name, &args) {
            // the trim dropped the parsed sidecars: warm them again off the
            // call path, as at start (a semantic call opens them itself)
            self.prewarm_sidecars();
        }
        if name == "refresh_index" {
            return self.refresh_index(&args, format).map(|v| (v, None));
        }
        if wants_semantic(name, &args) {
            self.wait_for_warm();
        }
        self.adopt_warm();
        self.ensure_shards_watch();
        self.reload_if_needed();
        self.maybe_adopt_repo();
        self.auto_refresh();
        self.maybe_compact_periodic();
        self.maybe_save_model();
        self.maybe_import_sessions();
        self.maybe_sync_others();
        // Several requests in flight: indexio-query keeps small parallel
        // maps on the calling thread instead of contending on rayon.
        let _in_flight = indexio_query::begin_request();
        let engine = self.engine.read().expect("engine lock poisoned");
        let current = self.current();
        let mut baseline = None;
        let v = call_tool(
            &engine,
            self.embedder.as_ref(),
            self.reranker.as_ref(),
            name,
            &args,
            format,
            current.as_deref(),
            &self.read_seen,
            &mut baseline,
            true,
        )?;
        drop(engine);
        if format == OutputFormat::Text && ELIDE_REPEATS.contains(&name) {
            return Ok((self.elide_repeat(name, v), baseline));
        }
        Ok((v, baseline))
    }

    /// A `read_span` (or grep, search, outline) whose answer is byte for byte
    /// one this session got moments ago is answered with a line saying so:
    /// 505 such read_span repeats in two weeks, 2.1M chars, half of them
    /// within 17 s of the first (and 640 grep/search/outline ones, 0.6M).
    /// The repeat is forgotten once elided, so sending the same call again
    /// returns the text; a compaction or `/clear` anywhere (the SessionStart
    /// hook touches `<data_dir>/hook/compacted`) forgets every earlier answer.
    fn elide_repeat(&self, tool: &str, v: Value) -> Value {
        let Some(text) = v["content"][0]["text"].as_str() else { return v };
        if text.len() < ELIDE_MIN_CHARS {
            return v;
        }
        let hash = indexio_types::BlobId::from_content(format!("{tool}\n{text}").as_bytes());
        let now = std::time::SystemTime::now();
        let reset = self
            .engine
            .read()
            .ok()
            .and_then(|e| e.data_dir().map(crate::hook::compacted_marker))
            .and_then(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        let Ok(mut seen) = self.span_seen.lock() else { return v };
        seen.retain(|_, t| now.duration_since(*t).is_ok_and(|d| d < SPAN_REPEAT_WINDOW));
        match seen.remove(&hash) {
            Some(t) if reset.is_none_or(|r| r < t) => {
                let ago = now.duration_since(t).map_or(0, |d| d.as_secs());
                plain_result(if tool == "read_span" {
                    let header = text.lines().next().unwrap_or("");
                    format!("{header}: unchanged since this session read it {ago}s ago (same lines, same text). Send the same call again if it is no longer in your context.")
                } else {
                    format!("Same answer as this session's identical {tool} call {ago}s ago (nothing changed). Send the same call again if it is no longer in your context.")
                })
            }
            _ => {
                seen.insert(hash, now);
                v
            }
        }
    }

    /// Delta re-index every registered repo (or one), embed the repos that
    /// changed, then reopen the engine so the new shards are visible.
    fn refresh_index(&self, args: &Value, format: OutputFormat) -> Result<Value, (i64, String)> {
        let data_dir = self
            .engine
            .read()
            .expect("engine lock poisoned")
            .data_dir()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| internal("engine has no data dir"))?;
        let only: Option<String> = match args.get("repo") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| invalid("'repo' must be a string"))?
                    .to_string(),
            ),
        };
        let embed = match args.get("embed") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(invalid("'embed' must be a boolean")),
        };
        // an agent refreshes to see what it is editing, so the
        // working tree is the default; worktree=false re-indexes HEAD.
        let worktree = match args.get("worktree") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(invalid("'worktree' must be a boolean")),
        };
        let names = match &only {
            Some(n) => vec![n.clone()],
            None => indexio_ingest::sources::registered_repo_names(&data_dir)
                .map_err(|e| internal(format!("{e:#}")))?,
        };
        let cas = indexio_ingest::Cas::open(&data_dir.join("cas"))
            .map_err(|e| internal(format!("{e:#}")))?;
        let mut repos = Vec::new();
        let mut changed: Vec<String> = Vec::new();
        let mut failed = Vec::new();
        for n in &names {
            let res = if worktree {
                if self.current().as_deref() == Some(n.as_str()) {
                    if let Some(w) = self.watch.lock().expect("watch poisoned").as_ref() {
                        w.take_changes();
                    }
                    let mut cache = self.wt_cache.lock().expect("worktree cache poisoned");
                    indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, Some(&mut cache))
                } else {
                    // starts from (and updates) that repo's saved stamps
                    let mut cache = indexio_ingest::WorktreeCache::default();
                    indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, Some(&mut cache))
                }
            } else {
                indexio_ingest::reindex_repo(n, &data_dir, &cas)
            };
            match res {
                Ok(r) => {
                    if r.docs_added > 0 || r.docs_deleted > 0 {
                        changed.push(n.clone());
                    }
                    repos.push(json!({
                        "repo": r.repo, "docs_added": r.docs_added, "docs_deleted": r.docs_deleted,
                        "docs_unchanged": r.docs_unchanged, "elapsed_ms": r.elapsed_ms,
                    }));
                }
                Err(e) => failed.push(json!({ "repo": n, "error": format!("{e:#}") })),
            }
        }
        let mut embedded = 0u64;
        if embed && !changed.is_empty() {
            let set = indexio_index::ShardSet::open_dir(&data_dir.join("shards"))
                .map_err(|e| internal(format!("{e:#}")))?;
            let reports = indexio_embed::pipeline::embed_repos_with(
                &set,
                &data_dir,
                &changed,
                self.embedder.as_ref(),
                indexio_embed::pipeline::MAX_CHARS,
            )
            .map_err(|e| internal(format!("embed failed: {e:#}")))?;
            embedded = reports.iter().map(|r| r.embedded).sum();
        }
        self.reload_swap_and_mark_seen(&data_dir).map_err(|e| internal(format!("reopen failed: {e}")))?;
        self.maybe_compact();
        let compacting = self.compacting.load(Ordering::Acquire);
        if format == OutputFormat::Text {
            let rows: Vec<(String, u64, u64, u64, u64)> = repos
                .iter()
                .map(|r| {
                    (
                        r["repo"].as_str().unwrap_or("").to_string(),
                        r["docs_added"].as_u64().unwrap_or(0),
                        r["docs_deleted"].as_u64().unwrap_or(0),
                        r["docs_unchanged"].as_u64().unwrap_or(0),
                        r["elapsed_ms"].as_u64().unwrap_or(0),
                    )
                })
                .collect();
            let fails: Vec<(String, String)> = failed
                .iter()
                .map(|f| {
                    (
                        f["repo"].as_str().unwrap_or("").to_string(),
                        f["error"].as_str().unwrap_or("").to_string(),
                    )
                })
                .collect();
            let mut s = mcp_text::refresh(&rows, &fails, embedded);
            if compacting {
                s.push_str(", shard compaction running in the background");
            }
            return Ok(plain_result(s));
        }
        Ok(text_result(json!({
            "repos": repos, "failed": failed, "changed_repos": changed,
            "embedded_chunks": embedded, "reloaded": true, "compacting": compacting,
        })))
    }
}

/// Single-call entry point for tests: builds a server around a fresh
/// engine on the same data dir.
#[cfg(test)]
pub fn handle(engine: &Engine, embedder: &dyn Embedder, reranker: &dyn Reranker, line: &str) -> Option<String> {
    let _ = (embedder, reranker);
    let dir = engine.data_dir().expect("engine opened from a data dir");
    let server = McpServer::with_format(
        Engine::open(dir).expect("reopen"),
        Arc::new(indexio_embed::embed::HashEmbedder::new(512)),
        Arc::new(indexio_embed::rerank::OverlapReranker),
        OutputFormat::Json,
    );
    server.handle(line)
}

/// Same as [`handle`] but rendering the default text format.
#[cfg(test)]
pub fn handle_text(engine: &Engine, line: &str) -> Option<String> {
    let dir = engine.data_dir().expect("engine opened from a data dir");
    let server = McpServer::with_format(
        Engine::open(dir).expect("reopen"),
        Arc::new(indexio_embed::embed::HashEmbedder::new(512)),
        Arc::new(indexio_embed::rerank::OverlapReranker),
        OutputFormat::Text,
    );
    server.handle(line)
}

/// The `initialize` instructions: what is indexed, how fresh it
/// is, and when to prefer these tools over the harness's own. Kept short —
/// harnesses inject it into every system prompt.
pub fn server_instructions(engine: &Engine, current: Option<&str>) -> String {
    let stats = engine.stats();
    // Names only: paths and sync times are one index_stats call away, and
    // this string is paid for in every prompt of every session.
    let mut repo_lines: Vec<String> = stats.repos.clone();
    repo_lines.sort();
    let shown: Vec<String> = repo_lines.iter().take(80).cloned().collect();
    let more = if repo_lines.len() > 80 {
        format!(" … and {} more (see index_stats)", repo_lines.len() - 80)
    } else {
        String::new()
    };
    let here = match current {
        Some(r) => format!(
            " You are in repo \"{r}\": its hits come first (pass repo: to look elsewhere) \
             and its working tree — uncommitted and untracked edits included — is re-indexed \
             automatically before each call, so never call refresh_index for it."
        ),
        None => String::new(),
    };
    format!(
        "indexio is a pre-built index of {} repo(s), {} files: lexical + symbols + call \
         graph + semantic search over source and every other text file (docs, configs, \
         scripts, SQL, markup). Indexed repos: {}{}. Paths are repo-relative.{here}\n\
         PREFER these tools over grep/rg/Glob/find/Read/cat/sed for anything in an indexed \
         repo: code_search (\"hybrid\" for questions, \"lexical\" for identifiers/regex) or \
         code_grep instead of grep; find_symbol/who_calls for definitions and call sites, \
         or resolve_symbol to get an exact id/ref then find_references/graph_traverse for \
         disambiguated callers and transitive walks; list_files instead of Glob; file_outline \
         then read_span (by path/start or id/ref) instead of reading whole files; \
         impact_of_symbol BEFORE changing a function/type, impact_of_diff AFTER \
         editing. recall searches past conversation (this and other sessions) instead of \
         re-deriving it.\n\
         Other repos reflect their last sync/refresh: call refresh_index {{repo}} for them \
         when results look stale. Local tools only for repos not listed above.",
        stats.repos.len(),
        stats.doc_count,
        shown.join(", "),
        more
    )
}

/// Tools a remote (HTTP) client does not get: they act on the server's own
/// machine (its checkouts, its transcripts) or list every repo regardless
/// of the caller's ACL.
const REMOTE_EXCLUDED_TOOLS: &[&str] = &["refresh_index", "recall", "index_stats"];

/// What a remote (team server) call knows beyond its engine view.
pub struct RemoteCtx<'a> {
    /// The repo the caller works in: own-repo-first answers and repo-less
    /// `read_span`/`file_outline`, as a local session gets them.
    pub current: Option<&'a str>,
    /// The shared engine under the caller's view: the pre-change side of
    /// their worktree diff.
    pub base: &'a Engine,
    /// The caller's synced worktree patch of a repo (team hook uploads).
    pub patch: &'a (dyn Fn(&str) -> Option<String> + Sync),
}

/// MCP protocol versions the HTTP transport answers with (the client's own
/// when it is one of these).
const REMOTE_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// One JSON-RPC message from a remote MCP client (streamable HTTP, team
/// server). `engine` is the caller's view: the shared index with their
/// worktree overlay on top and their ACL applied, so every tool answers
/// from what that user may see and is editing. `None` = notification.
pub fn handle_remote(engine: &Engine, embedder: &dyn Embedder, reranker: &dyn Reranker, msg: &Value, ctx: &RemoteCtx<'_>) -> Option<Value> {
    let id = msg.get("id").cloned()?;
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    match method {
        "initialize" => {
            let asked = msg["params"]["protocolVersion"].as_str().unwrap_or("");
            let version = REMOTE_PROTOCOL_VERSIONS
                .iter()
                .find(|v| **v == asked)
                .copied()
                .unwrap_or(REMOTE_PROTOCOL_VERSIONS[1]);
            Some(result_response(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "indexio", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": remote_instructions(engine, ctx.current),
                }),
            ))
        }
        "ping" => Some(result_response(id, json!({}))),
        "tools/list" => {
            let mut list = tools_list();
            if let Some(tools) = list["tools"].as_array_mut() {
                tools.retain(|t| !REMOTE_EXCLUDED_TOOLS.contains(&t["name"].as_str().unwrap_or("")));
            }
            Some(result_response(id, list))
        }
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty() || REMOTE_EXCLUDED_TOOLS.contains(&name) {
                return Some(error_response(id, INVALID_PARAMS, &format!("unknown tool: {name}")));
            }
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let res = opt_format(&args, OutputFormat::from_env()).and_then(|format| {
                if name == "impact_of_diff" {
                    return remote_impact_of_diff(engine, ctx, &args, format);
                }
                call_tool(engine, embedder, reranker, name, &args, format, ctx.current, &new_read_seen(), &mut None, false)
            });
            Some(match res {
                Ok(v) => result_response(id, v),
                Err((code, message)) => error_response(id, code, &message),
            })
        }
        _ => Some(error_response(id, METHOD_NOT_FOUND, &format!("method not found: {method}"))),
    }
}

/// `impact_of_diff` for a remote caller: the server has no checkout of
/// theirs, so the diff is the one given, else their synced worktree patch
/// (the team hook's upload, against its merge-base); the pre-change side is
/// the shared index and the post-change side their own view of each file.
/// Sites outside the repos their view shows are left out.
fn remote_impact_of_diff(view: &Engine, ctx: &RemoteCtx<'_>, args: &Value, format: OutputFormat) -> Result<Value, (i64, String)> {
    let repo = match args.get("repo").and_then(Value::as_str).map(str::trim).filter(|r| !r.is_empty()) {
        Some(r) => r.to_string(),
        None => ctx.current.map(str::to_string).ok_or_else(|| invalid("missing 'repo'"))?,
    };
    let visible: std::collections::HashSet<String> = view.visible_repos().into_iter().collect();
    if !visible.contains(&repo) {
        return Err(invalid(format!("no repo '{repo}' in this index")));
    }
    let opts = impact_opts(args)?;
    let diff = match args.get("diff") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::Null) | None | Some(Value::String(_)) => (ctx.patch)(&repo).ok_or_else(|| {
            invalid(format!("no synced worktree of '{repo}' for this user (the team hook uploads it); pass 'diff' text explicitly"))
        })?,
        Some(_) => return Err(invalid("'diff' must be a string")),
    };
    let provider = |path: &str| view.file_content(&repo, path);
    let (changed, mut report) = ctx.base.impact_diff(&repo, &diff, &provider, &opts);
    report.definitions.retain(|h| visible.contains(&h.repo));
    report.sites.retain(|s| visible.contains(&s.repo));
    report.files.retain(|f| visible.contains(&f.repo));
    report.importers.retain(|h| visible.contains(&h.repo));
    if format == OutputFormat::Text {
        return Ok(plain_result(mcp_text::impact(Some(&changed), &report, Some(&repo))));
    }
    Ok(text_result(crate::impact_cli::impact_to_json(Some(&changed), &report)))
}

/// `initialize` instructions for a remote client: the repos this caller
/// can see (not the whole server's), and how their own edits get in.
fn remote_instructions(engine: &Engine, current: Option<&str>) -> String {
    let here = match current {
        Some(r) => format!(" You are in repo \"{r}\": its hits come first (pass repo: to look elsewhere)."),
        None => String::new(),
    };
    let repos = engine.visible_repos();
    let shown: Vec<&str> = repos.iter().take(80).map(String::as_str).collect();
    let more = if repos.len() > 80 { format!(" … and {} more", repos.len() - 80) } else { String::new() };
    format!(
        "indexio is a shared, pre-built index of {} repo(s): lexical + symbols + call graph + \
         semantic search over source and every other text file. Repos: {}{more}. Paths are \
         repo-relative. Your own uncommitted edits are synced to it before each call when the \
         team hook is installed, so results show your working tree over everyone's latest \
         default branch.\n\
         PREFER these tools over grep/rg/Glob/find/Read for anything in these repos: \
         code_search (\"hybrid\" for questions, \"lexical\" for identifiers/regex) or code_grep \
         instead of grep; find_symbol/who_calls for definitions and call sites, or \
         resolve_symbol for an exact id/ref then find_references/graph_traverse; list_files \
         instead of Glob; file_outline then read_span instead of reading whole files; \
         impact_of_symbol BEFORE changing a function/type, impact_of_diff AFTER editing (your synced worktree).{here}",
        repos.len(),
        shown.join(", "),
    )
}

fn result_response(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    })
}

/// The tools a session reaches for first (see `tools_list`).
const ALWAYS_LOAD: &[&str] = &["read_span", "code_grep", "file_outline", "code_search", "recall", "list_files"];

fn base_selector_props() -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert(
        "id".into(),
        json!({ "type": "string", "description": "opaque symbol ID from resolve_symbol" }),
    );
    m.insert(
        "ref".into(),
        json!({ "type": "string", "description": "source reference (repo:path:start-end) from resolve_symbol" }),
    );
    m.insert(
        "symbol".into(),
        json!({ "type": "string", "description": "qualified (Type::name) or bare symbol name" }),
    );
    m.insert(
        "compiler".into(),
        json!({ "type": "string", "description": "exact compiler symbol key (e.g. canonical SCIP moniker) in CompilerDoc postings; alias external_symbol. Exact lookup only: unknown/external compiler keys return unresolved with NO name-heuristic fallback; compiler refs/edges resolve with resolved_by=compiler, confidence=1.0" }),
    );
    m.insert(
        "external_symbol".into(),
        json!({ "type": "string", "description": "alias of 'compiler' (exact compiler symbol key / external symbol moniker; same exact lookup and no name fallback)" }),
    );
    m.insert(
        "repo".into(),
        json!({ "type": "string", "description": "restrict to this exact repo name" }),
    );
    m.insert(
        "path".into(),
        json!({ "type": "string", "description": "restrict to this repo-relative path" }),
    );
    m.insert("line".into(), json!({ "type": "integer", "minimum": 1, "description": "restrict to definitions containing this 1-based line" }));
    m.insert(
        "kind".into(),
        json!({ "type": "string", "description": "symbol kind filter: fn, method, struct, class, trait, enum, type, interface, ..." }),
    );
    m
}

fn selector_object_schema() -> Value {
    json!({
        "type": "object",
        "description": "selector object: one primary of id, compiler/external_symbol, symbol, or ref (ref may combine with a symbol name filter); narrow with repo/path/line/kind",
        "properties": Value::Object(base_selector_props()),
    })
}

fn graph_start_item_schema() -> Value {
    json!({ "anyOf": [{ "type": "string" }, selector_object_schema()] })
}

fn graph_start_schema() -> Value {
    let mut v = graph_start_item_schema();
    v["description"] = json!("one start selector: a string (ID, ref, or symbol name) or an object with one of id/ref/symbol/compiler (alias external_symbol) plus optional repo/path/line/kind filters");
    v
}

fn tools_list() -> Value {
    let string_prop = |desc: &str| json!({ "type": "string", "description": desc });
    let limit_prop =
        json!({ "type": "integer", "description": "max results (default 50)", "minimum": 1 });
    let selector_props = |extra: Vec<(&str, Value)>| {
        let mut m = base_selector_props();
        for (k, v) in extra {
            m.insert(k.to_string(), v);
        }
        Value::Object(m)
    };
    let tool = |name: &str, desc: &str, props: Value, required: &[&str]| {
        let mut t = json!({
            "name": name,
            "description": desc,
            "inputSchema": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        });
        // Claude Code defers MCP tools behind ToolSearch: these six were
        // loaded that way 72 times in two weeks (up to 10 times in one
        // session, again after each compaction) in 47 of 52 sessions, so
        // they come loaded (~1.3k tokens) and the rest stay deferred
        if ALWAYS_LOAD.contains(&name) {
            t["_meta"] = json!({ "anthropic/alwaysLoad": true });
        }
        if matches!(
            name,
            "resolve_symbol" | "find_references" | "graph_traverse" | "context_for_symbol" | "affected_tests" | "service_graph"
        ) {
            t["annotations"] =
                json!({ "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true });
        }
        t
    };
    json!({
        "tools": [
            tool(
                "code_search",
                "USE THIS INSTEAD OF grep/rg: ranked search over every indexed repo. mode lexical \
                 (default): exact identifiers, \"phrases\", /regex/, repo:/lang:/path: filters. mode \
                 hybrid: natural-language questions (exact + BM25 + semantic; use when unsure of \
                 the identifier). mode semantic: concepts only. mode graph (opt-in): graph-aware \
                 hybrid over lex/BM25/semantic seeds + precise non-heuristic graph expansion that \
                 pins exact identifier hits and reports coverage, truncation and ambiguity candidates \
                 (depth/fanout/graph_weight/scope options; rerank unsupported). Hits are `repo:path` + `line: \
                 snippet`; follow up with read_span. lines=N (lexical) lists up to N matching lines \
                 per file like `grep -n`.",
                json!({
                    "query": string_prop("search query"),
                    "limit": limit_prop,
                    "lines": json!({ "type": "integer", "description": "lexical: matching lines per file (default 1, max 100)", "minimum": 1 }),
                    "mode": json!({ "type": "string", "enum": ["lexical", "semantic", "hybrid", "graph"] }),
                    "rerank": json!({ "type": "boolean", "description": "hybrid only (default false); needs a configured rerank endpoint, otherwise no effect" }),
                    "fusion": json!({ "type": "string", "enum": ["rrf", "combmnz"], "description": "hybrid and graph (default rrf)" }),
                    "depth": json!({ "type": "integer", "minimum": 0, "description": "mode=graph only: graph expansion hops (default 1; 0 = seed fusion only)" }),
                    "fanout": json!({ "type": "integer", "minimum": 1, "description": "mode=graph only: max graph neighbors per frontier symbol per channel (default 8)" }),
                    "graph_weight": json!({ "type": "number", "minimum": 0, "description": "mode=graph only: graph score weight relative to normalized seed score (default 0.75)" }),
                    "scope": json!({ "type": "string", "enum": ["start_repos", "current", "all"], "description": "mode=graph only: graph neighbor scope (default start_repos = seed repos; current = session repo; all = all ACL-visible repos)" }),
                }),
                // not required: a call with code_grep's `pattern` (+ `repo`,
                // `path`) instead failed the harness's schema check
                &[],
            ),
            tool(
                "semantic_search",
                "Pure vector search over code chunks for natural-language concept queries \
                 when the identifier is unknown. For identifiers or regex use code_search.",
                json!({
                    "query": string_prop("natural-language query"),
                    "k": json!({ "type": "integer", "description": "nearest chunks (default 10)", "minimum": 1 }),
                }),
                &["query"],
            ),
            tool(
                "code_grep",
                "`grep -n` over every indexed repo instead of grep/rg: up to `lines` matching lines \
                 per file (default 20), files ranked. Regex; append ` repo:X path:Y` filters to the \
                 pattern to narrow.",
                json!({
                    "pattern": string_prop("regex (may end with repo:/path:/lang: filters)"),
                    "repo": string_prop("only this repo (optional; same as a repo: filter)"),
                    "path": string_prop("only paths containing this (optional; same as a path: filter)"),
                    "head_limit": json!({ "type": "integer", "description": "alias of lines (Grep's name for it)", "minimum": 1 }),
                    "limit": limit_prop,
                    "lines": json!({ "type": "integer", "description": "matching lines per file (default 20, max 100)", "minimum": 1 }),
                }),
                &["pattern"],
            ),
            tool(
                "list_files",
                "USE THIS INSTEAD OF Glob/find/ls: indexed paths matching a glob (`**/*.rs`, \
                 `src/**/handler*`) or a substring, optionally in one repo; folded per directory.",
                json!({
                    "pattern": string_prop("glob (* ? **) or substring, case-insensitive; omitted = every file"),
                    "repo": string_prop("only this repo (optional)"),
                    "limit": json!({ "type": "integer", "minimum": 1, "description": "max paths (default 200)" }),
                }),
                &[],
            ),
            tool(
                "find_symbol",
                "Where a function/method/class/struct/trait/enum/type is DEFINED (exact name; longer \
                 names containing it only when none matches exactly, and then flagged), instead of grepping for `fn name` / `def name` / `class name`. Rows \
                 read `start-end: signature`; read_span with that start returns the definition. \
                 Your repo first; a common name lists your repo and counts the others (pass repo: \
                 to list one).",
                json!({ "name": string_prop("symbol name"), "repo": string_prop("only this repo (substring)") }),
                &["name"],
            ),
            tool(
                "who_calls",
                "Call sites of a function/method (name-based call graph; qualifiers that cannot be \
                 a repo definition, such as `tokio::spawn`, are left out), instead of grepping for \
                 `name(`. Transitive blast radius: impact_of_symbol.",
                json!({ "name": string_prop("callee name"), "repo": string_prop("only this repo (substring)") }),
                &["name"],
            ),
            tool(
                "resolve_symbol",
                "Resolve an exact symbol handle before trusting callers or blast radius. Pass one of `id` \
                 (opaque symbol ID), `compiler` (exact compiler symbol key, alias `external_symbol`, from \
                 CompilerDoc postings), `ref` (source reference repo:path:start-end; may combine with a \
                 symbol name filter), or `symbol` (qualified Type::name or bare name), optionally narrowed by \
                 repo/path/line/kind. Compiler keys resolve exactly (compiler refs/edges carry \
                 resolved_by=compiler, confidence=1.0); an unknown or external-only compiler key returns \
                 unresolved with NO name-heuristic fallback. Returns one symbol with its ID, ref, signature \
                 and ranges, or ranked candidates with ambiguous:true and no guessed symbol. Non-semantic.",
                selector_props(vec![(
                    "limit",
                    json!({ "type": "integer", "minimum": 1, "description": "max candidates returned when ambiguous (default 20)" }),
                )]),
                &[],
            ),
            tool(
                "find_references",
                "Typed incoming references to ONE exact symbol selected by `id`, `compiler` (exact compiler \
                 symbol key, alias `external_symbol`), `ref`, or `symbol` (plus repo/path/line/kind filters). \
                 Compiler-key refs and exact target bindings carry resolved_by=compiler and confidence=1.0. \
                 An unknown/external compiler target returns resolved:false, empty references and \
                 fallback_used:false (no name fallback). Returns real columns, snippets, enclosing symbol, \
                 resolution confidence, deterministic offset/limit pages, and fallback/coverage metadata. \
                 Ambiguous selectors return candidates and no references. Non-semantic.",
                selector_props(vec![
                    ("scope", json!({ "type": "string", "enum": ["repo", "current", "all"], "description": "repo: same repo (default); current: session repo; all: cross-repo opt-in" })),
                    ("ref_kinds", json!({ "type": "array", "items": { "type": "string", "enum": ["call", "type", "value", "inherit", "implement", "import"] }, "description": "reference kinds to include (default: all; import adds import sites)" })),
                    ("include_heuristic", json!({ "type": "boolean", "description": "include heuristic name-only matches (default false)" })),
                    ("offset", json!({ "type": "integer", "minimum": 0, "description": "pagination offset (default 0)" })),
                    ("limit", json!({ "type": "integer", "minimum": 1, "description": "max references per page (default from query)" })),
                ]),
                &[],
            ),
            tool(
                "graph_traverse",
                "Bounded typed graph walk from one (`start`) or more (`starts`) selectors (strings or \
                 {id|ref|symbol|compiler|external_symbol, repo, path, line, kind} objects — pass compiler keys \
                 as object compiler or external_symbol fields). Exact compiler-key edges resolve with \
                 resolved_by=compiler, confidence=1.0; external compiler refs with no visible indexed target \
                 are not followed via name fallback. Walk calls, references, imports, \
                 containment, or implementation edges in/out with depth/node/edge/fanout budgets, \
                 pagination and explicit truncation. Cross-repo traversal only when `scope` opts in. Non-semantic.",
                json!({
                    "start": graph_start_schema(),
                    "starts": { "type": "array", "items": graph_start_item_schema(), "description": "start selectors (strings or objects with id/ref/symbol/compiler/external_symbol); alternative to start" },
                    "edge_types": { "type": "array", "items": { "type": "string" }, "description": "edge types to follow (default: calls): calls, references, imports, containment, inheritance, types, values" },
                    "direction": { "type": "string", "enum": ["in", "out"], "description": "in (callers/importers) or out (callees/dependencies); default in" },
                    "depth": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_DEPTH, "description": "max hops from start nodes (default 2, clamped to max 12)" }),
                    "scope": json!({ "type": "string", "enum": ["start_repos", "current", "all"], "description": "repository scope: start_repos (default), current, or all (cross-repo opt-in)" }),
                    "include_heuristic": json!({ "type": "boolean", "description": "include heuristic edges (default false)" }),
                    "max_nodes": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_NODES, "description": "node budget (default 100, clamped to max 10000)" }),
                    "max_edges": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_EDGES, "description": "edge budget (default 300, clamped to max 50000)" }),
                    "max_fanout": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_FANOUT, "description": "max edges per expanded node (default 100, clamped to max 2000)" }),
                    "offset": json!({ "type": "integer", "minimum": 0, "description": "edge/node pagination offset (default 0)" }),
                    "limit": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_LIMIT, "description": "page size (default 100, clamped to max 5000)" }),
                }),
                &[],
            ),
            tool(
                "index_stats",
                "What is indexed and how fresh: repos grouped by sync date (folders that \
                 differ from root/name spelled out), file/shard counts, last week's usage.",
                json!({}),
                &[],
            ),
            tool(
                "recall",
                "Search past conversation and command output: every Claude Code session on this \
                 machine (this one included, minutes old) is indexed: requests, answers, tool calls, \
                 the first lines of results, compaction summaries; so is every long command output \
                 kept by `indexio run` (builds, tests, scripts). USE THIS INSTEAD OF re-deriving or \
                 asking again: earlier decisions, findings, commands that worked, what a build said, \
                 what another session did here; especially after a context compaction. Hits are \
                 `sessions:<project>/<session>.md` or `runs:<repo>/<log>` + `line: text`; a lone \
                 hit comes with its exchange, else read_span for it. brief:true: whole \
                 session summaries instead (asks, files, commits, outcome); query \"\" = latest here.",
                json!({
                    "query": string_prop("what to look for (natural language or exact words)"),
                    "limit": json!({ "type": "integer", "minimum": 1, "description": "max hits (default 8; brief 2)" }),
                    "brief": json!({ "type": "boolean" }),
                    "all_projects": json!({ "type": "boolean", "description": "every project's sessions (default: this project first)" }),
                }),
                &["query"],
            ),
            tool(
                "refresh_index",
                "Delta re-index a repo (or all) from its WORKING TREE (uncommitted edits and new \
                 files included), embed what changed, reload. Your own repo refreshes itself; call \
                 this for other repos or when results look stale.",
                json!({
                    "repo": string_prop("only this repo (optional; default all)"),
                    "embed": json!({ "type": "boolean", "description": "also embed changed repos (default true)" }),
                    "worktree": json!({ "type": "boolean", "description": "index the working tree (default true); false = committed HEAD only" }),
                }),
                &[],
            ),
            tool(
                "impact_of_symbol",
                "Blast radius of changing symbols: reverse call graph across ALL repos (depth 1 = \
                 direct callers, 2 = their callers). Pass 'names' for the legacy name-based walk, or \
                 exact 'targets' / 'symbol_ids' from resolve_symbol to avoid same-name collisions. \
                 Definitions, then call sites per file with the enclosing caller. Use BEFORE editing a function/method/type.",
                json!({
                    "names": json!({ "type": "array", "items": { "type": "string" }, "description": "symbol names to start from" }),
                    "targets": json!({ "type": "array", "items": { "anyOf": [{ "type": "string" }, selector_object_schema()] }, "description": "exact selectors (id/ref/symbol strings or {id|ref|symbol|compiler|external_symbol, ...} objects; compiler keys resolve exactly with no name fallback) for graph-based impact" }),
                    "symbol_ids": json!({ "type": "array", "items": { "type": "string" }, "description": "exact symbol IDs returned by resolve_symbol" }),
                    "depth": json!({ "type": "integer", "minimum": 1, "maximum": IMPACT_MAX_DEPTH, "description": "reverse-call hops (default 2, clamped to max 12)" }),
                    "max_sites": json!({ "type": "integer", "minimum": 1, "maximum": IMPACT_MAX_SITES, "description": "stop after this many call sites (default 500, max 50000)" }),
                    "max_fanout": json!({ "type": "integer", "minimum": 1, "maximum": GRAPH_TRAVERSE_MAX_FANOUT, "description": "max call sites followed per symbol (default 200, max 2000)" }),
                    "scope": { "type": "string", "enum": ["start_repos", "current", "all"], "description": "exact-target repository scope (default all): start_repos, current, or all" },
                }),
                &[],
            ),
            tool(
                "impact_of_diff",
                "Impact of a change: maps a unified diff to the definitions it touches, walks their \
                 callers across all repos, lists importers of the changed files. Pass `diff`, or \
                 omit it to diff the repo's working tree against `base` (HEAD). Use AFTER editing \
                 to find what to update.",
                json!({
                    "repo": string_prop("registered repo name"),
                    "diff": string_prop("unified diff text (optional: omit to diff the working tree)"),
                    "base": string_prop("git ref to diff against (default HEAD)"),
                    "depth": json!({ "type": "integer", "minimum": 1, "maximum": IMPACT_MAX_DEPTH, "description": "reverse-call hops (default 2, clamped to max 12)" }),
                    "max_sites": json!({ "type": "integer", "minimum": 1, "maximum": IMPACT_MAX_SITES, "description": "stop after this many call sites (default 500, max 50000)" }),
                }),
                &["repo"],
            ),
            tool(
                "file_outline",
                "USE THIS BEFORE READING A FILE: every definition with kind, scope and start-end \
                 lines in a few hundred tokens (an indented row without a kind is a method); then \
                 read_span only the lines you need.",
                json!({
                    "repo": string_prop("registered repo name (default: this session's repo)"),
                    "path": string_prop("repo-relative file path"),
                }),
                &["path"],
            ),
            tool(
                "read_span",
                "USE THIS INSTEAD OF reading a whole file: lines [start, end] (max 400) from the \
                 index, or the definition of a symbol `id` or `ref` from resolve_symbol. Without \
                 `end`: the symbol/definition range, else 60 lines. Rows are `N<TAB>text`; N appears \
                 on the first, the last and every 5th line (other rows start with the tab).",
                json!({
                    "repo": string_prop("registered repo name (default: this session's repo)"),
                    "path": string_prop("repo-relative file path"),
                    "start": json!({ "type": "integer", "minimum": 1, "description": "first line (1-based; default 1; for id/ref defaults to symbol start)" }),
                    "end": json!({ "type": "integer", "minimum": 1, "description": "last line inclusive (default: end of the definition at start, else start+59)" }),
                    "id": string_prop("opaque symbol ID from resolve_symbol (alternative to path)"),
                    "ref": string_prop("source reference repo:path:start-end from resolve_symbol (alternative to path)"),
                }),
                &[],
            ),
            tool(
                "context_for_symbol",
                "Token-budgeted context bundle for ONE symbol selector (id, ref, symbol, or exact compiler \
                 key `compiler` / `external_symbol` plus optional repo/path/line/kind): target source span, \
                 docs, signature, callers, callees, implementations, imports, and related tests with witness \
                 sites. Ambiguity never guesses: status=ambiguous with candidates (no source/relations) — \
                 pick an exact id/ref or compiler key; unknown/external compiler keys return unresolved \
                 without name fallback. Non-semantic and read-only. Use after find_symbol/resolve_symbol to \
                 see everything relevant to a symbol in one bounded call instead of several reads/greps.",
                selector_props(vec![
                    ("max_tokens", json!({ "type": "integer", "minimum": 1, "description": "token budget (~4 chars/token) over serialized JSON bundle (default 2000)" })),
                    ("max_bytes", json!({ "type": "integer", "minimum": 1, "description": "byte budget over serialized JSON bundle (default 32768)" })),
                    ("max_source_lines", json!({ "type": "integer", "minimum": 1, "description": "max lines of target source span returned (default 120)" })),
                    ("max_nodes", json!({ "type": "integer", "minimum": 1, "description": "max related graph nodes visited (default 64)" })),
                    ("max_edges", json!({ "type": "integer", "minimum": 1, "description": "max graph edges walked (default 160)" })),
                    ("max_candidates", json!({ "type": "integer", "minimum": 1, "description": "max candidates shown on ambiguity (default 20)" })),
                    ("max_imports", json!({ "type": "integer", "minimum": 1, "description": "max file imports listed (default 32)" })),
                    ("max_sites_per_item", json!({ "type": "integer", "minimum": 1, "description": "max witness sites per related symbol (default 3)" })),
                    ("max_doc_lines", json!({ "type": "integer", "minimum": 1, "description": "max doc comment lines (default 40)" })),
                    ("max_doc_chars", json!({ "type": "integer", "minimum": 1, "description": "max doc comment chars (default 2000)" })),
                    ("include_callers", json!({ "type": "boolean", "description": "include callers (default true)" })),
                    ("include_callees", json!({ "type": "boolean", "description": "include callees (default true)" })),
                    ("include_implementations", json!({ "type": "boolean", "description": "include implementations (default true)" })),
                    ("include_imports", json!({ "type": "boolean", "description": "include file imports (default true)" })),
                    ("include_docs", json!({ "type": "boolean", "description": "include doc comments (default true)" })),
                    ("include_related_tests", json!({ "type": "boolean", "description": "include related tests (default true)" })),
                    ("include_test_content_fallback", json!({ "type": "boolean", "description": "also find macro-wrapped test callers via bounded literal search (default true)" })),
                    ("include_heuristic", json!({ "type": "boolean", "description": "include heuristic name-only edges (default false)" })),
                    ("scope", json!({ "type": "string", "enum": ["repo", "all"], "description": "relation/caller scope: repo (target's repo, default) or all (all repos visible in this index view)" })),
                    ("format", json!({ "type": "string", "enum": ["text", "json"], "description": "output format (default session format; text = dense source+rows, json = full SymbolContext JSON)" })),
                ]),
                &[],
            ),
            tool(
                "affected_tests",
                "Tests affected by exact `targets`/`symbol_ids`, a unified `diff`, or `changed_files` \
                 (`repo` is required with diff or changed_files). Ranks tests via reverse graph walks \
                 with shortest witness chains, test flags/names/paths, importers and Cargo/package \
                 target ownership with runnable commands. Explicit ambiguity (ambiguous_targets with \
                 candidates, never traversed), unresolved_targets, input_issues, change_coverage, \
                 coverage/fallback reasons, truncated and limits_hit. Local diffs read post-change \
                 working-tree files; HTTP MCP reads the caller's ACL/overlay view. Non-semantic, read-only.",
                json!({
                    "targets": json!({ "type": "array", "items": { "anyOf": [{ "type": "string" }, selector_object_schema()] }, "description": "exact selectors (id/ref/symbol strings, or {id,ref,symbol,compiler,external_symbol,repo,path,line,kind} objects; compiler keys exact, no name fallback)" }),
                    "symbol_ids": json!({ "type": "array", "items": { "type": "string" }, "description": "exact symbol IDs from resolve_symbol (may be combined with targets)" }),
                    "repo": string_prop("repo name; required when diff or changed_files is given"),
                    "diff": string_prop("unified diff text; new-side symbol ranges are parsed from post-change content"),
                    "changed_files": json!({ "type": "array", "items": { "type": "string" }, "description": "changed repo-relative paths (requires repo; may be combined with diff)" }),
                    "depth": json!({ "type": "integer", "minimum": 1, "description": "max reverse traversal hops from roots (default 5, max 12)" }),
                    "scope": json!({ "type": "string", "enum": ["start_repos", "repo", "current", "all"], "description": "traversal/importer scope (default start_repos)" }),
                    "current_repo": string_prop("repo consulted only when scope is 'current' (default: session's current repo)"),
                    "edge_types": json!({ "type": "array", "items": { "type": "string" }, "description": "graph edge types (default: calls, types, values, inheritance)" }),
                    "include_heuristic": json!({ "type": "boolean", "description": "include heuristic name-only edges (default false)" }),
                    "max_targets": json!({ "type": "integer", "minimum": 1, "description": "max root symbols (default 64)" }),
                    "max_nodes": json!({ "type": "integer", "minimum": 1, "description": "max traversal nodes (default 2000)" }),
                    "max_edges": json!({ "type": "integer", "minimum": 1, "description": "max traversal edges (default 8000)" }),
                    "max_fanout": json!({ "type": "integer", "minimum": 1, "description": "max edges per node (default 200)" }),
                    "max_tests": json!({ "type": "integer", "minimum": 1, "description": "max tests returned (default 100)" }),
                    "max_witnesses_per_test": json!({ "type": "integer", "minimum": 1, "description": "max witness chains per test (default 3)" }),
                    "max_hops_per_witness": json!({ "type": "integer", "minimum": 1, "description": "max hops per witness chain (default 8)" }),
                    "max_importers_per_file": json!({ "type": "integer", "minimum": 1, "description": "max importers followed per changed file (default 100)" }),
                    "max_legacy_sites": json!({ "type": "integer", "minimum": 1, "description": "max legacy call sites inspected for fallback (default 200)" }),
                    "max_changed_files": json!({ "type": "integer", "minimum": 1, "description": "max diff/changed files processed (default 128)" }),
                    "package_fallback_per_package": json!({ "type": "integer", "minimum": 1, "description": "max package-fallback tests per package (default 24)" }),
                    "include_package_fallback": json!({ "type": "boolean", "description": "include package/build-target fallback tests with commands (default true)" }),
                    "include_test_content_fallback": json!({ "type": "boolean", "description": "also find macro-wrapped tests via bounded literal search in test files (default true)" }),
                    "max_content_sites_per_root": json!({ "type": "integer", "minimum": 1, "description": "max content-search test sites per root (default 80)" }),
                    "max_candidates": json!({ "type": "integer", "minimum": 1, "description": "max candidates per ambiguous selector (default 20)" }),
                    "format": json!({ "type": "string", "enum": ["text", "json"], "description": "output format (default session format; text = dense ranked tests/metadata, json = full AffectedTestsReport JSON)" }),
                }),
                &[],
            ),
            tool(
                "service_graph",
                "Cross-service facts extracted from shards: HTTP routes/clients (Express, Nest, axum, actix, Rocket, Flask, FastAPI, Spring/Feign), RPC/protobuf/gRPC services, DI bindings, config keys, and SQL readers/writers. One `op` selects lookup_routes, lookup_rpc, lookup_di, lookup_config, lookup_sql (filters + limit/cursor), match_fact (`fact_id`), match_targets (`kind` + fields), or trace (`fact_ids` + budgets). Textual facts and matches are HEURISTIC (never compiler precision); ambiguous matches return status=ambiguous and candidates without guessing. Every answer reports view generation, load counters, and bounded corrupt/stale doc issues. Reads only the live ACL/overlay view; non-semantic, read-only, deferred.",
                json!({
                    "op": json!({ "type": "string", "enum": ["lookup_routes", "lookup_rpc", "lookup_di", "lookup_config", "lookup_sql", "match_fact", "match_targets", "trace"], "description": "operation to run (required)" }),
                    "query": json!({ "type": "object", "description": "optional nested query object using landed query_api fields; top-level filter fields also accepted" }),
                    "fact_id": string_prop("match_fact: exact fact_id returned by a lookup or trace"),
                    "target": json!({ "type": "object", "description": "match_targets: {kind: http|rpc|dependency_injection|config|sql, ...fields}" }),
                    "kind": json!({ "type": "string", "enum": ["http", "rpc", "dependency_injection", "config", "sql"], "description": "match_targets target kind (with method/path/service/key/env_key/table etc.)" }),
                    "direction": json!({ "type": "string", "enum": ["client", "server", "definition", "provider", "consumer", "producer", "reader", "writer", "migration"], "description": "direction filter for lookup ops" }),
                    "method": string_prop("HTTP method filter (case-insensitive; normalized uppercase)"),
                    "path": string_prop("lookup_routes: exact canonical route path such as /users/{}"),
                    "path_contains": string_prop("lookup_routes: substring of canonical or raw route path"),
                    "host": string_prop("lookup_routes / http match_targets: host filter"),
                    "repo": string_prop("restrict lookups to repo name"),
                    "file_prefix": string_prop("restrict lookups to source path prefix"),
                    "protocol": json!({ "type": "string", "enum": ["grpc", "protobuf", "trpc", "unknown"], "description": "lookup_rpc protocol filter" }),
                    "service": string_prop("RPC service name (full package.Service or short name for lookup_rpc)"),
                    "key": string_prop("DI binding key or config key"),
                    "implementation": string_prop("DI provider implementation filter"),
                    "qualifier": string_prop("DI qualifier filter"),
                    "env_key": string_prop("config environment variable key filter"),
                    "operation": string_prop("SQL operation filter: select, insert, update, delete, create_table, alter_table, drop_table, truncate"),
                    "table": string_prop("SQL table filter (schema-qualified or bare name)"),
                    "fact_ids": json!({ "type": "array", "items": { "type": "string" }, "description": "trace start fact IDs" }),
                    "max_depth": json!({ "type": "integer", "minimum": 1, "description": "trace max depth (default 4, bounded)" }),
                    "max_nodes": json!({ "type": "integer", "minimum": 1, "description": "trace max nodes (default 100, bounded)" }),
                    "max_edges": json!({ "type": "integer", "minimum": 1, "description": "trace max edges (default 200, bounded)" }),
                    "max_neighbors_per_node": json!({ "type": "integer", "minimum": 1, "description": "trace max neighbors per node (default 64, bounded)" }),
                    "include_same_file": json!({ "type": "boolean", "description": "trace only: include non-causal same-file co-occurrence hops, explicitly labeled heuristic (default false)" }),
                    "limit": json!({ "type": "integer", "minimum": 1, "maximum": 500, "description": "lookup page size (default 50, max 200 default cap)" }),
                    "cursor": string_prop("lookup pagination cursor from next_cursor; bound to view generation and filters"),
                    "format": json!({ "type": "string", "enum": ["text", "json"], "description": "output format (default session format; text = dense rows, json = result + meta envelope)" }),
                }),
                &["op"],
            ),
        ]
    })
}

/// MCP tool result envelope: compact JSON as a single text block
/// (compact, not pretty — the consumer is a model, and whitespace is
/// paid for in tokens).
fn text_result(payload: Value) -> Value {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| payload.to_string());
    json!({ "content": [ { "type": "text", "text": text } ] })
}

/// MCP tool result envelope for an already-rendered text block.
fn plain_result(text: String) -> Value {
    json!({ "content": [ { "type": "text", "text": text } ] })
}

/// Per-call `format` override ("text" | "json"); default from the server.
fn opt_format(args: &Value, default: OutputFormat) -> Result<OutputFormat, (i64, String)> {
    match args.get("format") {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .and_then(OutputFormat::parse)
            .ok_or_else(|| invalid("'format' must be \"text\" or \"json\"")),
    }
}

fn invalid(msg: impl Into<String>) -> (i64, String) {
    (INVALID_PARAMS, msg.into())
}

/// The error for a `repo:path` the index does not hold, with the indexed
/// paths of that repo that share the file name (else the stem) appended as
/// `did you mean`. Agents guess paths from memory — a component under
/// `pages/` instead of `components/` — and without the hint the miss costs
/// a `list_files` round trip.
fn not_indexed(engine: &Engine, repo: &str, path: &str) -> (i64, String) {
    let mut msg = format!("{repo}:{path} is not indexed");
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let mut found: Vec<String> = Vec::new();
    for pattern in [format!("**/{name}"), format!("**/*{stem}*")] {
        if stem.is_empty() {
            break;
        }
        let (hits, _) = engine.list_paths(&pattern, Some(repo), 5);
        for (_, p) in hits {
            if p != path && !found.contains(&p) {
                found.push(p);
            }
        }
        if !found.is_empty() {
            break;
        }
    }
    if !found.is_empty() {
        msg.push_str("; did you mean ");
        msg.push_str(&found.join(", "));
    }
    (INVALID_PARAMS, msg)
}

/// Fallible internals (semantic plane embed/index I/O) map to -32603.
fn internal(msg: impl Into<String>) -> (i64, String) {
    (INTERNAL_ERROR, msg.into())
}

/// `repo:path`, the form every answer prints, pasted back as the path
///: the prefix is dropped when it names this repo.
fn strip_repo_prefix<'a>(repo: &str, path: &'a str) -> &'a str {
    path.strip_prefix(repo).and_then(|rest| rest.strip_prefix(':')).unwrap_or(path)
}

/// `code_grep`'s separate `repo` / `path` arguments as filters. A path that
/// starts with a registered repo's name (`Swarmio_cloud/src`, seen in
/// empty greps: no path inside the repo contains its name) or is absolute
/// under a registered repo becomes that repo plus the path inside it.
fn path_filter(engine: &Engine, repo: Option<&str>, path: Option<&str>) -> (Option<String>, Option<String>) {
    let (Some(p), Some(d)) = (path, engine.data_dir()) else {
        return (repo.map(str::to_string), path.map(str::to_string));
    };
    // a bare repo name as the path: the whole repo
    if repo.is_none() && p.len() > 1 && indexio_ingest::repo_state(d, p.trim_end_matches('/')).is_ok() {
        return (Some(p.trim_end_matches('/').to_string()), None);
    }
    if let Some((head, rest)) = p.split_once(['/', ':']) {
        if repo.is_none_or(|r| r == head) && head.len() > 1 && indexio_ingest::repo_state(d, head).is_ok() {
            let rest = rest.trim_start_matches('/');
            return (Some(head.to_string()), (!rest.is_empty()).then(|| rest.to_string()));
        }
    }
    let abs = std::path::Path::new(p);
    if abs.is_absolute() {
        if let Some(name) = repo_containing(d, abs) {
            if let Ok(st) = indexio_ingest::repo_state(d, &name) {
                let root = st.path.canonicalize().unwrap_or(st.path);
                let full = abs.canonicalize().unwrap_or_else(|_| abs.to_path_buf());
                if let Ok(rel) = full.strip_prefix(&root) {
                    let rel = rel.to_string_lossy().replace('\\', "/");
                    return (Some(name), (!rel.is_empty()).then_some(rel));
                }
            }
        }
    }
    (repo.map(str::to_string), Some(p.to_string()))
}

/// The (repo, repo-relative path) a file tool targets. `repo` may be left
/// out (16 failed calls a week did): then a `repo:path` path names it, an
/// absolute path under a registered repo resolves to it, and otherwise the
/// session's repo is meant.
fn file_target(engine: &Engine, args: &Value, current: Option<&str>) -> Result<(String, String), (i64, String)> {
    let path = req_str(args, "path")?;
    if let Some(repo) = args.get("repo").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        let path = strip_repo_prefix(repo, path);
        // `Swarmio_cloud/deploy/deploy.sh` in repo Swarmio_cloud: the path
        // from the folder above the checkout
        if let Some(rest) = path.strip_prefix(repo).and_then(|r| r.strip_prefix('/')) {
            if engine.file_version(repo, path).is_none() && engine.file_version(repo, rest).is_some() {
                return Ok((repo.to_string(), rest.to_string()));
            }
        }
        return Ok((repo.to_string(), path.to_string()));
    }
    let data_dir = engine.data_dir();
    if let (Some((head, rest)), Some(d)) = (path.split_once(':'), data_dir) {
        if head.len() > 1 && indexio_ingest::repo_state(d, head).is_ok() {
            return Ok((head.to_string(), rest.to_string()));
        }
    }
    let p = std::path::Path::new(path);
    if p.is_absolute() {
        if let Some(d) = data_dir {
            if let Some(name) = repo_containing(d, p) {
                if let Ok(st) = indexio_ingest::repo_state(d, &name) {
                    let root = st.path.canonicalize().unwrap_or(st.path);
                    let full = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
                    if let Ok(rel) = full.strip_prefix(&root) {
                        let rel = rel.to_string_lossy().replace('\\', "/");
                        return Ok((name, rel));
                    }
                }
            }
        }
    }
    if let Some(cur) = current.filter(|cur| engine.file_version(cur, path).is_some()) {
        return Ok((cur.to_string(), path.to_string()));
    }
    // not the session's file (or no session repo: 17 failed calls in two
    // weeks came from unregistered folders): the one repo that holds it
    let mut holders = engine.visible_repos().into_iter().filter(|r| engine.file_version(r, path).is_some());
    if let (Some(only), None) = (holders.next(), holders.next()) {
        return Ok((only, path.to_string()));
    }
    match current {
        Some(cur) => Ok((cur.to_string(), path.to_string())),
        None => Err(invalid("missing or invalid 'repo' parameter (this session is not in a registered repo)")),
    }
}

/// `repo` / `path` as separate arguments, the way Grep takes them (agents
/// send them; they used to be ignored), appended to a query as filters;
/// also returns the (repo, path) filters those arguments resolved to.
fn with_filters(engine: &Engine, args: &Value, query: &str) -> (String, Option<String>, Option<String>) {
    let arg = |k: &str| args.get(k).and_then(Value::as_str).filter(|v| !v.is_empty() && !v.contains(char::is_whitespace));
    let (repo_arg, path_arg) = path_filter(engine, arg("repo"), arg("path"));
    let mut query = query.to_string();
    if let Some(r) = &repo_arg {
        query.push_str(&format!(" repo:{r}"));
    }
    if let Some(p) = &path_arg {
        query.push_str(&format!(" path:{p}"));
    }
    (query, repo_arg, path_arg)
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, (i64, String)> {
    // the names agents reach for from the built-in tools:
    // `query` for a grep pattern, `symbol` for a symbol name, `file` for a path
    let alias = match key {
        "pattern" => Some("query"),
        "name" => Some("symbol"),
        "path" => Some("file"),
        _ => None,
    };
    args.get(key)
        .or_else(|| alias.and_then(|a| args.get(a)))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(format!("missing or invalid '{key}' parameter")))
}

fn opt_limit(args: &Value) -> Result<usize, (i64, String)> {
    match args.get("limit") {
        None | Some(Value::Null) => Ok(DEFAULT_LIMIT),
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= 1)
            .map(|n| n as usize)
            .ok_or_else(|| invalid("'limit' must be a positive integer")),
    }
}

fn opt_usize(args: &Value, key: &str, default: usize) -> Result<usize, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= 1)
            .map(|n| n as usize)
            .ok_or_else(|| invalid(format!("'{key}' must be a positive integer"))),
    }
}

/// index_stats payload: EngineStats plus per-repo freshness.
fn stats_payload(engine: &Engine) -> Value {
    let stats = engine.stats();
    let mut v = serde_json::to_value(&stats).expect("EngineStats is Serialize");
    if let Some(dir) = engine.data_dir() {
        let detail: Vec<Value> = stats
            .repos
            .iter()
            .map(|name| match indexio_ingest::repo_state(dir, name) {
                Ok(st) => json!({
                    "name": name, "path": st.path.display().to_string(),
                    "commit": st.last_commit, "indexed_at": st.indexed_at, "plain": st.is_plain(),
                }),
                Err(_) => json!({ "name": name }),
            })
            .collect();
        v["repos_detail"] = Value::Array(detail);
    }
    v
}

/// Files the semantic plane may lack before index_stats says so: docs that
/// chunk to nothing (empty `__init__.py`) never get a row.
const UNEMBEDDED_NOTE_ABOVE: usize = 100;

/// index_stats lines for a semantic plane that is failing to update or is
/// missing many files (empty when healthy). Embeds run on background
/// threads, so this is the one place such a failure becomes visible.
fn semantic_health(engine: &Engine, data_dir: &std::path::Path, model_id: &str) -> String {
    let mut s = String::new();
    if let Some((msg, age)) = indexio_embed::pipeline::last_embed_error(data_dir, model_id) {
        s.push_str(&format!(
            "\nsemantic plane: the last embed failed {} min ago: {msg}",
            age.as_secs() / 60
        ));
    }
    if let Ok(missing) = indexio_embed::pipeline::unembedded_docs(engine.shard_set(), data_dir, model_id) {
        if missing.len() > UNEMBEDDED_NOTE_ABOVE {
            s.push_str(&format!(
                "\nsemantic plane: {} files have no vectors yet (hybrid/semantic search misses them until the background repair embeds them)",
                missing.len()
            ));
        }
    }
    s
}

/// index_stats as text.
fn stats_text(engine: &Engine) -> String {
    let stats = engine.stats();
    let mut detail = Vec::new();
    if let Some(dir) = engine.data_dir() {
        for name in &stats.repos {
            if let Ok(st) = indexio_ingest::repo_state(dir, name) {
                detail.push((
                    name.clone(),
                    st.path.display().to_string(),
                    st.last_commit.clone().unwrap_or_default(),
                    st.indexed_at.clone(),
                    st.is_plain(),
                ));
            }
        }
    }
    mcp_text::stats(&stats, &detail)
}

/// One usage line (see [`McpServer::log_usage`]); `via` marks a call that
/// did not come over MCP (`"shell"`: a read the shell hooks served through
/// `indexio tool`), which `indexio usage` does not count as a session.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_usage_line(
    data_dir: &std::path::Path,
    repo: Option<&str>,
    tool: &str,
    ms: u64,
    bytes: usize,
    builtin: Option<u64>,
    ok: bool,
    via: Option<&str>,
) {
    // benchmarks and sweeps set INDEXIO_NO_USAGE so the stats stay real traffic
    if std::env::var_os("INDEXIO_NO_USAGE").is_some() {
        return;
    }
    let dir = data_dir.join("usage");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day = indexio_ingest::unix_to_iso_date(now);
    let mut line = json!({
        "ts": now, "pid": std::process::id(), "repo": repo,
        "tool": tool, "ms": ms, "bytes": bytes, "builtin": builtin, "ok": ok,
    });
    if let Some(v) = via {
        line["via"] = json!(v);
    }
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(format!("{day}.jsonl"))) {
        use std::io::Write as _;
        let _ = writeln!(f, "{line}");
    }
}

/// How long a semantic call waits for a sidecar warm-up in flight (the
/// warm-up takes under a second on a 2.3 GB plane; past this the call opens
/// the sidecars itself, as it always did).
const WARM_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

/// Counts a warm-up out when its thread ends, however it ends.
struct WarmDone(Arc<(Mutex<usize>, std::sync::Condvar)>);

impl Drop for WarmDone {
    fn drop(&mut self) {
        let (count, done) = &*self.0;
        let mut n = count.lock().unwrap_or_else(|e| e.into_inner());
        *n = n.saturating_sub(1);
        done.notify_all();
    }
}

/// Whether a call uses the semantic plane (the embedder and the sidecars).
fn wants_semantic(name: &str, args: &Value) -> bool {
    if name == "code_search" && args.get("mode").and_then(Value::as_str) == Some("graph") {
        return true;
    }
    if matches!(
        name,
        "resolve_symbol" | "find_references" | "graph_traverse" | "context_for_symbol" | "affected_tests" | "service_graph"
    ) {
        return false;
    }
    matches!(name, "semantic_search" | "recall")
        || args.get("mode").and_then(Value::as_str).is_some_and(|m| !m.eq_ignore_ascii_case("lexical"))
}

/// One tool call outside a server (`indexio tool`): the text the MCP tool
/// would return, or its error message. The shell hooks rewrite a read the
/// index can answer into this call, so the answer does not depend on the
/// session's MCP connection — a server that dropped, a subagent whose
/// indexio tools are deferred, an agent type without them all get it.
pub fn call_once(data_dir: &std::path::Path, name: &str, args: &Value, current: Option<&str>) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let engine = Engine::open(data_dir).map_err(|e| format!("opening index at {}: {e}", data_dir.display()))?;
    // the lexical tools never embed: skip loading the model
    let semantic = wants_semantic(name, args);
    let embedder: Arc<dyn Embedder> = if semantic {
        crate::select_embedder_or_fallback(data_dir)
    } else {
        Arc::new(indexio_embed::embed::HashEmbedder::new(512))
    };
    let reranker = crate::select_reranker_or_fallback();
    let read_seen = new_read_seen();
    let mut baseline = None;
    let out = call_tool(&engine, embedder.as_ref(), reranker.as_ref(), name, args, OutputFormat::Text, current, &read_seen, &mut baseline, true)
        .map(|v| {
            v["content"]
                .as_array()
                .map(|a| a.iter().filter_map(|c| c["text"].as_str()).collect::<Vec<_>>().join("\n"))
                .unwrap_or_default()
        })
        .map_err(|(_, m)| m);
    let bytes = out.as_ref().map_or(0, String::len);
    log_usage_line(data_dir, current, name, t0.elapsed().as_millis() as u64, bytes, baseline, out.is_ok(), Some("shell"));
    out
}

/// `baseline` receives the size of the harness's own tool's output for
/// the same call where one exists (see `usage`).
#[allow(clippy::too_many_arguments)]
fn call_tool(
    engine: &Engine,
    embedder: &dyn Embedder,
    reranker: &dyn Reranker,
    name: &str,
    args: &Value,
    format: OutputFormat,
    current: Option<&str>,
    read_seen: &ReadSeen,
    baseline: &mut Option<u64>,
    local_worktree: bool,
) -> Result<Value, (i64, String)> {
    let text = format == OutputFormat::Text;
    // Over-fetch so the session's own repo is never cut off by `limit`
    // before it is moved to the front (the engine collects every hit and
    // only truncates at the end, so this costs nothing extra).
    let fetch = |limit: usize| if current.is_some() { limit.saturating_mul(8).max(400) } else { limit };
    match name {
        "code_search" => {
            let (q_full, repo_arg, _path_arg) = with_filters(engine, args, req_str(args, "query").or_else(|_| req_str(args, "pattern"))?);
            let q = q_full.as_str();
            let limit = opt_limit(args)?;
            let mode_str = match args.get("mode") {
                None | Some(Value::Null) => "lexical",
                Some(v) => v
                    .as_str()
                    .ok_or_else(|| invalid("'mode' must be a string"))?,
            };
            let graph_mode = mode_str == "graph";
            let mode = if graph_mode {
                SearchMode::Lexical
            } else {
                SearchMode::parse(mode_str).map_err(invalid)?
            };
            let rerank = match args.get("rerank") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err(invalid("'rerank' must be a boolean")),
            };
            if rerank && graph_mode {
                return Err(invalid("rerank=true is not supported with mode=graph (pinned exact hits keep fixed order); omit rerank or use mode=hybrid"));
            }
            if rerank && mode != SearchMode::Hybrid {
                return Err(invalid("rerank=true requires mode=hybrid"));
            }
            let fusion = match args.get("fusion") {
                None | Some(Value::Null) => FusionAlgo::Rrf,
                Some(v) => {
                    let f = v
                        .as_str()
                        .ok_or_else(|| invalid("'fusion' must be a string"))?;
                    FusionAlgo::parse(f).map_err(invalid)?
                }
            };
            if fusion != FusionAlgo::Rrf && mode != SearchMode::Hybrid && !graph_mode {
                return Err(invalid("fusion requires mode=hybrid"));
            }
            if graph_mode {
                return code_search_graph(
                    engine, embedder, q, args, limit, fusion, repo_arg, current, format, baseline,
                );
            }
            let lines = opt_usize(args, "lines", 1)?.clamp(1, MAX_LINES_PER_FILE);
            match mode {
                SearchMode::Lexical => {
                    let query = indexio_query::parse(q)
                        .map(|query| without_transcripts(query, q))
                        .map_err(|e| invalid(format!("invalid query: {e}")))?;
                    let mut res = engine.search_lines(&query, fetch(limit), lines);
                    // `a|b|c`, `width: 3[5-9]` — a grep-style
                    // pattern handed to lexical mode as if it were code_grep;
                    // as literal text it matches nothing, so run it as the
                    // regex it is
                    let mut as_regex = false;
                    if res.hits.is_empty() && query.regexes.is_empty() && looks_like_regex(q) {
                        if let Ok(rq) = grep_query(q) {
                            let r2 = engine.search_lines(&rq, fetch(limit), lines);
                            if !r2.hits.is_empty() {
                                res = r2;
                                as_regex = true;
                            }
                        }
                    }
                    *baseline = Some(grep_baseline(&res.hits, current));
                    let folded = if wants_sessions(q) {
                        res.hits.truncate(limit);
                        Folded::default()
                    } else {
                        fold_other_repos(&mut res.hits, current, limit, OTHER_REPO_ROWS)
                    };
                    if as_regex {
                        if text {
                            let mut out = String::from("no literal match; treated as a regex:\n");
                            out.push_str(&mcp_text::hits(&res.hits, true, res.truncated, "hits"));
                            out.push_str(&folded.note());
                            return Ok(plain_result(out));
                        }
                        let mut v = crate::serve::search_result_to_json(&res);
                        v["fallback"] = json!("regex");
                        return Ok(text_result(v));
                    }
                    // several words and nothing matches them
                    // all — the model meant "any of these"; answer with the
                    // hybrid ranking instead of an empty result it retries
                    if res.hits.is_empty()
                        && query.literals.len() >= 2
                        && query.regexes.is_empty()
                        && !wants_sessions(q)
                    {
                        let scope = repo_scope(engine, q);
                        if let Ok(mut fused) = engine.search_hybrid_in(q, limit.saturating_mul(2), embedder, FusionAlgo::Rrf, scope.as_deref()) {
                            fused.retain(|h| h.hit.repo != crate::sessions::REPO);
                            // a guess, not a grep: a short list, and other
                            // repos folded like the literal answer
                            let mut folded = Folded::default();
                            if let Some(cur) = current {
                                let (mut here, rest): (Vec<_>, Vec<_>) = fused.into_iter().partition(|h| h.hit.repo == cur);
                                if here.is_empty() {
                                    here.extend(rest);
                                } else {
                                    let (kept, left) = split_other_rows(rest, OTHER_REPO_ROWS, |h| (&h.hit.repo, &h.hit.path));
                                    folded.rows = left.len();
                                    folded.repos = left.iter().map(|h| h.hit.repo.as_str()).collect::<std::collections::HashSet<_>>().len();
                                    here.extend(kept);
                                }
                                fused = here;
                            }
                            fused.truncate(limit.min(FALLBACK_ROWS));
                            if !fused.is_empty() {
                                // a hybrid answer has no built-in equivalent
                                // (the literal grep it replaces was empty)
                                *baseline = None;
                                if text {
                                    let mut out = String::from("no line has every word; ranked by any of them (hybrid):\n");
                                    out.push_str(&mcp_text::hybrid_hits(&fused, "hits"));
                                    out.push_str(&folded.note());
                                    return Ok(plain_result(out));
                                }
                                return Ok(text_result(json!({
                                    "fallback": "hybrid",
                                    "hits": fused.iter().map(crate::serve::hybrid_hit_to_json).collect::<Vec<_>>(),
                                })));
                            }
                        }
                    }
                    if text {
                        let mut out = mcp_text::hits(&res.hits, true, res.truncated, "hits");
                        out.push_str(&folded.note());
                        return Ok(plain_result(out));
                    }
                    Ok(text_result(crate::serve::search_result_to_json(&res)))
                }
                SearchMode::Semantic => {
                    let scope = repo_scope(engine, q);
                    let mut hits = engine
                        .search_semantic_in(q, fetch(limit), embedder, scope.as_deref())
                        .map_err(|e| internal(format!("semantic search failed: {e}")))?;
                    prefer_repo(&mut hits, current, limit);
                    if text {
                        return Ok(plain_result(mcp_text::hits(&hits, false, false, "hits")));
                    }
                    Ok(text_result(
                        json!({ "hits": hits.iter().map(crate::serve::hit_to_json).collect::<Vec<_>>() }),
                    ))
                }
                SearchMode::Hybrid => {
                    let n = if current.is_some() { limit.saturating_mul(3) } else { limit.saturating_mul(2) };
                    let scope = repo_scope(engine, q);
                    // no explicit repo: the session's own repo gets a pass of
                    // its own — in the global ranking a sibling corpus can
                    // push every one of its rows out (for hybrid)
                    let own = current.filter(|_| scope.is_none() && !rerank && !wants_sessions(q));
                    let (fused, scoped) = std::thread::scope(|s| {
                        let scoped = own.map(|cur| s.spawn(move || engine.search_hybrid_in(q, limit, embedder, fusion, Some(cur))));
                        let fused = if rerank {
                            engine
                                .search_hybrid_fused_reranked(q, n, embedder, reranker, fusion)
                                .map_err(|e| internal(format!("hybrid rerank failed: {e}")))
                        } else {
                            engine
                                .search_hybrid_in(q, n, embedder, fusion, scope.as_deref())
                                .map_err(|e| internal(format!("hybrid search failed: {e}")))
                        };
                        (fused, scoped.and_then(|h| h.join().ok()).and_then(Result::ok))
                    });
                    let mut fused = fused?;
                    if !wants_sessions(q) {
                        fused.retain(|h| h.hit.repo != crate::sessions::REPO);
                    }
                    let mut folded = Folded::default();
                    if let Some(cur) = current {
                        // stable: the fused order is kept inside each half
                        let (mut here, rest): (Vec<_>, Vec<_>) =
                            fused.into_iter().partition(|h| h.hit.repo == cur);
                        match scoped.filter(|s| !s.is_empty()) {
                            Some(own_hits) => {
                                here = own_hits;
                                let (kept, left) = split_other_rows(rest, OTHER_REPO_ROWS, |h| (&h.hit.repo, &h.hit.path));
                                folded.rows = left.len();
                                folded.repos = left.iter().map(|h| h.hit.repo.as_str()).collect::<std::collections::HashSet<_>>().len();
                                here.truncate(limit.saturating_sub(kept.len().min(limit / 2)));
                                here.extend(kept);
                            }
                            None => here.extend(rest),
                        }
                        fused = here;
                    }
                    fused.truncate(limit);
                    if text {
                        let mut out = mcp_text::hybrid_hits(&fused, "hits");
                        out.push_str(&folded.note());
                        return Ok(plain_result(out));
                    }
                    Ok(text_result(
                        json!({ "hits": fused.iter().map(crate::serve::hybrid_hit_to_json).collect::<Vec<_>>() }),
                    ))
                }
            }
        }
        "semantic_search" => {
            let q = req_str(args, "query")?;
            let k = opt_usize(args, "k", 10)?;
            let mut hits = engine
                .search_semantic(q, fetch(k), embedder)
                .map_err(|e| internal(format!("semantic search failed: {e}")))?;
            prefer_repo(&mut hits, current, k);
            if text {
                return Ok(plain_result(mcp_text::hits(&hits, false, false, "hits")));
            }
            Ok(text_result(
                json!({ "hits": hits.iter().map(crate::serve::hit_to_json).collect::<Vec<_>>() }),
            ))
        }
        "code_grep" => {
            let (pattern, repo_arg, path_arg) = with_filters(engine, args, req_str(args, "pattern")?);
            let pattern = pattern.as_str();
            let limit = opt_limit(args)?;
            // Grep's `head_limit` (agents send it) caps the lines per file too
            let default_lines = match args.get("head_limit").and_then(Value::as_u64) {
                Some(n) if args.get("lines").is_none() => (n as usize).max(1),
                _ => GREP_LINES_PER_FILE,
            };
            let lines = opt_usize(args, "lines", default_lines)?.clamp(1, MAX_LINES_PER_FILE);
            // an unbalanced parenthesis (`):.*=>` meaning a literal `)`) is
            // escaped and retried instead of failing the call
            // a lookaround (unsupported by the regex engine; 4 failed calls in
            // two weeks) is dropped: the answer is a superset, and says so
            let (query, note) = match grep_query(pattern) {
                Ok(q) => (q, None),
                Err(e) => {
                    let retry = [
                        (escape_unbalanced_parens(pattern), "unbalanced parenthesis treated as literal:\n"),
                        (strip_lookarounds(pattern), "lookaround is unsupported and was dropped, so lines it would exclude are listed too:\n"),
                    ];
                    match retry.into_iter().find_map(|(fixed, note)| Some((grep_query(&fixed?).ok()?, Some(note)))) {
                        Some(found) => found,
                        None => return Err(invalid(format!("invalid pattern: {e}"))),
                    }
                }
            };
            let mut res = engine.search_lines(&query, fetch(limit), lines);
            let mut note: Option<String> = note.map(str::to_string);
            // `\\.` where `\.` was meant (an escape doubled on the way into
            // JSON, 1 in 9 empty greps): it asks for a literal backslash, so
            // an empty answer is retried with the escapes undoubled
            if res.hits.is_empty() && pattern.contains("\\\\") {
                let undoubled = pattern.replace("\\\\", "\\");
                if let Ok(q) = grep_query(&undoubled) {
                    let retry = engine.search_lines(&q, fetch(limit), lines);
                    if !retry.hits.is_empty() {
                        res = retry;
                        note = Some("doubled backslashes read as single escapes (`\\\\.` -> `\\.`):\n".to_string());
                    }
                }
            }
            *baseline = Some(grep_baseline(&res.hits, current));
            let folded = fold_other_repos(&mut res.hits, current, limit, OTHER_REPO_ROWS);
            if text {
                let mut body = mcp_text::hits(&res.hits, true, res.truncated, "matches") + &folded.note();
                // an empty answer under a path filter that names no indexed
                // file is a wrong path, not proof the code is absent
                if res.hits.is_empty() {
                    if let Some(p) = &path_arg {
                        if indexio_query::path_alternatives(p).split('|').all(|alt| engine.list_paths(alt, repo_arg.as_deref(), 1).0.is_empty()) {
                            body.push_str(&format!(" (no indexed file path contains '{p}'{}; try list_files)", repo_arg.as_deref().map(|r| format!(" in {r}")).unwrap_or_default()));
                        }
                    }
                }
                return Ok(plain_result(match note {
                    Some(n) => format!("{n}{body}"),
                    None => body,
                }));
            }
            Ok(text_result(crate::serve::search_result_to_json(&res)))
        }
        "list_files" => {
            // no pattern (a worker sent `{}`) lists the session's repo, not an error
            let pattern = match args.get("pattern") {
                None | Some(Value::Null) => "**",
                Some(v) => v.as_str().ok_or_else(|| invalid("'pattern' must be a string"))?,
            };
            let repo = match args.get("repo") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_str().ok_or_else(|| invalid("'repo' must be a string"))?),
            };
            let limit = opt_usize(args, "limit", 200)?;
            let (mut files, truncated) = match (repo, current) {
                (None, Some(cur)) => {
                    // the session's repo first, then everything else
                    let (mut files, t1) = engine.list_paths(pattern, Some(cur), limit);
                    let (others, t2) = engine.list_paths(pattern, None, limit);
                    let mut truncated = t1 || t2;
                    for f in others {
                        if f.0 == cur {
                            continue;
                        }
                        if files.len() >= limit {
                            truncated = true;
                            break;
                        }
                        files.push(f);
                    }
                    (files, truncated)
                }
                _ => engine.list_paths(pattern, repo, limit),
            };
            if repo.is_none() {
                files.retain(|(r, _)| r != crate::sessions::REPO);
            }
            // Glob lists the session's repo (all of them without one) as
            // absolute paths, one per line
            let mut roots: HashMap<String, usize> = HashMap::new();
            let mut root_len = |r: &str| -> usize {
                if let Some(n) = roots.get(r) {
                    return *n;
                }
                let n = engine
                    .data_dir()
                    .and_then(|d| indexio_ingest::repo_state(d, r).ok())
                    .map_or(0, |st| st.path.as_os_str().len());
                roots.insert(r.to_string(), n);
                n
            };
            let listed: Vec<(&str, &str)> = files
                .iter()
                .filter(|(r, _)| current.is_none_or(|c| c == r))
                .map(|(r, p)| (r.as_str(), p.as_str()))
                .collect();
            let mut b = 0u64;
            for (r, p) in &listed {
                b += crate::usage::glob_bytes(std::iter::once(*p), root_len(r));
            }
            *baseline = Some(b);
            if text {
                return Ok(plain_result(mcp_text::files(&files, truncated)));
            }
            Ok(text_result(json!({
                "files": files.iter().map(|(r, p)| json!({ "repo": r, "path": p })).collect::<Vec<_>>(),
                "truncated": truncated,
            })))
        }
        "find_symbol" => {
            let name = req_str(args, "name")?;
            let repo = opt_repo(args)?;
            let mut hits = engine.find_symbol(name, fetch(DEFAULT_LIMIT).max(HUB_FETCH));
            // no definition has exactly this name: the rows are longer names
            let fallback = indexio_query::is_substring_fallback(&hits);
            // a grep for `fn name` in the session's repo: the definition lines
            *baseline = Some(grep_baseline(&hits, current));
            let note = focus_repo(&mut hits, current, repo.as_deref(), DEFAULT_LIMIT, "definitions");
            if text {
                // definition end lines for the first hits (one cached parse per file)
                let ends: HashMap<(String, String, u32), u32> = hits
                    .iter()
                    .take(RANGE_HITS)
                    .filter_map(|h| {
                        let (s, e) = engine.definition_range(&h.repo, &h.path, h.line)?;
                        (s == h.line).then_some(((h.repo.clone(), h.path.clone(), h.line), e))
                    })
                    .collect();
                let end_of = |h: &indexio_types::SearchHit| ends.get(&(h.repo.clone(), h.path.clone(), h.line)).copied();
                let mut out = mcp_text::hits_with_ends(
                    &hits,
                    true,
                    hits.len() >= DEFAULT_LIMIT,
                    "definitions",
                    &end_of,
                );
                if fallback && !hits.is_empty() {
                    out = format!(
                        "{}
{out}",
                        mcp_text::substring_fallback_note(name)
                    );
                }
                out.push_str(&note);
                return Ok(plain_result(out));
            }
            Ok(text_result(json!(hits)))
        }
        "who_calls" => {
            let name = req_str(args, "name")?;
            let repo = opt_repo(args)?;
            let mut hits = engine.who_calls(name, fetch(DEFAULT_LIMIT).max(HUB_FETCH));
            // a grep for `name(` in the session's repo: the call lines
            *baseline = Some(grep_baseline(&hits, current));
            let note = focus_repo(&mut hits, current, repo.as_deref(), DEFAULT_LIMIT, "call sites");
            if text {
                let mut out = mcp_text::call_sites(&hits, hits.len() >= DEFAULT_LIMIT, "call sites");
                out.push_str(&note);
                return Ok(plain_result(out));
            }
            Ok(text_result(json!(hits)))
        }
        "recall" => {
            if args.get("brief").and_then(Value::as_bool).unwrap_or(false) {
                // "" is a valid brief query: the latest sessions here
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let limit = opt_usize(args, "limit", 2)?;
                return Ok(plain_result(recall_cards(engine, embedder, q, limit)));
            }
            let q = req_str(args, "query")?;
            let limit = opt_usize(args, "limit", 8)?;
            // every leg scoped to the transcripts: before, the
            // legs ran over the whole corpus and the session hits were
            // whatever survived in a 60-deep fused list; the command-output
            // source is searched the same way and merged
            let n = limit.saturating_mul(3).max(24);
            let repos = engine.stats().repos;
            let has_runs = repos.iter().any(|r| r == crate::runs::REPO);
            // the memory notes are decisions written down: recalled with the
            // transcripts they came from
            let has_memory = repos.iter().any(|r| r == crate::sessions::MEMORY_REPO);
            // the legs are independent: run them side by side
            let (sessions, runs, memory) = std::thread::scope(|s| {
                let runs = has_runs.then(|| s.spawn(|| engine.search_hybrid_in(q, n, embedder, FusionAlgo::Rrf, Some(crate::runs::REPO))));
                let memory = has_memory
                    .then(|| s.spawn(|| engine.search_hybrid_in(q, n, embedder, FusionAlgo::Rrf, Some(crate::sessions::MEMORY_REPO))));
                let sessions = engine.search_hybrid_in(q, n, embedder, FusionAlgo::Rrf, Some(crate::sessions::REPO));
                (sessions, runs.and_then(|h| h.join().ok()), memory.and_then(|h| h.join().ok()))
            });
            let mut fused = sessions.map_err(|e| internal(format!("recall failed: {e}")))?;
            for more in [runs, memory].into_iter().flatten().flatten() {
                fused.extend(more);
            }
            fused.sort_by(|a, b| b.rrf.partial_cmp(&a.rrf).unwrap_or(std::cmp::Ordering::Equal));
            let slug = std::env::current_dir().ok().map(|d| crate::sessions::project_slug(&d));
            let mut hits: Vec<indexio_types::SearchHit> = fused
                .into_iter()
                .map(|h| h.hit)
                // an earlier recall of the same question is not an answer
                .filter(|h| !h.snippet.contains("mcp__indexio__recall"))
                // cards are the brief:true answer; lines come from the parts
                .filter(|h| !h.path.ends_with(crate::sessions::CARD_SUFFIX))
                .collect();
            // this project's sessions and runs first (stable), then the others
            let mine = |h: &indexio_types::SearchHit| {
                ([crate::sessions::REPO, crate::sessions::MEMORY_REPO].contains(&h.repo.as_str())
                    && slug.as_ref().is_some_and(|s| h.path.starts_with(&format!("{s}/"))))
                    || (h.repo == crate::runs::REPO && current.is_some_and(|c| h.path.starts_with(&format!("{c}/"))))
            };
            let (mut here, rest): (Vec<_>, Vec<_>) = hits.into_iter().partition(mine);
            here.extend(rest);
            hits = here;
            hits.truncate(limit);
            // when one exchange clearly answers, hand it back
            // whole instead of a pointer the model has to follow
            let exchange = hits.first().filter(|_| hits.len() == 1 || limit == 1).and_then(|h| {
                let start = h.line.saturating_sub(RECALL_EXCHANGE_BEFORE).max(1);
                engine.read_span(&h.repo, &h.path, start, h.line + RECALL_EXCHANGE_AFTER).map(|(body, last)| (h.repo.clone(), h.path.clone(), start, last, body))
            });
            if text {
                let mut out = mcp_text::hits(&hits, false, false, "recalled exchanges");
                if let Some((repo, path, start, last, body)) = &exchange {
                    out.push_str("\n\n");
                    out.push_str(&mcp_text::span(repo, path, *start, *last, body));
                }
                return Ok(plain_result(out));
            }
            Ok(text_result(json!({
                "hits": hits.iter().map(crate::serve::hit_to_json).collect::<Vec<_>>(),
                "exchange": exchange.map(|(repo, path, start, end, text)| json!({"repo": repo, "path": path, "start": start, "end": end, "text": text})),
            })))
        }
        "index_stats" => {
            let usage = engine.data_dir().map(|d| crate::usage::aggregate(d, USAGE_DAYS));
            if text {
                let mut s = stats_text(engine);
                if let Some(cur) = current {
                    s.push_str(&format!("\ncurrent repo (this session's working directory): {cur}"));
                }
                if let Some(d) = engine.data_dir() {
                    s.push_str(&semantic_health(engine, d, embedder.model_id()));
                }
                // the two summary lines only: the per-tool table is
                // `indexio usage`, and index_stats is called at most
                // session starts
                if let Some(u) = &usage {
                    if u.total.calls > 0 {
                        s.push('\n');
                        s.push_str(&crate::usage::render_summary(u));
                    }
                }
                return Ok(plain_result(s));
            }
            let mut v = stats_payload(engine);
            if let Some(u) = &usage {
                v["usage"] = crate::usage::to_json(u);
            }
            Ok(text_result(v))
        }
        "resolve_symbol" => {
            let sel = selector_from_args(args)?;
            let limit = graph_usize_min(args, "limit", 20, 1)?;
            let res = engine.graph_resolve(&sel, current, limit);
            let v = serde_json::to_value(&res)
                .map_err(|e| internal(format!("serialize graph result: {e}")))?;
            if text {
                return Ok(plain_result(mcp_text::resolve_symbol(&v)));
            }
            Ok(text_result(v))
        }
        "find_references" => {
            let sel = selector_from_args(args)?;
            let opts = graph_ref_options(args)?;
            let res = engine.graph_references(&sel, current, &opts);
            let v = serde_json::to_value(&res)
                .map_err(|e| internal(format!("serialize graph result: {e}")))?;
            if text {
                return Ok(plain_result(mcp_text::find_references(&v)));
            }
            Ok(text_result(v))
        }
        "graph_traverse" => {
            let starts = graph_traverse_starts(args)?;
            let opts = graph_traverse_options(args)?;
            let res = engine.graph_traverse(&starts, current, &opts);
            let v = serde_json::to_value(&res)
                .map_err(|e| internal(format!("serialize graph result: {e}")))?;
            if text {
                return Ok(plain_result(mcp_text::graph_traverse(&v)));
            }
            Ok(text_result(v))
        }
        "context_for_symbol" => {
            let sel = selector_from_args(args)?;
            let opts = context_options(args)?;
            let ctx = indexio_agent::context_for_symbol(engine, &sel, &opts);
            let v = serde_json::to_value(&ctx)
                .map_err(|e| internal(format!("serialize symbol context: {e}")))?;
            if text {
                return Ok(plain_result(mcp_text::context_for_symbol(&v)));
            }
            Ok(text_result(v))
        }
        "affected_tests" => {
            return affected_tests_tool(engine, args, current, format, local_worktree);
        }
        "service_graph" => {
            return service_graph_tool(engine, args, format);
        }
        "impact_of_symbol" => {
            let has_exact = args.get("targets").is_some_and(|v| !v.is_null())
                || args.get("symbol_ids").is_some_and(|v| !v.is_null());
            if has_exact {
                if args.get("names").is_some_and(|v| !v.is_null()) {
                    return Err(invalid(
                        "pass either legacy 'names' or exact 'targets'/'symbol_ids', not both",
                    ));
                }
                let starts = exact_impact_selectors(args)?;
                let iopts = impact_opts(args)?;
                let topts = exact_impact_traverse_options(args, &iopts)?;
                let (report, fallback_used) =
                    exact_impact_report(engine, &starts, current, &iopts, &topts)?;
                if text {
                    let mut s = mcp_text::impact(None, &report, current);
                    if fallback_used {
                        s.push_str("\n-- graph fallback used (partial legacy graph coverage)");
                    }
                    return Ok(plain_result(s));
                }
                let mut v = crate::impact_cli::impact_to_json(None, &report);
                v["graph_fallback_used"] = json!(fallback_used);
                return Ok(text_result(v));
            }
            let names: Vec<String> = match args.get("names") {
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_string)
                            .ok_or_else(|| invalid("'names' must be an array of strings"))
                    })
                    .collect::<Result<_, _>>()?,
                Some(Value::String(s)) => vec![s.clone()],
                _ => return Err(invalid("missing or invalid 'names' parameter")),
            };
            if names.iter().all(|n| n.trim().is_empty()) {
                return Err(invalid("'names' must contain at least one symbol"));
            }
            let opts = impact_opts(args)?;
            let report = engine.impact_symbols(&names, &opts);
            if text {
                return Ok(plain_result(mcp_text::impact(None, &report, current)));
            }
            Ok(text_result(crate::impact_cli::impact_to_json(None, &report)))
        }
        "impact_of_diff" => {
            let repo = req_str(args, "repo")?;
            let opts = impact_opts(args)?;
            let repo_path = engine
                .data_dir()
                .and_then(|d| crate::impact_cli::resolve_repo_path(d, repo).ok());
            let diff = match args.get("diff") {
                Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
                Some(Value::Null) | None | Some(Value::String(_)) => {
                    let Some(path) = repo_path.clone() else {
                        return Err(invalid(format!(
                            "repo '{repo}' is not registered here; pass 'diff' text explicitly"
                        )));
                    };
                    let base = match args.get("base") {
                        None | Some(Value::Null) => "HEAD",
                        Some(v) => v.as_str().ok_or_else(|| invalid("'base' must be a string"))?,
                    };
                    crate::impact_cli::git_diff(&path, base)
                        .map_err(|e| internal(format!("git diff failed: {e:#}")))?
                }
                Some(_) => return Err(invalid("'diff' must be a string")),
            };
            let provider = crate::impact_cli::working_tree_provider(repo_path);
            let (changed, report) = engine.impact_diff(repo, &diff, &provider, &opts);
            if text {
                return Ok(plain_result(mcp_text::impact(Some(&changed), &report, Some(repo))));
            }
            Ok(text_result(crate::impact_cli::impact_to_json(Some(&changed), &report)))
        }
        "file_outline" => {
            let (repo, path) = file_target(engine, args, current)?;
            let (repo, path) = (repo.as_str(), path.as_str());
            let items = engine
                .outline(repo, path)
                .ok_or_else(|| not_indexed(engine, repo, path))?;
            // the harness has no outline: this call is the cost of reading
            // by span instead of whole
            *baseline = Some(0);
            if text {
                return Ok(plain_result(mcp_text::outline(repo, path, &items)));
            }
            Ok(text_result(crate::impact_cli::outline_to_json(repo, path, &items)))
        }
        "read_span" => {
            let has_handle = args.get("id").is_some_and(|v| !v.is_null())
                || args.get("ref").is_some_and(|v| !v.is_null());
            let (repo, path, sym_start, sym_end) = if has_handle {
                let sel = selector_from_args(args)?;
                if sel.id.is_none() && sel.reference.is_none() {
                    return Err(invalid("read_span handle lookup requires 'id' or 'ref'"));
                }
                let res = engine.graph_resolve(&sel, current, 10);
                let rv = serde_json::to_value(&res)
                    .map_err(|e| internal(format!("serialize graph result: {e}")))?;
                let sym = if res.ambiguous {
                    return Err(invalid(ambiguous_selector_message("read_span", &rv)));
                } else {
                    rv.get("symbol").filter(|s| s.is_object() && !s.is_null())
                };
                let Some(sym) = sym.filter(|_| res.resolved) else {
                    return Err(invalid("symbol handle was not found in this index view"));
                };
                let r = sym["repo"].as_str().unwrap_or("").to_string();
                let p = sym["path"].as_str().unwrap_or("").to_string();
                if r.is_empty() || p.is_empty() {
                    return Err(invalid("resolved symbol has no source location"));
                }
                let s_line = sym["start_line"].as_u64().unwrap_or(1).max(1) as usize;
                let e_line = sym["end_line"]
                    .as_u64()
                    .unwrap_or(s_line as u64)
                    .max(s_line as u64) as usize;
                (r, p, s_line, e_line)
            } else {
                let (repo, path) = file_target(engine, args, current)?;
                (repo, path, 1usize, 0usize)
            };
            let (repo_s, path_s) = (repo.as_str(), path.as_str());
            // no start: path mode reads from the top (legacy); a handle reads its symbol's start.
            let has_start = args.get("start").is_some_and(|v| !v.is_null());
            let start = if has_handle && !has_start {
                sym_start
            } else {
                opt_usize(args, "start", 1)?.max(1)
            };
            let default_end = if has_handle {
                if has_start {
                    engine
                        .definition_range(repo_s, path_s, start as u32)
                        .map(|(_, e)| (e as usize).max(start))
                        .unwrap_or(start + 59)
                } else {
                    sym_end.max(start)
                }
            } else {
                engine
                    .definition_range(repo_s, path_s, start as u32)
                    .map(|(_, e)| (e as usize).max(start))
                    .unwrap_or(start + 59)
            };
            let end = opt_usize(args, "end", default_end)?;
            // `start` after `end` is a swapped pair, not a request for one line
            let (start, end) = if end < start {
                (end.max(1), start)
            } else {
                (start, end)
            };
            let (body, last) = engine
                .read_span(repo_s, path_s, start as u32, end as u32)
                .ok_or_else(|| not_indexed(engine, repo_s, path_s))?;
            // the harness would have read the whole file: once per version
            let version = engine.file_version(repo_s, path_s).unwrap_or([0; 16]);
            let first = read_seen
                .lock()
                .map(|mut s| {
                    s.insert((repo_s.to_string(), path_s.to_string()), version) != Some(version)
                })
                .unwrap_or(false);
            *baseline = Some(if first {
                engine
                    .file_content(repo_s, path_s)
                    .map_or(0, |c| crate::usage::read_bytes(&c))
            } else {
                0
            });
            if text {
                return Ok(plain_result(mcp_text::span(
                    repo_s,
                    path_s,
                    start as u32,
                    last,
                    &body,
                )));
            }
            Ok(text_result(json!({
                "repo": repo_s, "path": path_s, "start": start, "end": last, "text": body,
            })))
        }
        other => Err(invalid(format!("unknown tool: {other}"))),
    }
}

/// Move the session repo's hits to the front (stable within each half),
/// drop transcript hits (the `sessions` source is for `recall`, not for
/// code lookups — a symbol name occurs in every transcript that touched
/// it), then truncate to `limit`.
fn prefer_repo(hits: &mut Vec<indexio_types::SearchHit>, current: Option<&str>, limit: usize) {
    fold_other_repos(hits, current, limit, usize::MAX);
}

/// Other repos' rows kept in a grep-like answer once the session's own
/// repo has hits: a name that occurs in a sibling checkout
/// or a copied project is shown once per file there, not in full.
const OTHER_REPO_ROWS: usize = 3;

/// What [`fold_other_repos`] left out: rows of other repos beyond the
/// allowance, and how many repos they came from.
#[derive(Default)]
struct Folded {
    rows: usize,
    repos: usize,
}

impl Folded {
    /// The trailer for a text answer; empty when nothing was folded.
    fn note(&self) -> String {
        if self.rows == 0 {
            return String::new();
        }
        format!(
            "\n+{} more in {} other repo{} (pass repo: to search one)",
            self.rows,
            self.repos,
            if self.repos == 1 { "" } else { "s" }
        )
    }
}

/// [`prefer_repo`] with an allowance for other repos' rows: when the
/// session's repo has hits, at most `keep` rows of other repos follow
/// (the best-ranked ones, one file each where possible) and the rest is
/// counted. Without a session repo, or when it has no hits, every repo is
/// listed as before.
fn fold_other_repos(hits: &mut Vec<indexio_types::SearchHit>, current: Option<&str>, limit: usize, keep: usize) -> Folded {
    hits.retain(|h| h.repo != crate::sessions::REPO);
    let mut folded = Folded::default();
    if let Some(cur) = current {
        let (mut here, rest): (Vec<_>, Vec<_>) = std::mem::take(hits).into_iter().partition(|h| h.repo == cur);
        if here.is_empty() || keep == usize::MAX {
            here.extend(rest);
        } else {
            let (kept, left) = split_other_rows(rest, keep, |h| (&h.repo, &h.path));
            folded.rows = left.len();
            folded.repos = left.iter().map(|h| h.repo.as_str()).collect::<std::collections::HashSet<_>>().len();
            here.extend(kept);
        }
        *hits = here;
    }
    hits.truncate(limit);
    folded
}

/// `recall {brief:true}`: whole session cards (sessions::Card) — the
/// compressed form of a session — ranked for `q`, this project's first; an
/// empty `q` lists this project's latest sessions.
fn recall_cards(engine: &Engine, embedder: &dyn Embedder, q: &str, limit: usize) -> String {
    let Some(root) = engine.data_dir().map(|d| d.join("sessions")) else {
        return "no sessions indexed".into();
    };
    let slug = std::env::current_dir().ok().map(|d| crate::sessions::project_slug(&d));
    let mut paths: Vec<String> = Vec::new();
    if q.trim().is_empty() {
        let dir = slug.as_ref().map(|s| root.join(s));
        let mut cards: Vec<(std::time::SystemTime, String)> = dir
            .and_then(|d| std::fs::read_dir(d).ok())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                let t = e.metadata().ok()?.modified().ok()?;
                n.ends_with(crate::sessions::CARD_SUFFIX).then(|| (t, format!("{}/{n}", slug.as_deref().unwrap_or(""))))
            })
            .collect();
        cards.sort_by_key(|c| std::cmp::Reverse(c.0));
        paths.extend(cards.into_iter().map(|(_, p)| p));
    } else {
        let fused = engine
            .search_hybrid_in(q, limit.saturating_mul(10).max(40), embedder, FusionAlgo::Rrf, Some(crate::sessions::REPO))
            .unwrap_or_default();
        // a session scores the sum of its hits (card and parts): one stray
        // line must not outrank a session that discussed the topic at length
        let mut score: HashMap<String, f64> = HashMap::new();
        for h in &fused {
            let p = &h.hit.path;
            let card = match p.strip_suffix(crate::sessions::CARD_SUFFIX) {
                Some(_) => p.clone(),
                None => {
                    let stem = p.trim_end_matches(".md");
                    let stem = stem.split_once(".part").map_or(stem, |(s, _)| s);
                    format!("{stem}{}", crate::sessions::CARD_SUFFIX)
                }
            };
            *score.entry(card).or_default() += h.rrf;
        }
        let mut ranked: Vec<(String, f64)> = score.into_iter().filter(|(c, _)| root.join(c).is_file()).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
        paths.extend(ranked.into_iter().map(|(c, _)| c));
        if let Some(s) = &slug {
            let (mut here, rest): (Vec<_>, Vec<_>) = paths.into_iter().partition(|p| p.starts_with(&format!("{s}/")));
            here.extend(rest);
            paths = here;
        }
    }
    let mut out = String::new();
    for p in paths.iter().take(limit) {
        if let Ok(body) = std::fs::read_to_string(root.join(p)) {
            if !out.is_empty() {
                out.push_str("\n---\n");
            }
            out.push_str(&format!("sessions:{p}\n{}", body.trim_end()));
        }
    }
    if out.is_empty() {
        return "no session cards match (try recall without brief)".into();
    }
    if paths.len() > limit {
        out.push_str(&format!("\n-- {} more session{} (raise limit)", paths.len() - limit, if paths.len() - limit == 1 { "" } else { "s" }));
    }
    out
}

/// Rows of the lexical no-hit hybrid fallback: a ranking
/// by any of the words is a guess, and 50 guesses cost ~2k tokens.
const FALLBACK_ROWS: usize = 10;

/// Keep at most `keep` of `rest`, one row per file first so the allowance
/// shows breadth; the remainder is returned for counting.
fn split_other_rows<T>(rest: Vec<T>, keep: usize, key: impl Fn(&T) -> (&String, &String)) -> (Vec<T>, Vec<T>) {
    let mut seen_files: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut kept = Vec::new();
    let mut left = Vec::new();
    for h in rest {
        let (repo, path) = key(&h);
        if kept.len() < keep && seen_files.insert((repo.clone(), path.clone())) {
            kept.push(h);
        } else {
            left.push(h);
        }
    }
    (kept, left)
}

/// Days of the usage log `index_stats` summarises.
const USAGE_DAYS: u64 = 7;
/// Lines of transcript handed back around a lone recall hit.
const RECALL_EXCHANGE_BEFORE: u32 = 4;
const RECALL_EXCHANGE_AFTER: u32 = 36;

/// What a built-in `Grep` in the session's repo (every repo without one)
/// would have printed for these rows.
fn grep_baseline(hits: &[indexio_types::SearchHit], current: Option<&str>) -> u64 {
    crate::usage::grep_bytes(
        hits.iter()
            .filter(|h| h.repo != crate::sessions::REPO && current.is_none_or(|c| h.repo == c))
            .map(|h| (h.path.as_str(), h.line, h.snippet.as_str())),
    )
}

/// The query for a `code_grep` pattern: the pattern as one regex, with any
/// trailing ` repo:X path:Y lang:Z case:` tokens as filters.
pub(crate) fn grep_query(pattern: &str) -> Result<indexio_query::Query, String> {
    let mut pattern = pattern.trim_end();
    let mut filters = String::new();
    while let Some((head, tail)) = pattern.rsplit_once(char::is_whitespace) {
        if ["repo:", "path:", "lang:", "case:"].iter().any(|p| tail.starts_with(p)) {
            filters.insert_str(0, &format!(" {tail}"));
            pattern = head.trim_end();
        } else {
            break;
        }
    }
    // `case:` applies to literals; the pattern is one regex, so `case:no`
    // is its `(?i)` (without it, `case:no` was silently case-sensitive)
    let insensitive = filters.split_whitespace().any(|f| f == "case:no") && !pattern.starts_with("(?i)");
    let pattern = if insensitive { format!("(?i){pattern}") } else { pattern.to_string() };
    let q = format!("/{}/{filters}", pattern.replace('/', "\\/"));
    indexio_query::parse(&q).map(|q| without_transcripts(q, &filters)).map_err(|e| e.to_string())
}

/// `q` with the `sessions` transcripts left out unless `text` asks for them
/// (`repo:sessions`): code lookups drop their hits anyway, and verifying
/// them was half of a global grep (9 of 18 ms) and took candidate slots.
fn without_transcripts(mut q: indexio_query::Query, text: &str) -> indexio_query::Query {
    if !wants_sessions(text) {
        q.filters.skip_repos.push(crate::sessions::REPO.to_string());
    }
    q
}

/// The pattern with every parenthesis that has no partner escaped, or
/// `None` when they all balance (the error is something else). Escaped
/// parentheses and character classes are left alone.
fn escape_unbalanced_parens(pattern: &str) -> Option<String> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut unmatched: Vec<usize> = Vec::new(); // positions to escape
    let mut open: Vec<usize> = Vec::new();
    let mut i = 0;
    let mut in_class = false;
    while i < chars.len() {
        match chars[i] {
            '\\' => i += 1,
            '[' if !in_class => in_class = true,
            ']' if in_class => in_class = false,
            '(' if !in_class => open.push(i),
            ')' if !in_class
                && open.pop().is_none() => {
                    unmatched.push(i);
                }
            _ => {}
        }
        i += 1;
    }
    unmatched.extend(open);
    if unmatched.is_empty() {
        return None;
    }
    unmatched.sort_unstable();
    let mut out = String::with_capacity(pattern.len() + unmatched.len());
    let mut next = unmatched.iter().peekable();
    for (i, c) in chars.iter().enumerate() {
        if next.peek() == Some(&&i) {
            out.push('\\');
            next.next();
        }
        out.push(*c);
    }
    Some(out)
}

/// The pattern without its lookaround groups (`(?=…)`, `(?!…)`, `(?<=…)`,
/// `(?<!…)`), or `None` when it has none. Escapes and character classes
/// are respected; an unclosed group is left for the regex error.
fn strip_lookarounds(pattern: &str) -> Option<String> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len());
    let mut stripped = false;
    let mut in_class = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let rest: String = chars[i..chars.len().min(i + 4)].iter().collect();
        if !in_class && ["(?=", "(?!", "(?<=", "(?<!"].iter().any(|p| rest.starts_with(p)) {
            // the group's closing parenthesis
            let (mut depth, mut j, mut cls) = (0usize, i, false);
            let end = loop {
                match chars.get(j) {
                    None => return None,
                    Some('\\') => j += 1,
                    Some('[') if !cls => cls = true,
                    Some(']') if cls => cls = false,
                    Some('(') if !cls => depth += 1,
                    Some(')') if !cls => {
                        depth -= 1;
                        if depth == 0 {
                            break j;
                        }
                    }
                    _ => {}
                }
                j += 1;
            };
            i = end + 1;
            stripped = true;
            continue;
        }
        out.push(c);
        match c {
            '\\' => {
                if let Some(n) = chars.get(i + 1) {
                    out.push(*n);
                }
                i += 1;
            }
            '[' if !in_class => in_class = true,
            ']' if in_class => in_class = false,
            _ => {}
        }
        i += 1;
    }
    stripped.then_some(out)
}

/// Whether a lexical query reads as a grep pattern rather than words: an
/// alternation, a character class, a quantifier, an anchor or an escape
///. `/…/` is already a regex to the parser and is excluded.
fn looks_like_regex(q: &str) -> bool {
    let mut toks: Vec<&str> = q.split_whitespace().collect();
    while toks.last().is_some_and(|t| ["repo:", "path:", "lang:", "case:"].iter().any(|p| t.starts_with(p))) {
        toks.pop();
    }
    let body = toks.join(" ");
    if body.starts_with('/') {
        return false;
    }
    body.contains('|')
        || body.contains('[')
        || body.contains(".*")
        || body.contains('\\')
        || body.ends_with('$')
        || body.starts_with('^')
        || body.contains(")?")
        || body.contains(")+")
        || body.contains(")*")
}

/// Rows fetched for a symbol lookup before the repo focus is applied (hub
/// names have hundreds of definitions across the index).
const HUB_FETCH: usize = 400;
/// Symbol lookups with at most this many rows are listed in full across
/// repos; above it the session's repo is listed and the others are counted.
const COLLAPSE_SYMBOLS_ABOVE: usize = 12;

/// Optional `repo` argument (substring, case-insensitive like `repo:`).
fn opt_repo(args: &Value) -> Result<Option<String>, (i64, String)> {
    match args.get("repo") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_ascii_lowercase()))
            .ok_or_else(|| invalid("'repo' must be a string")),
    }
}

/// Focus symbol-lookup rows: an explicit `repo` keeps only
/// that repo; otherwise a hub name (> [`COLLAPSE_SYMBOLS_ABOVE`] rows)
/// keeps the session's repo in full and collapses the others to per-repo
/// counts in the returned note (empty when nothing was collapsed). Rows
/// are truncated to `limit`.
fn focus_repo(
    hits: &mut Vec<indexio_types::SearchHit>,
    current: Option<&str>,
    repo: Option<&str>,
    limit: usize,
    what: &str,
) -> String {
    hits.retain(|h| h.repo != crate::sessions::REPO);
    if let Some(r) = repo {
        hits.retain(|h| h.repo.to_ascii_lowercase().contains(r));
        hits.truncate(limit);
        return String::new();
    }
    let Some(cur) = current else {
        hits.truncate(limit);
        return String::new();
    };
    let (mut here, elsewhere): (Vec<_>, Vec<_>) = std::mem::take(hits).into_iter().partition(|h| h.repo == cur);
    let n_here = here.len();
    if n_here + elsewhere.len() <= COLLAPSE_SYMBOLS_ABOVE || (n_here == 0 && elsewhere.len() <= limit) {
        here.extend(elsewhere);
        here.truncate(limit);
        *hits = here;
        return String::new();
    }
    let rest: Vec<indexio_types::SearchHit> = if n_here == 0 {
        // nothing in the session's repo: a page of the others, the rest counted
        let mut all = elsewhere;
        let rest = all.split_off(limit.min(all.len()));
        here = all;
        rest
    } else {
        let mut rest = here.split_off(limit.min(n_here));
        rest.extend(elsewhere);
        rest
    };
    *hits = here;
    if rest.is_empty() {
        return String::new();
    }
    let mut by_repo: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for h in &rest {
        *by_repo.entry(h.repo.as_str()).or_insert(0) += 1;
    }
    let mut repos: Vec<(&str, usize)> = by_repo.into_iter().collect();
    repos.sort_by_key(|(name, n)| (std::cmp::Reverse(*n), *name));
    let list: Vec<String> = repos.iter().map(|(name, n)| format!("{name} {n}")).collect();
    format!("\n… {} more {what} elsewhere (pass repo: to list them): {}", rest.len(), list.join(", "))
}

/// (files, bytes, newest mtime) of a shard directory.
pub(crate) type ShardsStamp = (usize, u64, Option<std::time::SystemTime>);

/// Open + warm an engine at the shards dir's current state on a
/// background thread and park it in `slot`; bursts of writes collapse into
/// one more pass after the running one.
fn prepare_engine(
    data_dir: &std::path::Path,
    slot: &Arc<Mutex<Option<(ShardsStamp, Engine)>>>,
    busy: &Arc<AtomicBool>,
    again: &Arc<AtomicBool>,
    seen: &Arc<Mutex<ShardsStamp>>,
) {
    again.store(true, Ordering::Release);
    if busy.swap(true, Ordering::AcqRel) {
        return;
    }
    let (data_dir, slot, busy, again, seen) =
        (data_dir.to_path_buf(), Arc::clone(slot), Arc::clone(busy), Arc::clone(again), Arc::clone(seen));
    std::thread::spawn(move || {
        while again.swap(false, Ordering::AcqRel) {
            // let the rest of a writer's burst (shard + tombstones) land
            std::thread::sleep(std::time::Duration::from_millis(40));
            let stamp = shards_stamp(&data_dir.join("shards"));
            // the state the server's own engine is at (its own refresh
            // wrote these shards and reopened already): nothing to prepare
            if *seen.lock().unwrap_or_else(|e| e.into_inner()) == stamp {
                continue;
            }
            if let Ok(e) = Engine::open(&data_dir) {
                e.warm();
                // Publish only an engine that still matches disk and a state the
                // live engine has not already adopted. `prepare_busy` guarantees
                // a single writer to `slot`; reload_if_needed only adopts a slot
                // entry whose stamp matches the live reload's shard stamp.
                let seen_now = *seen.lock().unwrap_or_else(|e| e.into_inner());
                if seen_now != stamp && shards_stamp(&data_dir.join("shards")) == stamp {
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((stamp, e));
                }
            }
        }
        busy.store(false, Ordering::Release);
    });
}

/// Cheap fingerprint of a shard directory: (files, bytes, newest mtime).
pub(crate) fn shards_stamp(dir: &std::path::Path) -> ShardsStamp {
    let mut n = 0usize;
    let mut bytes = 0u64;
    let mut newest: Option<std::time::SystemTime> = None;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.path().extension().and_then(|x| x.to_str()) != Some("cidx") {
                continue;
            }
            if let Ok(m) = e.metadata() {
                n += 1;
                bytes += m.len();
                if let Ok(t) = m.modified() {
                    newest = Some(newest.map_or(t, |c| c.max(t)));
                }
            }
        }
    }
    (n, bytes, newest)
}

/// Whether a lexical query explicitly asks for the transcripts.
/// The single registered repo an explicit `repo:X` token in `q` names
/// (case-insensitive substring, like the lexical filter); `None` when there
/// is no token or it matches several repos. Scopes every hybrid leg
/// instead of only the lexical one.
fn repo_scope(engine: &Engine, q: &str) -> Option<String> {
    engine.repo_scope(q)
}

fn wants_sessions(q: &str) -> bool {
    q.split_whitespace()
        .any(|t| t.strip_prefix("repo:").is_some_and(|r| crate::sessions::REPO.contains(&r.to_ascii_lowercase())))
}

/// The repo an MCP session works in: `explicit` (`--repo`) if registered,
/// else `INDEXIO_REPO`, else the registered repo whose folder contains the
/// process's working directory (harnesses start MCP servers in the project
/// directory). `None` when nothing matches.
pub fn resolve_current_repo(data_dir: &std::path::Path, explicit: Option<&str>) -> Option<String> {
    let names = indexio_ingest::sources::registered_repo_names(data_dir).unwrap_or_default();
    let pick = explicit
        .map(str::to_string)
        .or_else(|| std::env::var("INDEXIO_REPO").ok().filter(|s| !s.is_empty()));
    if let Some(p) = pick {
        return if names.contains(&p) {
            Some(p)
        } else {
            tracing::warn!(repo = %p, "current repo is not registered; ignoring");
            None
        };
    }
    let cwd = std::env::current_dir().ok()?;
    repo_containing(data_dir, &cwd)
}

/// One auto-add attempt per server process.
static AUTO_ADD_TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Registered siblings a new checkout needs before it is added on its own.
const AUTO_ADD_SIBLINGS: usize = 3;

/// Tracked files above which a checkout is left for an explicit `indexio add`.
const AUTO_ADD_MAX_FILES: usize = 20_000;

/// The git checkout holding `cwd`, when it is not registered but sits in a
/// folder with at least [`AUTO_ADD_SIBLINGS`] registered repos: a project
/// cloned next to the others (three unregistered siblings drew 1,460
/// shell and Read calls in two weeks that the index could have answered).
/// `INDEXIO_NO_AUTO_ADD` turns it off; a name in `<data_dir>/auto-add-skip`
/// (one per line) leaves that checkout out; so does a very large one.
fn auto_add_candidate(data_dir: &std::path::Path, cwd: &std::path::Path) -> Option<std::path::PathBuf> {
    if std::env::var_os("INDEXIO_NO_AUTO_ADD").is_some() {
        return None;
    }
    // canonical, without Windows' verbatim `\\?\` prefix (a source spec
    // with it discovers nothing)
    let norm = |p: &std::path::Path| p.canonicalize().map_or_else(|_| p.to_path_buf(), |c| std::path::PathBuf::from(c.to_string_lossy().trim_start_matches(r"\\?\")));
    let cwd = norm(cwd);
    let roots: Vec<std::path::PathBuf> = indexio_ingest::sources::registered_repo_names(data_dir)
        .unwrap_or_default()
        .iter()
        .filter_map(|n| indexio_ingest::repo_state(data_dir, n).ok())
        .map(|st| norm(&st.path))
        .collect();
    let siblings = |d: &std::path::Path| roots.iter().filter(|r| r.parent() == d.parent()).count();
    // the checkout holding cwd, else (a project folder without git) the
    // folder that sits among registered repos
    let git = cwd.ancestors().take(8).find(|d| indexio_ingest::is_git_checkout(d));
    let root = git.or_else(|| cwd.ancestors().take(8).find(|d| siblings(d) >= AUTO_ADD_SIBLINGS))?.to_path_buf();
    // never a folder that holds registered repos (the parent of them all)
    if siblings(&root) < AUTO_ADD_SIBLINGS || roots.iter().any(|r| r.starts_with(&root)) {
        return None;
    }
    let name = root.file_name()?.to_string_lossy().into_owned();
    let skip = std::fs::read_to_string(data_dir.join("auto-add-skip")).unwrap_or_default();
    if skip.lines().any(|l| l.trim().eq_ignore_ascii_case(&name)) {
        return None;
    }
    let files = if git.is_some() {
        let out = std::process::Command::new("git").arg("-C").arg(&root).args(["ls-files", "-z", "-co", "--exclude-standard"]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        out.stdout.split(|&b| b == 0).count()
    } else {
        indexio_ingest::walk_plain_tree(&root).ok()?.len()
    };
    (files <= AUTO_ADD_MAX_FILES).then_some(root)
}

/// The deepest registered repo whose folder contains `dir` (junctions and
/// symlinks resolved on both sides), if any.
pub fn repo_containing(data_dir: &std::path::Path, dir: &std::path::Path) -> Option<String> {
    let names = indexio_ingest::sources::registered_repo_names(data_dir).unwrap_or_default();
    let cwd = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let mut best: Option<(usize, String)> = None;
    for name in names {
        let Ok(st) = indexio_ingest::repo_state(data_dir, &name) else { continue };
        let root = st.path.canonicalize().unwrap_or(st.path.clone());
        if cwd.starts_with(&root) {
            let depth = root.components().count();
            if best.as_ref().is_none_or(|(d, _)| depth > *d) {
                best = Some((depth, name));
            }
        }
    }
    best.map(|(_, n)| n)
}

/// Hard ceilings for MCP graph/impact budgets. Never looser than query's public
/// ceilings (`indexio_query::graph::MAX_TRAVERSE_*`), and stricter on MCP for
/// depth/fanout/page-limit (and impact depth/sites).
const GRAPH_TRAVERSE_MAX_DEPTH: u32 = 12;
const GRAPH_TRAVERSE_MAX_NODES: usize = indexio_query::graph::MAX_TRAVERSE_NODES;
const GRAPH_TRAVERSE_MAX_EDGES: usize = indexio_query::graph::MAX_TRAVERSE_EDGES;
const GRAPH_TRAVERSE_MAX_FANOUT: usize = 2_000;
const GRAPH_TRAVERSE_MAX_LIMIT: usize = 5_000;
const IMPACT_MAX_DEPTH: u32 = 12;
const IMPACT_MAX_SITES: usize = 50_000;

fn graph_usize_bounded(
    args: &Value,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, (i64, String)> {
    Ok(graph_usize_min(args, key, default, min)?.min(max))
}

/// Integer >= `min` that also fits in u32 (no u64 -> u32 wrap), clamped to `max`.
fn graph_u32_bounded(
    args: &Value,
    key: &str,
    default: u32,
    min: u32,
    max: u32,
) -> Result<u32, (i64, String)> {
    Ok(graph_u32_min(args, key, default, min)?.min(max))
}

/// `depth` / `max_sites` / `max_fanout` (optional) → ImpactOptions.
fn impact_opts(args: &Value) -> Result<indexio_query::ImpactOptions, (i64, String)> {
    let d = indexio_query::ImpactOptions::default();
    let depth = graph_u32_bounded(args, "depth", d.depth, 1, IMPACT_MAX_DEPTH)?;
    let max_sites = graph_usize_bounded(args, "max_sites", d.max_sites, 1, IMPACT_MAX_SITES)?;
    let max_fanout = graph_usize_bounded(args, "max_fanout", d.max_fanout, 1, GRAPH_TRAVERSE_MAX_FANOUT)?;
    Ok(crate::impact_cli::options(depth, max_sites, max_fanout))
}

fn graph_str_field(args: &Value, key: &str) -> Result<Option<String>, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.trim().to_string())),
        Some(_) => Err(invalid(format!("'{key}' must be a non-empty string"))),
    }
}

fn graph_bool_field(args: &Value, key: &str, default: bool) -> Result<bool, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(invalid(format!("'{key}' must be a boolean"))),
    }
}

fn graph_usize_min(
    args: &Value,
    key: &str,
    default: usize,
    min: usize,
) -> Result<usize, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= min as u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid(format!("'{key}' must be an integer >= {min}"))),
    }
}

fn graph_u32_min(args: &Value, key: &str, default: u32, min: u32) -> Result<u32, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= min as u64 && n <= u32::MAX as u64)
            .map(|n| n as u32)
            .ok_or_else(|| {
                invalid(format!(
                    "'{key}' must be an integer in [{min}, {}]",
                    u32::MAX
                ))
            }),
    }
}

fn selector_from_args(args: &Value) -> Result<indexio_query::graph::GraphSelector, (i64, String)> {
    use indexio_query::graph::GraphSelector;
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let id = graph_str_field(args, "id")?;
    let reference = match graph_str_field(args, "ref")? {
        Some(r) => Some(r),
        None => graph_str_field(args, "reference")?,
    };
    let symbol = graph_str_field(args, "symbol")?;
    let compiler_main = graph_str_field(args, "compiler")?;
    let compiler_alias = graph_str_field(args, "external_symbol")?;
    if let (Some(a), Some(b)) = (&compiler_main, &compiler_alias) {
        if a != b {
            return Err(invalid(
                "'compiler' and 'external_symbol' are aliases; pass one or identical values",
            ));
        }
    }
    let compiler = compiler_main.or(compiler_alias);

    // Query resolution priority is id > compiler > ref > symbol; id/compiler
    // branches ignore other primary fields (and symbol is only an optional
    // filter inside the source-ref branch). Reject combinations that would
    // silently drop a selector rather than narrowing with repo/path/line/kind.
    if id.is_some() && (reference.is_some() || symbol.is_some() || compiler.is_some()) {
        return Err(invalid(
            "'id' cannot be combined with 'ref', 'symbol', or 'compiler'/'external_symbol'; narrow with repo/path/line/kind filters",
        ));
    }
    if compiler.is_some() && (reference.is_some() || symbol.is_some()) {
        return Err(invalid(
            "'compiler'/'external_symbol' cannot be combined with 'ref' or 'symbol'; narrow with repo/path/line/kind filters",
        ));
    }

    if id.is_none() && reference.is_none() && symbol.is_none() && compiler.is_none() {
        return Err(invalid(
            "selector requires at least one of 'id', 'ref', 'symbol', or 'compiler' (alias 'external_symbol')",
        ));
    }
    let line = match args.get("line") {
        None | Some(Value::Null) => None,
        Some(_) => Some(graph_u32_min(args, "line", 1, 1)?),
    };
    Ok(GraphSelector {
        id,
        reference,
        symbol,
        compiler,
        repo: graph_str_field(args, "repo")?,
        path: graph_str_field(args, "path")?,
        line,
        kind: graph_str_field(args, "kind")?,
    })
}

fn looks_like_source_ref(s: &str) -> bool {
    let Some((head, range)) = s.rsplit_once(':') else {
        return false;
    };
    if !head.contains(':') {
        return false;
    }
    let num = |p: &str| {
        !p.is_empty()
            && p.bytes().all(|c| c.is_ascii_digit())
            && p.parse::<u32>().is_ok_and(|n| n >= 1)
    };
    match range.split_once('-') {
        Some((a, b)) => num(a) && num(b),
        None => num(range),
    }
}

fn looks_like_symbol_id(s: &str) -> bool {
    s.strip_prefix('s')
        .or_else(|| s.strip_prefix('m'))
        .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|c| c.is_ascii_hexdigit()))
}

fn selector_from_string(s: &str) -> Result<indexio_query::graph::GraphSelector, (i64, String)> {
    use indexio_query::graph::GraphSelector;
    let s = s.trim();
    if s.is_empty() {
        return Err(invalid("selector string must not be empty"));
    }
    let mut sel = GraphSelector::default();
    if looks_like_source_ref(s) {
        sel.reference = Some(s.to_string());
    } else if looks_like_symbol_id(s) {
        sel.id = Some(s.to_string());
    } else {
        sel.symbol = Some(s.to_string());
    }
    Ok(sel)
}

fn selector_from_value(v: &Value) -> Result<indexio_query::graph::GraphSelector, (i64, String)> {
    match v {
        Value::String(s) => selector_from_string(s),
        Value::Object(_) => selector_from_args(v),
        _ => Err(invalid(
            "selector must be a string or an object with id, ref, symbol, or compiler (alias external_symbol)",
        )),
    }
}

fn graph_traverse_starts(
    args: &Value,
) -> Result<Vec<indexio_query::graph::GraphSelector>, (i64, String)> {
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let mut out = Vec::new();
    if let Some(v) = args.get("start").filter(|v| !v.is_null()) {
        out.push(selector_from_value(v)?);
    }
    if let Some(v) = args.get("starts").filter(|v| !v.is_null()) {
        let arr = v
            .as_array()
            .ok_or_else(|| invalid("'starts' must be an array of strings or selector objects"))?;
        for item in arr {
            out.push(selector_from_value(item)?);
        }
    }
    if out.is_empty()
        && (args.get("id").is_some_and(|v| !v.is_null())
            || args.get("ref").is_some_and(|v| !v.is_null())
            || args.get("symbol").is_some_and(|v| !v.is_null())
            || args.get("compiler").is_some_and(|v| !v.is_null())
            || args.get("external_symbol").is_some_and(|v| !v.is_null()))
    {
        out.push(selector_from_args(args)?);
    }
    if out.is_empty() {
        return Err(invalid("graph_traverse requires 'start' or non-empty 'starts' (strings or selector objects with id/ref/symbol/compiler)"));
    }
    Ok(out)
}

fn string_list_field(
    args: &Value,
    key: &str,
    allowed: Option<&[&str]>,
) -> Result<Option<Vec<String>>, (i64, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) if !a.is_empty() => {
            let mut out = Vec::with_capacity(a.len());
            for item in a {
                let s = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| invalid(format!("'{key}' entries must be non-empty strings")))?;
                if let Some(allowed) = allowed {
                    if !allowed.iter().any(|a| a.eq_ignore_ascii_case(s)) {
                        return Err(invalid(format!(
                            "invalid '{key}' entry '{s}'; allowed: {}",
                            allowed.join(", ")
                        )));
                    }
                }
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err(invalid(format!(
            "'{key}' must be a non-empty array of strings"
        ))),
    }
}

fn graph_ref_options(
    args: &Value,
) -> Result<indexio_query::graph::GraphReferenceOptions, (i64, String)> {
    use indexio_query::graph::GraphReferenceOptions;
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let d = GraphReferenceOptions::default();
    let scope = graph_str_field(args, "scope")?.unwrap_or(d.scope);
    if !matches!(scope.as_str(), "repo" | "current" | "all") {
        return Err(invalid(
            "'scope' for find_references must be \"repo\", \"current\", or \"all\"",
        ));
    }
    Ok(GraphReferenceOptions {
        scope,
        ref_kinds: string_list_field(
            args,
            "ref_kinds",
            Some(&["call", "type", "value", "inherit", "implement", "import"]),
        )?
        .unwrap_or(d.ref_kinds),
        include_heuristic: graph_bool_field(args, "include_heuristic", d.include_heuristic)?,
        offset: graph_usize_min(args, "offset", d.offset, 0)?,
        limit: graph_usize_min(args, "limit", d.limit.max(1), 1)?,
    })
}

fn graph_traverse_options(
    args: &Value,
) -> Result<indexio_query::graph::GraphTraverseOptions, (i64, String)> {
    use indexio_query::graph::GraphTraverseOptions;
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let d = GraphTraverseOptions::default();
    let direction = graph_str_field(args, "direction")?.unwrap_or(d.direction);
    if !matches!(direction.as_str(), "in" | "out") {
        return Err(invalid("'direction' must be \"in\" or \"out\""));
    }
    let scope = graph_str_field(args, "scope")?.unwrap_or(d.scope);
    if !matches!(scope.as_str(), "start_repos" | "current" | "all") {
        return Err(invalid(
            "'scope' for graph_traverse must be \"start_repos\", \"current\", or \"all\"",
        ));
    }
    const EDGE_TYPES: &[&str] = &[
        "calls", "call", "callsites", "references", "reference", "refs", "ref", "types", "type", "values", "value",
        "inheritance", "inherits", "inherit", "implements", "implementation", "implement", "imports", "import", "dependencies",
        "deps", "containment", "contains", "contain", "parent", "children", "all", "*",
    ];
    Ok(GraphTraverseOptions {
        scope,
        edge_types: string_list_field(args, "edge_types", Some(EDGE_TYPES))?.unwrap_or(d.edge_types),
        direction,
        depth: graph_u32_bounded(args, "depth", d.depth, 1, GRAPH_TRAVERSE_MAX_DEPTH)?,
        include_heuristic: graph_bool_field(args, "include_heuristic", d.include_heuristic)?,
        max_nodes: graph_usize_bounded(args, "max_nodes", d.max_nodes.max(1), 1, GRAPH_TRAVERSE_MAX_NODES)?,
        max_edges: graph_usize_bounded(args, "max_edges", d.max_edges.max(1), 1, GRAPH_TRAVERSE_MAX_EDGES)?,
        max_fanout: graph_usize_bounded(args, "max_fanout", d.max_fanout.max(1), 1, GRAPH_TRAVERSE_MAX_FANOUT)?,
        offset: graph_usize_min(args, "offset", d.offset, 0)?,
        limit: graph_usize_bounded(args, "limit", d.limit.max(1), 1, GRAPH_TRAVERSE_MAX_LIMIT)?,
    })
}

fn code_search_graph(
    engine: &Engine,
    embedder: &dyn Embedder,
    q: &str,
    args: &Value,
    limit: usize,
    fusion: FusionAlgo,
    repo_arg: Option<String>,
    current: Option<&str>,
    format: OutputFormat,
    baseline: &mut Option<u64>,
) -> Result<Value, (i64, String)> {
    use indexio_graph_retrieval::{FusionMethod, GraphRetrievalOptions, GraphScope};

    let d = GraphRetrievalOptions::default();
    let scope = match graph_str_field(args, "scope")?.as_deref() {
        None | Some("start_repos") | Some("seed_repos") => GraphScope::SeedRepos,
        Some("current") => GraphScope::Current,
        Some("all") => GraphScope::All,
        Some(other) => {
            return Err(invalid(format!(
                "'scope' for code_search mode=graph must be start_repos, current, or all (got '{other}')"
            )))
        }
    };
    let graph_weight = match args.get("graph_weight") {
        None | Some(Value::Null) => d.graph_weight,
        Some(v) => v
            .as_f64()
            .filter(|w| w.is_finite() && *w >= 0.0)
            .ok_or_else(|| invalid("'graph_weight' must be a finite number >= 0"))?,
    };
    let opts = GraphRetrievalOptions {
        limit,
        expansion_depth: graph_u32_min(args, "depth", d.expansion_depth, 0)?,
        fanout: graph_usize_min(args, "fanout", d.fanout, 1)?,
        graph_weight,
        scope,
        fusion: match fusion {
            FusionAlgo::Rrf => FusionMethod::Rrf,
            FusionAlgo::CombMnz => FusionMethod::CombMnz,
        },
        current_repo: current.map(str::to_string),
        repo: repo_arg,
        exclude_repos: if wants_sessions(q) {
            Vec::new()
        } else {
            vec![crate::sessions::REPO.to_string()]
        },
        include_heuristic: false,
        ..d
    };
    let mut res = indexio_graph_retrieval::search_graph_hybrid(engine, q, Some(embedder), &opts)
        .map_err(|e| internal(format!("graph search failed: {e}")))?;
    if !wants_sessions(q) {
        res.hits.retain(|h| h.hit.repo != crate::sessions::REPO);
        res.returned = res.hits.len();
    }
    *baseline = None;
    if format == OutputFormat::Text {
        return Ok(plain_result(mcp_text::graph_hits(&res)));
    }
    let mut v = serde_json::to_value(&res)
        .map_err(|e| internal(format!("serialize graph search result: {e}")))?;
    v["mode"] = json!("graph");
    Ok(text_result(v))
}

fn context_options(args: &Value) -> Result<indexio_agent::ContextOptions, (i64, String)> {
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let d = indexio_agent::ContextOptions::default();
    let scope = graph_str_field(args, "scope")?.unwrap_or(d.scope);
    if !matches!(scope.as_str(), "repo" | "all") {
        return Err(invalid("'scope' for context_for_symbol must be \"repo\" or \"all\""));
    }
    Ok(indexio_agent::ContextOptions {
        max_tokens: graph_usize_min(args, "max_tokens", d.max_tokens, 1)?,
        max_bytes: graph_usize_min(args, "max_bytes", d.max_bytes, 1)?,
        max_source_lines: graph_u32_min(args, "max_source_lines", d.max_source_lines, 1)?,
        max_nodes: graph_usize_min(args, "max_nodes", d.max_nodes, 1)?,
        max_edges: graph_usize_min(args, "max_edges", d.max_edges, 1)?,
        max_candidates: graph_usize_min(args, "max_candidates", d.max_candidates, 1)?,
        max_imports: graph_usize_min(args, "max_imports", d.max_imports, 1)?,
        max_sites_per_item: graph_usize_min(args, "max_sites_per_item", d.max_sites_per_item, 1)?,
        max_doc_lines: graph_usize_min(args, "max_doc_lines", d.max_doc_lines, 1)?,
        max_doc_chars: graph_usize_min(args, "max_doc_chars", d.max_doc_chars, 1)?,
        include_callers: graph_bool_field(args, "include_callers", d.include_callers)?,
        include_callees: graph_bool_field(args, "include_callees", d.include_callees)?,
        include_implementations: graph_bool_field(args, "include_implementations", d.include_implementations)?,
        include_imports: graph_bool_field(args, "include_imports", d.include_imports)?,
        include_docs: graph_bool_field(args, "include_docs", d.include_docs)?,
        include_related_tests: graph_bool_field(args, "include_related_tests", d.include_related_tests)?,
        include_test_content_fallback: graph_bool_field(args, "include_test_content_fallback", d.include_test_content_fallback)?,
        scope,
        include_heuristic: graph_bool_field(args, "include_heuristic", d.include_heuristic)?,
    })
}

const AFFECTED_EDGE_TYPES: &[&str] = &[
    "calls", "call", "callsites", "references", "reference", "refs", "ref", "types", "type", "values", "value",
    "inheritance", "inherits", "inherit", "implements", "implementation", "implement", "imports", "import", "dependencies",
    "deps", "containment", "contains", "contain", "parent", "children", "all", "*",
];

fn affected_request_options(
    engine: &Engine,
    args: &Value,
    current: Option<&str>,
) -> Result<(indexio_agent::AffectedTestsRequest, indexio_agent::AffectedTestsOptions), (i64, String)> {
    if !args.is_object() {
        return Err(invalid("arguments must be an object"));
    }
    let has_exact = args.get("targets").is_some_and(|v| !v.is_null())
        || args.get("symbol_ids").is_some_and(|v| !v.is_null());
    let targets = if has_exact { exact_impact_selectors(args)? } else { Vec::new() };
    let repo = graph_str_field(args, "repo")?;
    let diff = match args.get("diff") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(invalid("'diff' must be a string")),
    };
    let changed_files = string_list_field(args, "changed_files", None)?.unwrap_or_default();
    let has_diff = diff.as_deref().is_some_and(|d| !d.trim().is_empty());
    if targets.is_empty() && !has_diff && changed_files.is_empty() {
        return Err(invalid(
            "affected_tests requires non-empty 'targets' or 'symbol_ids', a non-empty 'diff', or non-empty 'changed_files'",
        ));
    }
    if (has_diff || !changed_files.is_empty()) && repo.is_none() {
        return Err(invalid("'repo' is required with 'diff' or 'changed_files'"));
    }
    if let Some(r) = &repo {
        if !engine.visible_repos().iter().any(|vr| vr == r) {
            return Err(invalid(format!("no repo '{r}' in this index view")));
        }
    }

    let d = indexio_agent::AffectedTestsOptions::default();
    let scope = graph_str_field(args, "scope")?.unwrap_or(d.scope);
    if !matches!(scope.as_str(), "start_repos" | "repo" | "current" | "all") {
        return Err(invalid("'scope' for affected_tests must be \"start_repos\", \"repo\", \"current\", or \"all\""));
    }
    let opts = indexio_agent::AffectedTestsOptions {
        depth: graph_u32_min(args, "depth", d.depth, 1)?,
        scope,
        edge_types: string_list_field(args, "edge_types", Some(AFFECTED_EDGE_TYPES))?.unwrap_or(d.edge_types),
        include_heuristic: graph_bool_field(args, "include_heuristic", d.include_heuristic)?,
        current_repo: graph_str_field(args, "current_repo")?.or_else(|| current.map(str::to_string)),
        max_targets: graph_usize_min(args, "max_targets", d.max_targets, 1)?,
        max_nodes: graph_usize_min(args, "max_nodes", d.max_nodes, 1)?,
        max_edges: graph_usize_min(args, "max_edges", d.max_edges, 1)?,
        max_fanout: graph_usize_min(args, "max_fanout", d.max_fanout, 1)?,
        max_tests: graph_usize_min(args, "max_tests", d.max_tests, 1)?,
        max_witnesses_per_test: graph_usize_min(args, "max_witnesses_per_test", d.max_witnesses_per_test, 1)?,
        max_hops_per_witness: graph_usize_min(args, "max_hops_per_witness", d.max_hops_per_witness, 1)?,
        max_importers_per_file: graph_usize_min(args, "max_importers_per_file", d.max_importers_per_file, 1)?,
        max_legacy_sites: graph_usize_min(args, "max_legacy_sites", d.max_legacy_sites, 1)?,
        max_changed_files: graph_usize_min(args, "max_changed_files", d.max_changed_files, 1)?,
        package_fallback_per_package: graph_usize_min(args, "package_fallback_per_package", d.package_fallback_per_package, 1)?,
        include_package_fallback: graph_bool_field(args, "include_package_fallback", d.include_package_fallback)?,
        include_test_content_fallback: graph_bool_field(args, "include_test_content_fallback", d.include_test_content_fallback)?,
        max_content_sites_per_root: graph_usize_min(args, "max_content_sites_per_root", d.max_content_sites_per_root, 1)?,
        max_candidates: graph_usize_min(args, "max_candidates", d.max_candidates, 1)?,
    };
    Ok((
        indexio_agent::AffectedTestsRequest { targets, repo, diff, changed_files },
        opts,
    ))
}

fn service_graph_query_error(error: indexio_service_graph::QueryError) -> (i64, String) {
    match error {
        indexio_service_graph::QueryError::Serialization(_) => internal(error.to_string()),
        other => invalid(other.to_string()),
    }
}

fn service_graph_from_json<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, (i64, String)> {
    serde_json::from_value(value)
        .map_err(|e| invalid(format!("invalid service_graph arguments: {e}")))
}

fn service_graph_query_value(args: &Value) -> Result<Value, (i64, String)> {
    match args.get("query") {
        None | Some(Value::Null) => Ok(args.clone()),
        Some(v) if v.is_object() => Ok(v.clone()),
        Some(_) => Err(invalid("'query' must be an object")),
    }
}

fn service_graph_usize(value: &Value, key: &str, default: usize) -> Result<usize, (i64, String)> {
    let Some(v) = value.get(key).filter(|v| !v.is_null()) else {
        return Ok(default);
    };
    let n = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid(format!("'{key}' must be a positive integer")))?;
    Ok(n)
}

fn service_graph_envelope(
    op: &str,
    result: Value,
    view: &indexio_service_graph::ServiceGraphView,
    match_status: Option<indexio_service_graph::MatchStatus>,
    ambiguous: bool,
    truncated: bool,
    has_more: Option<bool>,
) -> Result<Value, (i64, String)> {
    let report = &view.report;
    let issues = serde_json::to_value(&view.issues)
        .map_err(|e| internal(format!("serialize service graph issues: {e}")))?;
    Ok(json!({
        "op": op,
        "result": result,
        "meta": {
            "precision": "heuristic",
            "heuristic": true,
            "ambiguous": ambiguous,
            "match_status": match_status,
            "truncated": truncated,
            "has_more": has_more,
            "view": view.view,
            "load": {
                "visible_files": report.visible_files,
                "loaded_service_docs": report.loaded_service_docs,
                "missing_service_docs": report.missing_service_docs,
                "rejected_service_docs": report.rejected_service_docs,
                "corrupt_or_stale_docs": report.rejected_service_docs,
                "fact_count": report.fact_count,
                "graph_reused": report.graph_reused,
            },
            "issues": issues,
            "issues_truncated": report.rejected_service_docs > view.issues.len(),
        },
    }))
}

fn service_graph_tool(
    engine: &Engine,
    args: &Value,
    format: OutputFormat,
) -> Result<Value, (i64, String)> {
    use indexio_service_graph::{
        ConfigLookupQuery, DiLookupQuery, MatchStatus, MatchTargetsQuery, RouteLookupQuery,
        RpcLookupQuery, SqlLookupQuery, TraceOptions, TraceRequest,
    };

    let op = args
        .get("op")
        .or_else(|| args.get("mode"))
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("service_graph requires 'op'"))?;
    let view = engine
        .service_graph_view()
        .map_err(|e| internal(format!("service graph view load failed: {e}")))?;

    let payload = match op {
        "lookup_routes" => {
            let q: RouteLookupQuery = service_graph_from_json(service_graph_query_value(args)?)?;
            let r = view.lookup_routes(&q).map_err(service_graph_query_error)?;
            let (more, trunc) = (r.has_more, r.results_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                false,
                trunc,
                Some(more),
            )?
        }
        "lookup_rpc" => {
            let q: RpcLookupQuery = service_graph_from_json(service_graph_query_value(args)?)?;
            let r = view.lookup_rpc(&q).map_err(service_graph_query_error)?;
            let (more, trunc) = (r.has_more, r.results_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                false,
                trunc,
                Some(more),
            )?
        }
        "lookup_di" => {
            let q: DiLookupQuery = service_graph_from_json(service_graph_query_value(args)?)?;
            let r = view.lookup_di(&q).map_err(service_graph_query_error)?;
            let (more, trunc) = (r.has_more, r.results_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                false,
                trunc,
                Some(more),
            )?
        }
        "lookup_config" => {
            let q: ConfigLookupQuery = service_graph_from_json(service_graph_query_value(args)?)?;
            let r = view.lookup_config(&q).map_err(service_graph_query_error)?;
            let (more, trunc) = (r.has_more, r.results_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                false,
                trunc,
                Some(more),
            )?
        }
        "lookup_sql" => {
            let q: SqlLookupQuery = service_graph_from_json(service_graph_query_value(args)?)?;
            let r = view.lookup_sql(&q).map_err(service_graph_query_error)?;
            let (more, trunc) = (r.has_more, r.results_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                false,
                trunc,
                Some(more),
            )?
        }
        "match_fact" => {
            let query_obj = args.get("query").filter(|v| v.is_object());
            let fact_id = args
                .get("fact_id")
                .or_else(|| args.get("id"))
                .or_else(|| query_obj.and_then(|q| q.get("fact_id")))
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("match_fact requires 'fact_id'"))?;
            let r = view.match_fact_id(fact_id).map_err(service_graph_query_error)?;
            let (status, amb, trunc) = (r.status, r.status == MatchStatus::Ambiguous, r.candidates_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                Some(status),
                amb,
                trunc,
                None,
            )?
        }
        "match_targets" => {
            let target_value = match args.get("target").filter(|v| v.is_object()) {
                Some(t) => t.clone(),
                None => service_graph_query_value(args)?,
            };
            let q: MatchTargetsQuery = service_graph_from_json(target_value)?;
            let r = view.match_targets(&q).map_err(service_graph_query_error)?;
            let (status, amb, trunc) = (r.status, r.status == MatchStatus::Ambiguous, r.candidates_truncated);
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                Some(status),
                amb,
                trunc,
                None,
            )?
        }
        "trace" => {
            let base = service_graph_query_value(args)?;
            let fact_ids_value = base.get("fact_ids").cloned().unwrap_or_else(|| json!([]));
            let fact_ids: Vec<String> = service_graph_from_json(fact_ids_value)?;
            let opt_src = base.get("options").filter(|v| v.is_object()).unwrap_or(&base);
            let d = TraceOptions::default();
            let include_same_file = match opt_src.get("include_same_file") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err(invalid("'include_same_file' must be a boolean")),
            };
            let options = TraceOptions {
                max_depth: service_graph_usize(opt_src, "max_depth", d.max_depth)?,
                max_nodes: service_graph_usize(opt_src, "max_nodes", d.max_nodes)?,
                max_edges: service_graph_usize(opt_src, "max_edges", d.max_edges)?,
                max_neighbors_per_node: service_graph_usize(
                    opt_src,
                    "max_neighbors_per_node",
                    d.max_neighbors_per_node,
                )?,
                include_same_file,
            };
            let r = view
                .trace(&TraceRequest { fact_ids, options })
                .map_err(service_graph_query_error)?;
            let mut sources = std::collections::HashSet::new();
            let mut ambiguous = false;
            for edge in &r.edges {
                if edge.kind != indexio_service_graph::TraceEdgeKind::SameFileCooccurrence
                    && !sources.insert((edge.source_fact_id.clone(), edge.kind))
                {
                    ambiguous = true;
                    break;
                }
            }
            let trunc = r.truncated;
            service_graph_envelope(
                op,
                serde_json::to_value(&r).map_err(|e| internal(e.to_string()))?,
                &view,
                None,
                ambiguous,
                trunc,
                None,
            )?
        }
        other => {
            return Err(invalid(format!(
                "unknown service_graph op '{other}'; expected lookup_routes, lookup_rpc, lookup_di, lookup_config, lookup_sql, match_fact, match_targets, or trace"
            )))
        }
    };

    if format == OutputFormat::Text {
        Ok(plain_result(mcp_text::service_graph(&payload)))
    } else {
        Ok(text_result(payload))
    }
}

fn affected_tests_tool(
    engine: &Engine,
    args: &Value,
    current: Option<&str>,
    format: OutputFormat,
    local_worktree: bool,
) -> Result<Value, (i64, String)> {
    let (request, options) = affected_request_options(engine, args, current)?;
    let data_dir: Option<std::path::PathBuf> = if local_worktree {
        engine.data_dir().map(|d| d.to_path_buf())
    } else {
        None
    };
    let root_cache = std::sync::Mutex::new(std::collections::HashMap::<String, Option<std::path::PathBuf>>::new());
    let content = |repo: &str, path: &str| -> Option<Vec<u8>> {
        if local_worktree {
            let root = {
                let mut cache = root_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(r) = cache.get(repo) {
                    r.clone()
                } else {
                    let found = data_dir.as_ref().and_then(|d| crate::impact_cli::resolve_repo_path(d, repo).ok());
                    cache.insert(repo.to_string(), found.clone());
                    found
                }
            }?;
            crate::impact_cli::working_tree_provider(Some(root))(path)
        } else {
            // Remote HTTP: `engine` is already the caller's ACL/overlay view
            // (overlay shards shadow the base and Visibility is applied).
            engine.file_content(repo, path)
        }
    };
    let mut report = indexio_agent::affected_tests_with_content(engine, &request, &options, &content);
    // Defense in depth alongside the view's ShardSet visibility.
    let visible: std::collections::HashSet<String> = engine.visible_repos().into_iter().collect();
    report.tests.retain(|t| visible.contains(&t.repo));
    report.roots.retain(|r| visible.contains(&r.repo));
    report.change_coverage.retain(|c| visible.contains(&c.repo));
    for amb in &mut report.ambiguous_targets {
        amb.candidates.retain(|c| visible.contains(&c.repo));
    }
    let v = serde_json::to_value(&report)
        .map_err(|e| internal(format!("serialize affected tests report: {e}")))?;
    if format == OutputFormat::Text {
        return Ok(plain_result(mcp_text::affected_tests(&v)));
    }
    Ok(text_result(v))
}

fn ambiguous_selector_message(tool: &str, v: &Value) -> String {
    let mut msg = format!(
        "{tool}: selector is ambiguous; pass an exact id/ref or narrow with repo/path/line/kind"
    );
    if let Some(cands) = v["candidates"].as_array().filter(|c| !c.is_empty()) {
        let shown: Vec<String> = cands
            .iter()
            .take(5)
            .map(|c| {
                let q = c["qualified_name"]
                    .as_str()
                    .or_else(|| c["name"].as_str())
                    .unwrap_or("?");
                let r = c["repo"].as_str().unwrap_or("?");
                let p = c["path"].as_str().unwrap_or("?");
                let l = c["start_line"].as_u64().unwrap_or(0);
                format!("{q} ({r}:{p}:{l})")
            })
            .collect();
        msg.push_str(&format!(": {}", shown.join(", ")));
    }
    msg
}

fn exact_impact_selectors(
    args: &Value,
) -> Result<Vec<indexio_query::graph::GraphSelector>, (i64, String)> {
    let mut out = Vec::new();
    if let Some(v) = args.get("targets").filter(|v| !v.is_null()) {
        match v {
            Value::Array(a) => {
                if a.is_empty() {
                    return Err(invalid("'targets' must not be an empty array"));
                }
                for item in a {
                    out.push(selector_from_value(item)?);
                }
            }
            Value::String(_) | Value::Object(_) => out.push(selector_from_value(v)?),
            _ => {
                return Err(invalid(
                    "'targets' must be an array of selector strings or objects",
                ))
            }
        }
    }
    if let Some(v) = args.get("symbol_ids").filter(|v| !v.is_null()) {
        let items: Vec<&Value> = match v {
            Value::Array(a) if !a.is_empty() => a.iter().collect(),
            Value::String(_) => vec![v],
            _ => {
                return Err(invalid(
                    "'symbol_ids' must be a non-empty array of symbol ID strings",
                ))
            }
        };
        for item in items {
            let s = item
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| invalid("'symbol_ids' entries must be non-empty strings"))?;
            let mut sel = indexio_query::graph::GraphSelector::default();
            sel.id = Some(s.to_string());
            out.push(sel);
        }
    }
    if out.is_empty() {
        return Err(invalid(
            "exact impact requires non-empty 'targets' or 'symbol_ids'",
        ));
    }
    Ok(out)
}

fn exact_impact_traverse_options(
    args: &Value,
    iopts: &indexio_query::ImpactOptions,
) -> Result<indexio_query::graph::GraphTraverseOptions, (i64, String)> {
    let base = graph_traverse_options(args)?;
    Ok(indexio_query::graph::GraphTraverseOptions {
        direction: "in".to_string(),
        depth: iopts.depth.min(GRAPH_TRAVERSE_MAX_DEPTH),
        scope: graph_str_field(args, "scope")?.unwrap_or_else(|| "all".to_string()),
        max_nodes: iopts.max_sites.saturating_mul(2).max(100).min(GRAPH_TRAVERSE_MAX_NODES),
        max_edges: iopts.max_sites.min(GRAPH_TRAVERSE_MAX_EDGES),
        max_fanout: iopts.max_fanout.min(GRAPH_TRAVERSE_MAX_FANOUT),
        offset: 0,
        limit: iopts.max_sites.clamp(1, GRAPH_TRAVERSE_MAX_LIMIT),
        edge_types: base.edge_types,
        include_heuristic: base.include_heuristic,
    })
}

fn exact_impact_report(
    engine: &Engine,
    selectors: &[indexio_query::graph::GraphSelector],
    current: Option<&str>,
    _iopts: &indexio_query::ImpactOptions,
    topts: &indexio_query::graph::GraphTraverseOptions,
) -> Result<(indexio_query::ImpactReport, bool), (i64, String)> {
    use indexio_query::{FileImpact, ImpactReport, ImpactSite};
    use std::collections::BTreeMap;

    let t0 = std::time::Instant::now();
    let mut roots = Vec::new();
    let mut definitions = Vec::new();
    let mut exact_starts = Vec::new();
    for sel in selectors {
        let r = engine.graph_resolve(sel, current, 10);
        let rv = serde_json::to_value(&r)
            .map_err(|e| internal(format!("serialize graph result: {e}")))?;
        if r.ambiguous {
            return Err(invalid(ambiguous_selector_message(
                "impact_of_symbol target",
                &rv,
            )));
        }
        let sym = rv
            .get("symbol")
            .filter(|s| s.is_object() && !s.is_null())
            .filter(|_| r.resolved);
        let Some(sym) = sym else {
            return Err(invalid(
                "impact target selector did not resolve to a unique symbol in this index view",
            ));
        };
        let repo = sym["repo"].as_str().unwrap_or("").to_string();
        let path = sym["path"].as_str().unwrap_or("").to_string();
        let line = sym["start_line"].as_u64().unwrap_or(1) as u32;
        let qname = sym["qualified_name"]
            .as_str()
            .or_else(|| sym["name"].as_str())
            .unwrap_or("")
            .to_string();
        let snippet = sym["signature"].as_str().unwrap_or("").to_string();
        let col = sym["col"].as_u64().unwrap_or(0) as u32;
        if !qname.is_empty() {
            roots.push(qname);
        }
        let mut start = indexio_query::graph::GraphSelector::default();
        start.id = sym["id"]
            .as_str()
            .map(str::to_string)
            .or_else(|| sel.id.clone());
        start.reference = sym["ref"]
            .as_str()
            .or_else(|| sym["reference"].as_str())
            .map(str::to_string)
            .or_else(|| sel.reference.clone());
        exact_starts.push(start);
        definitions.push(indexio_types::SearchHit {
            repo,
            path: path.clone(),
            line,
            col,
            snippet,
            score: 0.0,
            lang: indexio_types::Lang::from_path(&path),
        });
    }

    let tres = engine.graph_traverse(&exact_starts, current, topts);
    let tv = serde_json::to_value(&tres)
        .map_err(|e| internal(format!("serialize graph result: {e}")))?;
    let visible: std::collections::HashSet<String> = engine.visible_repos().into_iter().collect();
    let nodes: Vec<&Value> = tv["nodes"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let node_by_id = |key: Option<&str>| -> Option<&Value> {
        let key = key?;
        nodes.iter().copied().find(|n| {
            ["id", "symbol_id", "node_id", "key"]
                .iter()
                .any(|k| n[*k].as_str() == Some(key))
        })
    };

    let mut sites = Vec::new();
    if let Some(edges) = tv["edges"].as_array() {
        for e in edges {
            let witness = e.get("witness").filter(|w| w.is_object()).unwrap_or(e);
            let repo = witness["repo"]
                .as_str()
                .or_else(|| e["repo"].as_str())
                .unwrap_or("");
            let path = witness["path"]
                .as_str()
                .or_else(|| e["path"].as_str())
                .unwrap_or("");
            let line = witness["line"]
                .as_u64()
                .or_else(|| e["line"].as_u64())
                .unwrap_or(0) as u32;
            if repo.is_empty() || path.is_empty() || line == 0 || !visible.contains(repo) {
                continue;
            }
            let src_key = e["src"]
                .as_str()
                .or_else(|| e["from"].as_str())
                .or_else(|| e["source"].as_str())
                .or_else(|| e["source_id"].as_str())
                .or_else(|| e["from_id"].as_str());
            let dst_key = e["dst"]
                .as_str()
                .or_else(|| e["to"].as_str())
                .or_else(|| e["target"].as_str())
                .or_else(|| e["target_id"].as_str())
                .or_else(|| e["to_id"].as_str());
            let src_node = node_by_id(src_key);
            let dst_node = node_by_id(dst_key);
            let symbol = e["symbol"]
                .as_str()
                .or_else(|| dst_node.and_then(|n| n["name"].as_str()))
                .or_else(|| dst_node.and_then(|n| n["qualified_name"].as_str()))
                .unwrap_or("")
                .to_string();
            let caller = e["caller"]
                .as_str()
                .or_else(|| e["caller_qualified_name"].as_str())
                .or_else(|| src_node.and_then(|n| n["qualified_name"].as_str()))
                .or_else(|| src_node.and_then(|n| n["name"].as_str()))
                .unwrap_or("")
                .to_string();
            let snippet = witness["snippet"]
                .as_str()
                .or_else(|| e["snippet"].as_str())
                .map(str::to_string)
                .or_else(|| {
                    engine
                        .read_span(repo, path, line, line)
                        .map(|(s, _)| s.trim().to_string())
                })
                .unwrap_or_default();
            let depth = e["depth"].as_u64().unwrap_or(1).max(1) as u32;
            sites.push(ImpactSite {
                repo: repo.to_string(),
                path: path.to_string(),
                line,
                lang: indexio_types::Lang::from_path(path),
                symbol,
                caller,
                depth,
                snippet,
            });
            if sites.len() >= topts.max_edges {
                break;
            }
        }
    }

    let mut by_file: BTreeMap<(String, String), (u32, u32)> = BTreeMap::new();
    for s in &sites {
        let entry = by_file
            .entry((s.repo.clone(), s.path.clone()))
            .or_insert((0, u32::MAX));
        entry.0 += 1;
        entry.1 = entry.1.min(s.depth);
    }
    let files: Vec<FileImpact> = by_file
        .into_iter()
        .map(|((repo, path), (count, min_depth))| FileImpact {
            repo,
            path,
            sites: count,
            min_depth,
        })
        .collect();
    let fallback_used = tv["fallback_used"].as_bool().unwrap_or(false);
    let truncated =
        tv["truncated"].as_bool().unwrap_or(false) || tv["has_more"].as_bool().unwrap_or(false);
    Ok((
        ImpactReport {
            roots,
            definitions,
            sites,
            files,
            importers: Vec::new(),
            truncated,
            took_ms: t0.elapsed().as_millis() as u64,
        },
        fallback_used,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use indexio_core::grams::{self, CommonGrams};
    use indexio_index::ShardWriter;
    use indexio_types::{BlobId, CallRec, DocMeta, ExtractedArtifact, Lang, SymbolKind, SymbolRec};

    /// Fixture engine: one shard, repo "alpha", two docs with a symbol and
    /// a call posting (same pattern as the indexio-query tests).
    fn fixture_engine() -> (tempfile::TempDir, Engine) {
        let tmp = tempfile::tempdir().unwrap();
        let shards = tmp.path().join("shards");
        std::fs::create_dir_all(&shards).unwrap();

        let docs = [
            (
                "src/foo.rs",
                "fn foo_bar_123(x: i32) -> i32 {\n    helper(x)\n}\n",
                vec![SymbolRec {
                    name: "foo_bar_123".into(),
                    kind: SymbolKind::Fn,
                    line: 1,
                    col: 0,
                    scope: String::new(),
                }],
                vec![],
            ),
            (
                "src/caller.rs",
                "fn run() {\n    foo_bar_123(3);\n}\n",
                vec![SymbolRec {
                    name: "run".into(),
                    kind: SymbolKind::Fn,
                    line: 1,
                    col: 0,
                    scope: String::new(),
                }],
                vec![CallRec {
                    callee: "foo_bar_123".into(),
                    caller: "run".into(),
                    line: 2,
                }],
            ),
        ];
        write_shard(&shards, &docs, &["alpha".to_string()]);
        let engine = Engine::open(tmp.path()).unwrap();
        (tmp, engine)
    }

    type Doc<'a> = (
        &'a str,
        &'a str,
        Vec<SymbolRec>,
        Vec<CallRec>,
    );

    fn write_shard(dir: &Path, docs: &[Doc], repos: &[String]) {
        let mut w = ShardWriter::new(dir).unwrap();
        for (path, content, symbols, calls) in docs {
            let content = content.as_bytes();
            let art = ExtractedArtifact {
                ngrams: grams::extract(content, &CommonGrams::empty()),
                symbols: symbols.clone(),
                calls: calls.clone(),
                raw_len: content.len() as u32,
                lang: Lang::Rust,
                graph: Default::default(),
            };
            let meta = DocMeta {
                blob: BlobId::from_content(content),
                repo_id: 0,
                path: path.to_string(),
                lang: Lang::Rust,
                raw_len: content.len() as u32,
            };
            w.add_doc(&meta, content, &art).unwrap();
        }
        w.finish(repos).unwrap();
    }

    fn parse_resp(s: &str) -> Value {
        serde_json::from_str(s).unwrap()
    }

    /// Offline embedder for the semantic plane in tests.
    fn hash_emb() -> indexio_embed::embed::HashEmbedder {
        indexio_embed::embed::HashEmbedder::new(512)
    }

    /// Offline reranker for the rerank stage in tests.
    fn rr() -> indexio_embed::rerank::OverlapReranker {
        indexio_embed::rerank::OverlapReranker
    }

    #[test]
    fn initialize_handshake_shape() {
        let (_t, e) = fixture_engine();
        let out = handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap();
        let v = parse_resp(&out);
        assert_eq!(v["jsonrpc"], "2.0");
        assert_eq!(v["id"], 1);
        assert_eq!(v["result"]["protocolVersion"], "2024-11-05");
        assert!(v["result"]["capabilities"]["tools"].is_object());
        assert_eq!(v["result"]["serverInfo"]["name"], "indexio");
        assert_eq!(v["result"]["serverInfo"]["version"], "0.1.0");
    }

    #[test]
    fn ping_returns_empty_object() {
        let (_t, e) = fixture_engine();
        let out = handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#).unwrap();
        let v = parse_resp(&out);
        assert_eq!(v["id"], 2);
        assert_eq!(v["result"], json!({}));
    }

    #[test]
    fn initialized_notification_gets_no_reply() {
        let (_t, e) = fixture_engine();
        assert!(handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        // any id-less message is a notification, even known methods
        assert!(handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","method":"ping"}"#).is_none());
        assert!(handle(&e, &hash_emb(), &rr(), "").is_none());
    }

    #[test]
    fn tools_list_has_expected_tools_with_schemas() {
        let (_t, e) = fixture_engine();
        let out = handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#).unwrap();
        let v = parse_resp(&out);
        let tools = v["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 19);
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        for want in [
            "code_search",
            "semantic_search",
            "code_grep",
            "find_symbol",
            "who_calls",
            "index_stats",
            "impact_of_symbol",
            "impact_of_diff",
            "file_outline",
            "read_span",
            "list_files",
            "refresh_index",
            "resolve_symbol",
            "find_references",
            "graph_traverse",
            "context_for_symbol",
            "affected_tests",
            "service_graph",
        ] {
            assert!(names.contains(&want), "missing tool {want}");
        }
        for t in tools {
            assert_eq!(t["inputSchema"]["type"], "object");
            assert!(t["inputSchema"]["properties"].is_object(), "{}", t["name"]);
            assert!(t["description"].is_string());
        }
        for name in ["resolve_symbol", "find_references", "graph_traverse", "context_for_symbol", "affected_tests"] {
            let t = tools.iter().find(|t| t["name"] == name).unwrap();
            assert!(t.get("_meta").is_none(), "{name} must stay deferred");
            assert_eq!(t["inputSchema"]["required"], json!([]));
            assert_eq!(t["annotations"]["readOnlyHint"], true);
            if matches!(name, "resolve_symbol" | "find_references" | "context_for_symbol") {
                assert!(t["inputSchema"]["properties"]["id"].is_object());
                assert!(t["inputSchema"]["properties"]["ref"].is_object());
            }
        }
        assert!(tools
            .iter()
            .find(|t| t["name"] == "resolve_symbol")
            .unwrap()["inputSchema"]["properties"]["line"]
            .is_object());
        let gt = tools
            .iter()
            .find(|t| t["name"] == "graph_traverse")
            .unwrap();
        for p in [
            "start",
            "starts",
            "edge_types",
            "direction",
            "depth",
            "scope",
            "max_nodes",
            "max_edges",
            "max_fanout",
            "offset",
            "limit",
        ] {
            assert!(
                gt["inputSchema"]["properties"].get(p).is_some(),
                "graph_traverse lacks {p}"
            );
        }
        // required params
        // the hot tools skip Claude Code's ToolSearch, the rest stay deferred
        let loaded: Vec<&str> = tools.iter().filter(|t| t["_meta"]["anthropic/alwaysLoad"] == true).map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(loaded, ["code_search", "code_grep", "list_files", "recall", "file_outline", "read_span"]);
        let sg = tools.iter().find(|t| t["name"] == "service_graph").unwrap();
        assert!(sg.get("_meta").is_none(), "service_graph must stay deferred");
        assert_eq!(sg["annotations"]["readOnlyHint"], true);
        assert_eq!(sg["annotations"]["destructiveHint"], false);
        assert_eq!(sg["inputSchema"]["required"], json!(["op"]));
        assert!(!wants_semantic("service_graph", &json!({"mode": "semantic"})));
        assert!(!is_refresh_call(&json!({"method": "tools/call", "params": {"name": "service_graph"}})));
        let cs = tools.iter().find(|t| t["name"] == "code_search").unwrap();
        // `query` or code_grep's `pattern`: neither is schema-required
        assert_eq!(cs["inputSchema"]["required"], json!([]));
        // code_search gained the optional mode enum
        assert_eq!(
            cs["inputSchema"]["properties"]["mode"]["enum"],
            json!(["lexical", "semantic", "hybrid", "graph"])
        );
        // descriptions tell the agent WHEN to use each mode
        let cs_desc = cs["description"].as_str().unwrap();
        for kw in ["lexical", "semantic", "hybrid", "graph"] {
            assert!(cs_desc.contains(kw), "code_search description lacks '{kw}'");
        }
        let ss = tools.iter().find(|t| t["name"] == "semantic_search").unwrap();
        assert_eq!(ss["inputSchema"]["required"], json!(["query"]));
        assert!(ss["inputSchema"]["properties"]["k"].is_object());
        assert!(
            ss["description"].as_str().unwrap().contains("natural-language"),
            "semantic_search description must say when to use it"
        );
    }

    #[test]
    fn tools_call_code_search_against_fixture() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","limit":10}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["id"], 4);
        let content = v["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"], "text");
        let payload: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
        let paths: Vec<&str> = payload["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["path"].as_str().unwrap())
            .collect();
        assert!(paths.contains(&"src/foo.rs"), "{paths:?}");
        assert!(paths.contains(&"src/caller.rs"), "{paths:?}");
        assert_eq!(payload["truncated"], false);
        assert!(payload["took_ms"].is_u64());
    }

    /// shards written by other processes are folded by any
    /// server's periodic check, not only after its own refresh.
    #[test]
    fn periodic_check_compacts_shards_other_writers_left() {
        let (t, e) = fixture_engine();
        let dir = e.data_dir().unwrap().to_path_buf();
        let shards = dir.join("shards");
        // 14 one-doc delta shards, as hooks and syncs would leave them
        for i in 0..14 {
            let path = format!("src/extra_{i}.rs");
            let body = format!("fn extra_{i}() {{}}\n");
            write_shard(&shards, &[(path.as_str(), body.as_str(), vec![], vec![])], &["alpha".to_string()]);
        }
        assert!(shards_stamp(&shards).0 > COMPACT_ABOVE);
        let server = McpServer::with_format(Engine::open(&dir).unwrap(), Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Text);
        let _ = t.path();
        // an ordinary call, no edit of the session's own repo
        let _ = server.handle(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"find_symbol","arguments":{"name":"foo_bar_123"}}}"#);
        server.finish_background_work();
        assert!(shards_stamp(&shards).0 <= COMPACT_TO, "shards left: {}", shards_stamp(&shards).0);
        // and the merged index still answers
        let v = parse_resp(&server.handle(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"extra_7","mode":"lexical"}}}"#).unwrap());
        assert!(v["result"]["content"][0]["text"].as_str().unwrap().contains("extra_7.rs"), "{v}");
    }

    #[test]
    fn tools_call_symbol_calls_and_stats() {
        let (_t, e) = fixture_engine();
        let find = r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"find_symbol","arguments":{"name":"foo_bar_123"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), find).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(payload.as_array().unwrap()[0]["path"], "src/foo.rs");

        let calls = r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"who_calls","arguments":{"name":"foo_bar_123"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), calls).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(payload.as_array().unwrap()[0]["path"], "src/caller.rs");

        let stats = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"index_stats","arguments":{}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), stats).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(payload["doc_count"], 2);
        assert_eq!(payload["repos"], json!(["alpha"]));
    }

    /// the whole-file Read baseline of `read_span` is
    /// charged on the first span of a file and again once the file changed,
    /// never for a repeat span of the same version.
    #[test]
    fn read_span_baseline_is_charged_once_per_file_version() {
        let (tmp, e) = fixture_engine();
        let seen = new_read_seen();
        let span = |e: &Engine, seen: &ReadSeen| {
            let mut baseline = None;
            let args = json!({"repo": "alpha", "path": "src/foo.rs", "start": 1, "end": 1});
            call_tool(e, &hash_emb(), &rr(), "read_span", &args, OutputFormat::Json, None, seen, &mut baseline, true).unwrap();
            baseline
        };
        let whole = crate::usage::read_bytes(&e.file_content("alpha", "src/foo.rs").unwrap());
        assert!(whole > 0);
        assert_eq!(span(&e, &seen), Some(whole), "first span: the harness would have read the file");
        assert_eq!(span(&e, &seen), Some(0), "same version again: nothing new to charge");

        // the file changes (a later shard shadows the doc): charged again
        write_shard(
            &tmp.path().join("shards"),
            &[("src/foo.rs", "fn foo_bar_123(x: u32) -> u32 {\n    helper(x + 1)\n}\n", vec![], vec![])],
            &["alpha".to_string()],
        );
        let e2 = Engine::open(tmp.path()).unwrap();
        let whole2 = crate::usage::read_bytes(&e2.file_content("alpha", "src/foo.rs").unwrap());
        assert_eq!(span(&e2, &seen), Some(whole2), "changed file: read again");
        assert_eq!(span(&e2, &seen), Some(0));
    }

    #[test]
    fn a_repeated_read_span_is_answered_with_a_line_once() {
        let (_tmp, e) = fixture_engine();
        let dir = e.data_dir().unwrap().to_path_buf();
        let long: String = (0..40).map(|i| format!("fn foo_bar_{i}() -> u32 {{ {i} }}\n")).collect();
        write_shard(&dir.join("shards"), &[("src/long.rs", long.as_str(), vec![], vec![])], &["alpha".to_string()]);
        let server = McpServer::with_format(Engine::open(&dir).unwrap(), Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Text);
        let span = |s: &McpServer| {
            let r = s.handle(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/long.rs","start":1,"end":30}}}"#);
            parse_resp(&r.unwrap())["result"]["content"][0]["text"].as_str().unwrap().to_string()
        };
        let first = span(&server);
        assert!(first.contains("foo_bar_12()"), "{first}");
        let again = span(&server);
        assert!(again.contains("unchanged since this session read it") && !again.contains("foo_bar_12()"), "{again}");
        // sent once more: the text, and that counts as a fresh read
        assert_eq!(span(&server), first);
        assert!(span(&server).contains("unchanged"));
        // a compaction anywhere: nothing earlier is in view
        assert_eq!(span(&server), first);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let marker = crate::hook::compacted_marker(&dir);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, "s").unwrap();
        assert_eq!(span(&server), first);
        // another range of the same file is its own read
        let r = server.handle(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/long.rs","start":1,"end":29}}}"#);
        assert!(!parse_resp(&r.unwrap())["result"]["content"][0]["text"].as_str().unwrap().contains("unchanged"));
    }

    #[test]
    fn a_new_checkout_beside_registered_repos_is_an_auto_add_candidate() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        let parent = tmp.path().join("code");
        let cas = indexio_ingest::Cas::open(&data.join("cas")).unwrap();
        for n in ["a", "b"] {
            std::fs::create_dir_all(parent.join(n)).unwrap();
            std::fs::write(parent.join(n).join("x.md"), "# x\n").unwrap();
            indexio_ingest::index_dir(&parent.join(n), n, &data, &cas).unwrap();
        }
        let new = parent.join("new");
        std::fs::create_dir_all(new.join("src")).unwrap();
        assert!(std::process::Command::new("git").arg("-C").arg(&new).arg("init").arg("-q").status().unwrap().success());
        // two siblings: not yet
        assert_eq!(auto_add_candidate(&data, &new.join("src")), None);
        std::fs::create_dir_all(parent.join("c")).unwrap();
        std::fs::write(parent.join("c").join("x.md"), "# x\n").unwrap();
        indexio_ingest::index_dir(&parent.join("c"), "c", &data, &cas).unwrap();
        let root = std::path::PathBuf::from(new.canonicalize().unwrap().to_string_lossy().trim_start_matches(r"\\?\"));
        assert_eq!(auto_add_candidate(&data, &new.join("src")), Some(root));
        // the folder of them all is never one; a plain project folder among them is
        assert_eq!(auto_add_candidate(&data, &tmp.path().join("code")), None);
        std::fs::create_dir_all(parent.join("plain").join("docs")).unwrap();
        let plain = std::path::PathBuf::from(parent.join("plain").canonicalize().unwrap().to_string_lossy().trim_start_matches(r"\\?\"));
        assert_eq!(auto_add_candidate(&data, &parent.join("plain").join("docs")), Some(plain));
        // the skip list
        std::fs::write(data.join("auto-add-skip"), "new\n").unwrap();
        assert_eq!(auto_add_candidate(&data, &new), None);
    }

    /// A file tool without `repo`: the session's repo when it holds the
    /// path, else the one repo that does.
    #[test]
    fn file_tools_find_the_repo_that_holds_the_path() {
        let (tmp, _e) = fixture_engine();
        write_shard(&tmp.path().join("shards"), &[("copy/f0.rs", "fn other() {}\n", vec![], vec![])], &["beta".to_string()]);
        let e = Engine::open(tmp.path()).unwrap();
        let target = |path: &str, current: Option<&str>| file_target(&e, &json!({"path": path}), current);
        assert_eq!(target("copy/f0.rs", Some("alpha")).unwrap(), ("beta".to_string(), "copy/f0.rs".to_string()));
        assert_eq!(target("copy/f0.rs", None).unwrap().0, "beta");
        assert_eq!(target("src/foo.rs", None).unwrap().0, "alpha");
        assert_eq!(target("src/foo.rs", Some("beta")).unwrap().0, "alpha");
        // nobody holds it: the session's repo (whose error names lookalikes), or the old error
        assert_eq!(target("nope.rs", Some("alpha")).unwrap().0, "alpha");
        assert!(target("nope.rs", None).is_err());
        // the repo's own folder name in front of the path
        let with_repo = |path: &str| file_target(&e, &json!({"repo": "beta", "path": path}), None).unwrap().1;
        assert_eq!(with_repo("beta/copy/f0.rs"), "copy/f0.rs");
        assert_eq!(with_repo("beta:copy/f0.rs"), "copy/f0.rs");
        assert_eq!(with_repo("beta/nope.rs"), "beta/nope.rs", "left alone when the rest is not indexed either");
    }

    /// once the session's repo has hits, other repos get a
    /// few rows and a count, not the full list (a copied project next door
    /// doubled every grep answer).
    #[test]
    fn grep_answers_fold_other_repos_behind_the_session_repo() {
        let (tmp, _e) = fixture_engine();
        let shards = tmp.path().join("shards");
        // a sibling checkout: the same identifier in six files
        let docs: Vec<Doc> = (0..6)
            .map(|i| (format!("copy/f{i}.rs"), "fn other() {\n    foo_bar_123(1);\n}\n".to_string(), vec![], vec![]))
            .map(|(p, c, s, k)| (Box::leak(p.into_boxed_str()) as &str, Box::leak(c.into_boxed_str()) as &str, s, k))
            .collect();
        write_shard(&shards, &docs, &["beta".to_string()]);
        let e = Engine::open(tmp.path()).unwrap();
        let seen = new_read_seen();
        let grep = |current: Option<&str>| {
            let mut baseline = None;
            let args = json!({"pattern": "foo_bar_123"});
            let v = call_tool(&e, &hash_emb(), &rr(), "code_grep", &args, OutputFormat::Text, current, &seen, &mut baseline, true).unwrap();
            v["content"][0]["text"].as_str().unwrap().to_string()
        };
        // in alpha: its two files first, then at most three beta rows and the count
        let t = grep(Some("alpha"));
        let beta_rows = t.lines().filter(|l| l.starts_with("beta:")).count();
        assert!(t.starts_with("alpha:"), "{t}");
        assert_eq!(beta_rows, 3, "{t}");
        assert!(t.trim_end().ends_with("+3 more in 1 other repo (pass repo: to search one)"), "{t}");
        // no session repo: everything is listed, no note
        let t = grep(None);
        assert_eq!(t.lines().filter(|l| l.starts_with("beta:")).count(), 6, "{t}");
        assert!(!t.contains("more in"), "{t}");
        // a session repo without hits: the others are listed in full
        let t = grep(Some("gamma"));
        assert_eq!(t.lines().filter(|l| l.starts_with("beta:")).count(), 6, "{t}");
        assert!(!t.contains("more in"), "{t}");
    }

    #[test]
    fn tools_call_code_grep_wraps_pattern() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"foo_bar_[0-9]+"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(!payload["hits"].as_array().unwrap().is_empty());
    }

    #[test]
    fn unknown_method_is_method_not_found() {
        let (_t, e) = fixture_engine();
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":9,"method":"bogus"}"#).unwrap());
        assert_eq!(v["error"]["code"], -32601);
        assert_eq!(v["id"], 9);
    }

    #[test]
    fn invalid_params_are_minus_32602() {
        let (_t, e) = fixture_engine();
        // missing arguments.query
        let v = parse_resp(
            &handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"code_search","arguments":{}}}"#).unwrap(),
        );
        assert_eq!(v["error"]["code"], -32602);
        // unknown tool
        let v = parse_resp(
            &handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"nope"}}"#).unwrap(),
        );
        assert_eq!(v["error"]["code"], -32602);
        // unparsable query (bad regex; an unbalanced parenthesis alone is repaired)
        let v = parse_resp(
            &handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"a{3,1}"}}}"#).unwrap(),
        );
        assert_eq!(v["error"]["code"], -32602);
    }

    /// Fixture with the vec sidecar embedded for repo "alpha".
    fn fixture_engine_embedded() -> (tempfile::TempDir, Engine) {
        let (tmp, e) = fixture_engine();
        let emb = hash_emb();
        let set = indexio_index::ShardSet::open_dir(&tmp.path().join("shards")).unwrap();
        indexio_embed::pipeline::embed_repo(&set, tmp.path(), "alpha", &emb).unwrap();
        (tmp, e)
    }

    #[test]
    fn tools_call_code_search_hybrid_mode() {
        let (_t, e) = fixture_engine_embedded();
        let req = r#"{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"hybrid","limit":10}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["id"], 20);
        assert!(v.get("error").is_none(), "{v}");
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let hits = payload["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{payload}");
        // Hybrid envelope: fused score + per-list ranks. Both fixture docs
        // contain the token, so both are in both lists (ranks may tie).
        let first = &hits[0];
        assert!(first["hit"]["path"].is_string(), "{first}");
        assert!(first["rrf"].is_f64());
        assert!(first["lex_rank"].is_u64(), "{first}");
        assert!(first["sem_rank"].is_u64(), "vec index embedded: {first}");
        assert!(
            hits[0]["rrf"].as_f64().unwrap() >= hits[1]["rrf"].as_f64().unwrap(),
            "rrf sorted desc: {hits:?}"
        );
        // The defining doc appears.
        let paths: Vec<&str> = hits
            .iter()
            .map(|h| h["hit"]["path"].as_str().unwrap())
            .collect();
        assert!(paths.contains(&"src/foo.rs"), "{paths:?}");
    }

    /// a grep-style alternation given to lexical mode is run
    /// as the regex it is once the literal reading finds nothing.
    #[test]
    fn lexical_regex_looking_query_without_hits_is_retried_as_a_regex() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"zzz_absent|foo_bar_123","mode":"lexical"}}}"#;
        let v = parse_resp(&handle_text(&e, req).unwrap());
        let t = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.starts_with("no literal match; treated as a regex:"), "{t}");
        assert!(t.contains("src/foo.rs"), "{t}");
        // a character class too, and the filters survive
        let req = r#"{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_[0-9]+ repo:alpha","mode":"lexical"}}}"#;
        let v = parse_resp(&handle_text(&e, req).unwrap());
        let t = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.contains("src/foo.rs"), "{t}");
        // code_grep's argument names: `pattern`, `repo`, `path`
        let req = r#"{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"code_search","arguments":{"pattern":"foo_bar_123","repo":"alpha","path":"src/caller.rs"}}}"#;
        let v = parse_resp(&handle_text(&e, req).unwrap());
        let t = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.contains("src/caller.rs") && !t.contains("src/foo.rs"), "{t}");
        // plain words are not regexes
        assert!(!looks_like_regex("storage_state_set session_save"));
        assert!(!looks_like_regex("/a|b/"));
        assert!(looks_like_regex("onHover|onMouseEnter|:hover repo:x"));
        assert!(looks_like_regex("width: 3[5-9][0-9]"));
    }

    /// a multi-word lexical query that matches no line as a
    /// conjunction falls through to the hybrid ranking with a note, instead
    /// of `no hits` (which the model answered with a reworded retry).
    #[test]
    fn lexical_conjunction_without_hits_falls_back_to_hybrid() {
        let (_t, e) = fixture_engine_embedded();
        let req = r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123 zzz_not_in_fixture","mode":"lexical"}}}"#;
        let out = handle_text(&e, req).unwrap();
        let v = parse_resp(&out);
        let t = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.starts_with("no line has every word"), "{t}");
        assert!(t.contains("src/foo.rs"), "{t}");
        // a single word or a regex still reports no hits
        let req = r#"{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"zzz_not_in_fixture","mode":"lexical"}}}"#;
        let v = parse_resp(&handle_text(&e, req).unwrap());
        assert_eq!(v["result"]["content"][0]["text"], "no hits");
    }

    #[test]
    fn tools_call_semantic_search_tool() {
        let (_t, e) = fixture_engine_embedded();
        // "helper" appears only in src/foo.rs.
        let req = r#"{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"semantic_search","arguments":{"query":"helper","k":5}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let hits = payload["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{payload}");
        assert_eq!(hits[0]["path"], "src/foo.rs", "{hits:?}");
        assert!(hits[0]["score"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn code_search_invalid_mode_is_invalid_params() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo","mode":"bogus"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        assert!(v["error"]["message"].as_str().unwrap().contains("bogus"));
    }

    #[test]
    fn semantic_modes_degrade_without_vec_index() {
        let (_t, e) = fixture_engine(); // no embed run
        // pure semantic: graceful empty result, not an error
        let req = r#"{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"semantic"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(payload["hits"].as_array().unwrap().len(), 0);
        // hybrid: lexical-only, sem_rank null everywhere
        let req = r#"{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"hybrid"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let hits = payload["hits"].as_array().unwrap();
        assert!(!hits.is_empty());
        for h in hits {
            assert_eq!(h["sem_rank"], Value::Null, "{h}");
            assert!(h["lex_rank"].is_u64());
        }
    }

    #[test]
    fn batch_request_returns_array() {
        let (_t, e) = fixture_engine();
        let batch = r#"[{"jsonrpc":"2.0","id":1,"method":"initialize"},{"jsonrpc":"2.0","id":2,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"}]"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), batch).unwrap());
        let arr = v.as_array().unwrap();
        assert_eq!(arr.len(), 2, "notification must not produce a response");
        assert_eq!(arr[0]["id"], 1);
        assert_eq!(arr[1]["id"], 2);
        // all-notification batch -> no output line at all
        let all_notif = r#"[{"jsonrpc":"2.0","method":"notifications/initialized"}]"#;
        assert!(handle(&e, &hash_emb(), &rr(), all_notif).is_none());
    }

    #[test]
    fn code_search_rerank_requires_hybrid_mode() {
        let (_t, e) = fixture_engine();
        // rerank=true + mode=lexical -> -32602 invalid params
        let req = r#"{"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"lexical","rerank":true}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        assert!(v["error"]["message"].as_str().unwrap().contains("hybrid"));
        // rerank=true + default (lexical) mode -> also -32602
        let req = r#"{"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","rerank":true}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        // rerank=true + mode=semantic -> -32602
        let req = r#"{"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"semantic","rerank":true}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        // non-boolean rerank -> -32602
        let req = r#"{"jsonrpc":"2.0","id":33,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"hybrid","rerank":"yes"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
    }

    #[test]
    fn code_search_hybrid_rerank_returns_rerank_scores() {
        let (_t, e) = fixture_engine_embedded();
        let req = r#"{"jsonrpc":"2.0","id":34,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"hybrid","rerank":true,"limit":10}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let hits = payload["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{payload}");
        for h in hits {
            assert!(h["rerank_score"].is_f64(), "rerank_score filled: {h}");
        }
        // rerank=false (or absent) keeps rerank_score null
        let req = r#"{"jsonrpc":"2.0","id":35,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"foo_bar_123","mode":"hybrid","rerank":false}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let payload: Value =
            serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        for h in payload["hits"].as_array().unwrap() {
            assert_eq!(h["rerank_score"], Value::Null);
        }
    }

    #[test]
    fn tools_list_code_search_has_rerank_schema() {
        let (_t, e) = fixture_engine();
        let out = handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":36,"method":"tools/list"}"#).unwrap();
        let v = parse_resp(&out);
        let tools = v["result"]["tools"].as_array().unwrap();
        let cs = tools.iter().find(|t| t["name"] == "code_search").unwrap();
        assert_eq!(cs["inputSchema"]["properties"]["rerank"]["type"], "boolean");
        assert_eq!(
            cs["inputSchema"]["properties"]["rerank"]["description"],
            "hybrid only (default false); needs a configured rerank endpoint, otherwise no effect"
        );
        // still optional
        assert_eq!(cs["inputSchema"]["required"], json!([]));
    }

    // ------------------------------------------------------------------
    // impact / outline / span tools
    // ------------------------------------------------------------------

    fn payload_of(v: &Value) -> Value {
        serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    #[test]
    fn tools_call_impact_of_symbol() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":40,"method":"tools/call","params":{"name":"impact_of_symbol","arguments":{"names":["foo_bar_123"],"depth":1}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let p = payload_of(&v);
        assert_eq!(p["roots"], json!(["foo_bar_123"]));
        assert_eq!(p["definitions"][0]["path"], "src/foo.rs");
        assert_eq!(p["sites"][0]["path"], "src/caller.rs");
        assert_eq!(p["sites"][0]["caller"], "run");
        assert_eq!(p["sites"][0]["depth"], 1);
        assert_eq!(p["files"][0]["path"], "src/caller.rs");
        assert_eq!(p["truncated"], false);
        assert!(p.get("changed").is_none());
        // a bare string is accepted for `names`
        let req = r#"{"jsonrpc":"2.0","id":41,"method":"tools/call","params":{"name":"impact_of_symbol","arguments":{"names":"foo_bar_123"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        // missing names -> -32602
        let req = r#"{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"impact_of_symbol","arguments":{}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
    }

    #[test]
    fn tools_call_impact_of_diff_with_patch_text() {
        let (_t, e) = fixture_engine();
        // Edit inside foo_bar_123 (line 2 of src/foo.rs); the repo is not
        // registered, so the pre-change side maps through the index.
        let req = json!({
            "jsonrpc": "2.0", "id": 43, "method": "tools/call",
            "params": { "name": "impact_of_diff", "arguments": {
                "repo": "alpha",
                "diff": "--- a/src/foo.rs\n+++ b/src/foo.rs\n@@ -2,1 +2,1 @@\n-    helper(x)\n+    helper(x + 1)\n",
                "depth": 1
            }}
        })
        .to_string();
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), &req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let p = payload_of(&v);
        assert_eq!(p["changed"][0]["name"], "foo_bar_123");
        assert_eq!(p["changed"][0]["lines"], json!([2]));
        assert_eq!(p["sites"][0]["path"], "src/caller.rs");
        // no diff + unregistered repo -> -32602 with guidance
        let req = r#"{"jsonrpc":"2.0","id":44,"method":"tools/call","params":{"name":"impact_of_diff","arguments":{"repo":"alpha"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        assert!(v["error"]["message"].as_str().unwrap().contains("not registered"));
    }

    #[test]
    fn tools_call_file_outline_and_read_span() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":45,"method":"tools/call","params":{"name":"file_outline","arguments":{"repo":"alpha","path":"src/foo.rs"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let p = payload_of(&v);
        assert_eq!(p["items"][0]["name"], "foo_bar_123");
        assert_eq!(p["items"][0]["start_line"], 1);
        assert_eq!(p["items"][0]["end_line"], 3);
        let req = r#"{"jsonrpc":"2.0","id":46,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/foo.rs","start":2,"end":3}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let p = payload_of(&v);
        assert_eq!(p["text"], "    helper(x)\n}\n");
        assert_eq!(p["end"], 3);
        // unknown file -> -32602; missing start -> -32602
        let req = r#"{"jsonrpc":"2.0","id":47,"method":"tools/call","params":{"name":"file_outline","arguments":{"repo":"alpha","path":"nope.rs"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        assert!(!v["error"]["message"].as_str().unwrap().contains("did you mean"), "{v}");
        // the printed `repo:path` form pasted back as the path
        let req = r#"{"jsonrpc":"2.0","id":470,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"alpha:src/foo.rs","start":2,"end":3}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(payload_of(&v)["text"], "    helper(x)
}
", "{v}");
        // a guessed folder for a real file name: the miss names the real path
        let req = r#"{"jsonrpc":"2.0","id":471,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"lib/foo.rs","start":1}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602);
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("alpha:lib/foo.rs is not indexed; did you mean src/foo.rs"), "{msg}");
        // no start: the top of the file (a worker omitted it and lost the turn)
        let req = r#"{"jsonrpc":"2.0","id":48,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/foo.rs"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        assert_eq!(payload_of(&v)["start"], 1);
    }

    #[test]
    fn unbalanced_parens_are_escaped_and_retried() {
        assert_eq!(escape_unbalanced_parens("export function x|return async|):.*=>").as_deref(), Some("export function x|return async|\\):.*=>"));
        assert_eq!(escape_unbalanced_parens("(foo|bar").as_deref(), Some("\\(foo|bar"));
        assert_eq!(escape_unbalanced_parens("(a)|[)]|\\)"), None, "balanced, class and escaped are fine");
        assert_eq!(strip_lookarounds(r"supabase\.(?!auth)\w+|from '@/lib'").as_deref(), Some(r"supabase\.\w+|from '@/lib'"));
        assert_eq!(strip_lookarounds(r"bg-(card|muted)\b(?!/)").as_deref(), Some(r"bg-(card|muted)\b"));
        assert_eq!(strip_lookarounds(r"(?<=a(b))c(?<![x)])d").as_deref(), Some("cd"));
        assert_eq!(strip_lookarounds(r"\(?!x|[(?!]"), None, "escaped and in a class: not lookarounds");
        assert_eq!(strip_lookarounds("a(?!b"), None);
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":60,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"helper\\(x|):"}}}"#;
        let v = parse_resp(&handle_text(&e, req).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let t = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.starts_with("unbalanced parenthesis treated as literal:\n"), "{t}");
        assert!(t.contains("helper(x)"), "{t}");
        // a pattern that is broken for another reason still fails
        let req = r#"{"jsonrpc":"2.0","id":61,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"a{2,1}"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(v["error"]["code"], -32602, "{v}");
    }

    #[test]
    fn code_grep_takes_repo_and_path_as_arguments() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":63,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"foo_bar","path":"caller"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let hits = payload_of(&v)["hits"].as_array().unwrap().clone();
        assert!(!hits.is_empty(), "{v}");
        assert!(hits.iter().all(|h| h["path"].as_str().unwrap().contains("caller")), "{v}");
        let req = r#"{"jsonrpc":"2.0","id":64,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"foo_bar","repo":"nosuchrepo"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(payload_of(&v)["hits"].as_array().unwrap().is_empty(), "{v}");
        // `query` for the pattern, `symbol` for a name: the built-in tools' words
        let req = r#"{"jsonrpc":"2.0","id":66,"method":"tools/call","params":{"name":"code_grep","arguments":{"query":"foo_bar"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(!payload_of(&v)["hits"].as_array().unwrap().is_empty(), "{v}");
        let req = r#"{"jsonrpc":"2.0","id":67,"method":"tools/call","params":{"name":"who_calls","arguments":{"symbol":"foo_bar_123"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert_eq!(payload_of(&v).as_array().unwrap()[0]["path"], "src/caller.rs", "{v}");
        // Grep's head_limit is accepted as the per-file line cap
        let req = r#"{"jsonrpc":"2.0","id":65,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"foo_bar","head_limit":1}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let hits = payload_of(&v)["hits"].as_array().unwrap().clone();
        let mut per_file = std::collections::HashMap::new();
        for h in &hits {
            *per_file.entry(h["path"].as_str().unwrap().to_string()).or_insert(0) += 1;
        }
        assert!(per_file.values().all(|&n| n == 1), "{v}");
        // `case:no` makes the pattern case-insensitive, `case:yes` keeps it exact
        let req = r#"{"jsonrpc":"2.0","id":68,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"FOO_BAR case:no"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(!payload_of(&v)["hits"].as_array().unwrap().is_empty(), "{v}");
        let req = r#"{"jsonrpc":"2.0","id":69,"method":"tools/call","params":{"name":"code_grep","arguments":{"pattern":"FOO_BAR case:yes"}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        assert!(payload_of(&v)["hits"].as_array().unwrap().is_empty(), "{v}");
    }

    #[test]
    fn swapped_span_bounds_read_the_range() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":62,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/foo.rs","start":3,"end":2}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let p = payload_of(&v);
        assert_eq!(p["start"], 2, "{v}");
        assert_eq!(p["end"], 3);
        assert_eq!(p["text"], "    helper(x)\n}\n");
    }

    #[test]
    fn tool_results_are_compact_json() {
        let (_t, e) = fixture_engine();
        let req = r#"{"jsonrpc":"2.0","id":49,"method":"tools/call","params":{"name":"index_stats","arguments":{}}}"#;
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap());
        let text = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!text.contains('\n'), "compact JSON expected: {text}");
        assert!(serde_json::from_str::<Value>(text).is_ok());
    }

    #[test]
    fn parse_error_is_minus_32700() {
        let (_t, e) = fixture_engine();
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), "{not json").unwrap());
        assert_eq!(v["error"]["code"], -32700);
        assert_eq!(v["id"], Value::Null);
    }

    // ------------------------------------------------------------------
    // harness integration
    // ------------------------------------------------------------------

    #[test]
    fn initialize_carries_instructions_with_repos_and_guidance() {
        let (_t, e) = fixture_engine();
        let out = handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":50,"method":"initialize"}"#).unwrap();
        let v = parse_resp(&out);
        let ins = v["result"]["instructions"].as_str().unwrap();
        assert!(ins.contains("alpha"), "{ins}");
        for kw in ["code_search", "list_files", "file_outline", "read_span", "impact_of_diff", "refresh_index", "grep"] {
            assert!(ins.contains(kw), "instructions lack '{kw}': {ins}");
        }
        assert!(ins.len() < 3000, "instructions must stay short: {}", ins.len());
        assert!(HARNESS_GUIDANCE.contains("code_search") && HARNESS_GUIDANCE.contains("Glob"));
    }

    #[test]
    fn tool_descriptions_name_the_builtins_they_replace() {
        let (_t, e) = fixture_engine();
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":51,"method":"tools/list"}"#).unwrap());
        let desc = |n: &str| {
            v["result"]["tools"].as_array().unwrap().iter().find(|t| t["name"] == n).unwrap()["description"]
                .as_str().unwrap().to_string()
        };
        assert!(desc("code_search").contains("INSTEAD OF grep"));
        assert!(desc("list_files").contains("INSTEAD OF Glob"));
        assert!(desc("read_span").contains("INSTEAD OF reading a whole file"));
        assert!(desc("file_outline").contains("BEFORE READING A FILE"));
        assert!(desc("refresh_index").contains("stale"));
    }

    #[test]
    fn text_format_renders_grouped_hits() {
        let (_t, e) = fixture_engine();
        let out = handle_text(&e, r#"{"jsonrpc":"2.0","id":60,"method":"tools/call","params":{"name":"find_symbol","arguments":{"name":"foo_bar_123"}}}"#).unwrap();
        let v = parse_resp(&out);
        let text = v["result"]["content"][0]["text"].as_str().unwrap();
        // definition rows carry their end line: the fn spans lines 1-3
        assert_eq!(text, "alpha:src/foo.rs\n  1-3: fn foo_bar_123(x: i32) -> i32 {\n-- 1 definitions in 1 file");
        // read_span without `end` returns exactly that definition
        let out = handle_text(&e, r#"{"jsonrpc":"2.0","id":62,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/foo.rs","start":1}}}"#).unwrap();
        let v = parse_resp(&out);
        let span = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(span.starts_with("alpha:src/foo.rs L1-3\n1\tfn foo_bar_123"), "{span}");
        assert_eq!(span.lines().count(), 4, "{span}");
        // per-call override back to JSON
        let out = handle_text(&e, r#"{"jsonrpc":"2.0","id":61,"method":"tools/call","params":{"name":"find_symbol","arguments":{"name":"foo_bar_123","format":"json"}}}"#).unwrap();
        let v = parse_resp(&out);
        let p: Value = serde_json::from_str(v["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p[0]["path"], "src/foo.rs");
    }

    #[test]
    fn find_symbol_flags_the_substring_fallback() {
        let (_t, e) = fixture_engine();
        let text_of = |name: &str| {
            let req = format!(
                r#"{{"jsonrpc":"2.0","id":63,"method":"tools/call","params":{{"name":"find_symbol","arguments":{{"name":"{name}"}}}}}}"#
            );
            let v = parse_resp(&handle_text(&e, &req).unwrap());
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        };
        // no definition is named `foo_bar`: the longer name is listed, flagged
        let text = text_of("foo_bar");
        assert!(
            text.starts_with("no definition named exactly `foo_bar`; definitions whose name contains it:\nalpha:src/foo.rs\n"),
            "{text}"
        );
        // an exact definition is listed alone, unflagged
        assert!(text_of("foo_bar_123").starts_with("alpha:src/foo.rs\n"));
        assert_eq!(text_of("nothing_like_it"), "no definitions");
    }

    #[test]
    fn tools_call_list_files_glob_substring_repo() {
        let (_t, e) = fixture_engine();
        let call = |args: &str| {
            let req = format!(r#"{{"jsonrpc":"2.0","id":52,"method":"tools/call","params":{{"name":"list_files","arguments":{args}}}}}"#);
            let v = parse_resp(&handle(&e, &hash_emb(), &rr(), &req).unwrap());
            assert!(v.get("error").is_none(), "{v}");
            let p = payload_of(&v);
            p["files"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap().to_string()).collect::<Vec<_>>()
        };
        assert_eq!(call(r#"{"pattern":"**/*.rs"}"#), vec!["src/caller.rs", "src/foo.rs"]);
        assert_eq!(call(r#"{"pattern":"src/foo*"}"#), vec!["src/foo.rs"]);
        assert_eq!(call(r#"{"pattern":"CALLER"}"#), vec!["src/caller.rs"], "substring, case-insensitive");
        assert_eq!(call(r#"{"pattern":"*.rs"}"#), Vec::<String>::new(), "single star does not cross '/'");
        assert_eq!(call(r#"{"pattern":"**/*.rs","repo":"nope"}"#), Vec::<String>::new());
        assert_eq!(call(r#"{"pattern":"**/*.rs","repo":"alpha","limit":1}"#).len(), 1);
        // no pattern at all lists everything (a worker sent `{}`; an error
        // cost it the turn)
        assert_eq!(call("{}"), vec!["src/caller.rs", "src/foo.rs"]);
        let req = r#"{"jsonrpc":"2.0","id":53,"method":"tools/call","params":{"name":"list_files","arguments":{"pattern":7}}}"#;
        assert_eq!(parse_resp(&handle(&e, &hash_emb(), &rr(), req).unwrap())["error"]["code"], -32602);
    }

    /// a server started outside any registered repo adopts
    /// the repo its working directory lands in once that repo is
    /// registered; a subdirectory counts, an unrelated folder does not.
    #[test]
    fn server_adopts_a_repo_registered_after_it_started() {
        let (t, e) = fixture_engine();
        let dir = e.data_dir().unwrap().to_path_buf();
        let server = McpServer::with_format(
            Engine::open(&dir).unwrap(),
            Arc::new(hash_emb()),
            Arc::new(rr()),
            OutputFormat::Text,
        )
        .with_current_repo(None);
        let root = t.path().join("checkout");
        std::fs::create_dir_all(root.join("src")).unwrap();
        server.adopt_repo_at(&root.join("src"));
        assert_eq!(server.current(), None, "nothing registered yet");
        // register it (what `indexio add` writes)
        std::fs::create_dir_all(dir.join("repos")).unwrap();
        std::fs::write(
            dir.join("repos").join("alpha.json"),
            serde_json::to_string(&indexio_ingest::RepoState {
                name: "alpha".into(),
                path: root.clone(),
                last_commit: None,
                indexed_at: String::new(),
                plain: true,
                worktree: false,
                skip: Vec::new(),
                pdf_text: false,
                within: Vec::new(),
                extract_gen: 0,
            })
            .unwrap(),
        )
        .unwrap();
        server.adopt_repo_at(&t.path().join("elsewhere"));
        assert_eq!(server.current(), None, "an unrelated folder");
        server.adopt_repo_at(&root.join("src"));
        assert_eq!(server.current().as_deref(), Some("alpha"));
        assert!(server.watch.lock().unwrap().is_some(), "auto-refresh watch started");
        // the repo now leads the initialize instructions and usage rows
        let v = parse_resp(&server.handle(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#).unwrap());
        assert!(v["result"]["instructions"].as_str().unwrap().contains("alpha"));
    }

    #[test]
    fn index_stats_reports_freshness_and_refresh_index_reloads() {
        let (_t, e) = fixture_engine();
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":54,"method":"tools/call","params":{"name":"index_stats","arguments":{}}}"#).unwrap());
        let p = payload_of(&v);
        assert_eq!(p["repos"], json!(["alpha"]));
        assert!(p["repos_detail"].is_array(), "{p}");
        // No registered repos in the fixture (shards only): refresh is a
        // harmless no-op that still reloads the engine.
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":55,"method":"tools/call","params":{"name":"refresh_index","arguments":{}}}"#).unwrap());
        assert!(v.get("error").is_none(), "{v}");
        let p = payload_of(&v);
        assert_eq!(p["reloaded"], true);
        assert_eq!(p["repos"].as_array().unwrap().len(), 0);
        let v = parse_resp(&handle(&e, &hash_emb(), &rr(), r#"{"jsonrpc":"2.0","id":56,"method":"tools/call","params":{"name":"refresh_index","arguments":{"embed":"yes"}}}"#).unwrap());
        assert_eq!(v["error"]["code"], -32602);
    }

    // ------------------------------------------------------------------
    // graph tools, selector handles and exact impact
    // ------------------------------------------------------------------

    fn graph_fixture_engine() -> (tempfile::TempDir, Engine) {
        let tmp = tempfile::tempdir().unwrap();
        let shards = tmp.path().join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        let repos = vec!["alpha".to_string(), "beta_secret".to_string()];
        let big_body: String = (0..450)
            .map(|i| format!("    let _v{i} = {i};\n"))
            .collect();
        let big_file = format!("pub fn big_span_fn() {{\n{big_body}}}\n");
        let files: Vec<(&str, &str, String)> = vec![
            ("alpha", "src/foo.rs", "pub struct Foo;\nimpl Foo {\n    pub fn run(&self) -> u32 {\n        1\n    }\n}\n".into()),
            ("alpha", "src/bar.rs", "pub struct Bar;\nimpl Bar {\n    pub fn run(&self) -> u32 {\n        2\n    }\n}\n".into()),
            ("alpha", "src/target.rs", "pub fn chosen_target() -> u32 {\n    42\n}\n\npub fn shared_fn() -> u32 {\n    10\n}\n\npub fn other_target() -> u32 {\n    20\n}\n".into()),
            ("alpha", "src/other_mod.rs", "pub fn shared_fn() -> u32 {\n    99\n}\n".into()),
            ("alpha", "src/caller_a.rs", "use crate::target::chosen_target;\npub fn caller_a() -> u32 {\n    chosen_target()\n}\n".into()),
            ("alpha", "src/caller_b.rs", "use crate::target::chosen_target as ct;\npub fn caller_b() -> u32 {\n    ct()\n}\n".into()),
            ("alpha", "src/caller_other.rs", "use crate::target::other_target;\npub fn caller_other() -> u32 {\n    other_target()\n}\n".into()),
            ("alpha", "src/big.rs", big_file),
            ("beta_secret", "src/secret.rs", "pub fn secret_only_symbol() -> u32 {\n    777\n}\npub fn secret_caller() -> u32 {\n    chosen_target()\n}\nfn chosen_target() -> u32 { 0 }\n".into()),
        ];
        let mut w = ShardWriter::new(&shards).unwrap();
        for (repo, path, content) in &files {
            let repo_id = repos.iter().position(|r| r == repo).unwrap() as u32;
            let bytes = content.as_bytes();
            let (symbols, calls, graph) = indexio_symbols::extract_with_graph(Lang::Rust, bytes);
            let art = ExtractedArtifact {
                ngrams: grams::extract(bytes, &CommonGrams::empty()),
                symbols,
                calls,
                raw_len: bytes.len() as u32,
                lang: Lang::Rust,
                graph,
            };
            let meta = DocMeta {
                blob: BlobId::from_content(bytes),
                repo_id,
                path: (*path).to_string(),
                lang: Lang::Rust,
                raw_len: bytes.len() as u32,
            };
            w.add_doc(&meta, bytes, &art).unwrap();
        }
        w.finish(&repos).unwrap();
        let engine = Engine::open(tmp.path()).unwrap();
        (tmp, engine)
    }

    fn mcp_json_call(e: &Engine, name: &str, args: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": name, "arguments": args }
        })
        .to_string();
        parse_resp(&handle(e, &hash_emb(), &rr(), &req).unwrap())
    }

    fn mcp_text_call(e: &Engine, name: &str, args: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": name, "arguments": args }
        })
        .to_string();
        parse_resp(&handle_text(e, &req).unwrap())
    }

    #[test]
    fn graph_tools_stay_deferred_non_semantic_and_guided() {
        assert!(!wants_semantic(
            "resolve_symbol",
            &json!({"mode": "hybrid"})
        ));
        assert!(!wants_semantic(
            "find_references",
            &json!({"mode": "semantic"})
        ));
        assert!(!wants_semantic(
            "graph_traverse",
            &json!({"mode": "hybrid"})
        ));
        assert!(!wants_semantic("read_span", &json!({"id": "s123"})));
        assert!(wants_semantic("semantic_search", &json!({})));
        assert!(wants_semantic("code_search", &json!({"mode": "hybrid"})));

        assert!(looks_like_symbol_id(&format!("s{}", "ab".repeat(16))));
        assert!(!looks_like_symbol_id("Foo::run"));
        let sel = selector_from_string(&format!("s{}", "cd".repeat(16))).unwrap();
        assert!(sel.id.is_some() && sel.symbol.is_none());
        let rsel = selector_from_string("alpha:src/a.rs:3-9").unwrap();
        assert_eq!(rsel.reference.as_deref(), Some("alpha:src/a.rs:3-9"));
        let ssel = selector_from_string("Foo::run").unwrap();
        assert_eq!(ssel.symbol.as_deref(), Some("Foo::run"));

        let (_t, e) = fixture_engine();
        let out = handle(
            &e,
            &hash_emb(),
            &rr(),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#,
        )
        .unwrap();
        let ins = parse_resp(&out)["result"]["instructions"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            ins.contains("resolve_symbol") && ins.contains("find_references"),
            "{ins}"
        );
        assert!(ins.len() < 3000, "{ins}");

        let list = parse_resp(
            &handle(
                &e,
                &hash_emb(),
                &rr(),
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
            )
            .unwrap(),
        );
        let tools = list["result"]["tools"].as_array().unwrap();
        let read_span = tools.iter().find(|t| t["name"] == "read_span").unwrap();
        assert!(read_span["inputSchema"]["properties"].get("id").is_some());
        assert!(read_span["inputSchema"]["properties"].get("ref").is_some());
        assert_eq!(read_span["inputSchema"]["required"], json!([]));
        let impact = tools
            .iter()
            .find(|t| t["name"] == "impact_of_symbol")
            .unwrap();
        for p in ["names", "targets", "symbol_ids", "max_fanout"] {
            assert!(
                impact["inputSchema"]["properties"].get(p).is_some(),
                "impact_of_symbol lacks {p}"
            );
        }
        let loaded: Vec<&str> = tools
            .iter()
            .filter(|t| t["_meta"]["anthropic/alwaysLoad"] == true)
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            loaded,
            [
                "code_search",
                "code_grep",
                "list_files",
                "recall",
                "file_outline",
                "read_span"
            ]
        );
    }

    #[test]
    fn graph_selector_and_bound_validation_errors_are_minus_32602() {
        let (_t, e) = fixture_engine();
        let bad: Vec<(&str, Value)> = vec![
            ("resolve_symbol", json!({})),
            ("resolve_symbol", json!({"id": ""})),
            ("resolve_symbol", json!({"id": 7})),
            ("resolve_symbol", json!({"symbol": "x", "line": 0})),
            ("resolve_symbol", json!({"symbol": "x", "line": "2"})),
            ("resolve_symbol", json!({"symbol": "x", "kind": 3})),
            ("resolve_symbol", json!({"symbol": "x", "repo": ""})),
            (
                "find_references",
                json!({"ref": "a:src/x.rs:1-2", "scope": "galaxy"}),
            ),
            (
                "find_references",
                json!({"symbol": "x", "ref_kinds": "call"}),
            ),
            (
                "find_references",
                json!({"symbol": "x", "ref_kinds": ["bogus"]}),
            ),
            (
                "find_references",
                json!({"symbol": "x", "include_heuristic": "yes"}),
            ),
            ("find_references", json!({"symbol": "x", "offset": -1})),
            ("find_references", json!({"symbol": "x", "limit": 0})),
            ("graph_traverse", json!({})),
            (
                "graph_traverse",
                json!({"start": "x", "direction": "sideways"}),
            ),
            ("graph_traverse", json!({"start": "x", "depth": 0})),
            (
                "graph_traverse",
                json!({"start": "x", "scope": "everywhere"}),
            ),
            ("graph_traverse", json!({"start": "x", "max_nodes": 0})),
            ("graph_traverse", json!({"start": "x", "max_edges": 0})),
            ("graph_traverse", json!({"start": "x", "max_fanout": 0})),
            ("graph_traverse", json!({"start": "x", "offset": -2})),
            ("graph_traverse", json!({"starts": []})),
            ("graph_traverse", json!({"starts": [123]})),
            ("graph_traverse", json!({"start": {"path": "src/a.rs"}})),
            ("graph_traverse", json!({"start": "x", "edge_types": []})),
            ("graph_traverse", json!({"start": "x", "edge_types": [""]})),
            ("graph_traverse", json!({"start": "x", "edge_types": ["bogus_edge"]})),
            ("impact_of_symbol", json!({"targets": []})),
            ("impact_of_symbol", json!({"symbol_ids": [""]})),
            ("impact_of_symbol", json!({"targets": [42]})),
        ];
        for (name, args) in bad {
            let v = mcp_json_call(&e, name, args.clone());
            assert_eq!(v["error"]["code"], -32602, "{name} {args} -> {v}");
        }
        let mixed = mcp_json_call(
            &e,
            "impact_of_symbol",
            json!({"names": ["a"], "symbol_ids": ["s1"]}),
        );
        assert_eq!(mixed["error"]["code"], -32602, "{mixed}");
    }

    #[test]
    fn resolve_find_references_traverse_and_read_span_by_handle() {
        let (_t, e) = graph_fixture_engine();
        let res = mcp_json_call(
            &e,
            "resolve_symbol",
            json!({"symbol": "chosen_target", "repo": "alpha"}),
        );
        assert!(res.get("error").is_none(), "{res}");
        let p = payload_of(&res);
        assert_eq!(p["resolved"], true, "{p}");
        assert_eq!(p["ambiguous"], false);
        assert_eq!(p["symbol"]["repo"], "alpha");
        assert_eq!(p["symbol"]["path"], "src/target.rs");
        let id = p["symbol"]["id"].as_str().unwrap().to_string();
        let sref = p["symbol"]["ref"].as_str().unwrap().to_string();
        assert!(!id.is_empty() && !sref.is_empty());

        let by_symbol_path = mcp_json_call(
            &e,
            "resolve_symbol",
            json!({"symbol": "shared_fn", "path": "src/other_mod.rs", "repo": "alpha"}),
        );
        assert_eq!(
            payload_of(&by_symbol_path)["symbol"]["path"],
            "src/other_mod.rs",
            "{by_symbol_path}"
        );

        let amb = mcp_json_call(
            &e,
            "resolve_symbol",
            json!({"symbol": "shared_fn", "repo": "alpha"}),
        );
        assert!(amb.get("error").is_none(), "{amb}");
        let ap = payload_of(&amb);
        assert_eq!(ap["ambiguous"], true, "{ap}");
        assert!(ap["symbol"].is_null(), "{ap}");
        assert!(ap["candidates"].as_array().unwrap().len() >= 2, "{ap}");

        let rtext = mcp_text_call(&e, "resolve_symbol", json!({"id": id}));
        assert!(rtext.get("error").is_none(), "{rtext}");
        let rt = rtext["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            rt.contains(&format!("id: {id}")) && rt.contains(&format!("ref: {sref}")),
            "{rt}"
        );

        let frefs = mcp_json_call(&e, "find_references", json!({"id": id, "scope": "repo"}));
        assert!(frefs.get("error").is_none(), "{frefs}");
        let fp = payload_of(&frefs);
        assert_eq!(fp["resolved"], true, "{fp}");
        let refs = fp["references"].as_array().unwrap();
        assert!(refs.len() >= 2, "{fp}");
        assert!(
            refs.iter().all(|r| r["path"] != "src/caller_other.rs"),
            "unrelated other_target caller leaked: {fp}"
        );
        assert!(refs.iter().any(|r| r["path"] == "src/caller_a.rs"), "{fp}");
        assert!(
            refs[0]["col"].is_u64() && refs[0]["end_col"].is_u64(),
            "{refs:?}"
        );

        let page1 = payload_of(&mcp_json_call(
            &e,
            "find_references",
            json!({"id": id, "limit": 1, "offset": 0}),
        ));
        assert_eq!(page1["references"].as_array().unwrap().len(), 1, "{page1}");
        assert_eq!(page1["has_more"], true, "{page1}");
        let next = page1["next_offset"]
            .as_u64()
            .expect("next_offset for page 2");
        let page2 = payload_of(&mcp_json_call(
            &e,
            "find_references",
            json!({"id": id, "limit": 1, "offset": next}),
        ));
        assert_eq!(page2["references"].as_array().unwrap().len(), 1, "{page2}");
        assert_ne!(page1["references"][0], page2["references"][0]);

        let famb = mcp_json_call(
            &e,
            "find_references",
            json!({"symbol": "shared_fn", "repo": "alpha"}),
        );
        let fap = payload_of(&famb);
        assert_eq!(fap["references"].as_array().unwrap().len(), 0, "{fap}");
        assert_eq!(fap["resolved"], false, "{fap}");

        let ft = mcp_text_call(&e, "find_references", json!({"id": id}));
        assert!(
            ft["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("references of"),
            "{ft}"
        );

        for start in [json!(id), json!({"ref": sref})] {
            let tr = mcp_json_call(
                &e,
                "graph_traverse",
                json!({"start": start, "direction": "in", "depth": 2}),
            );
            assert!(tr.get("error").is_none(), "{tr}");
            let tp = payload_of(&tr);
            assert!(tp["nodes"].as_array().unwrap().len() >= 2, "{tp}");
            assert!(tp["edges"].as_array().unwrap().len() >= 1, "{tp}");
            assert!(
                tp["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|n| n["repo"] == "alpha"),
                "{tp}"
            );
        }
        let multi = mcp_json_call(
            &e,
            "graph_traverse",
            json!({"starts": [id, sref], "direction": "in", "depth": 1}),
        );
        assert!(multi.get("error").is_none(), "{multi}");
        let tt = mcp_text_call(
            &e,
            "graph_traverse",
            json!({"start": id, "direction": "in"}),
        );
        assert!(
            tt["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("graph:"),
            "{tt}"
        );

        // read_span by id and by ref default to the symbol's full range; legacy keys/shape preserved.
        let span_id = mcp_json_call(&e, "read_span", json!({"id": id}));
        let sp = payload_of(&span_id);
        assert_eq!(sp["repo"], "alpha");
        assert_eq!(sp["path"], "src/target.rs");
        assert_eq!(sp["start"], 1);
        assert!(
            sp["text"].as_str().unwrap().contains("fn chosen_target"),
            "{sp}"
        );
        let span_ref = payload_of(&mcp_json_call(&e, "read_span", json!({"ref": sref})));
        assert_eq!(span_ref["start"], sp["start"]);
        assert_eq!(span_ref["repo"], sp["repo"]);
        assert_eq!(span_ref["text"], sp["text"]);
        assert_eq!(span_ref["end"], sp["end"]);
        let sub = payload_of(&mcp_json_call(
            &e,
            "read_span",
            json!({"ref": sref, "start": 1, "end": 1}),
        ));
        assert_eq!(sub["text"], "pub fn chosen_target() -> u32 {\n");

        let big = mcp_json_call(
            &e,
            "resolve_symbol",
            json!({"symbol": "big_span_fn", "repo": "alpha"}),
        );
        let big_id = payload_of(&big)["symbol"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        let bspan = payload_of(&mcp_json_call(&e, "read_span", json!({"id": big_id})));
        assert_eq!(
            bspan["end"].as_u64().unwrap() - bspan["start"].as_u64().unwrap() + 1,
            u64::from(indexio_query::MAX_SPAN_LINES),
            "{bspan}"
        );

        let missing_handle = mcp_json_call(
            &e,
            "read_span",
            json!({"id": format!("s{}", "0".repeat(32))}),
        );
        assert_eq!(missing_handle["error"]["code"], -32602, "{missing_handle}");
        let only_symbol_on_read_span = mcp_json_call(
            &e,
            "read_span",
            json!({"symbol": "chosen_target", "repo": "alpha"}),
        );
        assert_eq!(
            only_symbol_on_read_span["error"]["code"], -32602,
            "{only_symbol_on_read_span}"
        );

        // Exact ID impact stays precise where legacy name matching is broad.
        let exact = mcp_json_call(
            &e,
            "impact_of_symbol",
            json!({"symbol_ids": [id], "depth": 1}),
        );
        assert!(exact.get("error").is_none(), "{exact}");
        let ep = payload_of(&exact);
        assert!(ep["sites"].as_array().is_some(), "{ep}");
        assert!(
            ep["sites"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["path"] != "src/caller_other.rs"),
            "{ep}"
        );
        assert!(ep.get("graph_fallback_used").is_some(), "{ep}");
        let exact_targets = mcp_json_call(
            &e,
            "impact_of_symbol",
            json!({"targets": [{"ref": sref}], "depth": 1, "max_fanout": 50}),
        );
        assert!(exact_targets.get("error").is_none(), "{exact_targets}");
        let legacy = mcp_json_call(
            &e,
            "impact_of_symbol",
            json!({"names": ["chosen_target"], "depth": 1}),
        );
        assert!(legacy.get("error").is_none(), "{legacy}");
    }

    #[test]
    fn remote_mcp_exposes_graph_tools_and_filters_hidden_repos() {
        let (tmp, base) = graph_fixture_engine();
        let view = indexio_index::Visibility {
            hidden: Default::default(),
            allow: Some(std::sync::Arc::new(|r: &str| r == "alpha")),
        };
        let restricted = Engine::open_layered(tmp.path(), &[], view).unwrap();
        let patch = |_: &str| None;
        let ctx = RemoteCtx {
            current: Some("alpha"),
            base: &base,
            patch: &patch,
        };
        let rem = |method: &str, params: Value| {
            handle_remote(
                &restricted,
                &hash_emb(),
                &rr(),
                &json!({"jsonrpc": "2.0", "id": 7, "method": method, "params": params}),
                &ctx,
            )
            .unwrap()
        };

        let list = rem("tools/list", json!({}));
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        for n in [
            "resolve_symbol",
            "find_references",
            "graph_traverse",
            "read_span",
        ] {
            assert!(names.contains(&n), "remote tools/list missing {n}");
        }
        for n in ["refresh_index", "recall", "index_stats"] {
            assert!(!names.contains(&n), "remote tools/list leaked {n}");
        }

        let secret_resolve = rem(
            "tools/call",
            json!({"name": "resolve_symbol", "arguments": {"symbol": "secret_only_symbol", "format": "json"}}),
        );
        let sres = secret_resolve["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(!sres.contains("beta_secret"), "{sres}");
        assert_eq!(
            serde_json::from_str::<Value>(sres).unwrap()["resolved"],
            false,
            "{sres}"
        );

        // Find beta_secret's id on the unrestricted base, then confirm the restricted view cannot resolve it.
        let unres = base.graph_resolve(
            &indexio_query::graph::GraphSelector::by_symbol("secret_only_symbol".to_string()),
            None,
            5,
        );
        let beta_id = unres.symbol.expect("beta symbol on base").id;
        let hidden_id = rem(
            "tools/call",
            json!({"name": "resolve_symbol", "arguments": {"id": beta_id.clone(), "format": "json"}}),
        );
        let htext = hidden_id["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!htext.contains("beta_secret"), "{htext}");
        assert_eq!(
            serde_json::from_str::<Value>(htext).unwrap()["resolved"],
            false,
            "{htext}"
        );

        let alpha_res = rem(
            "tools/call",
            json!({"name": "resolve_symbol", "arguments": {"symbol": "chosen_target", "repo": "alpha", "format": "json"}}),
        );
        let ap = payload_of(&alpha_res);
        let aid = ap["symbol"]["id"].as_str().unwrap().to_string();

        let frefs = rem(
            "tools/call",
            json!({"name": "find_references", "arguments": {"id": aid, "scope": "all", "format": "json"}}),
        );
        let ftext = frefs["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!ftext.contains("beta_secret"), "{ftext}");
        assert_eq!(
            serde_json::from_str::<Value>(ftext).unwrap()["resolved"],
            true,
            "{ftext}"
        );

        let trav = rem(
            "tools/call",
            json!({"name": "graph_traverse", "arguments": {"start": aid, "direction": "in", "scope": "all", "format": "json"}}),
        );
        let ttext = trav["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!ttext.contains("beta_secret"), "{ttext}");

        let span = rem(
            "tools/call",
            json!({"name": "read_span", "arguments": {"id": aid}}),
        );
        assert!(
            span["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("chosen_target"),
            "{span}"
        );

        let exact_ok = rem("tools/call", json!({"name": "impact_of_symbol", "arguments": {"symbol_ids": [aid.clone()], "format": "json"}}));
        let exact_text = exact_ok["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!exact_text.contains("beta_secret"), "{exact_text}");
        let exact_hidden = rem("tools/call", json!({"name": "impact_of_symbol", "arguments": {"symbol_ids": [beta_id], "format": "json"}}));
        assert_eq!(exact_hidden["error"]["code"], -32602, "{exact_hidden}");
        assert!(!exact_hidden.to_string().contains("beta_secret"), "{exact_hidden}");

        // Excluded tools stay excluded even when called directly.
        let denied = rem(
            "tools/call",
            json!({"name": "refresh_index", "arguments": {}}),
        );
        assert_eq!(denied["error"]["code"], -32602);
    }

    #[test]
    fn background_sync_plan_preserves_worktree_and_dedups_plain_backfill() {
        let list = tools_list();
        let impact = list["tools"].as_array().unwrap().iter().find(|t| t["name"] == "impact_of_symbol").unwrap();
        assert_eq!(impact["inputSchema"]["properties"]["scope"]["enum"], json!(["start_repos", "current", "all"]));

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let cas = indexio_ingest::Cas::open(&data_dir.join("cas")).unwrap();
        let git = |dir: &std::path::Path, args: &[&str]| {
            let ok = std::process::Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(["-c", "user.email=t@e.com", "-c", "user.name=T"])
                .args(args)
                .status()
                .unwrap()
                .success();
            assert!(ok, "git {args:?} failed in {}", dir.display());
        };
        for name in ["wt_git", "head_git", "clean_git"] {
            let d = tmp.path().join(name);
            std::fs::create_dir_all(d.join("src")).unwrap();
            git(&d, &["init", "-q"]);
            std::fs::write(d.join("src/lib.rs"), "pub fn base_fn() -> u32 { 1 }\n").unwrap();
            git(&d, &["add", "src/lib.rs"]);
            git(&d, &["commit", "-qm", "init"]);
            indexio_ingest::index_repo(&d, name, &data_dir, &cas).unwrap();
        }
        let plain_root = tmp.path().join("plain_dir");
        std::fs::create_dir_all(&plain_root).unwrap();
        std::fs::write(plain_root.join("p.rs"), "pub fn plain_fn() {}\n").unwrap();
        indexio_ingest::index_dir(&plain_root, "plain_dir", &data_dir, &cas).unwrap();

        let patch_state = |name: &str, patch: &dyn Fn(&mut Value)| {
            let p = data_dir.join("repos").join(format!("{name}.json"));
            let mut v: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            patch(&mut v);
            std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
        };
        patch_state("wt_git", &|v| {
            v["worktree"] = json!(true);
            v["extract_gen"] = json!(0);
        });
        patch_state("head_git", &|v| {
            v["worktree"] = json!(false);
            v["extract_gen"] = json!(0);
        });
        patch_state("plain_dir", &|v| {
            v["extract_gen"] = json!(0);
        });
        let wt_commit_before = indexio_ingest::repo_state(&data_dir, "wt_git").unwrap().last_commit;
        // Uncommitted worktree edit that a HEAD-based reindex_repo would wipe out.
        std::fs::write(
            tmp.path().join("wt_git/src/lib.rs"),
            "pub fn base_fn() -> u32 { 2 }\npub fn uncommitted_marker_fn() {}\n",
        )
        .unwrap();

        assert!(indexio_ingest::head_moved(&data_dir, "wt_git"));
        assert!(indexio_ingest::head_moved(&data_dir, "plain_dir"));
        assert!(indexio_ingest::head_moved(&data_dir, "head_git"));
        assert!(!indexio_ingest::head_moved(&data_dir, "clean_git"));

        let others: Vec<String> = ["wt_git", "plain_dir", "head_git", "clean_git"].iter().map(|s| s.to_string()).collect();
        let plan = background_sync_plan(&data_dir, &others);
        assert_eq!(plan.head, vec!["head_git".to_string()], "{plan:?}");
        assert_eq!(plan.worktree, vec!["wt_git".to_string()], "{plan:?}");
        assert_eq!(plan.plain, vec!["plain_dir".to_string()], "{plan:?}");

        for n in &plan.head {
            indexio_ingest::reindex_repo(n, &data_dir, &cas).unwrap();
        }
        for n in &plan.worktree {
            indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, None).unwrap();
        }
        for n in &plan.plain {
            indexio_ingest::reindex_worktree_cached(n, &data_dir, &cas, None).unwrap();
        }

        let wt_st = indexio_ingest::repo_state(&data_dir, "wt_git").unwrap();
        assert!(wt_st.worktree, "worktree state preserved after backfill");
        assert_eq!(wt_st.last_commit, wt_commit_before, "HEAD commit label not switched");
        assert_eq!(wt_st.extract_gen, indexio_symbols::GENERATION);
        assert!(!indexio_ingest::head_moved(&data_dir, "wt_git"));
        let e = Engine::open(&data_dir).unwrap();
        let body = e.file_content("wt_git", "src/lib.rs").expect("worktree file indexed");
        assert!(String::from_utf8_lossy(&body).contains("uncommitted_marker_fn"), "uncommitted worktree edit kept in index");

        let head_st = indexio_ingest::repo_state(&data_dir, "head_git").unwrap();
        assert!(!head_st.worktree);
        assert_eq!(head_st.extract_gen, indexio_symbols::GENERATION);
        assert!(!indexio_ingest::head_moved(&data_dir, "head_git"));

        let plain_st = indexio_ingest::repo_state(&data_dir, "plain_dir").unwrap();
        assert!(plain_st.is_plain());
        assert_eq!(plain_st.extract_gen, indexio_symbols::GENERATION);
        assert!(!indexio_ingest::head_moved(&data_dir, "plain_dir"));
    }

    // ------------------------------------------------------------------
    // Bounded concurrency: gate permits, refresh exclusion, batch fan-out
    // ------------------------------------------------------------------

    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct GateProbeState {
        reads: usize,
        writes: usize,
        max_reads: usize,
        max_writes: usize,
        violations: usize,
        /// Readers in the probe wait until this many are active at once
        /// (bounded by a deadline so a regression fails instead of hanging).
        rendezvous: usize,
        hold_reads: bool,
        hold_writes: bool,
    }

    struct GateProbe {
        st: Mutex<GateProbeState>,
        cv: std::sync::Condvar,
    }

    impl GateProbe {
        fn new() -> Self {
            Self { st: Mutex::new(GateProbeState::default()), cv: std::sync::Condvar::new() }
        }

        fn into_server(self: Arc<Self>, dir_engine: Engine, max_readers: usize) -> McpServer {
            let probe = self.clone();
            McpServer::with_format(
                dir_engine,
                Arc::new(hash_emb()),
                Arc::new(rr()),
                OutputFormat::Json,
            )
            .with_max_readers(max_readers)
            .with_call_probe(Arc::new(move |msg: &Value, write: bool, run: &dyn Fn() -> Option<Value>| {
                let _ = msg;
                let mut st = probe.st.lock().unwrap_or_else(|e| e.into_inner());
                if (write && (st.reads > 0 || st.writes > 0)) || (!write && st.writes > 0) {
                    st.violations += 1;
                }
                if write {
                    st.writes += 1;
                    st.max_writes = st.max_writes.max(st.writes);
                } else {
                    st.reads += 1;
                    st.max_reads = st.max_reads.max(st.reads);
                }
                let deadline = Instant::now() + Duration::from_secs(3);
                loop {
                    let waiting = if write {
                        st.hold_writes
                    } else {
                        st.hold_reads || (st.rendezvous > 0 && st.max_reads < st.rendezvous)
                    };
                    if !waiting || Instant::now() >= deadline {
                        break;
                    }
                    st = probe.cv.wait_timeout(st, Duration::from_millis(10)).unwrap_or_else(|e| e.into_inner()).0;
                }
                drop(st);
                let out = run();
                let mut st = probe.st.lock().unwrap_or_else(|e| e.into_inner());
                if write {
                    st.writes -= 1;
                } else {
                    st.reads -= 1;
                }
                drop(st);
                probe.cv.notify_all();
                out
            }))
        }

        fn wait_until(&self, what: &str, cond: impl Fn(&GateProbeState) -> bool) -> bool {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if cond(&st) {
                    return true;
                }
                let now = Instant::now();
                if now >= deadline {
                    eprintln!("timed out waiting for {what}: {st:?}");
                    return false;
                }
                st = self.cv.wait_timeout(st, Duration::from_millis(10)).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }

    impl std::fmt::Debug for GateProbeState {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("GateProbeState")
                .field("reads", &self.reads)
                .field("writes", &self.writes)
                .field("max_reads", &self.max_reads)
                .field("max_writes", &self.max_writes)
                .field("violations", &self.violations)
                .finish()
        }
    }

    fn server_on(e: &Engine) -> McpServer {
        McpServer::with_format(
            Engine::open(e.data_dir().unwrap()).unwrap(),
            Arc::new(hash_emb()),
            Arc::new(rr()),
            OutputFormat::Json,
        )
    }

    fn tool_line(id: impl Into<Value>, name: &str, args: Value) -> String {
        json!({"jsonrpc": "2.0", "id": id.into(), "method": "tools/call", "params": {"name": name, "arguments": args}}).to_string()
    }

    #[test]
    fn mcp_request_gate_caps_simultaneous_readers() {
        let gate = RequestGate::new(4);
        let (st, cv) = (Mutex::new((0usize, false)), std::sync::Condvar::new());
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    let _permit = gate.read();
                    {
                        let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
                        g.0 += 1;
                        cv.notify_all();
                        let deadline = Instant::now() + Duration::from_secs(3);
                        while !g.1 && Instant::now() < deadline {
                            g = cv.wait_timeout(g, Duration::from_millis(10)).unwrap_or_else(|e| e.into_inner()).0;
                        }
                    }
                });
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
            while g.0 < 4 && Instant::now() < deadline {
                g = cv.wait_timeout(g, Duration::from_millis(10)).unwrap_or_else(|e| e.into_inner()).0;
            }
            assert_eq!(g.0, 4, "4 readers must enter concurrently");
            let t0 = Instant::now();
            while Instant::now().duration_since(t0) < Duration::from_millis(60) {
                g = cv.wait_timeout(g, Duration::from_millis(10)).unwrap_or_else(|e| e.into_inner()).0;
            }
            assert_eq!(g.0, 4, "a 5th reader must not enter while 4 hold permits");
            g.1 = true;
            drop(g);
            cv.notify_all();
        });
    }

    #[test]
    fn mcp_reads_overlap_and_refresh_is_exclusive() {
        let (_t, e) = fixture_engine();
        let probe = Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        let read_lines: Vec<String> = (1..=4)
            .map(|id| tool_line(id, "code_search", json!({"query": "foo_bar_123", "mode": "lexical"})))
            .collect();
        {
            let mut st = probe.st.lock().unwrap();
            st.hold_reads = true;
        }
        let t0 = Instant::now();

        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for l in &read_lines {
                readers.push(scope.spawn(|| server.handle(l)));
            }
            assert!(probe.wait_until("4 readers inside gate", |s| s.reads == 4));

            // Queue a refresh (write) and then another read: both must wait
            // for the active readers; the later read must also not overtake
            // the queued writer (writer-preferring gate).
            let w1 = scope.spawn(|| server.handle(&tool_line(100, "refresh_index", json!({}))));
            let r5 = scope.spawn(|| server.handle(r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#));
            std::thread::sleep(Duration::from_millis(60));
            {
                let st = probe.st.lock().unwrap();
                assert!(st.reads >= 4 && st.reads <= 5, "initial 4 readers still held (plus r5 if it took an earlier ticket): {st:?}");
                assert_eq!(st.writes, 0, "refresh must not enter while reads active");
                assert_eq!(st.violations, 0);
            }

            // Keep the refresh inside its write permit once it gets in.
            {
                let mut st = probe.st.lock().unwrap();
                st.hold_writes = true;
                st.rendezvous = 0;
                st.hold_reads = false;
                probe.cv.notify_all();
            }

            assert!(probe.wait_until("refresh inside write permit", |s| s.writes == 1));
            // While refresh is active, a read and a second refresh stay out.
            let r6 = scope.spawn(|| server.handle(r#"{"jsonrpc":"2.0","id":6,"method":"ping"}"#));
            let w2 = scope.spawn(|| server.handle(&tool_line(101, "refresh_index", json!({"embed": "bad"}))));
            std::thread::sleep(Duration::from_millis(60));
            {
                let st = probe.st.lock().unwrap();
                assert_eq!(st.writes, 1, "only one refresh in the gate");
                assert_eq!(st.reads, 0, "no read overlaps refresh");
                assert_eq!(st.violations, 0);
            }

            // r5 arrived before w2 and after w1; ensure no assertion depends on
            // r5/r6 order by releasing the active writer now.
            probe.st.lock().unwrap().hold_writes = false;
            probe.cv.notify_all();

            for h in readers {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert!(out["result"].is_object(), "{out}");
            }
            for (h, id) in [(w1, 100), (r5, 5), (r6, 6), (w2, 101)] {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert_eq!(out["id"], id, "{out}");
                if id == 100 {
                    assert_eq!(out["result"]["content"][0]["text"].is_string(), true, "{out}");
                } else if id == 101 {
                    assert_eq!(out["error"]["code"], -32602, "refresh with bad embed arg errors normally: {out}");
                } else {
                    assert_eq!(out["result"], json!({}), "{out}");
                }
            }
        });

        let st = probe.st.lock().unwrap();
        assert_eq!(st.violations, 0, "refresh never overlapped reads or writes");
        assert_eq!(st.max_writes, 1);
        assert!(st.max_reads >= 4, "at least 4 readers overlapped");
        assert_eq!((st.reads, st.writes), (0, 0), "all permits released");
        println!("mcp_reads_overlap_and_refresh_is_exclusive elapsed: {:?}", t0.elapsed());
    }

    #[test]
    fn mcp_refresh_notification_takes_write_gate_and_replies_nothing() {
        let (_t, e) = fixture_engine();
        let probe = Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        // Notification of refresh_index has no id but must still run under
        // the write permit and produce no output.
        let notif = r#"{"jsonrpc":"2.0","method":"tools/call","params":{"name":"refresh_index","arguments":{}}}"#;
        assert!(server.handle(notif).is_none());
        let st = probe.st.lock().unwrap();
        assert_eq!(st.max_writes, 1, "refresh notification used write permit");
        assert_eq!(st.max_reads, 0);
    }

    #[test]
    fn mcp_batch_concurrent_reads_keep_order_and_valid_shape() {
        let (_t, e) = fixture_engine();
        let probe = Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        {
            let mut st = probe.st.lock().unwrap();
            st.rendezvous = 4;
        }
        let batch = json!([
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "code_search", "arguments": {"query": "foo_bar_123", "mode": "lexical"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": "two", "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_span", "arguments": {"repo": "alpha", "path": "src/foo.rs", "start": 1, "end": 3}}},
            {"jsonrpc": "2.0", "id": 4, "method": "initialize"},
            {"jsonrpc": "2.0", "id": 5, "method": "no_such_method"},
            {"jsonrpc": "2.0", "id": 6, "method": "ping"}
        ]);
        let t0 = Instant::now();
        let out = server.handle(&batch.to_string()).expect("batch with requests replies");
        let v = parse_resp(&out);
        let arr = v.as_array().expect("batch response is one JSON array");
        let ids: Vec<&Value> = arr.iter().map(|r| &r["id"]).collect();
        assert_eq!(ids, vec![&json!(1), &json!("two"), &json!(3), &json!(4), &json!(5), &json!(6)]);
        assert_eq!(arr[0]["result"]["content"][0]["text"].is_string(), true);
        let span_txt = arr[2]["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(span_txt.contains("src/foo.rs"), "{span_txt}");
        assert_eq!(arr[4]["error"]["code"], METHOD_NOT_FOUND);
        let mut st = probe.st.lock().unwrap();
        assert!(st.max_reads >= 4, "batch read items overlapped, peak={}", st.max_reads);
        assert_eq!(st.violations, 0);
        st.rendezvous = 0;
        drop(st);

        // Batches mixing a refresh stay a single valid JSON array line.
        let mixed = json!([
            {"jsonrpc": "2.0", "id": "a", "method": "ping"},
            {"jsonrpc": "2.0", "id": "b", "method": "tools/call", "params": {"name": "refresh_index", "arguments": {}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        ]);
        let v2 = parse_resp(&server.handle(&mixed.to_string()).unwrap());
        let ids2: Vec<&Value> = v2.as_array().unwrap().iter().map(|r| &r["id"]).collect();
        assert_eq!(ids2, vec![&json!("a"), &json!("b")]);
        let st = probe.st.lock().unwrap();
        assert_eq!(st.violations, 0);
        println!("mcp_batch elapsed: {:?}, max_reads={}", t0.elapsed(), st.max_reads);
    }

    #[test]
    fn mcp_single_call_outputs_unchanged_under_gate() {
        let (_t, e) = fixture_engine();
        let plain = server_on(&e);
        let capped = server_on(&e).with_max_readers(4);
        let norm = |s: Option<String>| -> Value {
            let mut v: Value = serde_json::from_str(&s.unwrap()).unwrap();
            if let Some(txt) = v["result"]["content"][0]["text"].as_str() {
                if let Ok(mut inner) = serde_json::from_str::<Value>(txt) {
                    if inner.get("took_ms").is_some() {
                        inner["took_ms"] = json!(0);
                    }
                    v["result"]["content"][0]["text"] = json!(inner.to_string());
                }
            }
            v
        };
        for line in [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":"p","method":"ping"}"#.to_string(),
            tool_line(9, "code_search", json!({"query": "foo_bar_123", "mode": "lexical"})),
            tool_line(10, "read_span", json!({"repo": "alpha", "path": "src/foo.rs", "start": 1, "end": 2})),
            tool_line(11, "refresh_index", json!({})),
        ] {
            assert_eq!(norm(plain.handle(&line)), norm(capped.handle(&line)), "single-call output unchanged for {line}");
        }
    }

    // ------------------------------------------------------------------
    // indexio-agent tools: context_for_symbol and affected_tests
    // ------------------------------------------------------------------

    fn write_graph_shard_dir(dir: &Path, files: &[(&str, &str, Lang, &str)]) {
        std::fs::create_dir_all(dir).unwrap();
        let mut repos: Vec<String> = files.iter().map(|f| f.0.to_string()).collect();
        repos.sort();
        repos.dedup();
        let mut w = ShardWriter::new(dir).unwrap();
        for (repo, path, lang, src) in files {
            let bytes = src.as_bytes();
            let (symbols, calls, graph) = indexio_symbols::extract_with_graph(*lang, bytes);
            let art = ExtractedArtifact {
                ngrams: grams::extract(bytes, &CommonGrams::empty()),
                symbols,
                calls,
                raw_len: bytes.len() as u32,
                lang: *lang,
                graph,
            };
            let meta = DocMeta {
                blob: BlobId::from_content(bytes),
                repo_id: repos.iter().position(|r| r == repo).unwrap() as u32,
                path: (*path).to_string(),
                lang: *lang,
                raw_len: bytes.len() as u32,
            };
            w.add_doc_with_graph(&meta, bytes, &art, true).unwrap();
        }
        w.finish(&repos).unwrap();
    }

    const CORE_SRC: &str = "/// Doubles the input value and returns it to the caller for arithmetic.\npub fn compute(v: u32) -> u32 {\n    v * 2\n}\npub fn wrapper(v: u32) -> u32 {\n    compute(v)\n}\n";
    const CORE_TESTS_SRC: &str = "use crate::core::compute;\n\n#[test]\nfn test_direct_compute() {\n    assert_eq!(compute(2), 4);\n}\n\n#[test]\nfn test_direct_compute_again() {\n    assert_eq!(compute(5), 10);\n}\n";

    fn agent_fixture() -> (tempfile::TempDir, Engine) {
        let tmp = tempfile::tempdir().unwrap();
        let work = tmp.path().join("work");
        std::fs::create_dir_all(work.join("src")).unwrap();
        std::fs::write(work.join("src/core.rs"), CORE_SRC).unwrap();
        write_graph_shard_dir(
            &tmp.path().join("shards"),
            &[
                ("poly", "Cargo.toml", Lang::Text, "[package]\nname = \"poly\"\nversion = \"0.1.0\"\n"),
                ("poly", "src/core.rs", Lang::Rust, CORE_SRC),
                ("poly", "src/core_tests.rs", Lang::Rust, CORE_TESTS_SRC),
                ("poly", "src/a.rs", Lang::Rust, "pub fn duplicate() -> u32 {\n    1\n}\n#[test]\nfn test_dup_a() {\n    assert_eq!(crate::a::duplicate(), 1);\n}\n"),
                ("poly", "src/b.rs", Lang::Rust, "pub fn duplicate() -> u32 {\n    2\n}\n#[test]\nfn test_dup_b() {\n    assert_eq!(crate::b::duplicate(), 2);\n}\n"),
                ("secret", "src/secret.rs", Lang::Rust, "pub fn secret_fn() -> u32 { 42 }\n#[test]\nfn test_secret() { assert_eq!(secret_fn(), 42); }\n"),
            ],
        );
        std::fs::create_dir_all(tmp.path().join("repos")).unwrap();
        std::fs::write(
            tmp.path().join("repos/poly.json"),
            serde_json::to_vec_pretty(&json!({
                "name": "poly", "path": work, "indexed_at": "2026-12-23T00:00:00Z",
                "extract_gen": indexio_symbols::GENERATION,
            })).unwrap(),
        ).unwrap();
        let e = Engine::open(tmp.path()).unwrap();
        (tmp, e)
    }

    #[test]
    fn mcp_agent_tools_list_schema_and_nonsemantic_nonwrite_flags() {
        assert!(!wants_semantic("context_for_symbol", &json!({"mode": "hybrid"})));
        assert!(!wants_semantic("affected_tests", &json!({"mode": "semantic"})));
        assert!(!is_refresh_call(&json!({"method": "tools/call", "params": {"name": "context_for_symbol"}})));
        assert!(!is_refresh_call(&json!({"method": "tools/call", "params": {"name": "affected_tests"}})));

        let list = tools_list();
        let arr = list["tools"].as_array().unwrap();
        assert_eq!(arr.len(), 19);
        for name in ["context_for_symbol", "affected_tests", "service_graph"] {
            let t = arr.iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("{name} missing from tools/list"));
            assert!(t.get("_meta").is_none(), "{name} must be deferred");
            assert_eq!(t["annotations"]["readOnlyHint"], true);
            assert_eq!(t["annotations"]["destructiveHint"], false);
            assert_eq!(t["inputSchema"]["type"], "object");
        }
        let ctx = arr.iter().find(|t| t["name"] == "context_for_symbol").unwrap();
        for p in ["id", "ref", "symbol", "repo", "path", "line", "kind", "max_tokens", "max_bytes", "max_source_lines", "scope", "include_callers", "include_callees", "include_docs", "include_related_tests", "include_test_content_fallback", "include_heuristic"] {
            assert!(ctx["inputSchema"]["properties"].get(p).is_some(), "context_for_symbol missing schema prop {p}");
        }
        assert_eq!(ctx["inputSchema"]["properties"]["scope"]["enum"], json!(["repo", "all"]));
        let aff = arr.iter().find(|t| t["name"] == "affected_tests").unwrap();
        for p in ["targets", "symbol_ids", "repo", "diff", "changed_files", "depth", "scope", "max_tests", "max_targets", "max_nodes", "include_package_fallback", "include_test_content_fallback"] {
            assert!(aff["inputSchema"]["properties"].get(p).is_some(), "affected_tests missing schema prop {p}");
        }
    }

    #[test]
    fn mcp_context_for_symbol_success_ambiguity_budget_and_text() {
        let (_t, e) = agent_fixture();
        let p = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"symbol": "compute", "repo": "poly", "path": "src/core.rs"})));
        assert_eq!(p["status"], "resolved", "{p}");
        assert_eq!(p["resolved"], true);
        assert_eq!(p["symbol"]["path"], "src/core.rs");
        assert!(p["source"]["text"].as_str().unwrap().contains("v * 2"));
        let tests_or_callers = !p["related_tests"].as_array().unwrap().is_empty() || !p["callers"].as_array().unwrap().is_empty();
        assert!(tests_or_callers, "expected relations in context: {p}");
        let id = p["symbol"]["id"].as_str().unwrap().to_string();

        let by_id = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"id": id, "max_source_lines": 1})));
        assert_eq!(by_id["status"], "resolved");
        assert_eq!(by_id["source"]["truncated"], true, "max_source_lines=1 truncates source: {by_id}");
        assert_eq!(by_id["truncation"]["source_lines"], true);

        let small = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"id": id, "max_tokens": 120, "max_bytes": 500})));
        assert_eq!(small["truncation"]["truncated"], true);
        assert!(small["truncation"]["token_budget"].as_bool().unwrap_or(false) || small["truncation"]["byte_budget"].as_bool().unwrap_or(false));

        let no_rel = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({
            "id": id, "include_callers": false, "include_callees": false, "include_related_tests": false, "include_imports": false, "include_docs": false,
        })));
        assert_eq!(no_rel["callers"], json!([]));
        assert_eq!(no_rel["callees"], json!([]));
        assert_eq!(no_rel["related_tests"], json!([]));
        assert_eq!(no_rel["imports"], json!([]));

        let amb = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"symbol": "duplicate"})));
        assert_eq!(amb["status"], "ambiguous", "{amb}");
        assert_eq!(amb["candidates"].as_array().unwrap().len(), 2);
        assert!(amb["symbol"].is_null() && amb["source"].is_null());

        let t_ok = mcp_text_call(&e, "context_for_symbol", json!({"symbol": "compute", "repo": "poly", "path": "src/core.rs"}));
        assert!(t_ok.get("error").is_none(), "{t_ok}");
        let body = t_ok["result"]["content"][0]["text"].as_str().unwrap();
        assert!(body.starts_with("context:") && body.contains("source (lines") && body.contains("v * 2") && body.contains("id: ") && body.contains("meta:"), "{body}");

        let t_amb = mcp_text_call(&e, "context_for_symbol", json!({"symbol": "duplicate"}));
        let ab = t_amb["result"]["content"][0]["text"].as_str().unwrap();
        assert!(ab.contains("ambiguous selector") && ab.contains("context withheld") && ab.contains("id="), "{ab}");

        for bad in [
            json!({}),
            json!({"max_tokens": 0, "symbol": "compute"}),
            json!({"symbol": "compute", "scope": "bogus"}),
            json!({"symbol": "compute", "include_docs": "yes"}),
        ] {
            let r = mcp_json_call(&e, "context_for_symbol", bad);
            assert_eq!(r["error"]["code"], -32602, "{r}");
        }
    }

    #[test]
    fn mcp_affected_tests_targets_diff_changed_files_and_text() {
        let (tmp, e) = agent_fixture();
        let ctx_p = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"symbol": "compute", "path": "src/core.rs"})));
        let cid = ctx_p["symbol"]["id"].as_str().unwrap().to_string();

        let rep = payload_of(&mcp_json_call(&e, "affected_tests", json!({
            "symbol_ids": [cid.clone()], "include_package_fallback": false, "max_tests": 50,
        })));
        assert_eq!(rep["ambiguous_targets"], json!([]));
        assert_eq!(rep["roots"].as_array().unwrap().len(), 1, "{rep}");
        let tests = rep["tests"].as_array().unwrap();
        assert!(tests.iter().any(|t| t["name"] == "test_direct_compute"), "expected direct test in {rep:#}");

        let capped = payload_of(&mcp_json_call(&e, "affected_tests", json!({
            "symbol_ids": [cid.clone()], "include_package_fallback": false, "max_tests": 1,
        })));
        assert_eq!(capped["tests"].as_array().unwrap().len(), 1);
        assert_eq!(capped["truncated"], true, "max_tests truncation flagged: {capped}");
        assert!(capped["limits_hit"].as_array().unwrap().iter().any(|l| l == "max_tests"), "{capped}");

        let amb = payload_of(&mcp_json_call(&e, "affected_tests", json!({"targets": ["duplicate"], "include_package_fallback": false})));
        assert_eq!(amb["ambiguous_targets"].as_array().unwrap().len(), 1, "{amb}");
        assert!(amb["roots"].as_array().unwrap().is_empty() && amb["tests"].as_array().unwrap().is_empty());
        let t_amb = mcp_text_call(&e, "affected_tests", json!({"targets": ["duplicate"]}));
        let tab = t_amb["result"]["content"][0]["text"].as_str().unwrap();
        assert!(tab.contains("ambiguous targets") && tab.contains("NOT traversed"), "{tab}");

        let t_ok = mcp_text_call(&e, "affected_tests", json!({"symbol_ids": [cid], "include_package_fallback": false}));
        let tb = t_ok["result"]["content"][0]["text"].as_str().unwrap();
        assert!(tb.contains("affected tests:") && tb.contains("test_direct_compute") && tb.contains("coverage: mode="), "{tb}");

        // Post-change working-tree content: in the worktree file compute spans
        // lines 2-12 (wrapper moved to line 13), while indexed compute is lines
        // 2-4 of a 6-line file. New-side lines 9-11 therefore map to compute
        // ONLY when new-side ranges come from working-tree bytes.
        let work_src = "/// Doubles the input value and returns it to the caller for arithmetic.\npub fn compute(v: u32) -> u32 {\n    // wt pad 1\n    // wt pad 2\n    // wt pad 3\n    // wt pad 4\n    // wt pad 5\n    // wt pad 6\n    // wt pad 7\n    // wt pad 8\n    v * 2\n}\npub fn wrapper(v: u32) -> u32 {\n    compute(v)\n}\n";
        std::fs::write(tmp.path().join("work/src/core.rs"), work_src).unwrap();
        let diff = "--- a/src/core.rs\n+++ b/src/core.rs\n@@ -5 +9,3 @@\n-pub fn wrapper(v: u32) -> u32 {\n+    // wt pad 7\n+    // wt pad 8\n+    v * 2\n";
        let drep = payload_of(&mcp_json_call(&e, "affected_tests", json!({
            "repo": "poly", "diff": diff, "include_package_fallback": false,
        })));
        assert!(drep["roots"].as_array().unwrap().iter().any(|r| r["name"] == "compute"), "new-side diff lines must parse working-tree content: {drep:#}");
        assert!(drep["change_coverage"].as_array().unwrap().iter().any(|c| c["path"] == "src/core.rs" && c["status"] == "mapped_symbols" && c["mapped_symbol_count"].as_u64().unwrap_or(0) >= 1), "{drep}");
        assert!(drep["tests"].as_array().unwrap().iter().any(|t| t["name"] == "test_direct_compute"), "{drep}");

        let crep = payload_of(&mcp_json_call(&e, "affected_tests", json!({
            "repo": "poly", "changed_files": ["src/core.rs"], "include_package_fallback": false,
        })));
        assert!(crep["change_coverage"].as_array().unwrap().iter().any(|c| c["path"] == "src/core.rs"), "{crep}");
        assert!(crep["input_issues"].as_array().unwrap().is_empty(), "{crep}");

        for bad in [
            json!({}),
            json!({"diff": diff}),
            json!({"changed_files": ["src/core.rs"]}),
            json!({"repo": "poly", "changed_files": ["src/core.rs"], "depth": 0}),
            json!({"symbol_ids": [1]}),
            json!({"repo": "nonexistent_repo", "changed_files": ["src/core.rs"]}),
            json!({"symbol_ids": ["s00000000000000000000000000000000"], "scope": "bogus"}),
        ] {
            let r = mcp_json_call(&e, "affected_tests", bad.clone());
            assert_eq!(r["error"]["code"], -32602, "expected -32602 for {bad}: {r}");
        }
    }

    #[test]
    fn mcp_agent_remote_acl_overlay_and_tools_list_parity() {
        let (tmp, base_eng) = agent_fixture();
        let upper = tmp.path().join("upper_shards");
        let overlay_src = "pub fn compute(v: u32) -> u32 {\n    // OVERLAY_MARKER_777\n    v * 777\n}\npub fn wrapper(v: u32) -> u32 {\n    compute(v)\n}\n";
        write_graph_shard_dir(&upper, &[("poly", "src/core.rs", Lang::Rust, overlay_src)]);
        let mut hidden = std::collections::HashSet::new();
        hidden.insert(("poly".to_string(), "src/core_tests.rs".to_string()));
        let vis = indexio_index::Visibility {
            hidden,
            allow: Some(std::sync::Arc::new(|r: &str| r == "poly")),
        };
        let view = Engine::open_over(&base_eng, &[upper], vis).unwrap();
        let current = Some("poly");
        let patch = |_repo: &str| -> Option<String> { None };
        let ctx = RemoteCtx { current, base: &base_eng, patch: &patch };
        let emb = hash_emb();
        let rr_ = rr();

        let call_remote = |name: &str, args: Value| -> Value {
            handle_remote(&view, &emb, &rr_, &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": name, "arguments": args}}), &ctx).unwrap()
        };

        let list = handle_remote(&view, &emb, &rr_, &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}), &ctx).unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 16, "19 tools minus 3 remote-excluded");
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"context_for_symbol") && names.contains(&"affected_tests"));
        assert!(!names.contains(&"refresh_index") && !names.contains(&"recall") && !names.contains(&"index_stats"));

        let r1 = call_remote("context_for_symbol", json!({"symbol": "compute", "path": "src/core.rs", "format": "json"}));
        assert!(r1["result"].is_object(), "{r1}");
        let p1: Value = serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p1["status"], "resolved", "{p1}");
        assert!(p1["source"]["text"].as_str().unwrap().contains("OVERLAY_MARKER_777"), "overlay content must come from caller view: {p1}");
        assert!(p1["related_tests"].as_array().unwrap().iter().all(|t| t["path"] != "src/core_tests.rs"));
        assert!(p1["callers"].as_array().unwrap().iter().all(|c| c["repo"] == "poly"));

        let leak = call_remote("context_for_symbol", json!({"symbol": "secret_fn", "scope": "all", "format": "json"}));
        let lp: Value = serde_json::from_str(leak["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(lp["status"], "unresolved", "ACL-hidden repo leaked via context: {lp}");
        assert!(lp["candidates"].as_array().unwrap().is_empty());

        let arep = call_remote("affected_tests", json!({"targets": ["secret_fn"], "scope": "all", "format": "json"}));
        let ap: Value = serde_json::from_str(arep["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(ap["tests"].as_array().unwrap().iter().all(|t| t["repo"] == "poly"), "ACL leak in affected tests: {ap:#}");

        // Hidden test file excluded from affected tests of compute; explicit diff
        // works with ctx.patch=None and uses view content without error.
        let caff = call_remote("affected_tests", json!({"targets": [{"symbol": "compute", "path": "src/core.rs", "repo": "poly"}], "include_package_fallback": false, "format": "json"}));
        let cp: Value = serde_json::from_str(caff["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(cp["tests"].as_array().unwrap().iter().all(|t| t["path"] != "src/core_tests.rs"), "hidden test file leaked: {cp:#}");

        let diff = "--- a/src/core.rs\n+++ b/src/core.rs\n@@ -3 +3 @@\n-    v * 2\n+    v * 777\n";
        let drem = call_remote("affected_tests", json!({"repo": "poly", "diff": diff, "include_package_fallback": false, "format": "json"}));
        assert!(drem.get("result").is_some(), "{drem}");
        let dp: Value = serde_json::from_str(drem["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(dp["tests"].as_array().unwrap().iter().all(|t| t["repo"] == "poly"));

        // Invisible repo argument rejected cleanly over remote MCP.
        let denied_repo = call_remote("affected_tests", json!({"repo": "secret", "changed_files": ["src/secret.rs"]}));
        assert_eq!(denied_repo["error"]["code"], -32602, "{denied_repo}");

        // Remote text output works too.
        let trem = call_remote("affected_tests", json!({"targets": [{"symbol": "compute", "path": "src/core.rs", "repo": "poly"}], "include_package_fallback": false, "format": "text"}));
        let tt = trem["result"]["content"][0]["text"].as_str().unwrap();
        assert!(tt.contains("affected tests:"), "{tt}");
        let tc = call_remote("context_for_symbol", json!({"symbol": "compute", "path": "src/core.rs", "format": "text"}));
        assert!(tc["result"]["content"][0]["text"].as_str().unwrap().contains("OVERLAY_MARKER_777"));
    }

    #[test]
    fn mcp_agent_tools_concurrency_and_refresh_gate() {
        let (_t, e) = agent_fixture();
        let probe = std::sync::Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        let server = &server;
        {
            let mut st = probe.st.lock().unwrap();
            st.hold_reads = true;
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for i in 0..4 {
                let line = if i % 2 == 0 {
                    tool_line(i + 1, "context_for_symbol", json!({"symbol": "compute", "repo": "poly", "path": "src/core.rs"}))
                } else {
                    tool_line(i + 1, "affected_tests", json!({"targets": ["compute"], "include_package_fallback": false}))
                };
                handles.push(scope.spawn(move || server.handle(&line)));
            }
            assert!(probe.wait_until("4 agent read calls in gate", |s| s.reads == 4));
            {
                let st = probe.st.lock().unwrap();
                assert_eq!(st.writes, 0, "context_for_symbol and affected_tests take read permits, not write permits");
            }
            let refresh = scope.spawn(|| server.handle(&tool_line(99, "refresh_index", json!({}))));
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(probe.st.lock().unwrap().writes, 0, "refresh_index excluded while agent read tools in flight");
            {
                let mut st = probe.st.lock().unwrap();
                st.hold_reads = false;
                probe.cv.notify_all();
            }
            for (i, h) in handles.into_iter().enumerate() {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert_eq!(out["id"], i + 1, "{out}");
                assert!(out["result"].is_object(), "{out}");
            }
            let r_out: Value = parse_resp(&refresh.join().unwrap().unwrap());
            assert_eq!(r_out["id"], 99);
        });
        let st = probe.st.lock().unwrap();
        assert_eq!(st.violations, 0);
        assert_eq!(st.max_reads, 4);
        assert_eq!((st.reads, st.writes), (0, 0));
    }

    // ------------------------------------------------------------------
    // code_search mode=graph (indexio-graph-retrieval)
    // ------------------------------------------------------------------

    fn cursor_files() -> Vec<(&'static str, &'static str, Lang, &'static str)> {
        vec![
            ("alpha", "src/cursor.rs", Lang::Rust, "/// Cursor position tracking for diagnostics.\npub fn track_cursor_position(pos: &mut u32) -> u32 {\n    *pos += 1;\n    *pos\n}\n"),
            ("alpha", "src/diagnostic.rs", Lang::Rust, "use crate::cursor::track_cursor_position;\npub fn emit_highlight_span(p: &mut u32) -> u32 {\n    let v = track_cursor_position(p);\n    v + 7\n}\n"),
            ("alpha", "src/ui.rs", Lang::Rust, "use crate::diagnostic::emit_highlight_span;\npub fn render_highlight_bar(p: &mut u32) -> u32 {\n    emit_highlight_span(p)\n}\n"),
        ]
    }

    fn exact_anchor_files() -> Vec<(&'static str, &'static str, Lang, &'static str)> {
        vec![
            ("alpha", "src/target.rs", Lang::Rust, "use crate::helper::helper_one;\npub fn exact_anchor_fn(input: u32) -> u32 {\n    helper_one(input) + 1\n}\n"),
            ("alpha", "src/helper.rs", Lang::Rust, "pub fn helper_one(v: u32) -> u32 {\n    v * 2\n}\n"),
            ("alpha", "src/user.rs", Lang::Rust, "use crate::target::exact_anchor_fn;\npub fn invoke_anchor() -> u32 {\n    exact_anchor_fn(3)\n}\n"),
        ]
    }

    fn graph_search_json(e: &Engine, mut args: Value) -> Value {
        args["mode"] = json!("graph");
        args["format"] = json!("json");
        let r = mcp_json_call(e, "code_search", args);
        assert!(r.get("error").is_none(), "{r}");
        payload_of(&r)
    }

    fn hit_paths(p: &Value) -> Vec<String> {
        p["hits"].as_array().unwrap().iter().map(|h| h["hit"]["path"].as_str().unwrap().to_string()).collect()
    }

    fn populate_hash_sidecars(dir: &Path, files: &[(&str, &str, Lang, &str)]) {
        let hash = hash_emb();
        let mut vec_rows = Vec::new();
        let mut bm25_rows = Vec::new();
        for (repo, path, _lang, src) in files {
            let v = hash.embed(std::slice::from_ref(&src.to_string())).unwrap().remove(0);
            vec_rows.push((
                indexio_embed::index::VecRowMeta {
                    chunk_hash: BlobId::from_content(src.as_bytes()).0,
                    repo: (*repo).to_string(),
                    path: (*path).to_string(),
                    start_line: 1,
                    end_line: src.lines().count() as u32,
                },
                v,
            ));
            bm25_rows.push(((*path).to_string(), src.to_string()));
        }
        let mid = hash.model_id();
        indexio_embed::index::VecIndex::create(&dir.join("vec"), mid, hash.dim(), vec_rows).unwrap();
        indexio_embed::bm25::ChunkBm25::create(&dir.join("bm25"), mid, &bm25_rows).unwrap();
    }

    #[test]
    fn mcp_graph_search_schema_prewarm_flag_and_validation() {
        assert!(wants_semantic("code_search", &json!({"mode": "graph"})));
        assert!(wants_semantic("code_search", &json!({"query": "x", "mode": "graph"})));

        let list = tools_list();
        let arr = list["tools"].as_array().unwrap();
        assert_eq!(arr.len(), 19);
        let cs = arr.iter().find(|t| t["name"] == "code_search").unwrap();
        assert_eq!(cs["inputSchema"]["properties"]["mode"]["enum"], json!(["lexical", "semantic", "hybrid", "graph"]));
        assert_eq!(cs["inputSchema"]["required"], json!([]));
        assert_eq!(cs["inputSchema"]["properties"]["rerank"]["type"], "boolean");
        for p in ["depth", "fanout", "graph_weight", "scope"] {
            assert!(cs["inputSchema"]["properties"].get(p).is_some(), "missing {p}");
        }

        let (_t, e) = fixture_engine();
        for bad in [
            json!({"query": "foo", "mode": "graph", "rerank": true}),
            json!({"query": "foo", "mode": "graph", "depth": -1}),
            json!({"query": "foo", "mode": "graph", "fanout": 0}),
            json!({"query": "foo", "mode": "graph", "scope": "bogus"}),
            json!({"query": "foo", "mode": "graph", "graph_weight": -0.5}),
            json!({"query": "foo", "mode": "graph", "graph_weight": "high"}),
            json!({"query": "foo", "mode": "graph", "depth": "deep"}),
        ] {
            let r = mcp_json_call(&e, "code_search", bad.clone());
            assert_eq!(r["error"]["code"], -32602, "expected -32602 for {bad}: {r}");
        }
        let rr_err = mcp_json_call(&e, "code_search", json!({"query": "foo", "mode": "graph", "rerank": true}));
        let msg = rr_err["error"]["message"].as_str().unwrap();
        assert!(msg.contains("graph") && msg.contains("rerank"), "clear graph+rerank message: {msg}");

        // combmnz fusion is allowed for graph; legacy lexical rejection unchanged.
        let comb = mcp_json_call(&e, "code_search", json!({"query": "foo_bar_123", "mode": "graph", "fusion": "combmnz", "format": "json"}));
        assert!(comb.get("error").is_none(), "{comb}");
        let lex_comb = mcp_json_call(&e, "code_search", json!({"query": "foo_bar_123", "mode": "lexical", "fusion": "combmnz"}));
        assert_eq!(lex_comb["error"]["code"], -32602);
        assert_eq!(mcp_json_call(&e, "code_search", json!({"query": "foo", "mode": "bogus"}))["error"]["code"], -32602);
    }

    #[test]
    fn mcp_graph_search_known_answer_improvement_and_exact_top_stability() {
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &cursor_files());
        let e = Engine::open(tmp.path()).unwrap();

        // Seed-only baseline via depth=0: target lacks query words so lexical misses it.
        let base = graph_search_json(&e, json!({"query": "cursor position tracking", "limit": 10, "depth": 0}));
        let bp = hit_paths(&base);
        assert!(bp.iter().any(|p| p == "src/cursor.rs"), "{bp:?}");
        assert!(!bp.iter().any(|p| p == "src/diagnostic.rs"), "depth=0 must not graph-expand: {bp:?}");

        // Default depth is 1: graph expansion surfaces diagnostic.rs into top 3.
        let exp = graph_search_json(&e, json!({"query": "cursor position tracking", "limit": 10}));
        let ep = hit_paths(&exp);
        let pos = ep.iter().position(|p| p == "src/diagnostic.rs").expect("diagnostic surfaced in graph mode");
        assert!(pos < 3, "diagnostic in top 3, got rank {pos} in {ep:?}");
        assert_eq!(exp["mode"], "graph");
        assert!(exp["coverage"]["graph_only_hit_count"].as_u64().unwrap_or(0) >= 1 || exp["coverage"]["graph_hit_count"].as_u64().unwrap_or(0) >= 1);
        assert_eq!(exp["coverage"]["semantic_available"], false, "no sidecars yet");
        let dh = exp["hits"].as_array().unwrap().iter().find(|h| h["hit"]["path"] == "src/diagnostic.rs").unwrap();
        assert!(dh["graph_score"].as_f64().unwrap() > 0.0);
        assert!(dh["provenance"].as_array().unwrap().iter().any(|p| p["kind"] == "graph_edge" && p["resolved_by"] != "heuristic" && p["resolved_by"] != "legacy"));
        assert!(dh.get("rrf").is_some() && dh.get("lex_rank").is_some() && dh.get("bm25_rank").is_some() && dh.get("sem_rank").is_some() && dh.get("rerank_score").is_some());

        // Exact identifier pinning: top stays identical even at depth=2, graph_weight=50.
        let tmp2 = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp2.path().join("shards"), &exact_anchor_files());
        let e2 = Engine::open(tmp2.path()).unwrap();
        let lex = mcp_json_call(&e2, "code_search", json!({"query": "exact_anchor_fn", "mode": "lexical", "format": "json"}));
        let lex_p = payload_of(&lex);
        assert!(lex_p.get("coverage").is_none(), "lexical JSON shape unchanged");
        let lex_top_path = lex_p["hits"][0]["path"].as_str().unwrap().to_string();

        let g0 = graph_search_json(&e2, json!({"query": "exact_anchor_fn", "limit": 10, "depth": 0}));
        assert_eq!(g0["hits"][0]["pinned_exact"], true);
        assert_eq!(g0["hits"][0]["hit"]["path"].as_str().unwrap(), lex_top_path);

        let g2 = graph_search_json(&e2, json!({"query": "exact_anchor_fn", "limit": 10, "depth": 2, "graph_weight": 50.0, "fanout": 20}));
        assert_eq!(g2["hits"][0]["pinned_exact"], true);
        assert_eq!(g2["hits"][0]["hit"]["path"].as_str().unwrap(), lex_top_path);
        assert_eq!(g2["hits"][0]["hit"]["line"], g0["hits"][0]["hit"]["line"]);
        assert_eq!(g2["hits"][0]["symbol_id"], g0["hits"][0]["symbol_id"]);
        assert!(g2["hits"][0]["provenance"].as_array().unwrap().iter().any(|p| p["kind"] == "seed_exact_symbol"));
        assert!(hit_paths(&g2).iter().any(|p| p == "src/helper.rs"), "graph surfaces exact callee helper.rs");
        assert!(!hit_paths(&g0).iter().any(|p| p == "src/helper.rs"));

        // Legacy hybrid and semantic still return their original shapes.
        let hyb = mcp_json_call(&e2, "code_search", json!({"query": "exact_anchor_fn", "mode": "hybrid", "format": "json"}));
        assert!(hyb.get("error").is_none() && hyb["result"].is_object());
        let hyb_p = payload_of(&hyb);
        assert!(hyb_p.get("coverage").is_none() && hyb_p.get("mode").is_none());
    }

    #[test]
    fn mcp_graph_search_ambiguity_never_guesses_and_surfaces_candidates() {
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &[
            ("alpha", "src/mod_a.rs", Lang::Rust, "pub fn shared_ambig_api(x: u32) -> u32 { x + 1 }\n"),
            ("alpha", "src/mod_b.rs", Lang::Rust, "pub fn shared_ambig_api(x: u32) -> u32 { x + 2 }\n"),
        ]);
        let e = Engine::open(tmp.path()).unwrap();
        let p = graph_search_json(&e, json!({"query": "shared_ambig_api", "limit": 10, "depth": 2}));
        assert_eq!(p["coverage"]["ambiguous_query_symbols"], 1, "{p}");
        assert_eq!(p["coverage"]["ambiguous_query_total"], 2);
        assert_eq!(p["ambiguous_candidates"].as_array().unwrap().len(), 2);
        assert_eq!(p["coverage"]["exact_symbol_seed"], false);
        // Ambiguous symbol never becomes a pinned exact seed; lexical seed hits
        // (enabled by default) may still rank, none carrying pinned_exact.
        assert!(p["hits"].as_array().unwrap().iter().all(|h| h["pinned_exact"] == false));
        assert!(p["ambiguous_candidates"].as_array().unwrap().iter().all(|c| !c["id"].as_str().unwrap().is_empty()));

        let t = mcp_text_call(&e, "code_search", json!({"query": "shared_ambig_api", "mode": "graph", "limit": 10}));
        assert!(t.get("error").is_none(), "{t}");
        let body = t["result"]["content"][0]["text"].as_str().unwrap();
        assert!(body.contains("-- graph ambiguity:") && body.contains("not expanded as graph origin") && body.contains("id=") && body.contains("ref="), "{body}");
    }

    #[test]
    fn mcp_graph_search_empty_and_populated_sidecars_with_prewarm() {
        let files = cursor_files();
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &files);
        let e = Engine::open(tmp.path()).unwrap();

        let empty = graph_search_json(&e, json!({"query": "cursor position tracking", "limit": 10}));
        assert_eq!(empty["coverage"]["semantic_available"], false);
        assert_eq!(empty["coverage"]["bm25_available"], false);
        assert_eq!(empty["coverage"]["semantic_hits"], 0);
        assert_eq!(empty["coverage"]["bm25_hits"], 0);
        assert!(empty["hits"].as_array().unwrap().iter().all(|h| h["sem_rank"].is_null() && h["bm25_rank"].is_null()));
        assert!(hit_paths(&empty).iter().any(|p| p == "src/diagnostic.rs"), "graph expansion works without sidecars");

        populate_hash_sidecars(tmp.path(), &files);
        let e2 = Engine::open(tmp.path()).unwrap();
        let warm_p = graph_search_json(&e2, json!({"query": "cursor position tracking", "limit": 10}));
        assert_eq!(warm_p["coverage"]["semantic_available"], true, "{warm_p}");
        assert_eq!(warm_p["coverage"]["bm25_available"], true);
        assert!(warm_p["coverage"]["semantic_hits"].as_u64().unwrap() > 0, "{warm_p}");
        assert!(hit_paths(&warm_p).iter().any(|p| p == "src/diagnostic.rs"));

        // Prewarm path: start warm-up in background and immediately issue graph call;
        // wants_semantic triggers wait_for_warm() and adopts warmed sidecars.
        let server = McpServer::with_format(
            Engine::open(tmp.path()).unwrap(),
            std::sync::Arc::new(hash_emb()),
            std::sync::Arc::new(rr()),
            OutputFormat::Json,
        );
        server.prewarm_sidecars();
        let req = tool_line(1, "code_search", json!({"query": "cursor position tracking", "mode": "graph", "limit": 10, "format": "json"}));
        let out: Value = parse_resp(&server.handle(&req).unwrap());
        assert!(out["result"].is_object(), "{out}");
        assert_eq!(*server.warming.0.lock().unwrap_or_else(|e| e.into_inner()), 0, "graph call waited for warm-up to finish");
    }

    #[test]
    fn mcp_graph_search_repo_path_lang_and_sessions_filters() {
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &[
            ("alpha", "src/core.rs", Lang::Rust, "// cross_repo_anchor_token\npub fn cross_repo_anchor(x: u32) -> u32 { x + 1 }\n"),
            ("beta", "src/beta_caller.rs", Lang::Rust, "use alpha::core::cross_repo_anchor;\npub fn beta_caller_fn() -> u32 { cross_repo_anchor(4) }\n"),
            ("alpha", "py/helper.py", Lang::Python, "# cross_repo_anchor_token\ndef py_anchor():\n    return 1\n"),
            ("sessions", "s1.md", Lang::Text, "cross_repo_anchor_token appears in a transcript here\n"),
        ]);
        let e = Engine::open(tmp.path()).unwrap();

        // Explicit repo arg binds every seed and graph neighbor.
        let r = graph_search_json(&e, json!({"query": "cross_repo_anchor_token", "repo": "alpha", "scope": "all", "limit": 20}));
        assert!(!r["hits"].as_array().unwrap().is_empty());
        assert!(r["hits"].as_array().unwrap().iter().all(|h| h["hit"]["repo"] == "alpha"), "{r}");

        // Inline repo: filter (token cross_repo_anchor is present in beta's file).
        let r2 = graph_search_json(&e, json!({"query": "cross_repo_anchor repo:beta", "scope": "all", "limit": 20}));
        assert!(!r2["hits"].as_array().unwrap().is_empty());
        assert!(r2["hits"].as_array().unwrap().iter().all(|h| h["hit"]["repo"] == "beta"), "{r2}");

        // path arg and lang filter.
        let rp = graph_search_json(&e, json!({"query": "cross_repo_anchor", "path": "src/beta_caller.rs", "limit": 20}));
        assert!(!rp["hits"].as_array().unwrap().is_empty());
        assert!(rp["hits"].as_array().unwrap().iter().all(|h| h["hit"]["path"].as_str().unwrap().contains("beta_caller.rs")), "{rp}");
        let rl = graph_search_json(&e, json!({"query": "cross_repo_anchor lang:py", "limit": 20}));
        assert!(!rl["hits"].as_array().unwrap().is_empty(), "expected Python hit for lang:py: {rl}");
        assert!(rl["hits"].as_array().unwrap().iter().all(|h| h["hit"]["path"].as_str().unwrap().ends_with(".py")), "{rl}");

        // Sessions repo excluded by default even though s1.md contains the token.
        let all = graph_search_json(&e, json!({"query": "cross_repo_anchor_token", "scope": "all", "limit": 50}));
        assert!(all["hits"].as_array().unwrap().iter().all(|h| h["hit"]["repo"] != crate::sessions::REPO), "sessions leaked: {all}");
        // Explicit sessions opt-in via repo:sessions is honored.
        let sess = graph_search_json(&e, json!({"query": "cross_repo_anchor_token repo:sessions", "limit": 10}));
        assert!(sess["hits"].as_array().unwrap().iter().any(|h| h["hit"]["repo"] == crate::sessions::REPO), "{sess}");
    }

    #[test]
    fn mcp_graph_search_remote_acl_and_overlay_views() {
        let files = [
            ("alpha", "src/core.rs", Lang::Rust, "// cross_repo_anchor_token\npub fn cross_repo_anchor(x: u32) -> u32 { x + 1 }\n"),
            ("alpha", "src/open_caller.rs", Lang::Rust, "use crate::core::cross_repo_anchor;\npub fn open_alpha_caller() -> u32 { cross_repo_anchor(3) }\n"),
            ("alpha", "src/hidden_caller.rs", Lang::Rust, "use crate::core::cross_repo_anchor;\npub fn hidden_alpha_caller() -> u32 { cross_repo_anchor(2) }\n"),
            ("beta", "src/beta_caller.rs", Lang::Rust, "use alpha::core::cross_repo_anchor;\npub fn beta_caller_fn() -> u32 { cross_repo_anchor(4) }\n"),
            ("gamma", "src/gamma_caller.rs", Lang::Rust, "use alpha::core::cross_repo_anchor;\npub fn gamma_caller_fn() -> u32 { cross_repo_anchor(5) }\n"),
        ];
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &files);
        let base_eng = Engine::open(tmp.path()).unwrap();

        let upper = tmp.path().join("upper_shards");
        let overlay_src = "// cross_repo_anchor_token OVERLAY_GRAPH_888\npub fn cross_repo_anchor(x: u32) -> u32 { x + 888 }\n";
        write_graph_shard_dir(&upper, &[("alpha", "src/core.rs", Lang::Rust, overlay_src)]);

        let mut hidden = std::collections::HashSet::new();
        hidden.insert(("alpha".to_string(), "src/hidden_caller.rs".to_string()));
        let vis = indexio_index::Visibility {
            hidden,
            allow: Some(std::sync::Arc::new(|r: &str| r != "gamma")),
        };
        let view = Engine::open_over(&base_eng, &[upper], vis).unwrap();
        let current = Some("alpha");
        let patch = |_repo: &str| -> Option<String> { None };
        let ctx = RemoteCtx { current, base: &base_eng, patch: &patch };
        let emb = hash_emb();
        let rr_ = rr();
        let call_rem = |args: Value| -> Value {
            let mut a = args;
            a["mode"] = json!("graph");
            a["format"] = json!("json");
            let resp = handle_remote(&view, &emb, &rr_, &json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "code_search", "arguments": a}}), &ctx).unwrap();
            assert!(resp["result"].is_object(), "{resp}");
            let mut v: Value = serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
            v["took_ms"] = json!(0);
            v
        };

        // Default scope = seed_repos; explicit scope=all expands cross-repo under ACL.
        let dflt = call_rem(json!({"query": "cross_repo_anchor_token", "limit": 20}));
        assert_eq!(dflt["coverage"]["scope"], "seed_repos");

        let all = call_rem(json!({"query": "cross_repo_anchor_token", "scope": "all", "limit": 20}));
        let paths = hit_paths(&all);
        assert!(paths.iter().any(|p| p == "src/open_caller.rs") && paths.iter().any(|p| p == "src/beta_caller.rs"), "{all:#}");
        for h in all["hits"].as_array().unwrap() {
            assert_ne!(h["hit"]["repo"], "gamma");
            assert_ne!(h["hit"]["path"], "src/hidden_caller.rs");
            for p in h["provenance"].as_array().unwrap() {
                assert_ne!(p["witness_repo"], "gamma", "provenance witness leaked ACL-hidden repo");
                assert_ne!(p["witness_path"], "src/hidden_caller.rs", "provenance witness leaked hidden file");
            }
        }

        // scope=current with session repo alpha excludes beta neighbors.
        let cur = call_rem(json!({"query": "cross_repo_anchor_token", "scope": "current", "limit": 20}));
        assert!(cur["coverage"]["scope"].as_str().unwrap().starts_with("current:"));
        assert!(cur["hits"].as_array().unwrap().iter().all(|h| h["hit"]["repo"] == "alpha"), "current scope leaked other repo: {cur}");

        // Overlay content is what graph mode reads on view: snippet reflects upper shard.
        let ov = call_rem(json!({"query": "OVERLAY_GRAPH_888", "depth": 0, "limit": 10}));
        let core_hits: Vec<&Value> = ov["hits"].as_array().unwrap().iter().filter(|h| h["hit"]["path"] == "src/core.rs").collect();
        assert!(!core_hits.is_empty(), "{ov}");
        assert!(core_hits.iter().any(|h| h["hit"]["snippet"].as_str().unwrap().contains("OVERLAY_GRAPH_888")), "snippet from overlay view: {ov:#}");
    }

    #[test]
    fn mcp_graph_search_json_text_compatibility_and_truncation_footer() {
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &cursor_files());
        let e = Engine::open(tmp.path()).unwrap();

        let hyb = payload_of(&mcp_json_call(&e, "code_search", json!({"query": "cursor position tracking", "mode": "hybrid", "limit": 10, "format": "json"})));
        let g = graph_search_json(&e, json!({"query": "cursor position tracking", "limit": 10}));
        let hyb_first = &hyb["hits"][0];
        let g_first = &g["hits"][0];
        for k in hyb_first.as_object().unwrap().keys() {
            assert!(g_first.get(k).is_some(), "graph hit missing hybrid key {k}: {g_first}");
        }
        for k in ["coverage", "truncation", "ambiguous_candidates", "returned", "total_candidates", "took_ms"] {
            assert!(g.get(k).is_some(), "graph JSON missing metadata key {k}");
        }

        let t = mcp_text_call(&e, "code_search", json!({"query": "cursor position tracking", "mode": "graph", "limit": 10}));
        let body = t["result"]["content"][0]["text"].as_str().unwrap();
        assert!(body.contains("src/diagnostic.rs") && body.contains("-- graph:") && body.contains("-- graph legs:") && body.contains("-- graph provenance:"), "{body}");

        // Truncation footer surfaces active caps (result_limit when limit cuts candidates).
        let t_tr = mcp_text_call(&e, "code_search", json!({"query": "cursor position tracking", "mode": "graph", "limit": 1}));
        let btr = t_tr["result"]["content"][0]["text"].as_str().unwrap();
        assert!(btr.contains("-- graph truncation:") && btr.contains("result_limit"), "{btr}");

        // Graph hit rows ARE mcp_text::hybrid_hits output (byte-for-byte) plus footer;
        // legacy hybrid text has no graph footer.
        let rebuilt: Vec<indexio_query::HybridHit> = g["hits"].as_array().unwrap().iter().map(|h| {
            indexio_query::HybridHit {
                hit: serde_json::from_value(h["hit"].clone()).unwrap(),
                rrf: h["rrf"].as_f64().unwrap_or(0.0),
                lex_rank: h["lex_rank"].as_u64().map(|n| n as usize),
                bm25_rank: h["bm25_rank"].as_u64().map(|n| n as usize),
                sem_rank: h["sem_rank"].as_u64().map(|n| n as usize),
                rerank_score: h["rerank_score"].as_f64(),
            }
        }).collect();
        let expected_rows = mcp_text::hybrid_hits(&rebuilt, "hits");
        let prefix = body.split("\n-- graph:").next().unwrap();
        assert_eq!(prefix.trim_end(), expected_rows.trim_end(), "graph text uses exact dense hybrid rows");
        let hyb_t = mcp_text_call(&e, "code_search", json!({"query": "cursor position tracking", "mode": "hybrid", "limit": 10}));
        let hb = hyb_t["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!hb.contains("-- graph:"), "hybrid text gained graph footer");
    }

    #[test]
    fn mcp_graph_search_concurrency_and_refresh_gate() {
        let files = cursor_files();
        let tmp = tempfile::tempdir().unwrap();
        write_graph_shard_dir(&tmp.path().join("shards"), &files);
        populate_hash_sidecars(tmp.path(), &files);
        let e = Engine::open(tmp.path()).unwrap();
        let probe = std::sync::Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(tmp.path()).unwrap(), 4);
        let server = &server;
        probe.st.lock().unwrap().hold_reads = true;

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for i in 0..4 {
                let line = tool_line(i + 1, "code_search", json!({"query": "cursor position tracking", "mode": "graph", "limit": 5, "format": "json"}));
                handles.push(scope.spawn(move || server.handle(&line)));
            }
            assert!(probe.wait_until("4 graph search reads in gate", |s| s.reads == 4));
            assert_eq!(probe.st.lock().unwrap().writes, 0, "graph mode takes read permits");
            let refresh = scope.spawn(|| server.handle(&tool_line(99, "refresh_index", json!({}))));
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(probe.st.lock().unwrap().writes, 0, "refresh excluded while graph reads run");
            {
                probe.st.lock().unwrap().hold_reads = false;
                probe.cv.notify_all();
            }
            for (i, h) in handles.into_iter().enumerate() {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert_eq!(out["id"], i + 1, "{out}");
                assert!(out["result"].is_object(), "{out}");
            }
            assert_eq!(parse_resp(&refresh.join().unwrap().unwrap())["id"], 99);
        });
        let st = probe.st.lock().unwrap();
        assert_eq!(st.violations, 0);
        assert_eq!(st.max_reads, 4);
        drop(st);
        let _ = e;
    }

    // ------------------------------------------------------------------
    // Exact compiler selectors (CompilerDoc node/ref keys)
    // ------------------------------------------------------------------

    const CK_O1: &str = "scip-rust cargo mypkg 0.1.0 src/lib.rs/Over#foo(1).";
    const CK_O2: &str = "scip-rust cargo mypkg 0.1.0 src/lib.rs/Over#foo(2).";
    const CK_DUP: &str = "scip-rust cargo mypkg 0.1.0 src/dup.rs/shared#";
    const CK_BETA: &str = "scip-rust cargo betapkg 0.1.0 src/b.rs/beta_only_fn#";
    const CK_EXT: &str = "scip-typescript npm external-lib 2.3.4 index.ts/externalThing#";

    fn c_node(name: &str, qname: &str, kind: SymbolKind, start: u32, end: u32) -> indexio_types::GraphNode {
        indexio_types::GraphNode {
            parent: None,
            name: name.to_string(),
            qualified_name: qname.to_string(),
            kind,
            start_byte: start * 20,
            end_byte: end * 20,
            start_line: start,
            end_line: end,
            col: 0,
            end_col: 10,
            signature: format!("{} {}", kind.name(), name),
            param_count: 1,
            flags: indexio_types::NODE_FLAG_EXPORTED,
        }
    }

    fn c_ref(kind: indexio_types::RefKind, name: &str, from: Option<u32>, target_local: Option<u32>, line: u32) -> indexio_types::GraphRef {
        indexio_types::GraphRef {
            kind,
            from_local: from,
            name: name.to_string(),
            qualifier: String::new(),
            import_alias: None,
            target_local,
            line,
            col: 4,
            end_col: 4 + name.len() as u32,
            arg_count: 1,
            flags: 0,
        }
    }

    fn write_compiler_shard_fixture(dir: &Path) {
        use indexio_index::{DocWriteOptions, ShardWriter as CShardWriter};
        use indexio_types::{CompilerDoc, FileGraph};
        let specs: Vec<(&str, &str, FileGraph, Option<CompilerDoc>)> = vec![
            {
                let g = FileGraph {
                    nodes: vec![c_node("foo", "Over::foo", SymbolKind::Method, 1, 3), c_node("foo", "Over::foo", SymbolKind::Method, 5, 8)],
                    refs: vec![],
                    imports: vec![],
                };
                ("alpha", "src/lib.rs", g, Some(CompilerDoc { node_keys: vec![CK_O1.into(), CK_O2.into()], ref_keys: vec![] }))
            },
            {
                let g = FileGraph { nodes: vec![c_node("dup_fn", "dup_a::dup_fn", SymbolKind::Fn, 1, 3)], refs: vec![], imports: vec![] };
                ("alpha", "src/dup_a.rs", g, Some(CompilerDoc { node_keys: vec![CK_DUP.into()], ref_keys: vec![] }))
            },
            {
                let g = FileGraph { nodes: vec![c_node("dup_fn", "dup_b::dup_fn", SymbolKind::Fn, 1, 3)], refs: vec![], imports: vec![] };
                ("alpha", "src/dup_b.rs", g, Some(CompilerDoc { node_keys: vec![CK_DUP.into()], ref_keys: vec![] }))
            },
            {
                let g = FileGraph { nodes: vec![c_node("beta_only_fn", "beta_only_fn", SymbolKind::Fn, 1, 3)], refs: vec![], imports: vec![] };
                ("beta", "src/b.rs", g, Some(CompilerDoc { node_keys: vec![CK_BETA.into()], ref_keys: vec![] }))
            },
            {
                let nodes = vec![
                    c_node("caller_fn", "caller_fn", SymbolKind::Fn, 1, 30),
                    c_node("externalThing", "externalThing", SymbolKind::Fn, 33, 35),
                ];
                let refs = vec![
                    // ref 0: stale target_local=0 (overload 1), compiler key selects overload 2
                    c_ref(indexio_types::RefKind::Call, "foo", Some(0), Some(0), 3),
                    // ref 1: cross-repo compiler ref to beta target
                    c_ref(indexio_types::RefKind::Call, "beta_only_fn", Some(0), None, 5),
                    // ref 2: external compiler key; dynamic path would find local decoy node 1
                    c_ref(indexio_types::RefKind::Call, "externalThing", Some(0), Some(1), 7),
                    // ref 3: overload 1 compiler ref at line 10
                    c_ref(indexio_types::RefKind::Call, "foo", Some(0), None, 10),
                ];
                let cd = CompilerDoc {
                    node_keys: vec![String::new(), String::new()],
                    ref_keys: vec![CK_O2.into(), CK_BETA.into(), CK_EXT.into(), CK_O1.into()],
                };
                ("alpha", "src/caller.rs", FileGraph { nodes, refs, imports: vec![] }, Some(cd))
            },
        ];
        let mut repos: Vec<String> = specs.iter().map(|s| s.0.to_string()).collect();
        repos.sort();
        repos.dedup();
        let shards = dir.join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        let mut w = CShardWriter::new(&shards).unwrap();
        for (i, (repo, path, g, cd)) in specs.into_iter().enumerate() {
            let max_line = g.nodes.iter().map(|n| n.end_line).chain(g.refs.iter().map(|r| r.line)).max().unwrap_or(30).max(35);
            let mut content = String::new();
            for l in 1..=(max_line + 5) {
                content.push_str(&format!("// source line {l} for caller overload helper externalThing compute beta_only_fn\n"));
            }
            let bytes = content.as_bytes();
            let symbols: Vec<SymbolRec> = g.nodes.iter().map(|n| SymbolRec {
                name: n.name.clone(), kind: n.kind, line: n.start_line, col: n.col, scope: String::new(),
            }).collect();
            let art = ExtractedArtifact {
                ngrams: grams::extract(bytes, &CommonGrams::empty()),
                symbols,
                calls: vec![],
                raw_len: bytes.len() as u32,
                lang: Lang::Rust,
                graph: g,
            };
            let meta = DocMeta {
                blob: BlobId::from_content(bytes),
                repo_id: repos.iter().position(|r| r == repo).unwrap() as u32,
                path: path.to_string(),
                lang: Lang::Rust,
                raw_len: bytes.len() as u32,
            };
            let opts = DocWriteOptions {
                has_graph: Some(true),
                compiler: cd,
                service_json: None,
                compress_compiler: i % 2 == 0,
                compress_service: true,
            };
            w.add_doc_with_options(&meta, bytes, &art, &opts).unwrap();
        }
        w.finish(&repos).unwrap();
    }

    fn compiler_fixture() -> (tempfile::TempDir, Engine) {
        let tmp = tempfile::tempdir().unwrap();
        write_compiler_shard_fixture(tmp.path());
        let e = Engine::open(tmp.path()).unwrap();
        (tmp, e)
    }

    #[test]
    fn mcp_compiler_selector_schema_and_alias_mixing_validation() {
        let list = tools_list();
        let arr = list["tools"].as_array().unwrap();
        assert_eq!(arr.len(), 19, "all 19 tools preserved");
        let order: Vec<&str> = arr.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            order,
            [
                "code_search", "semantic_search", "code_grep", "list_files", "find_symbol", "who_calls",
                "resolve_symbol", "find_references", "graph_traverse", "index_stats", "recall",
                "refresh_index", "impact_of_symbol", "impact_of_diff", "file_outline", "read_span",
                "context_for_symbol", "affected_tests", "service_graph",
            ]
        );
        for name in ["resolve_symbol", "find_references", "context_for_symbol"] {
            let t = arr.iter().find(|t| t["name"] == name).unwrap();
            for k in ["compiler", "external_symbol"] {
                assert_eq!(t["inputSchema"]["properties"][k]["type"], "string", "{name} {k}");
            }
        }
        for (tool, path) in [
            ("graph_traverse", "start"),
            ("graph_traverse", "starts"),
            ("impact_of_symbol", "targets"),
            ("affected_tests", "targets"),
        ] {
            let t = arr.iter().find(|t| t["name"] == tool).unwrap();
            let item = if path == "start" {
                &t["inputSchema"]["properties"][path]
            } else {
                &t["inputSchema"]["properties"][path]["items"]
            };
            let props = item["anyOf"].as_array().unwrap().iter().find(|v| v["type"] == "object").unwrap()["properties"].clone();
            assert_eq!(props["compiler"]["type"], "string", "{tool}.{path} compiler");
            assert_eq!(props["external_symbol"]["type"], "string", "{tool}.{path} external_symbol");
        }
        let rs = arr.iter().find(|t| t["name"] == "read_span").unwrap();
        assert!(rs["inputSchema"]["properties"].get("compiler").is_none());
        assert!(rs["inputSchema"]["properties"].get("external_symbol").is_none());
        assert!(rs["inputSchema"]["properties"].get("id").is_some() && rs["inputSchema"]["properties"].get("ref").is_some());

        // Selector parser aliases and mixing rules.
        let a = selector_from_args(&json!({"compiler": CK_O1})).unwrap();
        let b = selector_from_args(&json!({"external_symbol": CK_O1})).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.compiler.as_deref(), Some(CK_O1));
        assert_eq!(selector_from_args(&json!({"compiler": CK_O1, "external_symbol": CK_O1})).unwrap(), a);

        for bad in [
            json!({}),
            json!({"path": "src/lib.rs"}),
            json!({"compiler": ""}),
            json!({"external_symbol": 7}),
            json!({"compiler": CK_O1, "external_symbol": "different"}),
            json!({"id": "s123", "symbol": "foo"}),
            json!({"id": "s123", "compiler": CK_O1}),
            json!({"id": "s123", "ref": "alpha:src/lib.rs:1-3"}),
            json!({"compiler": CK_O1, "symbol": "foo"}),
            json!({"external_symbol": CK_O1, "ref": "alpha:src/lib.rs:1-3"}),
        ] {
            let e = selector_from_args(&bad).unwrap_err();
            assert_eq!(e.0, INVALID_PARAMS, "expected -32602 for {bad}: {e:?}");
        }
        // Allowed: source ref with symbol filter, compiler with filters, symbol alone.
        let rf = selector_from_args(&json!({"ref": "alpha:src/lib.rs:1-3", "symbol": "foo"})).unwrap();
        assert_eq!(rf.reference.as_deref(), Some("alpha:src/lib.rs:1-3"));
        assert_eq!(rf.symbol.as_deref(), Some("foo"));
        let cf = selector_from_args(&json!({"compiler": CK_O1, "repo": "alpha", "path": "src/lib.rs", "line": 2, "kind": "method"})).unwrap();
        assert_eq!(cf.kind.as_deref(), Some("method"));
        assert!(selector_from_string("Foo::run").unwrap().compiler.is_none());
        assert_eq!(selector_from_value(&json!({"external_symbol": CK_O2})).unwrap().compiler.as_deref(), Some(CK_O2));
    }

    #[test]
    fn mcp_compiler_overloads_aliases_refs_and_other_surfaces() {
        let (_t, e) = compiler_fixture();
        let o1 = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"compiler": CK_O1})));
        assert_eq!(o1["resolved"], true, "{o1}");
        assert_eq!(o1["symbol"]["start_line"], 1);
        assert_eq!(o1["symbol"]["path"], "src/lib.rs");
        let o2 = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"external_symbol": CK_O2})));
        assert_eq!(o2["resolved"], true);
        assert_eq!(o2["symbol"]["start_line"], 5, "alias resolves overload 2 not overload 1");
        assert_ne!(o1["symbol"]["id"], o2["symbol"]["id"]);

        let by_ref_alias = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"reference": "alpha:src/lib.rs:5-8"})));
        assert_eq!(by_ref_alias["symbol"]["id"], o2["symbol"]["id"]);
        let by_ref = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"ref": "alpha:src/lib.rs:1-3"})));
        assert_eq!(by_ref["symbol"]["id"], o1["symbol"]["id"]);

        let name_amb = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"symbol": "Over::foo", "path": "src/lib.rs"})));
        assert_eq!(name_amb["ambiguous"], true, "name selector still ambiguous across overloads: {name_amb}");
        assert!(name_amb["candidates"].as_array().unwrap().len() >= 2);

        // Incoming refs for overload 2 vs overload 1 are distinct compiler refs.
        let r2 = payload_of(&mcp_json_call(&e, "find_references", json!({"compiler": CK_O2})));
        assert_eq!(r2["resolved"], true, "{r2}");
        assert_eq!(r2["total"], 1, "overload 2 gets only its own compiler ref: {r2}");
        assert_eq!(r2["references"][0]["line"], 3);
        assert_eq!(r2["references"][0]["resolved_by"], "compiler");
        assert_eq!(r2["references"][0]["confidence"], 1.0);
        assert_eq!(r2["fallback_used"], false);

        let r1_alias = payload_of(&mcp_json_call(&e, "find_references", json!({"external_symbol": CK_O1})));
        assert_eq!(r1_alias["total"], 1);
        assert_eq!(r1_alias["references"][0]["line"], 10);

        let t_refs = mcp_text_call(&e, "find_references", json!({"compiler": CK_O2}));
        let tb = t_refs["result"]["content"][0]["text"].as_str().unwrap();
        assert!(tb.contains("compiler 1") && tb.contains("compiler precision"), "{tb}");

        // graph_traverse start object with alias + compiler precision in text.
        let tr = mcp_json_call(&e, "graph_traverse", json!({"start": {"external_symbol": CK_O2}, "direction": "in", "edge_types": ["calls"]}));
        assert!(tr.get("error").is_none(), "{tr}");
        let trp = payload_of(&tr);
        assert!(trp["edges"].as_array().unwrap().iter().any(|ed| ed["dst"] == o2["symbol"]["id"] && ed["resolved_by"] == "compiler" && ed["confidence"] == 1.0), "{trp}");
        let trt = mcp_text_call(&e, "graph_traverse", json!({"start": {"compiler": CK_O2}, "direction": "in", "edge_types": ["calls"]}));
        assert!(trt["result"]["content"][0]["text"].as_str().unwrap().contains("compiler precision"));

        // Other exact-target selector surfaces: context_for_symbol and affected_tests/impact targets.
        let cctx = payload_of(&mcp_json_call(&e, "context_for_symbol", json!({"compiler": CK_O2})));
        assert_eq!(cctx["status"], "resolved", "{cctx}");
        assert_eq!(cctx["symbol"]["id"], o2["symbol"]["id"]);
        let aff = mcp_json_call(&e, "affected_tests", json!({"targets": [{"external_symbol": CK_O2}], "include_package_fallback": false}));
        assert!(aff.get("error").is_none(), "{aff}");
        let affp = payload_of(&aff);
        assert_eq!(affp["roots"].as_array().unwrap().len(), 1, "{affp}");
        assert_eq!(affp["roots"][0]["id"], o2["symbol"]["id"]);
        let imp = mcp_json_call(&e, "impact_of_symbol", json!({"targets": [{"compiler": CK_O2}]}));
        assert!(imp.get("error").is_none(), "{imp}");

        // read_span stays id/ref-only: compiler input is not treated as a handle.
        let sp = mcp_json_call(&e, "read_span", json!({"compiler": CK_O2}));
        assert_eq!(sp["error"]["code"], -32602, "{sp}");
    }

    #[test]
    fn mcp_compiler_cross_repo_scope_ambiguity_and_external_no_fallback() {
        let (_t, e) = compiler_fixture();
        let b = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"compiler": CK_BETA})));
        assert_eq!(b["resolved"], true);
        assert_eq!(b["symbol"]["repo"], "beta");

        // Repo filter narrows compiler match without falling back to another repo.
        let b_wrong_repo = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"compiler": CK_BETA, "repo": "alpha"})));
        assert_eq!(b_wrong_repo["resolved"], false);
        assert_eq!(b_wrong_repo["fallback_used"], false);

        // Cross-repo incoming ref from alpha caller to beta target found only with scope=all.
        let cross_all = payload_of(&mcp_json_call(&e, "find_references", json!({"compiler": CK_BETA, "scope": "all"})));
        assert_eq!(cross_all["resolved"], true);
        assert!(cross_all["references"].as_array().unwrap().iter().any(|r| r["repo"] == "alpha" && r["path"] == "src/caller.rs" && r["line"] == 5 && r["resolved_by"] == "compiler" && r["confidence"] == 1.0), "{cross_all:#}");

        let cross_repo = payload_of(&mcp_json_call(&e, "find_references", json!({"compiler": CK_BETA})));
        assert!(cross_repo["references"].as_array().unwrap().iter().all(|r| r["repo"] == "beta"), "default repo scope excluded alpha caller: {cross_repo}");

        // Duplicate compiler key on two distinct files is ambiguous (never guessed).
        let dup = payload_of(&mcp_json_call(&e, "resolve_symbol", json!({"compiler": CK_DUP})));
        assert_eq!(dup["resolved"], false);
        assert_eq!(dup["ambiguous"], true, "{dup}");
        assert_eq!(dup["candidates"].as_array().unwrap().len(), 2);
        let dup_ref = payload_of(&mcp_json_call(&e, "find_references", json!({"compiler": CK_DUP})));
        assert_eq!(dup_ref["resolved"], false);
        assert_eq!(dup_ref["references"], json!([]));

        // External compiler key: ref 2 points to CK_EXT and carries stale/dynamic
        // target_local decoy, but external selector itself is unresolved with no
        // candidates and no fallback; incoming refs to it are empty.
        for args in [json!({"compiler": CK_EXT}), json!({"external_symbol": CK_EXT})] {
            let ext = payload_of(&mcp_json_call(&e, "resolve_symbol", args));
            assert_eq!(ext["resolved"], false, "{ext}");
            assert_eq!(ext["ambiguous"], false);
            assert_eq!(ext["fallback_used"], false);
            assert_eq!(ext["candidates"], json!([]), "no name fallback candidates for external key: {ext}");
        }
        let ext_refs = payload_of(&mcp_json_call(&e, "find_references", json!({"compiler": CK_EXT})));
        assert_eq!(ext_refs["resolved"], false);
        assert_eq!(ext_refs["total"], 0);
        assert_eq!(ext_refs["references"], json!([]));
        assert_eq!(ext_refs["fallback_used"], false);
        let ext_text = mcp_text_call(&e, "find_references", json!({"compiler": CK_EXT}));
        assert!(ext_text["result"]["content"][0]["text"].as_str().unwrap().contains("target symbol not found"));

        // Outgoing calls from caller reach compiler targets via compiler key, never
        // the local same-name external decoy node.
        let decoy_id = e.graph_resolve(&indexio_query::GraphSelector::by_symbol("externalThing".to_string()).in_repo("alpha"), None, 10).symbol.unwrap().id;
        let t_out = payload_of(&mcp_json_call(&e, "graph_traverse", json!({
            "start": "alpha:src/caller.rs:1-30", "direction": "out", "edge_types": ["calls"], "scope": "all", "depth": 1,
        })));
        let edges = t_out["edges"].as_array().unwrap();
        assert!(edges.iter().all(|ed| ed["dst"] != decoy_id), "external compiler ref fell back to local decoy: {t_out:#}");
        assert!(edges.iter().any(|ed| ed["dst"] == b["symbol"]["id"] && ed["resolved_by"] == "compiler" && ed["confidence"] == 1.0), "cross-repo compiler edge present: {t_out:#}");
        let o2_id = e.graph_resolve(&indexio_query::GraphSelector::by_compiler(CK_O2.to_string()), None, 10).symbol.unwrap().id;
        assert!(edges.iter().any(|ed| ed["dst"].as_str() == Some(o2_id.as_str()) && ed["resolved_by"] == "compiler" && ed["confidence"] == 1.0), "overload 2 compiler edge present");
    }

    #[test]
    fn mcp_compiler_e2e_mixed_selectors_rejected_with_32602() {
        let (_t, e) = compiler_fixture();
        for (tool, args) in [
            ("resolve_symbol", json!({"id": "s123", "compiler": CK_O1})),
            ("resolve_symbol", json!({"compiler": CK_O1, "symbol": "foo"})),
            ("find_references", json!({"external_symbol": CK_O1, "ref": "alpha:src/lib.rs:1-3"})),
            ("graph_traverse", json!({"start": {"compiler": CK_O1, "symbol": "foo"}})),
            ("resolve_symbol", json!({"compiler": CK_O1, "external_symbol": "other"})),
        ] {
            let r = mcp_json_call(&e, tool, args.clone());
            assert_eq!(r["error"]["code"], -32602, "{tool} {args} -> {r}");
        }
        // Top-level compiler fallback in graph_traverse_starts also resolves.
        let tr = mcp_json_call(&e, "graph_traverse", json!({"compiler": CK_O2, "direction": "in", "edge_types": ["calls"]}));
        assert!(tr.get("error").is_none(), "{tr}");
    }

    fn sg_e2e_write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, content).unwrap();
    }

    fn sg_e2e_fixture() -> (tempfile::TempDir, tempfile::TempDir) {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        sg_e2e_write(
            root.path(),
            "server.py",
            "import os\nfrom fastapi import FastAPI, Depends\napp = FastAPI()\n@app.get('/api/items/{item_id}')\ndef get_item(item_id: str, db=Depends(get_db)):\n    cursor.execute('SELECT id FROM items WHERE id = %s')\n    return {}\ndef get_db():\n    return None\ntoken = os.getenv('ITEM_API_TOKEN')\n",
        );
        sg_e2e_write(
            root.path(),
            "client.rs",
            "async fn c() { reqwest::get(\"https://api.example.com/api/items/42\").await.ok(); }\n",
        );
        sg_e2e_write(
            root.path(),
            "writer.java",
            "class W { void w() { jdbc.update(\"INSERT INTO items (id) VALUES (1)\"); } }\n",
        );
        sg_e2e_write(root.path(), "amb_a.py", "@app.get('/amb/{id}')\ndef a(): pass\n");
        sg_e2e_write(root.path(), "amb_b.py", "@app.get('/amb/{name}')\ndef b(): pass\n");
        sg_e2e_write(root.path(), "amb_client.py", "import requests\nrequests.get('https://api.example.com/amb/7')\n");
        sg_e2e_write(root.path(), "greeter.proto", "syntax = \"proto3\"; package demo; service Greeter { rpc Hello(Req) returns (Res); }\n");
        sg_e2e_write(root.path(), "rpc_client.py", "import pb_grpc\nstub = pb_grpc.GreeterStub(channel)\nstub.Hello(req)\n");
        sg_e2e_write(root.path(), "rpc_server.py", "def serve(s):\n    pb_grpc.add_GreeterServicer_to_server(impl, s)\n");
        sg_e2e_write(root.path(), "config.yml", "ITEM_API_TOKEN: supersecretvalue987\n");
        let cas = indexio_ingest::Cas::open(&data.path().join("cas")).unwrap();
        let report = indexio_ingest::index_dir(root.path(), "svc", data.path(), &cas).unwrap();
        assert!(report.docs_added >= 8, "{report:?}");
        (root, data)
    }

    fn sg_e2e_call(e: &Engine, mut args: Value, text: bool) -> Value {
        if text {
            args["format"] = json!("text");
            mcp_text_call(e, "service_graph", args)
        } else {
            args["format"] = json!("json");
            mcp_json_call(e, "service_graph", args)
        }
    }

    fn sg_e2e_payload(resp: Value) -> Value {
        assert!(resp.get("error").is_none(), "{resp}");
        payload_of(&resp)
    }

    fn sg_e2e_items<'a>(p: &'a Value) -> &'a [Value] {
        p["result"]["items"].as_array().map(Vec::as_slice).unwrap_or(&[])
    }

    fn sg_e2e_item_id(p: &Value, pred: impl Fn(&Value) -> bool) -> String {
        p["result"]["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| pred(&i["fact"]))
            .unwrap_or_else(|| panic!("no matching item in {p}"))["fact_id"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn mcp_service_graph_lookup_match_trace_and_secret_redaction() {
        let (_root, data) = sg_e2e_fixture();
        let e = Engine::open(data.path()).unwrap();

        // Raw stored service JSON slots carry no config secret value.
        {
            let set = e.shard_set();
            let mut service_slots = 0;
            for (si, id, _) in set.visible_iter() {
                if let Some(bytes) = set.service_json(si, id) {
                    service_slots += 1;
                    let text = String::from_utf8(bytes).unwrap();
                    assert!(!text.contains("supersecretvalue987"), "secret persisted in service slot");
                }
            }
            assert!(service_slots >= 5, "expected normal source docs to carry service JSON");
        }

        let routes = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_routes", "path": "/api/items/{}"}), false));
        assert_eq!(sg_e2e_items(&routes).len(), 1, "{routes}");
        assert_eq!(routes["meta"]["precision"], "heuristic");
        assert_eq!(routes["meta"]["heuristic"], true);
        assert_eq!(routes["result"]["view"]["acl_generation"], 1);

        let text = sg_e2e_call(&e, json!({"op": "lookup_routes", "path": "/api/items/{}"}), true)["result"]["content"][0]["text"].as_str().unwrap().to_string();
        assert!(text.contains("service_graph op=lookup_routes prec=heuristic"), "{text}");
        assert!(!text.contains("supersecretvalue987"));

        let rpc = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_rpc", "service": "Greeter"}), false));
        assert!(!sg_e2e_items(&rpc).is_empty(), "{rpc}");
        let di = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_di", "key": "get_db"}), false));
        assert!(sg_e2e_items(&di).len() >= 2, "provider and consumer expected: {di}");
        let cfg = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_config", "env_key": "ITEM_API_TOKEN"}), false));
        assert!(sg_e2e_items(&cfg).len() >= 2, "{cfg}");
        for item in sg_e2e_items(&cfg) {
            assert!(item["fact"]["value"].is_null(), "config value returned: {item}");
        }
        let cfg_text = sg_e2e_call(&e, json!({"op": "lookup_config", "env_key": "ITEM_API_TOKEN"}), true)["result"]["content"][0]["text"].as_str().unwrap().to_string();
        assert!(!cfg_text.contains("supersecretvalue987"), "{cfg_text}");

        let sql = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_sql", "table": "items"}), false));
        assert!(sg_e2e_items(&sql).len() >= 2, "{sql}");

        let http_client_id = sg_e2e_item_id(
            &sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_routes", "direction": "client", "path": "/api/items/42"}), false)),
            |_| true,
        );
        let matched = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "match_fact", "fact_id": http_client_id}), false));
        assert_eq!(matched["result"]["status"], "unique", "{matched}");
        assert_eq!(matched["result"]["precision"], "heuristic");
        assert_eq!(matched["meta"]["ambiguous"], false);

        let target_match = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "match_targets", "kind": "http", "method": "GET", "path": "/api/items/42"}), false));
        assert_eq!(target_match["result"]["status"], "unique", "{target_match}");

        let amb_client_id = sg_e2e_item_id(
            &sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_routes", "direction": "client", "path": "/amb/7"}), false)),
            |_| true,
        );
        let amb = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "match_fact", "fact_id": amb_client_id}), false));
        assert_eq!(amb["result"]["status"], "ambiguous", "{amb}");
        assert_eq!(amb["meta"]["ambiguous"], true);
        assert!(amb["result"]["compatible_count"].as_u64().unwrap() >= 2);
        let amb_text = sg_e2e_call(&e, json!({"op": "match_targets", "kind": "http", "method": "GET", "path": "/amb/7"}), true)["result"]["content"][0]["text"].as_str().unwrap().to_string();
        assert!(amb_text.contains("ambiguous=true") && amb_text.contains("status=ambiguous"), "{amb_text}");

        // Cross-language SQL trace: Python reader -> Java writer.
        let reader_id = sg_e2e_item_id(
            &sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_sql", "direction": "reader", "table": "items"}), false)),
            |_| true,
        );
        let trace = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "trace", "fact_ids": [reader_id]}), false));
        assert!(trace["result"]["edges"].as_array().unwrap().iter().any(|edge| edge["kind"] == "sql_reader_to_writer"), "{trace}");
        assert_eq!(trace["result"]["precision"], "heuristic");
        let trace_text = sg_e2e_call(&e, json!({"op": "trace", "fact_ids": [reader_id]}), true)["result"]["content"][0]["text"].as_str().unwrap().to_string();
        assert!(trace_text.contains("sql_reader_to_writer"), "{trace_text}");

        // Cross-language RPC trace: Python stub -> Python service server, with proto definition available.
        let rpc_client_id = sg_e2e_item_id(
            &sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_rpc", "direction": "client", "method": "Hello"}), false)),
            |f| f["service"] == "Greeter",
        );
        let rpc_trace = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "trace", "fact_ids": [rpc_client_id], "max_depth": 4}), false));
        assert!(rpc_trace["result"]["edges"].as_array().unwrap().iter().any(|edge| edge["kind"] == "rpc_client_to_service"), "{rpc_trace}");

        // Config consumer -> producer trace preserves matching and hides values.
        let cfg_consumer_id = sg_e2e_item_id(
            &sg_e2e_payload(sg_e2e_call(&e, json!({"op": "lookup_config", "direction": "consumer", "env_key": "ITEM_API_TOKEN"}), false)),
            |_| true,
        );
        let cfg_trace = sg_e2e_payload(sg_e2e_call(&e, json!({"op": "trace", "fact_ids": [cfg_consumer_id]}), false));
        assert!(cfg_trace["result"]["edges"].as_array().unwrap().iter().any(|edge| edge["kind"] == "config_consumer_to_producer"), "{cfg_trace}");
        assert!(!serde_json::to_string(&cfg_trace).unwrap().contains("supersecretvalue987"));

        // `indexio tool` path (call_once) is nonsemantic and works without model loading.
        let shell_out = call_once(data.path(), "service_graph", &json!({"op": "lookup_routes", "path": "/api/items/{}"}), None).unwrap();
        assert!(shell_out.contains("service_graph"), "{shell_out}");
    }

    #[test]
    fn mcp_service_graph_corrupt_doc_issues_and_validation_bounds() {
        let (_root, data) = sg_e2e_fixture();
        {
            let mut writer = ShardWriter::new(&data.path().join("shards")).unwrap();
            let bytes = b"cursor.execute('SELECT id FROM corrupt_only')\n";
            let meta = DocMeta {
                blob: BlobId::from_content(bytes),
                repo_id: 0,
                path: "corrupt_doc.py".into(),
                lang: Lang::Python,
                raw_len: bytes.len() as u32,
            };
            writer
                .add_doc_with_options(
                    &meta,
                    bytes,
                    &ExtractedArtifact::default(),
                    &indexio_index::DocWriteOptions {
                        has_graph: Some(false),
                        service_json: Some(b"{corrupt-json".to_vec()),
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.finish(&["svc".to_string()]).unwrap();
        }
        let server = McpServer::with_format(
            Engine::open(data.path()).unwrap(),
            Arc::new(hash_emb()),
            Arc::new(rr()),
            OutputFormat::Json,
        );
        let run = |args: Value| {
            let line = tool_line(5, "service_graph", args);
            parse_resp(&server.handle(&line).unwrap())
        };
        let p = payload_of(&run(json!({"op": "lookup_routes", "format": "json"})));
        assert_eq!(p["meta"]["load"]["rejected_service_docs"], 1, "{p}");
        assert_eq!(p["meta"]["load"]["corrupt_or_stale_docs"], 1);
        assert_eq!(p["meta"]["issues"].as_array().unwrap().len(), 1);
        assert_eq!(p["meta"]["issues"][0]["kind"], "invalid_json_or_checksum");
        let text = run(json!({"op": "lookup_routes", "format": "text"}))["result"]["content"][0]["text"].as_str().unwrap().to_string();
        assert!(text.contains("service_doc issues") && text.contains("invalid_json_or_checksum"), "{text}");
        // Corrupt doc's source still has normal SQL literal extraction? Only pre-existing slots are read; rejected doc contributes zero facts.
        assert_eq!(p["meta"]["load"]["rejected_service_docs"].as_u64().unwrap(), p["meta"]["issues"].as_array().unwrap().len() as u64);

        let e = Engine::open(data.path()).unwrap();
        let bad_cases = [
            json!({"op": "bogus"}),
            json!({"op": "lookup_routes", "limit": 0}),
            json!({"op": "lookup_routes", "limit": "many"}),
            json!({"op": "match_fact", "fact_id": "sg_missing"}),
            json!({"op": "trace", "fact_ids": (0..100).map(|i| format!("sg_{i:016x}")).collect::<Vec<_>>()}),
            json!({"op": "match_targets", "kind": "bogus"}),
        ];
        for bad in bad_cases {
            let r = sg_e2e_call(&e, bad.clone(), false);
            assert_eq!(r["error"]["code"], -32602, "expected -32602 for {bad}: {r}");
        }

        // Pagination cursor bound to filter set and persistent Engine view.
        let p1 = payload_of(&run(json!({"op": "lookup_routes", "limit": 1, "format": "json"})));
        assert_eq!(p1["result"]["has_more"], true);
        let cursor = p1["result"]["next_cursor"].as_str().unwrap().to_string();
        let bad_cursor = run(json!({"op": "lookup_routes", "limit": 1, "cursor": cursor, "path_contains": "different"}));
        assert_eq!(bad_cursor["error"]["code"], -32602, "{bad_cursor}");
        let p2 = payload_of(&run(json!({"op": "lookup_routes", "limit": 1, "cursor": cursor, "format": "json"})));
        assert_eq!(p2["result"]["offset"], 1);
    }

    #[test]
    fn mcp_service_graph_refresh_edit_delete_compaction_and_gate() {
        let (root, data) = sg_e2e_fixture();
        let server = McpServer::with_format(
            Engine::open(data.path()).unwrap(),
            Arc::new(hash_emb()),
            Arc::new(rr()),
            OutputFormat::Json,
        );
        let call_server = |name: &str, args: Value| -> Value {
            let line = tool_line(77, name, args);
            let out = server.handle(&line).unwrap();
            parse_resp(&out)
        };
        let old_view = server.engine.read().unwrap().service_graph_view().unwrap();
        let before = sg_e2e_payload(call_server("service_graph", json!({"op": "lookup_routes", "path": "/amb/{}"})));
        assert_eq!(sg_e2e_items(&before).len(), 2);

        // Edit server route and delete one ambiguous route, then run real MCP refresh_index.
        sg_e2e_write(
            root.path(),
            "server.py",
            "@app.get('/api/items-v2/{item_id}')\ndef get_item(item_id: str): pass\n",
        );
        std::fs::remove_file(root.path().join("amb_b.py")).unwrap();
        let refreshed = call_server("refresh_index", json!({"repo": "svc", "embed": false, "worktree": false}));
        assert!(refreshed.get("error").is_none(), "{refreshed}");

        let new_view = server.engine.read().unwrap().service_graph_view().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&old_view, &new_view), "refresh must get fresh service graph view");
        assert_eq!(sg_e2e_items(&sg_e2e_payload(call_server("service_graph", json!({"op": "lookup_routes", "path": "/api/items/{}"})))).len(), 0);
        assert_eq!(sg_e2e_items(&sg_e2e_payload(call_server("service_graph", json!({"op": "lookup_routes", "path": "/api/items-v2/{}"})))).len(), 1);
        assert_eq!(sg_e2e_items(&sg_e2e_payload(call_server("service_graph", json!({"op": "lookup_routes", "file_prefix": "amb_b.py"})))).len(), 0);

        // Old immutable view is unchanged; ambiguity resolved by data change, not guessing.
        assert_eq!(old_view.lookup_routes(&indexio_service_graph::RouteLookupQuery { path: Some("/api/items/{}".into()), ..Default::default() }).unwrap().items.len(), 1);
        let amb_client = sg_e2e_item_id(
            &sg_e2e_payload(call_server("service_graph", json!({"op": "lookup_routes", "direction": "client", "path": "/amb/7"}))),
            |_| true,
        );
        let now_unique = sg_e2e_payload(call_server("service_graph", json!({"op": "match_fact", "fact_id": amb_client})));
        assert_eq!(now_unique["result"]["status"], "unique", "{now_unique}");

        // Generate another delta shard then compact the non-layered shard dir.
        sg_e2e_write(root.path(), "server.py", "@app.get('/api/items-v3/{item_id}')\ndef get_item(item_id: str): pass\n");
        let cas = indexio_ingest::Cas::open(&data.path().join("cas")).unwrap();
        indexio_ingest::reindex_repo("svc", data.path(), &cas).unwrap();
        drop(server);
        {
            let mut set = indexio_index::ShardSet::open_dir(&data.path().join("shards")).unwrap();
            set.merge(&data.path().join("shards"), 1).unwrap();
        }
        let e2 = Engine::open(data.path()).unwrap();
        assert_eq!(e2.shard_set().shards().len(), 1, "compaction left one shard");
        let compacted = sg_e2e_payload(sg_e2e_call(&e2, json!({"op": "lookup_routes", "path": "/api/items-v3/{}"}), false));
        assert_eq!(sg_e2e_items(&compacted).len(), 1, "{compacted}");
        assert_eq!(sg_e2e_items(&sg_e2e_payload(sg_e2e_call(&e2, json!({"op": "lookup_routes", "file_prefix": "amb_b.py"}), false))).len(), 0);
        let set = e2.shard_set();
        for (si, id, _) in set.visible_iter() {
            if let Some(bytes) = set.service_json(si, id) {
                assert!(!String::from_utf8(bytes).unwrap().contains("supersecretvalue987"));
            }
        }

        // Read gate and nonsemantic classification under concurrent load.
        let (_r2, data2) = sg_e2e_fixture();
        let probe = std::sync::Arc::new(GateProbe::new());
        let gate_server = probe.clone().into_server(Engine::open(data2.path()).unwrap(), 4);
        let gate_server = &gate_server;
        probe.st.lock().unwrap().hold_reads = true;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for i in 0..4 {
                let line = tool_line(i + 1, "service_graph", json!({"op": "lookup_routes", "mode": "semantic", "limit": 5}));
                handles.push(scope.spawn(move || gate_server.handle(&line)));
            }
            assert!(probe.wait_until("4 service_graph reads in gate", |s| s.reads == 4));
            assert_eq!(probe.st.lock().unwrap().writes, 0, "service_graph takes read permits even with mode=semantic");
            let refresh = scope.spawn(|| gate_server.handle(&tool_line(99, "refresh_index", json!({"embed": false}))));
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(probe.st.lock().unwrap().writes, 0, "refresh blocked while service_graph reads run");
            {
                probe.st.lock().unwrap().hold_reads = false;
                probe.cv.notify_all();
            }
            for h in handles {
                let out = parse_resp(&h.join().unwrap().unwrap());
                assert!(out.get("error").is_none(), "{out}");
            }
            assert!(parse_resp(&refresh.join().unwrap().unwrap()).get("error").is_none());
        });
        let st = probe.st.lock().unwrap();
        assert_eq!(st.violations, 0, "gate overlap violation");
        assert_eq!(st.max_reads, 4);
    }

    fn sg_e2e_git(dir: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("HOME", dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[test]
    fn mcp_service_graph_remote_acl_overlay_and_concurrency() {
        let origin = tempfile::tempdir().unwrap();
        sg_e2e_git(origin.path(), &["init", "-q"]);
        sg_e2e_git(origin.path(), &["config", "user.email", "t@example.com"]);
        sg_e2e_git(origin.path(), &["config", "user.name", "t"]);
        sg_e2e_git(origin.path(), &["config", "commit.gpgsign", "false"]);
        sg_e2e_write(origin.path(), "repo.py", "@app.get('/team/base')\ndef a(): pass\n");
        sg_e2e_write(origin.path(), "gone.py", "@app.get('/team/gone')\ndef g(): pass\n");
        sg_e2e_git(origin.path(), &["add", "-A"]);
        sg_e2e_git(origin.path(), &["commit", "-q", "-m", "base"]);
        let base_commit = sg_e2e_git(origin.path(), &["rev-parse", "HEAD"]);

        let data = tempfile::tempdir().unwrap();
        let cas = indexio_ingest::Cas::open(&data.path().join("cas")).unwrap();
        indexio_ingest::index_repo(origin.path(), "team", data.path(), &cas).unwrap();
        let private_root = tempfile::tempdir().unwrap();
        sg_e2e_write(private_root.path(), "secret_service_path.py", "@app.get('/private-secret-route')\ndef s(): pass\n");
        indexio_ingest::index_dir(private_root.path(), "private", data.path(), &cas).unwrap();

        let dev = data.path().join("dev");
        sg_e2e_git(data.path(), &["clone", "-q", origin.path().to_str().unwrap(), dev.to_str().unwrap()]);
        sg_e2e_write(&dev, "repo.py", "@app.get('/team/alice-overlay')\ndef a(): pass\n");
        std::fs::remove_file(dev.join("gone.py")).unwrap();
        let ix = dev.join(".git/sg-test-index");
        for args in [vec!["read-tree", &base_commit], vec!["add", "-A"]] {
            let out = std::process::Command::new("git").arg("-C").arg(&dev).args(args).env("GIT_INDEX_FILE", &ix).output().unwrap();
            assert!(out.status.success());
        }
        let patch = std::process::Command::new("git").arg("-C").arg(&dev).args(["diff", "--cached", "--binary", &base_commit]).env("GIT_INDEX_FILE", &ix).output().unwrap();
        indexio_ingest::team::apply_worktree_patch(data.path(), &cas, "team", "alice", &base_commit, &patch.stdout).unwrap();
        let layer = indexio_ingest::team::user_layer(data.path(), "alice");
        let upper: Vec<std::path::PathBuf> = layer.shards_dir.into_iter().collect();
        let base_engine = Engine::open(data.path()).unwrap();
        let view = Engine::open_over(
            &base_engine,
            &upper,
            indexio_index::Visibility {
                hidden: layer.hidden.clone(),
                allow: Some(Arc::new(|repo| repo != "private")),
            },
        )
        .unwrap();
        let current = Some("team");
        let patch_fn = |_repo: &str| -> Option<String> { None };
        let ctx = RemoteCtx { current, base: &base_engine, patch: &patch_fn };
        let emb = hash_emb();
        let rr_ = rr();
        let call_remote = |args: Value| -> Value {
            handle_remote(&view, &emb, &rr_, &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "service_graph", "arguments": args}}), &ctx).unwrap()
        };

        let list = handle_remote(&view, &emb, &rr_, &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}), &ctx).unwrap();
        assert!(list["result"]["tools"].as_array().unwrap().iter().any(|t| t["name"] == "service_graph"));

        let remote_routes = call_remote(json!({"op": "lookup_routes", "limit": 200, "format": "json"}));
        assert!(remote_routes.get("error").is_none(), "{remote_routes}");
        let p = payload_of(&remote_routes);
        let paths: Vec<&str> = sg_e2e_items(&p).iter().map(|i| i["fact"]["path"].as_str().unwrap()).collect();
        assert!(paths.contains(&"/team/alice-overlay"), "{paths:?}");
        assert!(!paths.contains(&"/team/base") && !paths.contains(&"/team/gone") && !paths.contains(&"/private-secret-route"), "{paths:?}");
        assert!(sg_e2e_items(&p).iter().all(|i| i["fact"]["meta"]["location"]["repo"] != "private"));
        let raw = serde_json::to_string(&p).unwrap();
        assert!(!raw.contains("secret_service_path.py"), "hidden path leaked in metadata: {raw}");

        let explicit_private = payload_of(&call_remote(json!({"op": "lookup_routes", "repo": "private", "format": "json"})));
        assert_eq!(sg_e2e_items(&explicit_private).len(), 0);

        // Different ACL principal gets a distinct per-Engine graph and base route.
        let bob = Engine::open_over(
            &base_engine,
            &[],
            indexio_index::Visibility {
                hidden: Default::default(),
                allow: Some(Arc::new(|repo| repo == "team")),
            },
        )
        .unwrap();
        let bob_view = bob.service_graph_view().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&bob_view, &view.service_graph_view().unwrap()));
        assert_eq!(bob_view.lookup_routes(&indexio_service_graph::RouteLookupQuery { path: Some("/team/base".into()), ..Default::default() }).unwrap().items.len(), 1);

        // Concurrent callers share one immutable cached graph view safely.
        let shared_view = Arc::new(view);
        let handles: Vec<_> = std::thread::scope(|scope| {
            (0..8)
                .map(|i| {
                    let sv = shared_view.clone();
                    let base_ref = ctx.base;
                    let patch_ref = ctx.patch;
                    scope.spawn(move || {
                        let thread_ctx = RemoteCtx { current, base: base_ref, patch: patch_ref };
                        let req = json!({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "service_graph", "arguments": {"op": "match_targets", "kind": "http", "method": "GET", "path": "/team/alice-overlay", "format": "json"}}});
                        let out = handle_remote(&sv, &hash_emb(), &rr(), &req, &thread_ctx).unwrap();
                        let p = payload_of(&out);
                        assert_eq!(p["result"]["status"], "unique", "{p}");
                        sv.service_graph_view().unwrap()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        assert!(handles.iter().all(|v| std::sync::Arc::ptr_eq(v, &handles[0])));
    }

    // ------------------------------------------------------------------
    // Reload serialization and budget ceilings regressions
    // ------------------------------------------------------------------

    fn reload_fixture() -> (tempfile::TempDir, std::path::PathBuf, Engine) {
        let tmp = tempfile::tempdir().unwrap();
        let shards = tmp.path().join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        write_shard(&shards, &[("src/a.rs", "fn token_v1_marker() {}\n", vec![], vec![])], &["alpha".to_string()]);
        let e = Engine::open(tmp.path()).unwrap();
        (tmp, shards, e)
    }

    fn add_shard_doc(shards: &Path, path: &str, src: &str) {
        write_shard(shards, &[(path, src, vec![], vec![])], &["alpha".to_string()]);
    }

    #[test]
    fn mcp_reload_serializes_check_open_swap_no_stale_second_read() {
        use std::sync::atomic::Ordering;
        use std::sync::{Condvar, Mutex};
        let (tmp, shards, e0) = reload_fixture();
        let stamp_s0 = shards_stamp(&shards);
        add_shard_doc(&shards, "src/b.rs", "fn token_v2_marker_new() {}\n");

        // Synchronize with a condvar barrier hook (zero sleep needed for sync).
        let hook_state = Arc::new((Mutex::new((0usize, false, false)), Condvar::new()));
        // tuple = (open_entries, first_reached, release_first)
        let hook = {
            let hs = Arc::clone(&hook_state);
            Arc::new(move || -> Result<(), String> {
                let (lock, cv) = &*hs;
                let mut g = lock.lock().unwrap();
                g.0 += 1;
                if g.0 == 1 {
                    g.1 = true;
                    cv.notify_all();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !g.2 && Instant::now() < deadline {
                        g = cv.wait_timeout(g, Duration::from_millis(20)).unwrap().0;
                    }
                }
                Ok(())
            })
        };
        let server = McpServer::with_format(e0, Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Json)
            .with_reload_open_hook(hook);
        *server.shards_seen.lock().unwrap() = stamp_s0;
        let server = &server;

        std::thread::scope(|scope| {
            let r1 = scope.spawn(|| {
                server.reload_if_needed();
                server.engine.read().unwrap().file_content("alpha", "src/b.rs")
            });
            {
                let (lock, cv) = &*hook_state;
                let mut g = lock.lock().unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                while !g.1 && Instant::now() < deadline {
                    g = cv.wait_timeout(g, Duration::from_millis(10)).unwrap().0;
                }
                assert!(g.1, "first reload open reached hook while holding reload_lock");
            }

            let r2 = scope.spawn(|| {
                server.reload_if_needed();
                server.engine.read().unwrap().file_content("alpha", "src/b.rs")
            });
            // While T1's open is blocked inside reload_lock, T2 must NOT finish
            // reload+read (it cannot answer from the old engine).
            std::thread::sleep(Duration::from_millis(80));
            assert!(!r2.is_finished(), "second reader must wait behind in-flight reload");
            assert!(!r1.is_finished(), "first reload still blocked in open hook");

            // Advance disk further while R1 is mid-open: pre-open stamp must stay
            // conservative so the next reload catches the newer state.
            add_shard_doc(&shards, "src/c.rs", "fn token_v3_during_open() {}\n");

            {
                let mut g = hook_state.0.lock().unwrap();
                g.2 = true;
            }
            hook_state.1.notify_all();

            let got1 = r1.join().unwrap();
            let got2 = r2.join().unwrap();
            assert!(got1.is_some(), "first reader saw new b.rs content");
            assert!(got2.is_some(), "second reader did NOT read stale state after waiting on reload_lock");
            assert_eq!(hook_state.0.lock().unwrap().0, 2, "R2 reloaded the state that landed mid-R1-open");

            // Settled now: a further reload is a no-op and stamps match disk.
            server.reload_if_needed();
            assert_eq!(hook_state.0.lock().unwrap().0, 2, "no further open once caught up");
            assert_eq!(*server.shards_seen.lock().unwrap(), shards_stamp(&shards), "shards_seen matches adopted disk state");
            assert!(server.engine.read().unwrap().file_content("alpha", "src/c.rs").is_some(), "c.rs present after catch-up");
            assert!(!server.reload_needed.load(Ordering::Acquire));
        });
        let _ = tmp;
    }

    #[test]
    fn mcp_reload_open_failure_keeps_seen_and_flag_retries_next_reader() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (_tmp, shards, e0) = reload_fixture();
        let stamp_s0 = shards_stamp(&shards);
        add_shard_doc(&shards, "src/b.rs", "fn token_v2_marker_new() {}\n");

        // Sequential: first reload fails open -> shards_seen NOT advanced, flag restored.
        let tries = Arc::new(AtomicUsize::new(0));
        let hook = {
            let tries = Arc::clone(&tries);
            Arc::new(move || -> Result<(), String> {
                if tries.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err("injected reload open failure".to_string())
                } else {
                    Ok(())
                }
            })
        };
        let s1 = McpServer::with_format(e0, Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Json)
            .with_reload_open_hook(hook);
        *s1.shards_seen.lock().unwrap() = stamp_s0;
        s1.reload_if_needed();
        assert_eq!(tries.load(Ordering::SeqCst), 1);
        assert_eq!(*s1.shards_seen.lock().unwrap(), stamp_s0, "failed open must not publish new shards_seen");
        assert!(s1.reload_needed.load(Ordering::Acquire), "failed open must restore reload_needed");
        assert!(s1.engine.read().unwrap().file_content("alpha", "src/b.rs").is_none(), "failed open leaves live engine untouched");

        // Next read via full MCP call retries and succeeds.
        let out = s1.handle(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_span","arguments":{"repo":"alpha","path":"src/b.rs","start":1,"end":2}}}"#).unwrap();
        let v: Value = parse_resp(&out);
        assert!(v["result"]["content"][0]["text"].as_str().unwrap_or("").contains("token_v2_marker_new"), "{v}");
        assert_eq!(tries.load(Ordering::SeqCst), 2, "exactly one retry after failure");
        assert_eq!(*s1.shards_seen.lock().unwrap(), shards_stamp(&shards));

        // Concurrent: one failing open + one retry across two racing readers -> exactly
        // one failed attempt and one successful open; retry reader always gets new doc.
        let (_tmp2, shards2, e2) = reload_fixture();
        let st_s0_b = shards_stamp(&shards2);
        add_shard_doc(&shards2, "src/b.rs", "fn token_v2_marker_new() {}\n");
        let calls = Arc::new(AtomicUsize::new(0));
        let hook2 = {
            let calls = Arc::clone(&calls);
            Arc::new(move || -> Result<(), String> {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    std::thread::sleep(Duration::from_millis(20));
                    Err("injected first open failure".to_string())
                } else {
                    Ok(())
                }
            })
        };
        let s2 = McpServer::with_format(e2, Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Json)
            .with_reload_open_hook(hook2);
        *s2.shards_seen.lock().unwrap() = st_s0_b;
        let s2 = &s2;
        std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                s2.reload_if_needed();
                s2.engine.read().unwrap().file_content("alpha", "src/b.rs")
            });
            let b = scope.spawn(|| {
                s2.reload_if_needed();
                s2.engine.read().unwrap().file_content("alpha", "src/b.rs")
            });
            let ra = a.join().unwrap();
            let rb = b.join().unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 2, "one failed open + exactly one retry open");
            assert!(ra.is_some() || rb.is_some(), "the reader that retried must observe fresh data");
        });
        assert_eq!(*s2.shards_seen.lock().unwrap(), shards_stamp(&shards2));

        // Coordinated swap helper used by auto_refresh also publishes stamp on success.
        s2.reload_swap_and_mark_seen(&shards2.parent().unwrap().to_path_buf()).unwrap();
        assert_eq!(*s2.shards_seen.lock().unwrap(), shards_stamp(&shards2));
        assert!(!s2.reload_needed.load(Ordering::Acquire));
    }

    #[test]
    fn mcp_reload_prepared_ordering_never_replaces_newer_state() {
        use std::sync::atomic::AtomicUsize;
        let (tmp, shards, e_s0) = reload_fixture();
        let stamp_s0 = shards_stamp(&shards);
        add_shard_doc(&shards, "src/b.rs", "fn token_v2_marker_new() {}\n");
        let stamp_s1 = shards_stamp(&shards);
        assert_ne!(stamp_s0, stamp_s1);

        // A: older prepared engine (stamp S0) must NOT replace live state at S1,
        // even when reload_needed is set: fresh open at current state is used.
        let opens = Arc::new(AtomicUsize::new(0));
        let hook = {
            let opens = Arc::clone(&opens);
            Arc::new(move || -> Result<(), String> {
                opens.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };
        let s = McpServer::with_format(Engine::open(tmp.path()).unwrap(), Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Json)
            .with_reload_open_hook(hook);
        *s.shards_seen.lock().unwrap() = stamp_s1;
        s.reload_needed.store(true, Ordering::Release);
        *s.prepared.lock().unwrap() = Some((stamp_s0, e_s0));

        s.reload_if_needed();
        assert_eq!(opens.load(Ordering::SeqCst), 1, "mismatched older prepared skipped, fresh open used");
        assert_eq!(*s.shards_seen.lock().unwrap(), stamp_s1, "shards_seen never regressed to S0");
        assert!(s.engine.read().unwrap().file_content("alpha", "src/b.rs").is_some(), "live engine not regressed to old engine");
        assert!(!s.reload_needed.load(Ordering::Acquire));

        // B: prepared engine stamped at CURRENT shard stamp IS adopted with no reopen.
        let opens_b = Arc::new(AtomicUsize::new(0));
        let hook_b = {
            let opens_b = Arc::clone(&opens_b);
            Arc::new(move || -> Result<(), String> {
                opens_b.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };
        let s2 = McpServer::with_format(Engine::open(tmp.path()).unwrap(), Arc::new(hash_emb()), Arc::new(rr()), OutputFormat::Json)
            .with_reload_open_hook(hook_b);
        let engine_pre = Engine::open(tmp.path()).unwrap();
        // Leave engine_pre's own state clean; shard stamp matches disk.
        *s2.shards_seen.lock().unwrap() = stamp_s0; // live was at S0 -> reload needed
        *s2.prepared.lock().unwrap() = Some((stamp_s1, engine_pre));
        s2.reload_needed.store(true, Ordering::Release);
        s2.reload_if_needed();
        assert_eq!(opens_b.load(Ordering::SeqCst), 0, "matching prepared engine adopted without fresh Engine::open");
        assert!(s2.prepared.lock().unwrap().is_none(), "adopted prepared entry removed from slot");
        assert_eq!(*s2.shards_seen.lock().unwrap(), stamp_s1);
        assert!(s2.engine.read().unwrap().file_content("alpha", "src/b.rs").is_some());
        assert!(!s2.reload_needed.load(Ordering::Acquire));
    }

    #[test]
    fn mcp_traverse_and_impact_budget_ceilings() {
        // Parsing clamps huge budgets to hard ceilings and never wraps depth.
        let t = graph_traverse_options(&json!({
            "start": "foo", "depth": 500, "max_nodes": 10_000_000,
            "max_edges": 10_000_000, "max_fanout": 500_000, "limit": 500_000,
        }))
        .unwrap();
        assert_eq!(t.depth, GRAPH_TRAVERSE_MAX_DEPTH);
        assert_eq!(t.max_nodes, GRAPH_TRAVERSE_MAX_NODES);
        assert_eq!(t.max_edges, GRAPH_TRAVERSE_MAX_EDGES);
        assert_eq!(t.max_fanout, GRAPH_TRAVERSE_MAX_FANOUT);
        assert_eq!(t.limit, GRAPH_TRAVERSE_MAX_LIMIT);

        // Depth that would wrap u32 (2^32 + 1 -> 1 under `as u32`) is rejected.
        assert_eq!(graph_traverse_options(&json!({"start": "foo", "depth": 4_294_967_297u64})).unwrap_err().0, INVALID_PARAMS);
        assert_eq!(impact_opts(&json!({"depth": 4_294_967_297u64})).unwrap_err().0, INVALID_PARAMS);
        assert_eq!(impact_opts(&json!({"depth": u64::MAX})).unwrap_err().0, INVALID_PARAMS);
        assert_eq!(impact_opts(&json!({"depth": 0})).unwrap_err().0, INVALID_PARAMS);
        assert_eq!(graph_traverse_options(&json!({"start": "foo", "max_nodes": 0})).unwrap_err().0, INVALID_PARAMS);

        let io = impact_opts(&json!({"depth": 500, "max_sites": 10_000_000, "max_fanout": 500_000})).unwrap();
        assert_eq!(io.depth, IMPACT_MAX_DEPTH);
        assert_eq!(io.max_sites, IMPACT_MAX_SITES);
        assert_eq!(io.max_fanout, GRAPH_TRAVERSE_MAX_FANOUT);

        // Even a hand-constructed ImpactOptions bypassing impact_opts cannot
        // make exact impact traversal exceed graph ceilings via max_sites.
        let raw_iopts = indexio_query::ImpactOptions { depth: 9999, max_sites: 10_000_000, max_fanout: 500_000 };
        let topts = exact_impact_traverse_options(&json!({}), &raw_iopts).unwrap();
        assert_eq!(topts.depth, GRAPH_TRAVERSE_MAX_DEPTH);
        assert_eq!(topts.max_nodes, GRAPH_TRAVERSE_MAX_NODES);
        assert_eq!(topts.max_edges, GRAPH_TRAVERSE_MAX_EDGES);
        assert_eq!(topts.max_fanout, GRAPH_TRAVERSE_MAX_FANOUT);
        assert_eq!(topts.limit, GRAPH_TRAVERSE_MAX_LIMIT);

        // Schema advertises the ceilings and end-to-end calls succeed with huge budgets.
        let list = tools_list();
        let arr = list["tools"].as_array().unwrap();
        let gt = arr.iter().find(|t| t["name"] == "graph_traverse").unwrap();
        assert_eq!(gt["inputSchema"]["properties"]["depth"]["maximum"], u64::from(GRAPH_TRAVERSE_MAX_DEPTH));
        assert_eq!(gt["inputSchema"]["properties"]["max_nodes"]["maximum"], GRAPH_TRAVERSE_MAX_NODES);
        assert_eq!(gt["inputSchema"]["properties"]["max_edges"]["maximum"], GRAPH_TRAVERSE_MAX_EDGES);
        assert_eq!(gt["inputSchema"]["properties"]["max_fanout"]["maximum"], GRAPH_TRAVERSE_MAX_FANOUT);
        assert_eq!(gt["inputSchema"]["properties"]["limit"]["maximum"], GRAPH_TRAVERSE_MAX_LIMIT);
        let imp_s = arr.iter().find(|t| t["name"] == "impact_of_symbol").unwrap();
        assert_eq!(imp_s["inputSchema"]["properties"]["depth"]["maximum"], u64::from(IMPACT_MAX_DEPTH));
        assert_eq!(imp_s["inputSchema"]["properties"]["max_sites"]["maximum"], IMPACT_MAX_SITES);

        let (_t, e) = fixture_engine();
        let r = mcp_json_call(&e, "graph_traverse", json!({
            "start": "foo_bar_123", "depth": 500, "max_nodes": 10_000_000,
            "max_edges": 10_000_000, "max_fanout": 500_000, "limit": 500_000,
        }));
        assert!(r.get("error").is_none(), "huge budgets clamped not fatal: {r}");
        let r2 = mcp_json_call(&e, "impact_of_symbol", json!({"names": ["foo_bar_123"], "depth": 500, "max_sites": 10_000_000}));
        assert!(r2.get("error").is_none(), "{r2}");
        let real_id = e.graph_resolve(&indexio_query::GraphSelector::by_symbol("foo_bar_123".to_string()), None, 10).symbol.unwrap().id;
        let r3 = mcp_json_call(&e, "impact_of_symbol", json!({"symbol_ids": [real_id], "max_sites": 10_000_000, "depth": 500}));
        assert!(r3.get("error").is_none(), "exact impact with huge max_sites still valid: {r3}");

        assert_eq!(GRAPH_TRAVERSE_MAX_NODES, indexio_query::graph::MAX_TRAVERSE_NODES);
        assert_eq!(GRAPH_TRAVERSE_MAX_EDGES, indexio_query::graph::MAX_TRAVERSE_EDGES);
        assert!(GRAPH_TRAVERSE_MAX_DEPTH <= indexio_query::graph::MAX_TRAVERSE_DEPTH);
        assert!(GRAPH_TRAVERSE_MAX_FANOUT <= indexio_query::graph::MAX_TRAVERSE_FANOUT);
        assert!(GRAPH_TRAVERSE_MAX_LIMIT <= indexio_query::graph::MAX_TRAVERSE_LIMIT);
    }

    #[test]
    fn mcp_ticketed_gate_orders_admission_by_ticket_not_thread_entry() {
        use std::sync::{Condvar, Mutex};
        let gate = RequestGate::new(8);
        // Reserve in stream order: r0, r1 (reads before refresh), w2 (write), r3, r4 (reads after).
        let gate = &gate;
        let r0 = gate.reserve(false);
        let r1 = gate.reserve(false);
        let w2 = gate.reserve(true);
        let r3 = gate.reserve(false);
        let r4 = gate.reserve(false);

        struct St {
            log: Vec<&'static str>,
            release: [bool; 5],
            hold: [bool; 5],
        }
        let shared = Arc::new((Mutex::new(St { log: Vec::new(), release: [false; 5], hold: [false; 5] }), Condvar::new()));

        std::thread::scope(|scope| {
            for (i, label, res) in [
                (0usize, "r0", r0),
                (1, "r1", r1),
                (2, "w2", w2),
                (3, "r3", r3),
                (4, "r4", r4),
            ] {
                let shared = &shared;
                scope.spawn(move || {
                    let (m, cv) = &**shared;
                    let mut st = m.lock().unwrap();
                    let deadline = Instant::now() + Duration::from_secs(3);
                    while !st.release[i] && Instant::now() < deadline {
                        st = cv.wait_timeout(st, Duration::from_millis(10)).unwrap().0;
                    }
                    drop(st);
                    let _permit = res.enter();
                    {
                        let mut st = m.lock().unwrap();
                        st.log.push(label);
                        cv.notify_all();
                        let deadline = Instant::now() + Duration::from_secs(3);
                        while !st.hold[i] && Instant::now() < deadline {
                            st = cv.wait_timeout(st, Duration::from_millis(10)).unwrap().0;
                        }
                    }
                });
            }

            let log_has = |want: &str| -> bool { shared.0.lock().unwrap().log.iter().any(|x| *x == want) };
            let wait_log = |want: &str| -> bool {
                let (m, cv) = &*shared;
                let mut st = m.lock().unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                while !st.log.iter().any(|x| *x == want) && Instant::now() < deadline {
                    st = cv.wait_timeout(st, Duration::from_millis(10)).unwrap().0;
                }
                st.log.iter().any(|x| *x == want)
            };

            // Release LATER reads r3/r4 first, even before write w2's thread enters:
            // they must stay blocked because earlier write ticket w2 is pending.
            {
                let mut st = shared.0.lock().unwrap();
                st.release[3] = true;
                st.release[4] = true;
            }
            shared.1.notify_all();
            std::thread::sleep(Duration::from_millis(40));
            assert!(!log_has("r3") && !log_has("r4"), "later reads must not overtake earlier queued refresh: {:?}", shared.0.lock().unwrap().log);

            // Release earlier reads r0/r1: both run concurrently without waiting for w2.
            {
                let mut st = shared.0.lock().unwrap();
                st.release[0] = true;
                st.release[1] = true;
            }
            shared.1.notify_all();
            assert!(wait_log("r0") && wait_log("r1"), "earlier reads run without waiting on later write");

            // Release w2: still must not enter while earlier reads hold permits.
            {
                shared.0.lock().unwrap().release[2] = true;
            }
            shared.1.notify_all();
            std::thread::sleep(Duration::from_millis(30));
            assert!(!log_has("w2"), "write waits for earlier active reads");

            // Release earlier reads: write enters and blocks later reads r3/r4.
            {
                let mut st = shared.0.lock().unwrap();
                st.hold[0] = true;
                st.hold[1] = true;
            }
            shared.1.notify_all();
            assert!(wait_log("w2"), "write enters after earlier reads finish");
            std::thread::sleep(Duration::from_millis(30));
            assert!(!log_has("r3") && !log_has("r4"), "later reads blocked while write runs");

            // Release write -> both later reads enter and run concurrently.
            {
                shared.0.lock().unwrap().hold[2] = true;
            }
            shared.1.notify_all();
            assert!(wait_log("r3") && wait_log("r4"), "later reads proceed after refresh completes");
            {
                let mut st = shared.0.lock().unwrap();
                for h in st.hold.iter_mut() {
                    *h = true;
                }
            }
            shared.1.notify_all();
        });
    }

    #[test]
    fn mcp_escaped_refresh_names_classified_exactly_and_excluded() {
        use std::sync::Condvar;
        // Exact classification from parsed JSON (unicode escapes decoded).
        let esc_tool = concat!(r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"refresh"#, "\\", r#"u005findex","arguments":{}}}"#);
        assert!(is_refresh_call(&serde_json::from_str::<Value>(esc_tool).unwrap()));
        let esc_method = concat!(r#"{"jsonrpc":"2.0","id":12,"method":"tools"#, "\\", r#"u002fcall","params":{"name":"refresh_index"}}"#);
        assert!(is_refresh_call(&serde_json::from_str::<Value>(esc_method).unwrap()));
        // Mentioning "refresh_index" in query text is NOT a refresh write.
        let mention_only = r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"code_search","arguments":{"query":"refresh_index"}}}"#;
        assert!(!is_refresh_call(&serde_json::from_str::<Value>(mention_only).unwrap()));

        // Gate-level reservation window: write reserved on main BEFORE later
        // read threads even start, then delayed before enter -> no later read enters.
        let gate = RequestGate::new(8);
        let gate_ref = &gate;
        let w_res = gate_ref.reserve(true);
        let active = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let active_for_test = &active;
        let readers_entered = Arc::new(std::sync::Barrier::new(5));
        let readers_entered_for_test = &readers_entered;
        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                readers.push(scope.spawn(move || {
                    let p = gate_ref.reserve(false).enter();
                    let (m, cv) = &**active_for_test;
                    {
                        let mut st = m.lock().unwrap();
                        st.0 += 1;
                        st.1 = st.1.max(st.0);
                        cv.notify_all();
                    }
                    readers_entered_for_test.wait();
                    {
                        let mut st = m.lock().unwrap();
                        st.0 -= 1;
                        cv.notify_all();
                    }
                    drop(p);
                }));
            }
            // Give all read threads a chance to contend on gate before write enters.
            std::thread::sleep(Duration::from_millis(40));
            assert_eq!(active.0.lock().unwrap().0, 0, "later reads entered while earlier refresh was merely reserved, not entered");
            drop(w_res.enter());
            readers_entered.wait();
            for r in readers {
                r.join().unwrap();
            }
        });
        assert_eq!(active.0.lock().unwrap().1, 4, "after write released, all 4 reads overlap concurrently");

        // Full McpServer::handle with escaped refresh held inside write permit:
        // later reads never overlap it.
        let (_t, e) = fixture_engine();
        let probe = Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        let server = &server;
        probe.st.lock().unwrap().hold_writes = true;
        let esc_refresh = r#"{"jsonrpc":"2.0","id":21,"method":"tools\u002fcall","params":{"name":"refresh\u005findex","arguments":{}}}"#;

        std::thread::scope(|scope| {
            let w = scope.spawn(|| server.handle(esc_refresh));
            assert!(probe.wait_until("escaped refresh inside write permit", |s| s.writes == 1));

            let mut later_reads = Vec::new();
            for i in 0..6 {
                let line = if i % 2 == 0 {
                    json!({"jsonrpc": "2.0", "id": 100 + i, "method": "ping"}).to_string()
                } else {
                    // query mentions refresh_index in plain text -> read-side
                    tool_line(100 + i, "code_search", json!({"query": "refresh_index", "mode": "lexical"}))
                };
                later_reads.push(scope.spawn(move || server.handle(&line)));
            }
            std::thread::sleep(Duration::from_millis(50));
            {
                let st = probe.st.lock().unwrap();
                assert_eq!(st.writes, 1);
                assert_eq!(st.reads, 0, "later reads overlapped active escaped refresh");
                assert_eq!(st.violations, 0);
            }
            {
                probe.st.lock().unwrap().hold_writes = false;
                probe.cv.notify_all();
            }
            assert_eq!(parse_resp(&w.join().unwrap().unwrap())["id"], 21);
            for (i, h) in later_reads.into_iter().enumerate() {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert_eq!(out["id"], 100 + i as u64, "{out}");
                assert!(out["result"].is_object(), "{out}");
            }
        });
        {
            let st = probe.st.lock().unwrap();
            assert_eq!(st.violations, 0);
            assert_eq!(st.max_writes, 1);
            assert_eq!((st.reads, st.writes), (0, 0));
        }

        // Escaped refresh notification (no id) also takes write gate and emits nothing.
        let probe_n = Arc::new(GateProbe::new());
        let server_n = probe_n.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        let notif = r#"{"jsonrpc":"2.0","method":"tools/call","params":{"name":"refresh\u005findex","arguments":{}}}"#;
        assert!(server_n.handle(notif).is_none(), "refresh notification produces no reply");
        {
            let st = probe_n.st.lock().unwrap();
            assert_eq!(st.max_writes, 1, "escaped refresh notification acquired write permit");
            assert_eq!(st.max_reads, 0);
            assert_eq!(st.violations, 0);
        }
    }

    #[test]
    fn mcp_plain_reads_still_overlap_after_exact_classification() {
        let (_t, e) = fixture_engine();
        let probe = Arc::new(GateProbe::new());
        let server = probe.clone().into_server(Engine::open(e.data_dir().unwrap()).unwrap(), 4);
        let server = &server;
        probe.st.lock().unwrap().hold_reads = true;

        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for i in 1..=4u64 {
                // One query even mentions refresh_index as text and must stay a read.
                let line = tool_line(i, "code_search", json!({"query": "foo_bar_123", "mode": "lexical"}));
                readers.push(scope.spawn(move || server.handle(&line)));
            }
            assert!(probe.wait_until("4 ordinary reads concurrent in gate", |s| s.reads == 4));
            {
                let st = probe.st.lock().unwrap();
                assert_eq!(st.writes, 0);
                assert_eq!(st.max_reads, 4);
            }
            {
                probe.st.lock().unwrap().hold_reads = false;
                probe.cv.notify_all();
            }
            for (i, h) in readers.into_iter().enumerate() {
                let out: Value = parse_resp(&h.join().unwrap().unwrap());
                assert_eq!(out["id"], (i + 1) as u64);
                assert!(out["result"].is_object());
            }
        });
        assert_eq!(probe.st.lock().unwrap().violations, 0);
    }

    #[test]
    fn mcp_service_graph_cursor_rejected_after_every_refresh_loop() {
        let (root, data) = sg_e2e_fixture();
        let server = McpServer::with_format(
            Engine::open(data.path()).unwrap(),
            Arc::new(hash_emb()),
            Arc::new(rr()),
            OutputFormat::Json,
        );
        let call = |args: Value| -> Value {
            let line = tool_line(501, "service_graph", args);
            parse_resp(&server.handle(&line).unwrap())
        };

        let mut all_old_cursors: Vec<String> = Vec::new();
        let mut previous_view_token = Value::Null;
        for round in 0..16u32 {
            // Warm calls on one immutable Engine view share the exact token and cursor validity.
            let warm_a = sg_e2e_payload(call(json!({"op": "lookup_routes", "limit": 1, "format": "json"})));
            let warm_b = sg_e2e_payload(call(json!({"op": "lookup_routes", "limit": 1, "format": "json"})));
            assert_eq!(warm_a["meta"]["view"], warm_b["meta"]["view"], "warm view token changed");
            assert_ne!(warm_a["meta"]["view"], previous_view_token, "view token did not change after refresh");
            previous_view_token = warm_a["meta"]["view"].clone();
            let cursor = warm_a["result"]["next_cursor"]
                .as_str()
                .expect("fixture has multiple routes")
                .to_string();

            // Cursor from current view works before refresh.
            let good_now = sg_e2e_payload(call(json!({
                "op": "lookup_routes", "limit": 1, "cursor": cursor, "format": "json"
            })));
            assert_eq!(good_now["result"]["offset"], 1);
            all_old_cursors.push(cursor);

            let route_path = format!("/rapid-{round}/items/{{item_id}}");
            sg_e2e_write(
                root.path(),
                "server.py",
                &format!("@app.get('{route_path}')\ndef get_item(item_id: str): pass\n"),
            );
            let worktree = round % 2 == 0;
            let refresh = call_refresh(&server, worktree);
            assert!(refresh.get("error").is_none(), "round {round} refresh failed: {refresh}");

            let after_page = sg_e2e_payload(call(json!({"op": "lookup_routes", "limit": 1, "format": "json"})));
            assert_ne!(after_page["meta"]["view"], previous_view_token, "refresh reused view token");
            // Even every cursor from earlier views remains rejected (none can become valid again).
            for stale in &all_old_cursors {
                let r = call(json!({
                    "op": "lookup_routes", "limit": 1, "cursor": stale, "format": "json"
                }));
                assert_eq!(
                    r["error"]["code"],
                    json!(-32602),
                    "round {round} accepted stale cursor {stale}: {r}"
                );
            }
        }
    }

    fn call_refresh(server: &McpServer, worktree: bool) -> Value {
        let line = tool_line(502, "refresh_index", json!({"repo": "svc", "embed": false, "worktree": worktree}));
        parse_resp(&server.handle(&line).unwrap())
    }
}
