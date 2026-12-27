//! ShardWriter: accumulates docs, then builds the immutable shard file.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use fs2::FileExt;
use fst::MapBuilder;
use indexio_types::codec::{encode_doc_postings, read_varint, write_varint};
use indexio_types::{CallRec, DocMeta, ExtractedArtifact, SymbolRec};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::format::{
    self, kind, put_u16, put_u32, put_u64, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_GRAPH_ZSTD,
    DOC_FLAG_HAS_COMPILER, DOC_FLAG_HAS_GRAPH, DOC_FLAG_HAS_SERVICE, DOC_FLAG_SERVICE_ZSTD,
    DOC_REC_LEN, TOMBSTONES_LEN,
};
use crate::{CompilerDoc, FileGraph, ShardMeta};

const ZSTD_LEVEL: i32 = 3;
/// Docs threshold above which a zstd dictionary is trained.
pub(crate) const DICT_MIN_DOCS: usize = 100;
/// Target dictionary size (112 KiB), clamped to what the sample set
/// can support so training does not fail on small corpora.
const DICT_TARGET: usize = 112 * 1024;
/// The dictionary is trained on the first this many docs of a shard…
pub(crate) const DICT_SAMPLES: usize = 512;
/// …on this many leading bytes of each.
pub(crate) const DICT_SAMPLE_BYTES: usize = 64 * 1024;

#[derive(Serialize, Deserialize)]
pub(crate) struct PendingDoc {
    meta: DocMeta,
    content: Vec<u8>,
    /// The doc's grams one after the other, each behind its varint length:
    /// 4 bytes per trigram, where the `Vec` per gram of
    /// [`ExtractedArtifact`] is a 24-byte header and a heap block.
    grams: Vec<u8>,
    symbols: Vec<SymbolRec>,
    calls: Vec<CallRec>,
    /// Graph facts for REF/IMPORT indexing (and slot encoding when
    /// `graph_slot` is `None`).
    graph: FileGraph,
    /// Pre-encoded verbatim GRAPH_DOC slot bytes (merge copies); when `None`
    /// and `HAS_GRAPH` is set, `graph` is bincode-encoded and zstd-compressed
    /// in `finish`. `None` with `graph_flags == 0` uses the default payload.
    graph_slot: Option<Vec<u8>>,
    /// DOCS record flags (`HAS_GRAPH` and optionally `GRAPH_ZSTD`, or 0).
    graph_flags: u16,
    /// Whether to index `graph` node IDs into SYMBOL_ID_POST. False only for
    /// merge references to input shards lacking a complete ID index.
    index_symbol_ids: bool,
    /// Whether to index this doc's ASCII-folded gram keys into
    /// CASEFOLD_NGRAM_POST (false when casefold plane opted out or on merge
    /// docs from inputs without complete folded coverage).
    index_casefold: bool,
    extras: PendingExtras,
    dead: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct PendingExtras {
    index_compiler_ref: bool,
    compiler: Option<CompilerDoc>,
    compiler_slot: Option<Vec<u8>>,
    compiler_flags: u16,
    service_raw: Option<Vec<u8>>,
    service_slot: Option<Vec<u8>>,
    service_flags: u16,
}

impl PendingExtras {
    #[cfg(test)]
    pub(crate) fn from_decoded(
        index_compiler_ref: bool,
        compiler: Option<CompilerDoc>,
        compiler_slot: Option<Vec<u8>>,
        compiler_flags: u16,
        service_slot: Option<Vec<u8>>,
        service_flags: u16,
    ) -> Self {
        Self {
            index_compiler_ref,
            compiler,
            compiler_slot,
            compiler_flags,
            service_raw: None,
            service_slot,
            service_flags,
        }
    }

    fn approx_bytes(&self) -> usize {
        let comp = self
            .compiler
            .as_ref()
            .map(|c| {
                c.node_keys.iter().map(|s| s.len() + 24).sum::<usize>()
                    + c.ref_keys.iter().map(|s| s.len() + 24).sum::<usize>()
            })
            .unwrap_or(0);
        comp + self.compiler_slot.as_ref().map_or(0, |v| v.len())
            + self.service_raw.as_ref().map_or(0, |v| v.len())
            + self.service_slot.as_ref().map_or(0, |v| v.len())
    }

    fn sanitize(&mut self) {
        if self.compiler_flags & DOC_FLAG_HAS_COMPILER != 0 {
            self.compiler_flags &= DOC_FLAG_HAS_COMPILER | DOC_FLAG_COMPILER_ZSTD;
            if self.compiler_slot.is_none() && self.compiler.is_none() {
                self.compiler = Some(CompilerDoc::default());
            }
        } else {
            self.compiler_flags = 0;
            self.compiler_slot = None;
            self.compiler = None;
        }
        if self.service_flags & DOC_FLAG_HAS_SERVICE != 0 {
            self.service_flags &= DOC_FLAG_HAS_SERVICE | DOC_FLAG_SERVICE_ZSTD;
        } else {
            self.service_flags = 0;
            self.service_slot = None;
            self.service_raw = None;
        }
    }
}

/// Options for [`ShardWriter::add_doc_with_options`] (and
/// [`ShardWriter::add_doc_with_extensions`]): graph facts (as in
/// `add_doc`/`add_doc_with_graph`) plus optional compiler identities and
/// opaque service JSON facts.
#[derive(Clone, Debug)]
pub struct DocWriteOptions {
    /// `None` uses `add_doc`'s default graph rule (non-empty graph -> HAS_GRAPH);
    /// `Some(b)` forces `HAS_GRAPH` on (`true`) or off (`false`) like `add_doc_with_graph`.
    pub has_graph: Option<bool>,
    /// Compiler identities aligned with `art.graph` nodes/refs (`None` = no
    /// compiler facts, `HAS_COMPILER` clear).
    pub compiler: Option<CompilerDoc>,
    /// Opaque UTF-8 JSON bytes (`None` = no service facts, `HAS_SERVICE` clear).
    pub service_json: Option<Vec<u8>>,
    /// Write compiler slot as one zstd frame (sets `COMPILER_ZSTD`, default
    /// true). `false` writes raw bincode (`COMPILER_ZSTD` clear).
    pub compress_compiler: bool,
    /// Write service slot as one zstd frame (sets `SERVICE_ZSTD`, default
    /// true). `false` writes raw JSON bytes (`SERVICE_ZSTD` clear).
    pub compress_service: bool,
}

impl Default for DocWriteOptions {
    fn default() -> Self {
        DocWriteOptions {
            has_graph: None,
            compiler: None,
            service_json: None,
            compress_compiler: true,
            compress_service: true,
        }
    }
}

/// Writes `shard-<ulid>.cidx.tmp` in `dir`; `finish()` renames atomically.
///
/// Small shards (below the spill budget) are built directly in memory by the
/// legacy unspilled writer. Larger inputs spill bounded batches of pending
/// docs to scratch files inside `.cidx-spill-<ulid>/` in `dir`, convert them
/// to segment shards in parallel at `finish` (when the repo name table is
/// known, needed by SYMBOL_ID keys), and stream-merge them with the same
/// STRINGS interning order — byte-for-byte the file the unspilled writer
/// would have written.
///
/// Duplicate `(repo_id, path)` within one shard: **replace-by-latest** —
/// the earlier doc is dropped from the shard (the docid returned for it
/// becomes invalid). Blob dedup across different paths is NOT done here
/// (ingest handles that via the CAS).
pub struct ShardWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    docs: Vec<PendingDoc>,
    /// `seen` indices refer to positions in `docs` (the current unspilled
    /// batch); cleared together with `docs` on every spill.
    seen: HashMap<(u32, String), usize>,
    created_unix: u64,
    finished: bool,
    /// Default off (opt-in plane); env `INDEXIO_CASEFOLD_INDEX=1|true|on|yes`
    /// opts in, `set_casefold_index(true)` forces it on.
    casefold_enabled: bool,
    pending_bytes: usize,
    spill_threshold_bytes: usize,
    spill_max_docs: usize,
    spill_threads: usize,
    spill_dir: PathBuf,
    /// Open OS-locked file handle for `<spill_dir>/owner.lock`, held from
    /// before any scratch files are written until after scratch removal.
    /// OS releases the lock automatically on process exit/SIGKILL, so lock
    /// probes never reap an active writer (any idle time) and do reap crashed
    /// writers promptly without mtime heuristics.
    spill_lock: Option<File>,
    batch_count: usize,
    /// Internal segment writers skip per-segment dict training (the final
    /// streaming merge trains the one shard dictionary once).
    skip_dict: bool,
    /// When set on an internal segment writer, writes per-doc scope/caller
    /// cstr offsets in symbol/call order to this sidecar file.
    cstr_sidecar: Option<PathBuf>,
    next_handle: u32,
}

/// Environment variable controlling the writer's casefold plane (default
/// off; `1`/`true`/`on`/`yes` opt in, case-insensitive).
pub const CASEFOLD_INDEX_ENV: &str = "INDEXIO_CASEFOLD_INDEX";
/// Environment variable overriding the per-batch spill byte budget
/// (`usize` byte count > 0). Default is 32 MiB.
pub const SPILL_BYTES_ENV: &str = "INDEXIO_SHARD_SPILL_BYTES";
/// Environment variable overriding segment-build parallelism (`usize` >= 1).
pub const SPILL_THREADS_ENV: &str = "INDEXIO_SHARD_SPILL_THREADS";
/// Default buffered-payload spill budget (32 MiB).
pub const DEFAULT_SPILL_BYTES: usize = 32 << 20;
/// Lock file name inside each `.cidx-spill-*` directory (OS-exclusive lock).
pub(crate) const SPILL_LOCK_FILE: &str = "owner.lock";

/// Remove abandoned `.cidx-spill-*` scratch directories in `dir` that belong
/// to writers no longer alive. Liveness is decided by an OS-exclusive lock
/// (`owner.lock`) held by each active writer for its whole lifetime, NOT by
/// mtime: a directory whose `owner.lock` cannot be exclusively acquired is
/// left untouched regardless of age. A directory whose lock CAN be acquired
/// has no live writer (OS released lock on process exit/crash) and is removed.
/// Directories lacking `owner.lock` (crash in the tiny window before lock
/// creation) are removed only if their mtime is older than 1 hour (`is_abandoned`),
/// so an active writer's just-created dir is never swept before it locks.
///
/// Pure readers (`ShardSet::open_dir`/`open_layers`/`open_over`) never delete
/// spill dirs and never call this. `ShardWriter::new` runs this opportunistically
/// for its shard directory; operators can also run it periodically or from a
/// maintenance job over shard directories.
/// Whether a `try_lock_exclusive` error is lock contention (as opposed to
/// permission or unsupported-filesystem errors). Compares against
/// `fs2::lock_contended_error()` raw OS code (`EWOULDBLOCK` / `ERROR_LOCK_VIOLATION`)
/// as well as `ErrorKind::WouldBlock` so classification does not depend on
/// std's `ErrorKind` mapping table version.
fn is_lock_contended(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::WouldBlock
        || e.raw_os_error() == fs2::lock_contended_error().raw_os_error()
}

pub fn cleanup_stale_spill_dirs(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.starts_with(".cidx-spill-") {
            continue;
        }
        let lock_path = p.join(SPILL_LOCK_FILE);
        if !lock_path.exists() {
            if crate::is_abandoned(&p) {
                let _ = fs::remove_dir_all(&p);
            }
            continue;
        }
        let Ok(f) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
            continue;
        };
        match FileExt::try_lock_exclusive(&f) {
            Ok(()) => {
                let _ = FileExt::unlock(&f);
                drop(f);
                let _ = fs::remove_dir_all(&p);
            }
            Err(ref e) if is_lock_contended(e) => {
                // Active writer holds the OS lock: never touch its scratch.
            }
            Err(_) => {
                // Lock unsupported / permission error: fail safe, never delete.
            }
        }
    }
}
/// Default buffered-doc count cap per segment.
const DEFAULT_SPILL_MAX_DOCS: usize = 50_000;

fn default_spill_bytes() -> usize {
    std::env::var(SPILL_BYTES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_SPILL_BYTES)
}

fn default_spill_threads() -> usize {
    std::env::var(SPILL_THREADS_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().min(4))
                .unwrap_or(1)
        })
}

impl PendingDoc {
    fn approx_bytes(&self) -> usize {
        let syms: usize = self.symbols.iter().map(|s| 48 + s.name.len() + s.scope.len()).sum();
        let calls: usize = self.calls.iter().map(|c| 40 + c.callee.len() + c.caller.len()).sum();
        let graph = self.graph.nodes.len() * 160
            + self.graph.refs.len() * 88
            + self.graph.imports.len() * 96;
        128 + self.meta.path.len() + self.content.len() + self.grams.len()
            + self.graph_slot.as_ref().map_or(0, |s| s.len())
            + self.extras.approx_bytes() + syms + calls + graph
    }
}

fn casefold_env_enabled() -> bool {
    casefold_opt_enabled(std::env::var(CASEFOLD_INDEX_ENV).ok().as_deref())
}

fn casefold_opt_enabled(v: Option<&str>) -> bool {
    v.is_some_and(casefold_str_enabled)
}

fn casefold_str_enabled(v: &str) -> bool {
    matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// STRINGS blob builder with interning. `off` values are relative to the
/// blob start (the blob sits after the repo table in the STRINGS section).
#[derive(Default)]
pub(crate) struct StringBlob {
    pub(crate) blob: Vec<u8>,
    intern: HashMap<Vec<u8>, u32>,
}

impl StringBlob {
    pub(crate) fn intern_bytes(&mut self, s: &[u8]) -> u32 {
        if let Some(&off) = self.intern.get(s) {
            return off;
        }
        let off = self.blob.len() as u32;
        self.blob.extend_from_slice(s);
        self.intern.insert(s.to_vec(), off);
        off
    }

    /// Intern a NUL-terminated string (scope/caller payloads store only an
    /// offset, so the terminator marks the end).
    pub(crate) fn intern_cstr(&mut self, s: &str) -> u32 {
        let clean = s.split('\0').next().unwrap_or("");
        let mut key = clean.as_bytes().to_vec();
        key.push(0);
        if let Some(&off) = self.intern.get(&key) {
            return off;
        }
        let off = self.blob.len() as u32;
        self.blob.extend_from_slice(&key);
        self.intern.insert(key, off);
        off
    }
}

pub(crate) fn to_io(e: impl std::fmt::Display) -> io::Error {
    crate::invalid(e.to_string())
}

/// `(temp path, final path)` of a new shard in `dir`.
pub(crate) fn shard_paths(dir: &Path) -> (PathBuf, PathBuf) {
    let id = ulid::Ulid::new();
    (
        dir.join(format!("shard-{id}.cidx.tmp")),
        dir.join(format!("shard-{id}.cidx")),
    )
}

/// Train the content dictionary of a shard on `data`, the samples one after
/// the other, `sizes` long each. `None` (the shard is written without one)
/// when training fails.
pub(crate) fn train_dict(data: &[u8], sizes: &[usize]) -> Option<Vec<u8>> {
    let size = DICT_TARGET.min(data.len() / 10).max(1024);
    match zstd::dict::from_continuous(data, sizes, size) {
        Ok(d) => Some(d),
        Err(e) => {
            warn!(error = %e, "zstd dict training failed; writing shard without dict");
            None
        }
    }
}

/// The TOMBSTONES section of a new shard: an empty bitmap, pre-sized.
pub(crate) fn empty_tombstones() -> io::Result<Vec<u8>> {
    let mut tomb = Vec::with_capacity(TOMBSTONES_LEN);
    RoaringBitmap::new().serialize_into(&mut tomb)?;
    tomb.resize(TOMBSTONES_LEN, 0);
    Ok(tomb)
}

pub(crate) fn compress(content: &[u8], dict: Option<&[u8]>) -> io::Result<Vec<u8>> {
    match dict {
        None => zstd::stream::encode_all(content, ZSTD_LEVEL),
        Some(d) => {
            let mut enc = zstd::stream::Encoder::with_dictionary(Vec::new(), ZSTD_LEVEL, d)?;
            enc.write_all(content)?;
            enc.finish()
        }
    }
}

impl ShardWriter {
    pub fn new(dir: &Path) -> io::Result<Self> {
        let (tmp_path, final_path) = shard_paths(dir);
        // Opportunistically reap lock-free (crashed/abandoned) spill scratch
        // dirs from previous writers; never touches active lock-held dirs.
        cleanup_stale_spill_dirs(dir);
        // Reserve the temp path now (also proves the dir is writable).
        File::create(&tmp_path)?;
        let created_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        debug!(?tmp_path, "shard writer created");
        let spill_id = ulid::Ulid::new();
        Ok(ShardWriter {
            tmp_path,
            final_path,
            docs: Vec::new(),
            seen: HashMap::new(),
            created_unix,
            finished: false,
            casefold_enabled: casefold_env_enabled(),
            pending_bytes: 0,
            spill_threshold_bytes: default_spill_bytes(),
            spill_max_docs: DEFAULT_SPILL_MAX_DOCS,
            spill_threads: default_spill_threads(),
            spill_dir: dir.join(format!(".cidx-spill-{spill_id}")),
            spill_lock: None,
            batch_count: 0,
            skip_dict: false,
            cstr_sidecar: None,
            next_handle: 0,
        })
    }

    /// Internal segment writer targeting fixed scratch paths; never spills.
    fn for_segment(
        seg_cidx: PathBuf,
        sidecar: PathBuf,
        created_unix: u64,
        casefold_enabled: bool,
    ) -> Self {
        ShardWriter {
            tmp_path: seg_cidx.with_extension("cidx.tmp"),
            final_path: seg_cidx,
            docs: Vec::new(),
            seen: HashMap::new(),
            created_unix,
            finished: false,
            casefold_enabled,
            pending_bytes: 0,
            spill_threshold_bytes: usize::MAX,
            spill_max_docs: usize::MAX,
            spill_threads: 1,
            spill_dir: PathBuf::new(),
            spill_lock: None,
            batch_count: 0,
            skip_dict: true,
            cstr_sidecar: Some(sidecar),
            next_handle: 0,
        }
    }

    /// Set the buffered-payload byte budget above which docs are spilled to
    /// scratch batch files (`usize::MAX` disables spilling entirely).
    /// Default: `INDEXIO_SHARD_SPILL_BYTES` or 32 MiB. Also triggers when
    /// `spill_max_docs` buffered docs accumulate.
    pub fn set_spill_threshold_bytes(&mut self, bytes: usize) {
        self.spill_threshold_bytes = bytes;
    }

    /// Set the max buffered doc count per segment before spilling (default
    /// 50,000; clamped to >= 1).
    pub fn set_spill_max_docs(&mut self, docs: usize) {
        self.spill_max_docs = docs.max(1);
    }

    /// Number of threads used to build segment shards in parallel at
    /// `finish` when spilling occurred (default `min(4, cpus)` or
    /// `INDEXIO_SHARD_SPILL_THREADS`). Uses dedicated scoped threads, never
    /// the global rayon pool.
    pub fn set_spill_threads(&mut self, threads: usize) {
        self.spill_threads = threads.max(1);
    }

    /// Create the scratch dir and acquire its exclusive `owner.lock` OS lock
    /// BEFORE any batch files are written. The lock is held in `self.spill_lock`
    /// until scratch removal, surviving arbitrarily long idle intervals.
    fn ensure_spill_dir(&mut self) -> io::Result<()> {
        if self.spill_lock.is_some() {
            return Ok(());
        }
        match fs::create_dir(&self.spill_dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        let lock_path = self.spill_dir.join(SPILL_LOCK_FILE);
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .or_else(|_| OpenOptions::new().read(true).write(true).open(&lock_path))?;
        match FileExt::try_lock_exclusive(&f) {
            Ok(()) => {
                self.spill_lock = Some(f);
                Ok(())
            }
            Err(e) => Err(crate::invalid(format!(
                "shard writer: could not acquire exclusive spill lock {}: {e}",
                lock_path.display()
            ))),
        }
    }

    /// Remove the scratch dir while still holding its lock (so no concurrent
    /// sweeper can probe an unlocked lock file mid-removal), then release the
    /// lock handle. Retries once after releasing if the OS refused to unlink
    /// an open lock file (older Windows semantics). Safe if another sweeper
    /// already removed it.
    fn remove_spill_scratch(&mut self) {
        if self.spill_dir.as_os_str().is_empty() {
            self.spill_lock.take();
            return;
        }
        match fs::remove_dir_all(&self.spill_dir) {
            Ok(()) => {
                self.spill_lock.take();
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.spill_lock.take();
            }
            Err(_) => {
                self.spill_lock.take();
                let _ = fs::remove_dir_all(&self.spill_dir);
            }
        }
    }

    /// Flush the current buffered docs to a length-safe bincode batch file
    /// in the scratch dir (atomic `.tmp` write then rename).
    fn flush_batch(&mut self) -> io::Result<()> {
        if self.docs.is_empty() {
            self.pending_bytes = 0;
            self.seen.clear();
            return Ok(());
        }
        self.ensure_spill_dir()?;
        let batch = std::mem::take(&mut self.docs);
        self.seen.clear();
        self.pending_bytes = 0;
        let idx = self.batch_count;
        let final_batch = self.spill_dir.join(format!("batch-{idx:08}.bin"));
        let tmp_batch = self.spill_dir.join(format!("batch-{idx:08}.bin.tmp"));
        {
            let f = File::create(&tmp_batch)?;
            let mut w = BufWriter::new(f);
            bincode::serialize_into(&mut w, &batch).map_err(to_io)?;
            w.flush()?;
        }
        fs::rename(&tmp_batch, &final_batch)?;
        self.batch_count += 1;
        Ok(())
    }

    /// Override creation time (tests: shards of chosen ages, and the
    /// in-memory merge the streaming one is compared with).
    pub fn set_created_unix(&mut self, t: u64) {
        self.created_unix = t;
    }

    /// Enable or disable writing the CASEFOLD_NGRAM plane for this shard
    /// (default **disabled**: opt-in plane; env `INDEXIO_CASEFOLD_INDEX=1|true|on|yes`
    /// enables by default, `0|off` or unset disables). Explicit `true` forces
    /// the plane on, `false` forces it off. When disabled, sections 19/20 are
    /// still written (empty) with `META.casefold_complete = false`, so
    /// readers fall back to the legacy case-variant union.
    pub fn set_casefold_index(&mut self, enabled: bool) {
        self.casefold_enabled = enabled;
    }

    /// Whether this writer currently emits casefold postings (see
    /// [`set_casefold_index`](Self::set_casefold_index)).
    pub fn casefold_index_enabled(&self) -> bool {
        self.casefold_enabled
    }

    pub fn add_doc(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
    ) -> io::Result<u32> {
        let has_graph = default_has_graph(art);
        self.add_doc_with_graph(meta, content, art, has_graph)
    }

    /// Like [`add_doc`](Self::add_doc), with an explicit choice of whether the
    /// doc carries graph facts. New graph slots are written zstd-compressed
    /// (`HAS_GRAPH | GRAPH_ZSTD`). Merge uses this for docs without a verbatim
    /// graph slot so an empty-but-graph-backed document keeps `HAS_GRAPH` and
    /// a legacy document never gains it.
    pub fn add_doc_with_graph(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        has_graph: bool,
    ) -> io::Result<u32> {
        let flags = if has_graph {
            DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD
        } else {
            0
        };
        let index_casefold = self.casefold_enabled;
        self.push_doc(meta, content, art, None, flags, has_graph, index_casefold, PendingExtras::default())
    }

    /// Add a doc with optional compiler identities and optional service JSON
    /// bytes, both stored as zstd-compressed per-doc slots with explicit flags
    /// (`HAS_COMPILER | COMPILER_ZSTD` and `HAS_SERVICE | SERVICE_ZSTD`).
    /// Existing `add_doc` / `add_doc_with_graph` write no compiler or service
    /// facts. For raw slots or per-field compression control use
    /// [`add_doc_with_options`](Self::add_doc_with_options).
    pub fn add_doc_with_extensions(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        has_graph: bool,
        compiler: Option<&CompilerDoc>,
        service_json: Option<&[u8]>,
    ) -> io::Result<u32> {
        let opts = DocWriteOptions {
            has_graph: Some(has_graph),
            compiler: compiler.cloned(),
            service_json: service_json.map(<[u8]>::to_vec),
            compress_compiler: true,
            compress_service: true,
        };
        self.add_doc_with_options(meta, content, art, &opts)
    }

    /// Additive options-based writer accepting optional `CompilerDoc` and
    /// optional service JSON bytes (zstd by default, raw when
    /// `compress_compiler`/`compress_service` is false). Postings in
    /// COMPILER_SYMBOL map non-empty `node_keys` entries to
    /// `(docid, node_idx)` (`node_idx` = index in `node_keys`, aligned with
    /// `FileGraph.nodes`). Docs without `compiler` never appear in those
    /// postings and report `compiler_doc == None`.
    pub fn add_doc_with_options(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        options: &DocWriteOptions,
    ) -> io::Result<u32> {
        let has_graph = options.has_graph.unwrap_or_else(|| default_has_graph(art));
        let graph_flags = if has_graph {
            DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD
        } else {
            0
        };
        let index_casefold = self.casefold_enabled;
        let compiler_flags = if options.compiler.is_some() {
            DOC_FLAG_HAS_COMPILER
                | if options.compress_compiler { DOC_FLAG_COMPILER_ZSTD } else { 0 }
        } else {
            0
        };
        let service_flags = if options.service_json.is_some() {
            DOC_FLAG_HAS_SERVICE
                | if options.compress_service { DOC_FLAG_SERVICE_ZSTD } else { 0 }
        } else {
            0
        };
        let extras = PendingExtras {
            index_compiler_ref: options.compiler.is_some(),
            compiler: options.compiler.clone(),
            compiler_slot: None,
            compiler_flags,
            service_raw: options.service_json.clone(),
            service_slot: None,
            service_flags,
        };
        self.push_doc(meta, content, art, None, graph_flags, has_graph, index_casefold, extras)
    }

    /// Add a doc with pre-encoded verbatim GRAPH_DOC slot bytes and graph
    /// flags (`HAS_GRAPH | GRAPH_ZSTD` bits; 0 for legacy). Used by the
    /// test-only in-memory reference merge so it preserves raw or compressed
    /// source slots byte for byte, exactly like the streamed merge.
    /// `art.graph` is still used to index REF/IMPORT and SYMBOL_ID postings;
    /// `index_symbol_ids` controls whether SYMBOL_ID postings are emitted
    /// for this doc (`false` mirrors an input lacking a complete ID index).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_doc_with_graph_slot(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        slot: Vec<u8>,
        flags: u16,
        index_symbol_ids: bool,
        index_casefold: bool,
    ) -> io::Result<u32> {
        let flags = if flags & DOC_FLAG_HAS_GRAPH != 0 {
            flags & (DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD)
        } else {
            0
        };
        let slot = if flags != 0 { Some(slot) } else { None };
        self.push_doc(meta, content, art, slot, flags, index_symbol_ids, index_casefold, PendingExtras::default())
    }

    /// Test-only full-slot variant used by `write_compound_in_memory` so
    /// verbatim graph/compiler/service slots and flags (raw or zstd) are
    /// preserved byte-for-byte like the streamed merge. `art.graph` and
    /// `compiler` must hold the decoded facts for REF/IMPORT/SYMBOL_ID and
    /// COMPILER_SYMBOL postings respectively.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_doc_with_full_slots(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        graph_slot: Vec<u8>,
        graph_flags: u16,
        index_symbol_ids: bool,
        index_casefold: bool,
        mut extras: PendingExtras,
    ) -> io::Result<u32> {
        extras.sanitize();
        let graph_flags = if graph_flags & DOC_FLAG_HAS_GRAPH != 0 {
            graph_flags & (DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD)
        } else {
            0
        };
        let graph_slot = if graph_flags != 0 { Some(graph_slot) } else { None };
        self.push_doc(meta, content, art, graph_slot, graph_flags, index_symbol_ids, index_casefold, extras)
    }

    fn push_doc(
        &mut self,
        meta: &DocMeta,
        content: &[u8],
        art: &ExtractedArtifact,
        graph_slot: Option<Vec<u8>>,
        graph_flags: u16,
        index_symbol_ids: bool,
        index_casefold: bool,
        mut extras: PendingExtras,
    ) -> io::Result<u32> {
        extras.sanitize();
        let key = (meta.repo_id, meta.path.clone());
        if let Some(&i) = self.seen.get(&key) {
            self.docs[i].dead = true; // replace-by-latest
        }
        let idx = self.docs.len();
        self.seen.insert(key, idx);
        let mut grams: Vec<u8> = Vec::with_capacity(art.ngrams.iter().map(|g| g.len() + 1).sum());
        for g in &art.ngrams {
            write_varint(&mut grams, g.len() as u64);
            grams.extend_from_slice(g);
        }
        self.docs.push(PendingDoc {
            meta: meta.clone(),
            content: content.to_vec(),
            grams,
            symbols: art.symbols.clone(),
            calls: art.calls.clone(),
            graph: art.graph.clone(),
            graph_slot,
            graph_flags,
            index_symbol_ids: index_symbol_ids && graph_flags & DOC_FLAG_HAS_GRAPH != 0,
            index_casefold: index_casefold && self.casefold_enabled,
            extras,
            dead: false,
        });
        self.pending_bytes += self.docs[idx].approx_bytes();
        self.next_handle = self.next_handle.wrapping_add(1);
        if self.spill_threshold_bytes != usize::MAX
            && (self.pending_bytes >= self.spill_threshold_bytes
                || self.docs.len() >= self.spill_max_docs)
        {
            self.flush_batch()?;
        }
        Ok(self.next_handle.wrapping_sub(1))
    }

    pub fn finish(mut self, repos: &[String]) -> io::Result<PathBuf> {
        if self.batch_count == 0 {
            return self.finish_unspilled(repos);
        }
        // Flush the tail batch so every doc lives in a scratch batch file.
        self.flush_batch()?;
        let scratch = self.spill_dir.clone();
        let final_path = self.final_path.clone();

        // Inner closure owns all open segment Shard mmaps: they are dropped
        // before this block returns (on Ok or Err), so scratch cleanup below
        // never unlinks live mappings on Windows.
        let work: io::Result<PathBuf> = (|| {
            let built = build_segments_parallel(
                &scratch,
                self.batch_count,
                self.spill_threads,
                self.created_unix,
                self.casefold_enabled,
                repos,
            );
            let mut seg_paths = Vec::with_capacity(built.len());
            let mut sidecars_oldest = Vec::with_capacity(built.len());
            for b in built {
                let (seg_cidx, sidecar) = b?;
                seg_paths.push(seg_cidx);
                sidecars_oldest.push(sidecar);
            }
            let mut seg_shards = Vec::with_capacity(seg_paths.len());
            for p in &seg_paths {
                seg_shards.push(crate::Shard::open(p)?);
            }
            // write_compound takes newest-first run and returns doc order
            // oldest-input-first, which equals the surviving add_doc order.
            let run: Vec<&crate::Shard> = seg_shards.iter().rev().collect();
            let sidecars_run_order: Vec<PathBuf> =
                sidecars_oldest.iter().rev().cloned().collect();
            // Write the streamed merge into the scratch subdir too: nothing
            // new appears in the shard dir until the single atomic rename of
            // `comp_path` into `final_path` below.
            let comp = crate::merge::write_compound_for_writer(
                &run,
                &scratch,
                &sidecars_run_order,
            )?;
            drop(run);
            drop(seg_shards);
            Ok(comp.path)
        })();

        match work {
            Ok(comp_path) => {
                // Rename out of scratch into the final shard path (same volume,
                // atomic), then drop the now-unneeded scratch dir while its
                // lock is still held. Drop is the backstop on errors.
                if let Err(e) = fs::rename(&comp_path, &final_path) {
                    self.remove_spill_scratch();
                    return Err(e);
                }
                self.remove_spill_scratch();
                let _ = fs::remove_file(&self.tmp_path);
                self.finished = true;
                info!(path = ?final_path, "spilled shard written and atomically renamed");
                Ok(final_path)
            }
            Err(e) => {
                self.remove_spill_scratch();
                Err(e)
            }
        }
    }

    pub(crate) fn finish_unspilled(mut self, repos: &[String]) -> io::Result<PathBuf> {
        let mut live: Vec<PendingDoc> = std::mem::take(&mut self.docs)
            .into_iter()
            .filter(|d| !d.dead)
            .collect();
        let n = live.len();

        // ---- strings blob + posting maps --------------------------------
        let mut strings = StringBlob::default();
        let mut repo_offs: Vec<(u32, u32)> = Vec::with_capacity(repos.len());
        for r in repos {
            let off = strings.intern_bytes(r.as_bytes());
            repo_offs.push((off, r.len() as u32));
        }

        // name -> (docid, line, kind, scope_off); callee -> (docid, caller_off, line)
        let mut ngram_map: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
        let mut casefold_map: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
        let mut folded_doc: Vec<Vec<u8>> = Vec::new();
        let mut sym_map: BTreeMap<Vec<u8>, Vec<(u32, u32, u8, u32)>> = BTreeMap::new();
        let mut call_map: BTreeMap<Vec<u8>, Vec<(u32, u32, u32)>> = BTreeMap::new();
        let mut ref_map: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        let mut import_map: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        let mut symbol_id_map: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        let mut compiler_map: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        let mut compiler_ref_map: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
        let mut symbol_id_complete = true;
        let mut path_offs: Vec<(u32, u32)> = Vec::with_capacity(n);
        let mut graph_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut compiler_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut service_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
        let default_graph_bytes = bincode::serialize(&FileGraph::default()).map_err(to_io)?;
        let default_compiler_bytes = bincode::serialize(&CompilerDoc::default()).map_err(to_io)?;
        let mut total_raw: u64 = 0;
        let mut side_w: Option<BufWriter<File>> = match &self.cstr_sidecar {
            Some(p) => Some(BufWriter::new(File::create(p)?)),
            None => None,
        };
        let mut doc_soffs: Vec<u32> = Vec::new();
        let mut doc_coffs: Vec<u32> = Vec::new();

        // each doc's lists are released as they go into the maps
        for (i, d) in live.iter_mut().enumerate() {
            let docid = i as u32;
            total_raw += d.meta.raw_len as u64;
            let poff = strings.intern_bytes(d.meta.path.as_bytes());
            path_offs.push((poff, d.meta.path.len() as u32));
            folded_doc.clear();
            let grams = std::mem::take(&mut d.grams);
            let mut pos = 0;
            while pos < grams.len() {
                let len = read_varint(&grams, &mut pos).unwrap_or(0) as usize;
                let gram = grams
                    .get(pos..pos + len)
                    .ok_or_else(|| crate::invalid("shard writer: gram list is cut short"))?;
                pos += len;
                if d.index_casefold {
                    // Byte-wise ASCII fold: non-ASCII bytes unchanged, length
                    // preserved, context independent -> equals grams of the
                    // ASCII-lowercased text for plain trigrams.
                    folded_doc.push(gram.iter().map(u8::to_ascii_lowercase).collect());
                }
                match ngram_map.get_mut(gram) {
                    Some(docs) => docs.push(docid),
                    None => {
                        ngram_map.insert(gram.to_vec(), vec![docid]);
                    }
                }
            }
            if d.index_casefold {
                folded_doc.sort_unstable();
                folded_doc.dedup();
                for key in folded_doc.drain(..) {
                    casefold_map.entry(key).or_default().push(docid);
                }
            }
            doc_soffs.clear();
            doc_coffs.clear();
            for s in std::mem::take(&mut d.symbols) {
                let soff = strings.intern_cstr(&s.scope);
                if side_w.is_some() {
                    doc_soffs.push(soff);
                }
                sym_map.entry(s.name.into_bytes()).or_default().push((
                    docid,
                    s.line,
                    s.kind.as_u8(),
                    soff,
                ));
            }
            for c in std::mem::take(&mut d.calls) {
                let coff = strings.intern_cstr(&c.caller);
                if side_w.is_some() {
                    doc_coffs.push(coff);
                }
                call_map
                    .entry(c.callee.into_bytes())
                    .or_default()
                    .push((docid, coff, c.line));
            }
            if let Some(w) = side_w.as_mut() {
                write_cstr_record(w, &doc_soffs, &doc_coffs)?;
            }
            if d.graph_flags & DOC_FLAG_HAS_GRAPH != 0 {
                for (ri, r) in d.graph.refs.iter().enumerate() {
                    if r.name.is_empty() || ri > u32::MAX as usize {
                        continue;
                    }
                    ref_map
                        .entry(r.name.as_bytes().to_vec())
                        .or_default()
                        .push((docid, ri as u32));
                }
                for (ii, imp) in d.graph.imports.iter().enumerate() {
                    if ii > u32::MAX as usize {
                        continue;
                    }
                    for key in import_key_variants(&imp.module) {
                        import_map.entry(key).or_default().push((docid, ii as u32));
                    }
                }
                if d.index_symbol_ids {
                    let repo = repos
                        .get(d.meta.repo_id as usize)
                        .map(String::as_str)
                        .unwrap_or("");
                    let qnames = indexio_types::graph_qnames(&d.graph);
                    let ids = indexio_types::graph_ids(repo, &d.meta.path, &d.graph, &qnames);
                    for (ni, id) in ids.into_iter().enumerate() {
                        if ni > u32::MAX as usize {
                            break;
                        }
                        symbol_id_map
                            .entry(id.into_bytes())
                            .or_default()
                            .push((docid, ni as u32));
                    }
                } else {
                    symbol_id_complete = false;
                }
            }
            let slot = if let Some(slot) = d.graph_slot.take() {
                slot
            } else if d.graph_flags & DOC_FLAG_HAS_GRAPH != 0 {
                let raw = bincode::serialize(&d.graph).map_err(to_io)?;
                compress_graph(&raw)?
            } else {
                default_graph_bytes.clone()
            };
            graph_blobs.push(slot);
            d.graph = FileGraph::default();

            if d.extras.compiler_flags & DOC_FLAG_HAS_COMPILER != 0 {
                if let Some(cd) = &d.extras.compiler {
                    for (ni, key) in cd.node_keys.iter().enumerate() {
                        if key.is_empty() || ni > u32::MAX as usize {
                            continue;
                        }
                        compiler_map
                            .entry(key.as_bytes().to_vec())
                            .or_default()
                            .push((docid, ni as u32));
                    }
                    if d.extras.index_compiler_ref {
                        for (ri, key) in cd.ref_keys.iter().enumerate() {
                            if key.is_empty() || ri > u32::MAX as usize {
                                continue;
                            }
                            compiler_ref_map
                                .entry(key.as_bytes().to_vec())
                                .or_default()
                                .push((docid, ri as u32));
                        }
                    }
                }
            }
            let cslot = if let Some(slot) = d.extras.compiler_slot.take() {
                slot
            } else if d.extras.compiler_flags & DOC_FLAG_HAS_COMPILER != 0 {
                let raw = match &d.extras.compiler {
                    Some(cd) => bincode::serialize(cd).map_err(to_io)?,
                    None => default_compiler_bytes.clone(),
                };
                if d.extras.compiler_flags & DOC_FLAG_COMPILER_ZSTD != 0 {
                    compress_graph(&raw)?
                } else {
                    raw
                }
            } else {
                default_compiler_bytes.clone()
            };
            compiler_blobs.push(cslot);
            d.extras.compiler = None;

            let sslot = if let Some(slot) = d.extras.service_slot.take() {
                slot
            } else if d.extras.service_flags & DOC_FLAG_HAS_SERVICE != 0 {
                let raw = d.extras.service_raw.take().unwrap_or_default();
                if d.extras.service_flags & DOC_FLAG_SERVICE_ZSTD != 0 {
                    compress_graph(&raw)?
                } else {
                    raw
                }
            } else {
                Vec::new()
            };
            service_blobs.push(sslot);
        }

        if let Some(mut w) = side_w.take() {
            w.flush()?;
        }

        // ---- zstd dictionary (>100 docs) ---------------------------------
        let dict: Option<Vec<u8>> = if !self.skip_dict && n > DICT_MIN_DOCS {
            // the samples back to back, as zstd wants them
            let mut data: Vec<u8> = Vec::new();
            let mut sizes: Vec<usize> = Vec::new();
            for d in live.iter().take(DICT_SAMPLES) {
                let take = d.content.len().min(DICT_SAMPLE_BYTES);
                data.extend_from_slice(&d.content[..take]);
                sizes.push(take);
            }
            train_dict(&data, &sizes)
        } else {
            None
        };

        // ---- CONTENT section --------------------------------------------
        let mut content_sect: Vec<u8> = Vec::new();
        let mut content_offs: Vec<(u64, u32)> = Vec::with_capacity(n);
        for d in live.iter_mut() {
            let frame = compress(&d.content, dict.as_deref())?;
            content_offs.push((content_sect.len() as u64, frame.len() as u32));
            content_sect.extend_from_slice(&frame);
            d.content = Vec::new(); // the raw bytes are not needed again
        }

        // ---- DOCS section ------------------------------------------------
        let mut docs_sect: Vec<u8> = Vec::with_capacity(n * DOC_REC_LEN);
        for (i, d) in live.iter().enumerate() {
            let (poff, plen) = path_offs[i];
            let (coff, clen) = content_offs[i];
            docs_sect.extend_from_slice(&d.meta.blob.0);
            put_u32(&mut docs_sect, d.meta.repo_id);
            put_u32(&mut docs_sect, poff);
            put_u32(&mut docs_sect, plen);
            put_u16(&mut docs_sect, d.meta.lang.as_u16());
            put_u16(
                &mut docs_sect,
                d.graph_flags | d.extras.compiler_flags | d.extras.service_flags,
            );
            put_u64(&mut docs_sect, coff);
            put_u32(&mut docs_sect, clen);
            put_u32(&mut docs_sect, d.meta.raw_len);
        }

        // ---- STRINGS section ---------------------------------------------
        let mut strings_sect: Vec<u8> = Vec::new();
        put_u32(&mut strings_sect, repos.len() as u32);
        for (off, len) in &repo_offs {
            put_u32(&mut strings_sect, *off);
            put_u32(&mut strings_sect, *len);
        }
        strings_sect.extend_from_slice(&strings.blob);

        // ---- NGRAM / SYM / CALL / REF / IMPORT FST + POST sections ---------
        let (ngram_fst, ngram_post) = build_ngram_index(&ngram_map)?;
        let (casefold_fst, casefold_post) = build_ngram_index(&casefold_map)?;
        let (sym_fst, sym_post) = build_sym_index(&sym_map)?;
        let (call_fst, call_post) = build_call_index(&call_map)?;
        let (ref_fst, ref_post) = build_pair_index(&ref_map)?;
        let (import_fst, import_post) = build_pair_index(&import_map)?;
        let (symbol_id_fst, symbol_id_post) = build_pair_index(&symbol_id_map)?;

        // ---- GRAPH_DOC: u64 offset table (n+1 entries) + per-doc slots -----
        let graph_doc_sect = build_graph_doc_section(&graph_blobs)?;
        let compiler_doc_sect = build_graph_doc_section(&compiler_blobs)?;
        let service_doc_sect = build_graph_doc_section(&service_blobs)?;
        let (compiler_symbol_fst, compiler_symbol_post) = build_pair_index(&compiler_map)?;
        let (compiler_ref_fst, compiler_ref_post) = build_pair_index(&compiler_ref_map)?;

        // ---- TOMBSTONES (empty bitmap, pre-sized 64KiB) ------------------
        let tomb = empty_tombstones()?;

        // ---- META ---------------------------------------------------------
        let meta = ShardMeta {
            repos: repos.to_vec(),
            doc_count: n as u64,
            total_raw_bytes: total_raw,
            gram_stats: Vec::new(), // no longer written: see ShardMeta
            zstd_dict: dict,
            created: format::unix_to_iso(self.created_unix),
            symbol_id_complete,
            casefold_complete: self.casefold_enabled && live.iter().all(|d| d.index_casefold),
        };
        let meta_bytes = serde_json::to_vec(&meta).map_err(to_io)?;

        // ---- assemble file ------------------------------------------------
        let sections: [(u32, &[u8]); 26] = [
            (kind::DOCS, &docs_sect),
            (kind::STRINGS, &strings_sect),
            (kind::CONTENT, &content_sect),
            (kind::NGRAM_FST, &ngram_fst),
            (kind::NGRAM_POST, &ngram_post),
            (kind::SYM_FST, &sym_fst),
            (kind::SYM_POST, &sym_post),
            (kind::CALL_FST, &call_fst),
            (kind::CALL_POST, &call_post),
            (kind::TOMBSTONES, &tomb),
            (kind::META, &meta_bytes),
            (kind::GRAPH_DOC, &graph_doc_sect),
            (kind::REF_FST, &ref_fst),
            (kind::REF_POST, &ref_post),
            (kind::IMPORT_FST, &import_fst),
            (kind::IMPORT_POST, &import_post),
            (kind::SYMBOL_ID_FST, &symbol_id_fst),
            (kind::SYMBOL_ID_POST, &symbol_id_post),
            (kind::CASEFOLD_NGRAM_FST, &casefold_fst),
            (kind::CASEFOLD_NGRAM_POST, &casefold_post),
            (kind::COMPILER_DOC, &compiler_doc_sect),
            (kind::COMPILER_SYMBOL_FST, &compiler_symbol_fst),
            (kind::COMPILER_SYMBOL_POST, &compiler_symbol_post),
            (kind::SERVICE_DOC, &service_doc_sect),
            (kind::COMPILER_REF_FST, &compiler_ref_fst),
            (kind::COMPILER_REF_POST, &compiler_ref_post),
        ];

        let mut offset = (format::HEADER_LEN + format::DIR_ENTRY_LEN * sections.len()) as u64;
        let mut dir_entries: Vec<(u32, u64, u64)> = Vec::with_capacity(sections.len());
        for (k, data) in &sections {
            offset = format::align8(offset);
            dir_entries.push((*k, offset, data.len() as u64));
            offset += data.len() as u64;
        }

        let header = format::encode_header(&format::Header {
            section_count: sections.len() as u32,
            doc_count: n as u64,
            created_unix: self.created_unix,
            flags: 0,
        });

        let file = File::create(&self.tmp_path)?; // truncates the placeholder
        let mut w = BufWriter::new(file);
        w.write_all(&header)?;
        for (k, off, len) in &dir_entries {
            put_u32_buf(&mut w, *k)?;
            put_u32_buf(&mut w, 0)?; // pad
            put_u64_buf(&mut w, *off)?;
            put_u64_buf(&mut w, *len)?;
        }
        let mut pos = (format::HEADER_LEN + format::DIR_ENTRY_LEN * sections.len()) as u64;
        const ZEROS: [u8; 8] = [0; 8];
        for ((_, data), (_, off, _)) in sections.iter().zip(dir_entries.iter()) {
            while pos < *off {
                let n = (*off - pos).min(8) as usize;
                w.write_all(&ZEROS[..n])?;
                pos += n as u64;
            }
            w.write_all(data)?;
            pos += data.len() as u64;
        }
        w.flush()?;
        if !self.skip_dict {
            w.get_ref().sync_all()?;
        }
        drop(w);

        fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        info!(path = ?self.final_path, docs = n, "shard written");
        Ok(self.final_path.clone())
    }
}

fn put_u32_buf(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_u64_buf(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn build_ngram_index(map: &BTreeMap<Vec<u8>, Vec<u32>>) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut post: Vec<u8> = Vec::new();
    let mut b = MapBuilder::memory();
    for (gram, docs) in map {
        let payload = encode_doc_postings(docs);
        let off = post.len() as u64;
        put_u32(&mut post, payload.len() as u32);
        post.extend_from_slice(&payload);
        b.insert(gram, off).map_err(to_io)?;
    }
    Ok((b.into_inner().map_err(to_io)?, post))
}

/// SYM payload per entry: varint(doc_delta), varint(line), u8 kind,
/// varint(scope_off into STRINGS blob).
fn build_sym_index(
    map: &BTreeMap<Vec<u8>, Vec<(u32, u32, u8, u32)>>,
) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut post: Vec<u8> = Vec::new();
    let mut b = MapBuilder::memory();
    for (name, entries) in map {
        let mut payload = Vec::new();
        let mut prev = 0u32;
        for (docid, line, kind, scope_off) in entries {
            write_varint(&mut payload, (*docid - prev) as u64);
            prev = *docid;
            write_varint(&mut payload, *line as u64);
            payload.push(*kind);
            write_varint(&mut payload, *scope_off as u64);
        }
        let off = post.len() as u64;
        put_u32(&mut post, payload.len() as u32);
        post.extend_from_slice(&payload);
        b.insert(name, off).map_err(to_io)?;
    }
    Ok((b.into_inner().map_err(to_io)?, post))
}

/// CALL payload per entry: varint(doc_delta), varint(caller_off into
/// STRINGS blob), varint(line).
fn build_call_index(
    map: &BTreeMap<Vec<u8>, Vec<(u32, u32, u32)>>,
) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut post: Vec<u8> = Vec::new();
    let mut b = MapBuilder::memory();
    for (callee, entries) in map {
        let mut payload = Vec::new();
        let mut prev = 0u32;
        for (docid, caller_off, line) in entries {
            write_varint(&mut payload, (*docid - prev) as u64);
            prev = *docid;
            write_varint(&mut payload, *caller_off as u64);
            write_varint(&mut payload, *line as u64);
        }
        let off = post.len() as u64;
        put_u32(&mut post, payload.len() as u32);
        post.extend_from_slice(&payload);
        b.insert(callee, off).map_err(to_io)?;
    }
    Ok((b.into_inner().map_err(to_io)?, post))
}

/// Zstd level for per-doc graph payloads (independent frames, no shared
/// dictionary, so any single doc can be decoded and compacted in isolation).
pub(crate) const GRAPH_ZSTD_LEVEL: i32 = 3;

/// Deterministic independent zstd compression of one serialized graph.
pub(crate) fn compress_graph(raw: &[u8]) -> io::Result<Vec<u8>> {
    zstd::stream::encode_all(raw, GRAPH_ZSTD_LEVEL).map_err(to_io)
}

/// Build the GRAPH_DOC section from per-doc slots: (n+1) u64 offsets
/// relative to the section start, then the concatenated slots.
pub(crate) fn build_graph_doc_section(blobs: &[Vec<u8>]) -> io::Result<Vec<u8>> {
    let table_len = blobs
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| crate::invalid("GRAPH_DOC table overflow"))?;
    let total: u64 = blobs
        .iter()
        .try_fold(table_len as u64, |acc, b| acc.checked_add(b.len() as u64))
        .ok_or_else(|| crate::invalid("GRAPH_DOC size overflow"))?;
    if total > usize::MAX as u64 {
        return Err(crate::invalid("GRAPH_DOC section too large"));
    }
    let mut out = Vec::with_capacity(total as usize);
    let mut off = table_len as u64;
    put_u64(&mut out, off);
    for b in blobs {
        off += b.len() as u64;
        put_u64(&mut out, off);
    }
    for b in blobs {
        out.extend_from_slice(b);
    }
    Ok(out)
}

/// Whether `add_doc` marks a doc `HAS_GRAPH` by default. An artifact with
/// graph nodes, refs or imports is graph-backed; callers that need to mark an
/// empty graph (or clear the flag on a non-empty one) use `add_doc_with_graph`.
pub(crate) fn default_has_graph(art: &ExtractedArtifact) -> bool {
    !art.graph.nodes.is_empty() || !art.graph.refs.is_empty() || !art.graph.imports.is_empty()
}

/// Conservative lookup keys for an import module: the raw module itself plus
/// a small set of normalized forms (quotes/angle brackets and leading `./`
/// stripped, backslashes to `/`, `::` to `/`, code extension dropped, dotted
/// Python module to slash path). Query filters any false positives.
pub(crate) fn import_key_variants(module: &str) -> Vec<Vec<u8>> {
    let mut set = std::collections::BTreeSet::<Vec<u8>>::new();
    if module.is_empty() {
        return Vec::new();
    }
    set.insert(module.as_bytes().to_vec());
    let unquoted = module.trim().trim_matches(['"', '\'', '`']);
    let unquoted = unquoted
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(unquoted);
    let mut base = unquoted.replace('\\', "/");
    while let Some(rest) = base.strip_prefix("./") {
        base = rest.to_string();
    }
    if !base.is_empty() {
        set.insert(base.as_bytes().to_vec());
    }
    if base.contains("::") {
        let slash = base.replace("::", "/");
        if let Some(stem) = strip_code_ext(&slash) {
            set.insert(stem.into_bytes());
        }
        set.insert(slash.into_bytes());
    } else if let Some(stem) = strip_code_ext(&base) {
        set.insert(stem.into_bytes());
    }
    if !base.contains("::")
        && !base.contains('/')
        && strip_code_ext(&base).is_none()
        && base.contains('.')
    {
        set.insert(base.replace('.', "/").into_bytes());
    }
    set.into_iter()
        .filter(|k: &Vec<u8>| !k.is_empty())
        .collect()
}

fn strip_code_ext(path: &str) -> Option<String> {
    for ext in [
        ".pyi", ".tsx", ".jsx", ".mjs", ".cjs", ".hpp", ".cpp", ".py", ".rs", ".ts", ".js", ".go",
        ".java", ".cc", ".cxx", ".h", ".c",
    ] {
        if let Some(stem) = path.strip_suffix(ext) {
            if !stem.is_empty() {
                return Some(stem.to_string());
            }
        }
    }
    None
}

/// REF / IMPORT payload per entry: varint(doc_delta), varint(ref/import idx).
/// Repeats of one docid in a list are allowed (doc_delta = 0).
fn build_pair_index(map: &BTreeMap<Vec<u8>, Vec<(u32, u32)>>) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut post: Vec<u8> = Vec::new();
    let mut b = MapBuilder::memory();
    for (key, entries) in map {
        let mut payload = Vec::new();
        let mut prev = 0u32;
        for (docid, idx) in entries {
            write_varint(&mut payload, (*docid - prev) as u64);
            prev = *docid;
            write_varint(&mut payload, *idx as u64);
        }
        let off = post.len() as u64;
        put_u32(&mut post, payload.len() as u32);
        post.extend_from_slice(&payload);
        b.insert(key, off).map_err(to_io)?;
    }
    Ok((b.into_inner().map_err(to_io)?, post))
}

impl Drop for ShardWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = fs::remove_file(&self.tmp_path);
        }
        self.remove_spill_scratch();
    }
}

/// Per-segment-doc sidecar record: `u32 sym_count, sym_count*u32 scope_off`,
/// `u32 call_count, call_count*u32 caller_off` (segment STRINGS cstr offsets
/// in `art.symbols` / `art.calls` order, so the final merge can intern
/// strings in the exact order the unspilled writer did).
pub(crate) fn write_cstr_record(
    w: &mut impl Write,
    soffs: &[u32],
    coffs: &[u32],
) -> io::Result<()> {
    w.write_all(&(soffs.len() as u32).to_le_bytes())?;
    for &o in soffs {
        w.write_all(&o.to_le_bytes())?;
    }
    w.write_all(&(coffs.len() as u32).to_le_bytes())?;
    for &o in coffs {
        w.write_all(&o.to_le_bytes())?;
    }
    Ok(())
}

pub(crate) fn read_cstr_record(r: &mut impl Read) -> io::Result<(Vec<u32>, Vec<u32>)> {
    const MAX_PER_DOC: usize = 10_000_000;
    fn read_vec<R: Read>(r: &mut R, b4: &mut [u8; 4]) -> io::Result<Vec<u32>> {
        r.read_exact(b4)?;
        let n = u32::from_le_bytes(*b4) as usize;
        if n > MAX_PER_DOC {
            return Err(crate::invalid("cstr sidecar: count out of range"));
        }
        let mut raw = vec![0u8; n * 4];
        r.read_exact(&mut raw)?;
        Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    let mut b4 = [0u8; 4];
    let soffs = read_vec(r, &mut b4)?;
    let coffs = read_vec(r, &mut b4)?;
    Ok((soffs, coffs))
}

/// Convert spilled batch files into segment `.cidx` shards in parallel over
/// dedicated scoped threads (no global rayon pool). Returns per-batch
/// results in batch index order regardless of thread completion order, so
/// the final merge is deterministic and parallel-safe.
fn build_segments_parallel(
    scratch: &Path,
    batch_count: usize,
    threads: usize,
    created_unix: u64,
    casefold_enabled: bool,
    repos: &[String],
) -> Vec<io::Result<(PathBuf, PathBuf)>> {
    let results: Vec<Mutex<Option<io::Result<(PathBuf, PathBuf)>>>> =
        (0..batch_count).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = threads.max(1).min(batch_count.max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let results_ref = &results;
            let next_ref = &next;
            scope.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= batch_count {
                    break;
                }
                let res = build_one_segment(
                    scratch,
                    i,
                    created_unix,
                    casefold_enabled,
                    repos,
                );
                *results_ref[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
            });
        }
    });
    results
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .unwrap_or_else(|| Err(crate::invalid("segment worker produced no result")))
        })
        .collect()
}

fn build_one_segment(
    scratch: &Path,
    batch_idx: usize,
    created_unix: u64,
    casefold_enabled: bool,
    repos: &[String],
) -> io::Result<(PathBuf, PathBuf)> {
    let batch_path = scratch.join(format!("batch-{batch_idx:08}.bin"));
    let f = File::open(&batch_path)?;
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let docs: Vec<PendingDoc> = bincode::deserialize_from(&mut r).map_err(to_io)?;
    let seg_cidx = scratch.join(format!("seg-{batch_idx:08}.cidx"));
    let sidecar = scratch.join(format!("seg-{batch_idx:08}.cstr"));
    let mut w = ShardWriter::for_segment(seg_cidx.clone(), sidecar.clone(), created_unix, casefold_enabled);
    w.docs = docs;
    let out = w.finish_unspilled(repos)?;
    Ok((out, sidecar))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casefold_env_switch_values() {
        assert_eq!(CASEFOLD_INDEX_ENV, "INDEXIO_CASEFOLD_INDEX");
        // Unset env (None) must disable; explicit off values disable.
        assert!(!casefold_opt_enabled(None), "unset INDEXIO_CASEFOLD_INDEX disables casefold");
        for on in ["1", "true", "TRUE", "True", "on", "ON", "yes", "YES", " 1 ", "\ttrue\n"] {
            assert!(casefold_opt_enabled(Some(on)), "{on} should enable");
        }
        for off in ["", "0", "false", "FALSE", "off", "OFF", "no", "2", "enable", "y", "tru", " false ", "off "] {
            assert!(!casefold_opt_enabled(Some(off)), "{off:?} should disable");
        }

        // Explicit programmatic setter overrides default either way, and
        // disabled plane writes empty 19/20 with casefold_complete=false.
        let dir = tempfile::tempdir().unwrap();
        let (m, c, a) = simple_doc(0, "src/case.rs", "HelloWorld Foobar\n");
        let mut w = ShardWriter::new(dir.path()).unwrap();
        if std::env::var(CASEFOLD_INDEX_ENV).is_err() {
            assert!(!w.casefold_index_enabled(), "default writer must be casefold-off");
        }
        w.set_casefold_index(true);
        assert!(w.casefold_index_enabled());
        w.add_doc(&m, &c, &a).unwrap();
        let p_on = w.finish(&["r".into()]).unwrap();
        let s_on = crate::Shard::open(&p_on).unwrap();
        assert!(s_on.has_casefold_index() && s_on.meta().casefold_complete);
        assert!(!s_on.casefold_posting_doc_ids(b"hel").is_empty());

        let mut w2 = ShardWriter::new(dir.path()).unwrap();
        w2.set_casefold_index(false);
        assert!(!w2.casefold_index_enabled());
        w2.add_doc(&m, &c, &a).unwrap();
        let p_off = w2.finish(&["r".into()]).unwrap();
        let s_off = crate::Shard::open(&p_off).unwrap();
        assert!(!s_off.has_casefold_index() && !s_off.meta().casefold_complete);
        assert!(s_off.casefold_posting_doc_ids(b"hel").is_empty());
    }

    fn simple_doc(repo_id: u32, path: &str, body: &str) -> (DocMeta, Vec<u8>, ExtractedArtifact) {
        let content = body.as_bytes().to_vec();
        let art = ExtractedArtifact {
            ngrams: content.windows(3).map(|w| w.to_vec()).collect(),
            raw_len: content.len() as u32,
            lang: indexio_types::Lang::Rust,
            ..Default::default()
        };
        let meta = DocMeta {
            blob: indexio_types::BlobId::from_content(&content),
            repo_id,
            path: path.to_string(),
            lang: indexio_types::Lang::Rust,
            raw_len: content.len() as u32,
        };
        (meta, content, art)
    }

    #[test]
    fn failed_spilled_finish_removes_scratch_and_temp_files() {
        for corrupt_first in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_spill_threshold_bytes(64);
            w.set_spill_threads(3);
            for i in 0..30u32 {
                let (m, c, a) = simple_doc(0, &format!("src/f{}.rs", i % 12), &format!("fn body_{i}() {{}} // some trigram text\n"));
                w.add_doc(&m, &c, &a).unwrap();
            }
            assert!(w.batch_count >= 4, "test must force several batches");
            let target = if corrupt_first {
                w.spill_dir.join("batch-00000000.bin")
            } else {
                w.spill_dir.join(format!("batch-{:08}.bin", w.batch_count - 1))
            };
            fs::write(&target, b"corrupt not bincode at all").unwrap();

            let err = w.finish(&["r".into()]).unwrap_err();
            assert!(err.to_string().contains("corrupt") || err.kind() == io::ErrorKind::InvalidData, "{err}");
            let leftovers: Vec<_> = fs::read_dir(dir.path()).unwrap().flatten().map(|e| e.file_name()).collect();
            assert!(leftovers.is_empty(), "failed finish left files/dirs: {leftovers:?}");

            // Subsequent write and compaction in the same dir work normally.
            let mut w2 = ShardWriter::new(dir.path()).unwrap();
            let (m, c, a) = simple_doc(0, "src/ok.rs", "fn ok() {}\n");
            w2.add_doc(&m, &c, &a).unwrap();
            w2.finish(&["r".into()]).unwrap();
            let mut set = crate::ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(set.len(), 1);
            set.merge(dir.path(), 1).unwrap();
            assert_eq!(set.len(), 1);
        }
    }

    #[test]
    fn verbatim_raw_and_zstd_graph_slots_spill_byte_identically() {
        use crate::format::DOC_FLAG_GRAPH_ZSTD;
        let items: Vec<_> = (0..80u32).map(|i| {
            let (m, c, mut a) = simple_doc(i % 2, &format!("src/v{}.rs", i % 20), &format!("verbatim graph body {i} trigrams\n"));
            a.graph.nodes.push(indexio_types::GraphNode {
                parent: None, name: format!("n{i}"), qualified_name: format!("n{i}"),
                kind: indexio_types::SymbolKind::Fn, start_byte: 0, end_byte: 10,
                start_line: 1, end_line: 1, col: 0, end_col: 10, signature: "fn n()".into(),
                param_count: (i % 3) as u32, flags: 0,
            });
            let flags = match i % 4 {
                0 => 0,
                1 => crate::DOC_FLAG_HAS_GRAPH, // raw bincode slot
                _ => crate::DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD,
            };
            (m, c, a, flags)
        }).collect();

        let run_writer = |spill: bool, threads: usize| -> Vec<u8> {
            let d = tempfile::tempdir().unwrap();
            let mut w = ShardWriter::new(d.path()).unwrap();
            w.set_created_unix(4242);
            if spill {
                w.set_spill_max_docs(3);
                w.set_spill_threshold_bytes(300);
                w.set_spill_threads(threads);
            } else {
                w.set_spill_threshold_bytes(usize::MAX);
            }
            for (m, c, a, flags) in &items {
                let slot = if *flags & crate::DOC_FLAG_HAS_GRAPH != 0 {
                    let raw = bincode::serialize(&a.graph).unwrap();
                    if *flags & DOC_FLAG_GRAPH_ZSTD != 0 {
                        compress_graph(&raw).unwrap()
                    } else {
                        raw
                    }
                } else {
                    Vec::new()
                };
                w.add_doc_with_graph_slot(m, c, a, slot, *flags, true, true).unwrap();
            }
            let p = w.finish(&["r0".into(), "r1".into()]).unwrap();
            fs::read(p).unwrap()
        };
        assert_eq!(run_writer(true, 1), run_writer(false, 1));
        assert_eq!(run_writer(true, 4), run_writer(false, 1));
    }
}
