//! Binary-quantized flat vector index sidecar.
//!
//! On-disk (v2): `<dir>/<model_id>.civec`
//! (pipeline passes `<data_dir>/vec`):
//! ```text
//! magic "CIVEC002" (8B) | u32 dim | u32 n_rows | u32 n_deleted
//! | u64 meta_len | bincode Vec<VecRowMeta>
//! | zero pad to an 8-byte boundary
//! | n_rows x dim f32 (little-endian) vectors
//! | n_rows x ceil(dim/8) binary sign-bit codes
//! | u64 tomb_len | bincode sorted Vec<u32> tombstones
//! ```
//! v1 files (`CIVEC001`, unpadded) are still opened, into owned memory.
//!
//! Newer segments are v3 (`CIVEC003`): the same header and
//! meta block, then `n_rows` f32 per-row scales, `n_rows x dim` **int8**
//! rows (`x = q * scale`, scale = max|x| / 127 per row), the binary codes
//! and the tombstones. A row is 2 KB instead of 8 at dim 2048, the rescore
//! reads a quarter of the bytes, and the score is `scale * dot(q, row_i8)`.
//! The quantisation round-trips exactly through a compaction (the maximum
//! component maps to 127, every other one to the same integer again). v2
//! files stay readable; `create_with_options` (the legacy f32 HNSW full
//! build) still writes v2 and its `CIHNSW1` graph.
//!
//! v3 segments at or above the HNSW threshold (`IndexOptions`, default
//! 1,000,000 rows or `INDEXIO_HNSW_THRESHOLD`) carry a per-segment
//! `<segment stem>.cihnsw` sidecar in `CIHNSW2` format: one HNSW graph built
//! with concurrent shared-graph parallel insertion and walked over the mapped int8
//! rows (`scale * dot(q, i8)`),
//! then rescored exactly. Sidecars are bound to the segment's byte length
//! and mtime and are optional on open: missing, stale or corrupt sidecars
//! fall back to the flat binary-code prescan. Tombstoned rows are filtered
//! from ANN candidates; repo-filtered search keeps the exact repo-run prescan.
//!
//! Opening a v2 or v3 file memory-maps it: the vector block is never
//! copied and the row metadata is read where it lies (`rowmeta`: one walk
//! of the meta block at open, four heap bytes per row afterwards), so a
//! multi-GB index costs a few MB of heap and a query touches just the
//! binary codes plus the rescored candidates. The mapping is the crate's
//! single `unsafe` site (`mapped`), under the same policy as indexio-index
//! shards: the file is immutable after its atomic rename.
//!
//! Tombstones are a bincode sorted `Vec<u32>` rather than a
//! `RoaringBitmap` to avoid a new dependency; the `.civec` file is a
//! rebuildable sidecar, so the encoding is internal to this crate.
//!
//! Query: hamming-distance prescan on the binary codes keeps the top
//! `max(k*8, 256)` candidates (capped at live rows), rescores with exact
//! f32 dot, returns top k. Tombstoned rows are skipped.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bm25::Bytes;
use crate::embed::dot;
use crate::hnsw::{Hnsw, HnswOptions, QuantHnsw};
use crate::rowmeta::{BlockError, MetaStore};
use crate::spool::Spool;

pub use crate::rowmeta::RowMeta;

const MAGIC_V1: &[u8; 8] = b"CIVEC001";
const MAGIC: &[u8; 8] = b"CIVEC002";
const MAGIC_V3: &[u8; 8] = b"CIVEC003";

/// Per-row symmetric int8 quantisation: the row's int8 values replace the
/// contents of `q` (as the bytes a segment stores) and its scale is
/// returned, with `x ≈ q * scale`.
fn quantize_into(v: &[f32], q: &mut Vec<u8>) -> f32 {
    q.clear();
    let amax = v.iter().fold(0f32, |m, &x| m.max(x.abs()));
    if amax == 0.0 {
        q.resize(v.len(), 0);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    q.extend(v.iter().map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    scale
}

/// `scale * dot(q, row)` for an int8 row. Four independent accumulators
/// break the serial FP-add latency chain (fixed order, so deterministic).
fn dot_i8(q: &[f32], row: &[i8], scale: f32) -> f32 {
    debug_assert_eq!(q.len(), row.len());
    let n = q.len().min(row.len());
    let mut acc = [0.0f32; 4];
    let mut i = 0usize;
    while i + 4 <= n {
        acc[0] += q[i] * row[i] as f32;
        acc[1] += q[i + 1] * row[i + 1] as f32;
        acc[2] += q[i + 2] * row[i + 2] as f32;
        acc[3] += q[i + 3] * row[i + 3] as f32;
        i += 4;
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    while i < n {
        sum += q[i] * row[i] as f32;
        i += 1;
    }
    sum * scale
}

/// Environment override for the HNSW build threshold (rows).
pub const HNSW_THRESHOLD_ENV: &str = "INDEXIO_HNSW_THRESHOLD";

/// Options for [`VecIndex::create_with_options`] (additive).
#[derive(Clone, Debug)]
pub struct IndexOptions {
    /// Build + save an HNSW `.cihnsw` sidecar when the row count is at or
    /// above this threshold. Default: `HnswOptions::default().threshold`
    /// (1,000,000 rows), overridable with `INDEXIO_HNSW_THRESHOLD`.
    /// Int8 segment sidecars build with concurrent parallel insertion over the mapped
    /// int8 rows; the legacy f32 `create_with_options` graph builds serially.
    pub hnsw_threshold: usize,
}

impl Default for IndexOptions {
    fn default() -> Self {
        let from_env = std::env::var(HNSW_THRESHOLD_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        IndexOptions {
            hnsw_threshold: from_env.unwrap_or(HnswOptions::default().threshold),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VecRowMeta {
    pub chunk_hash: [u8; 16],
    pub repo: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
}

/// Binary sign-bit code: bit i set iff `v[i] >= 0.0`.
fn encode_code(v: &[f32]) -> Vec<u8> {
    let mut code = Vec::new();
    encode_code_into(v, &mut code);
    code
}

/// [`encode_code`] into a buffer the caller keeps between rows.
fn encode_code_into(v: &[f32], code: &mut Vec<u8>) {
    code.clear();
    code.resize(v.len().div_ceil(8), 0);
    for (i, &x) in v.iter().enumerate() {
        if x >= 0.0 {
            code[i / 8] |= 1 << (i % 8);
        }
    }
}

/// Smallest row range worth a rayon task in the binary prescan.
const PRESCAN_MIN_RANGE: usize = 8192;

/// Hamming distance between two binary codes (u64 chunks + byte tail).
fn hamming(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    let mut d = 0u32;
    for (x, y) in (&mut ca).zip(&mut cb) {
        let x = u64::from_le_bytes(x.try_into().unwrap());
        let y = u64::from_le_bytes(y.try_into().unwrap());
        d += (x ^ y).count_ones();
    }
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        d += (x ^ y).count_ones();
    }
    d
}

/// Candidates a prescan holds before it cuts them back to its pool.
const PRESCAN_BATCH: usize = 1024;

/// The `pool` smallest `(distance, row)` pairs over `rows`, in no
/// particular order: what collecting a pair for every row and selecting
/// the `pool` smallest gives, without the pair per row (8 MB of scratch
/// per query at a million rows). The candidates are cut back to the pool
/// whenever a batch has gathered, and a row behind the worst pair kept by
/// the last cut is dropped on one comparison: `pool` pairs before it are
/// already known, so it cannot be one of the `pool` smallest.
fn prescan_best(rows: impl Iterator<Item = u32>, pool: usize, dist: impl Fn(u32) -> u32) -> Vec<(u32, u32)> {
    let pool = pool.max(1);
    let cap = (pool * 2).max(PRESCAN_BATCH);
    let mut best: Vec<(u32, u32)> = Vec::new();
    let mut worst = (u32::MAX, u32::MAX);
    for r in rows {
        let cand = (dist(r), r);
        if cand > worst {
            continue;
        }
        if best.len() == cap {
            best.select_nth_unstable(pool - 1);
            best.truncate(pool);
            worst = best[pool - 1];
            if cand > worst {
                continue;
            }
        }
        if best.capacity() == 0 {
            best.reserve_exact(cap);
        }
        best.push(cand);
    }
    if best.len() > pool {
        best.select_nth_unstable(pool - 1);
        best.truncate(pool);
    }
    best
}

// ---------------------------------------------------------------------------
// Memory-mapped storage (the crate's only unsafe)
// ---------------------------------------------------------------------------

#[allow(unsafe_code)]
mod mapped {
    use std::fs::File;
    use std::io;
    use std::sync::Arc;

    use memmap2::Mmap;

    /// Map a `.civec` file read-only. The mapping is shared by the vector
    /// blocks and the row metadata of the segment.
    ///
    /// # Safety (why this is sound)
    /// `memmap2` is unsafe because another process could mutate the file
    /// under the mapping. `.civec` files are written to a temp path and
    /// atomically renamed into place; they are never modified in place
    /// (tombstones go to a side file), so the mapping cannot be invalidated
    /// by this crate's own writers.
    pub fn map_file(file: &File) -> io::Result<Arc<Mmap>> {
        Ok(Arc::new(unsafe { Mmap::map(file)? }))
    }

    /// The vector and code blocks of a mapped v2 `.civec`.
    pub struct MappedVectors {
        map: Arc<Mmap>,
        vec_off: usize,
        n_f32: usize,
        code_off: usize,
        code_len: usize,
    }

    impl MappedVectors {
        /// Validate that `[vec_off, vec_off + 4*n_f32)` and
        /// `[code_off, code_off + code_len)` lie inside `map` and that the
        /// vector block is 4-byte aligned in memory.
        pub fn new(
            map: Arc<Mmap>,
            vec_off: usize,
            n_f32: usize,
            code_off: usize,
            code_len: usize,
        ) -> io::Result<Self> {
            let vec_end = vec_off
                .checked_add(n_f32.checked_mul(4).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            let code_end = code_off.checked_add(code_len).ok_or_else(bad)?;
            if vec_end > map.len() || code_end > map.len() {
                return Err(bad());
            }
            if (map.as_ptr() as usize + vec_off) % 4 != 0 {
                return Err(bad());
            }
            Ok(MappedVectors {
                map,
                vec_off,
                n_f32,
                code_off,
                code_len,
            })
        }

        /// The vector block as `&[f32]` (little-endian file on a
        /// little-endian host; alignment checked in `new`).
        #[cfg(target_endian = "little")]
        pub fn vectors(&self) -> &[f32] {
            let ptr = self.map[self.vec_off..].as_ptr() as *const f32;
            unsafe { std::slice::from_raw_parts(ptr, self.n_f32) }
        }

        pub fn codes(&self) -> &[u8] {
            &self.map[self.code_off..self.code_off + self.code_len]
        }
    }

    /// The blocks of a mapped v3 `.civec`: per-row scales, int8 rows and
    /// binary codes.
    pub struct MappedQuant {
        map: Arc<Mmap>,
        scale_off: usize,
        q_off: usize,
        n_rows: usize,
        dim: usize,
        code_off: usize,
        code_len: usize,
    }

    impl MappedQuant {
        pub fn new(
            map: Arc<Mmap>,
            scale_off: usize,
            q_off: usize,
            n_rows: usize,
            dim: usize,
            code_off: usize,
            code_len: usize,
        ) -> io::Result<Self> {
            let scale_end = scale_off.checked_add(n_rows.checked_mul(4).ok_or_else(bad)?).ok_or_else(bad)?;
            let q_end = q_off.checked_add(n_rows.checked_mul(dim).ok_or_else(bad)?).ok_or_else(bad)?;
            let code_end = code_off.checked_add(code_len).ok_or_else(bad)?;
            if scale_end > map.len() || q_end > map.len() || code_end > map.len() {
                return Err(bad());
            }
            if (map.as_ptr() as usize + scale_off) % 4 != 0 {
                return Err(bad());
            }
            Ok(MappedQuant { map, scale_off, q_off, n_rows, dim, code_off, code_len })
        }

        #[cfg(target_endian = "little")]
        pub fn scales(&self) -> &[f32] {
            let ptr = self.map[self.scale_off..].as_ptr() as *const f32;
            unsafe { std::slice::from_raw_parts(ptr, self.n_rows) }
        }

        pub fn row(&self, r: usize) -> &[i8] {
            let bytes = self.row_bytes(r);
            // i8 and u8 have the same layout
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, self.dim) }
        }

        /// The int8 row as the bytes the file holds (what a compaction copies).
        pub fn row_bytes(&self, r: usize) -> &[u8] {
            let start = self.q_off + r * self.dim;
            &self.map[start..start + self.dim]
        }

        pub fn codes(&self) -> &[u8] {
            &self.map[self.code_off..self.code_off + self.code_len]
        }
    }

    fn bad() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, "civec: mapped block out of bounds")
    }
}

use mapped::{map_file, MappedQuant, MappedVectors};

/// Where the vector + code blocks live.
enum Storage {
    Owned { vectors: Vec<f32>, codes: Vec<u8> },
    Mapped(MappedVectors),
    /// v3: int8 rows + per-row scales.
    Quant(MappedQuant),
}

/// Flat binary-quantized vector index with exact rescore.
pub struct VecIndex {
    path: PathBuf,
    dim: usize,
    /// Row metadata (read in place for a mapped segment) with the runs of
    /// consecutive rows of one file and of one repo: a compaction writes
    /// rows grouped by repo, so a repo-scoped search scans one run instead
    /// of testing every row.
    metas: MetaStore,
    /// n_rows * dim f32 (row-major) and n_rows * ceil(dim/8) codes.
    store: Storage,
    tombstones: BTreeSet<u32>,
    /// Legacy f32 HNSW ANN graph; `None` below threshold / when absent.
    hnsw: Option<Hnsw>,
    /// Per-segment int8 HNSW graph over mapped quantized rows.
    pub(crate) quant_hnsw: Option<QuantHnsw>,
    /// `(len, mtime_ns)` read from the exact `File` handle this segment was
    /// mmap'd from (before mapping); never re-stat'ed from `path` to identify
    /// the mapping. `None` for non-mapped / non-v3-owned stores.
    file_handle_stamp: Option<(u64, u64)>,
    /// Lazily built flat table of `[start, end, run_start_row]` records sorted
    /// by `(repo_name, start)`: one allocation at first repo lookup, and each
    /// repo's runs are a contiguous borrowed slice found by binary search.
    repo_ranges_cache: std::sync::OnceLock<Vec<[u32; 3]>>,
    #[cfg(test)]
    pub(crate) ann_queries: std::sync::atomic::AtomicUsize,
}

/// The row metadata of a mapped segment: read in place from
/// `map[at..at + len]`, or (a block too large for `u32` record offsets)
/// deserialized as before. Errors are the ones the deserializer gave.
fn open_metas(map: &Arc<Mmap>, at: usize, len: usize, n_rows: usize, path: &Path) -> anyhow::Result<MetaStore> {
    let bad = || anyhow!("{}: corrupt .civec file", path.display());
    let end = at.checked_add(len).filter(|&e| e <= map.len()).ok_or_else(bad)?;
    match MetaStore::in_place(Bytes::Mapped { map: Arc::clone(map), start: at, end }, n_rows) {
        Ok(m) => Ok(m),
        Err(BlockError::Corrupt) => Err(bad()),
        Err(BlockError::Count(_)) => Err(anyhow!("meta count != n_rows")),
        Err(BlockError::TooLarge) => {
            let metas: Vec<VecRowMeta> = bincode::deserialize(&map[at..end]).map_err(|_| bad())?;
            ensure!(metas.len() == n_rows, "meta count != n_rows");
            Ok(MetaStore::owned(metas))
        }
    }
}

impl VecIndex {
    pub(crate) fn file_path(dir: &Path, model_id: &str) -> PathBuf {
        dir.join(format!("{model_id}.civec"))
    }

    fn hnsw_path(dir: &Path, model_id: &str) -> PathBuf {
        dir.join(format!("{model_id}.cihnsw"))
    }

    fn code_bytes(&self) -> usize {
        self.dim.div_ceil(8)
    }

    /// The f32 row block, when the store has one (v1/v2; `None` for int8).
    fn vectors(&self) -> Option<&[f32]> {
        match &self.store {
            Storage::Owned { vectors, .. } => Some(vectors),
            Storage::Mapped(m) => Some(m.vectors()),
            Storage::Quant(_) => None,
        }
    }

    fn codes(&self) -> &[u8] {
        match &self.store {
            Storage::Owned { codes, .. } => codes,
            Storage::Mapped(m) => m.codes(),
            Storage::Quant(m) => m.codes(),
        }
    }

    /// Exact score of `q` against row `r` (cosine on unit vectors).
    fn score(&self, q: &[f32], r: usize) -> f32 {
        match &self.store {
            Storage::Owned { vectors, .. } => dot(q, &vectors[r * self.dim..(r + 1) * self.dim]),
            Storage::Mapped(m) => dot(q, &m.vectors()[r * self.dim..(r + 1) * self.dim]),
            Storage::Quant(m) => dot_i8(q, m.row(r), m.scales()[r]),
        }
    }

    /// Cosine-like distance `1 - x_a . x_b` between two dequantized int8 rows.
    fn quant_pair_dist(&self, a: u32, b: u32) -> f32 {
        let Storage::Quant(m) = &self.store else { return 0.0 };
        let (a, b) = (a as usize, b as usize);
        let (ra, rb) = (m.row(a), m.row(b));
        let mut acc = 0i32;
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            acc += i32::from(x) * i32::from(y);
        }
        1.0 - acc as f32 * m.scales()[a] * m.scales()[b]
    }

    /// Full build: writes `<dir>/<model_id>.civec` atomically (tmp+rename).
    /// Delegates to [`VecIndex::create_with_options`] with default options.
    pub fn create(
        dir: &Path,
        model_id: &str,
        dim: usize,
        rows: Vec<(VecRowMeta, Vec<f32>)>,
    ) -> anyhow::Result<Self> {
        Self::create_with_options(dir, model_id, dim, rows, &IndexOptions::default())
    }

    /// Full build with options. When
    /// `rows.len() >= opts.hnsw_threshold`, also builds a deterministic HNSW
    /// graph and saves `<dir>/<model_id>.cihnsw` alongside the v2 `.civec`;
    /// otherwise any stale `.cihnsw` is removed so a shrunken rebuild never
    /// picks up an outdated graph.
    pub fn create_with_options(
        dir: &Path,
        model_id: &str,
        dim: usize,
        rows: Vec<(VecRowMeta, Vec<f32>)>,
        opts: &IndexOptions,
    ) -> anyhow::Result<Self> {
        ensure!(dim > 0, "dim must be > 0");
        for (meta, v) in &rows {
            ensure!(
                v.len() == dim,
                "row {:?} has dim {}, expected {dim}",
                meta.path,
                v.len()
            );
        }
        fs::create_dir_all(dir)
            .with_context(|| format!("create vec dir {}", dir.display()))?;
        let mut vectors: Vec<f32> = Vec::with_capacity(rows.len() * dim);
        let mut codes: Vec<u8> = Vec::with_capacity(rows.len() * dim.div_ceil(8));
        let mut metas = Vec::with_capacity(rows.len());
        for (m, v) in rows {
            codes.extend(encode_code(&v));
            vectors.extend_from_slice(&v);
            metas.push(m);
        }
        let n_rows = metas.len();
        let idx = VecIndex {
            path: Self::file_path(dir, model_id),
            dim,
            metas: MetaStore::owned(metas),
            store: Storage::Owned { vectors, codes },
            tombstones: BTreeSet::new(),
            hnsw: None,
            quant_hnsw: None,
            file_handle_stamp: None,
            repo_ranges_cache: std::sync::OnceLock::new(),
            #[cfg(test)]
            ann_queries: std::sync::atomic::AtomicUsize::new(0),
        };
        idx.write_file()?;

        let hpath = Self::hnsw_path(dir, model_id);
        let hnsw = if n_rows >= opts.hnsw_threshold {
            let h = Hnsw::build_flat(dim, idx.vectors().expect("owned f32 store"), &HnswOptions::default());
            h.save(&hpath)
                .with_context(|| format!("save {}", hpath.display()))?;
            Some(h)
        } else {
            // Below threshold: flat path only; drop any stale graph sidecar.
            if hpath.exists() {
                fs::remove_file(&hpath).ok();
            }
            None
        };
        Ok(VecIndex { hnsw, ..idx })
    }

    /// Opens the index; `Ok(None)` if the file does not exist. v2 files are
    /// memory-mapped; v1 files are read into owned memory.
    pub fn open(dir: &Path, model_id: &str) -> anyhow::Result<Option<Self>> {
        let path = Self::file_path(dir, model_id);
        if !path.exists() {
            return Ok(None);
        }
        let mut idx = Self::open_file(path)?;
        // Load the HNSW sidecar if present. It is rebuildable,
        // so a corrupt or stale graph is ignored with a warning rather
        // than failing the open — search falls back to the flat BQ path.
        if matches!(idx.store, Storage::Quant(_)) {
            idx.load_quant_hnsw_sidecar();
        } else {
            let hpath = Self::hnsw_path(dir, model_id);
            idx.hnsw = if hpath.exists() {
                match Hnsw::load(&hpath) {
                    Ok(h) if h.n_nodes() == idx.raw_len() => Some(h),
                    Ok(h) => {
                        tracing::warn!(
                            "{}: stale .cihnsw ({} nodes, {} rows) — ignoring",
                            hpath.display(),
                            h.n_nodes(),
                            idx.raw_len()
                        );
                        None
                    }
                    Err(e) => {
                        tracing::warn!("{}: unreadable .cihnsw ({e:#}) — ignoring", hpath.display());
                        None
                    }
                }
            } else {
                None
            };
        }
        Ok(Some(idx))
    }

    fn open_file(path: PathBuf) -> anyhow::Result<Self> {
        let file = fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mut magic = [0u8; 8];
        {
            use std::io::Read as _;
            (&file).read_exact(&mut magic).map_err(|_| anyhow!("{}: truncated .civec", path.display()))?;
        }
        if &magic == MAGIC_V1 {
            let buf = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            return Self::parse_v1(path, &buf);
        }
        if &magic == MAGIC_V3 {
            return Self::open_v3(path, file);
        }
        ensure!(&magic == MAGIC, "{}: bad .civec magic", path.display());
        // Header + metas first (small), then map the whole file for the
        // vector/code blocks.
        let header_len = 8 + 4 + 4 + 4 + 8;
        let mut head = vec![0u8; header_len];
        {
            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut f = &file;
            f.seek(SeekFrom::Start(0))?;
            f.read_exact(&mut head).map_err(|_| anyhow!("{}: truncated .civec", path.display()))?;
        }
        let bad = || anyhow!("{}: corrupt .civec file", path.display());
        let dim = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let n_rows = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
        let n_deleted = u32::from_le_bytes(head[16..20].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(head[20..28].try_into().unwrap()) as usize;
        ensure!(dim > 0, "dim must be > 0");
        let vec_off = align8(header_len + meta_len);
        let n_f32 = n_rows.checked_mul(dim).ok_or_else(bad)?;
        let code_off = vec_off + n_f32 * 4;
        let code_len = n_rows.checked_mul(dim.div_ceil(8)).ok_or_else(bad)?;
        let map = map_file(&file).with_context(|| format!("map {}", path.display()))?;
        let mapped = MappedVectors::new(Arc::clone(&map), vec_off, n_f32, code_off, code_len)
            .with_context(|| format!("map {}", path.display()))?;
        let metas = open_metas(&map, header_len, meta_len, n_rows, &path)?;
        let bytes = &map[..];
        let mut off = code_off + code_len;
        let tomb_len = u64::from_le_bytes(
            bytes.get(off..off + 8).ok_or_else(bad)?.try_into().unwrap(),
        ) as usize;
        off += 8;
        let tombs: Vec<u32> =
            bincode::deserialize(bytes.get(off..off + tomb_len).ok_or_else(bad)?)
                .map_err(|_| bad())?;
        let mut tombstones: BTreeSet<u32> = tombs.into_iter().collect();
        ensure!(
            tombstones.len() == n_deleted,
            "n_deleted header != tombstone count"
        );
        tombstones.extend(read_tomb_side(&path));
        Ok(VecIndex {
            path,
            dim,
            metas,
            store: Storage::Mapped(mapped),
            tombstones,
            hnsw: None,
            quant_hnsw: None,
            file_handle_stamp: None,
            repo_ranges_cache: std::sync::OnceLock::new(),
            #[cfg(test)]
            ann_queries: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// v3: header | metas | pad | scales f32 | rows i8 | codes | tombs.
    fn open_v3(path: PathBuf, file: fs::File) -> anyhow::Result<Self> {
        let handle_stamp = file_sidecar_stamp(&file)?;
        let header_len = 8 + 4 + 4 + 4 + 8;
        let mut head = vec![0u8; header_len];
        {
            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut f = &file;
            f.seek(SeekFrom::Start(0))?;
            f.read_exact(&mut head).map_err(|_| anyhow!("{}: truncated .civec", path.display()))?;
        }
        let bad = || anyhow!("{}: corrupt .civec file", path.display());
        let dim = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let n_rows = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
        let n_deleted = u32::from_le_bytes(head[16..20].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(head[20..28].try_into().unwrap()) as usize;
        ensure!(dim > 0, "dim must be > 0");
        let scale_off = align8(header_len + meta_len);
        let q_off = scale_off + n_rows * 4;
        let code_off = align8(q_off + n_rows.checked_mul(dim).ok_or_else(bad)?);
        let code_len = n_rows.checked_mul(dim.div_ceil(8)).ok_or_else(bad)?;
        let map = map_file(&file).with_context(|| format!("map {}", path.display()))?;
        let mapped = MappedQuant::new(Arc::clone(&map), scale_off, q_off, n_rows, dim, code_off, code_len)
            .with_context(|| format!("map {}", path.display()))?;
        let metas = open_metas(&map, header_len, meta_len, n_rows, &path)?;
        let bytes = &map[..];
        let mut off = code_off + code_len;
        let tomb_len = u64::from_le_bytes(bytes.get(off..off + 8).ok_or_else(bad)?.try_into().unwrap()) as usize;
        off += 8;
        let tombs: Vec<u32> = bincode::deserialize(bytes.get(off..off + tomb_len).ok_or_else(bad)?).map_err(|_| bad())?;
        let mut tombstones: BTreeSet<u32> = tombs.into_iter().collect();
        ensure!(tombstones.len() == n_deleted, "n_deleted header != tombstone count");
        tombstones.extend(read_tomb_side(&path));
        ensure!(file_sidecar_stamp(&file)? == handle_stamp, "{}: segment file changed while mapping", path.display());
        Ok(VecIndex {
            path,
            dim,
            metas,
            store: Storage::Quant(mapped),
            tombstones,
            hnsw: None,
            quant_hnsw: None,
            file_handle_stamp: Some(handle_stamp),
            repo_ranges_cache: std::sync::OnceLock::new(),
            #[cfg(test)]
            ann_queries: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Open one segment file by path; v3 segments also load their HNSW sidecar
    /// when present and matching the segment file.
    pub fn open_segment(path: &Path) -> anyhow::Result<Self> {
        let mut idx = Self::open_file(path.to_path_buf())?;
        idx.load_quant_hnsw_sidecar();
        Ok(idx)
    }

    fn load_quant_hnsw_sidecar(&mut self) {
        self.load_quant_hnsw_sidecar_hooked(&|| {});
    }

    fn load_quant_hnsw_sidecar_hooked(&mut self, before_sidecar_read: &dyn Fn()) {
        self.quant_hnsw = None;
        if !matches!(self.store, Storage::Quant(_)) {
            return;
        }
        // Expected stamp comes from the opened File handle that was mmap'd,
        // never from a fresh stat of `path` (which could name a newer file).
        let Some(stamp) = self.file_handle_stamp else { return };
        let hpath = segment_hnsw_path(&self.path);
        if !hpath.exists() {
            return;
        }
        match segment_sidecar_stamp(&self.path) {
            Ok(cur) if cur == stamp => {}
            Ok(_) => {
                tracing::warn!("{}: segment replaced since mapping — ignoring .cihnsw", self.path.display());
                return;
            }
            Err(e) => {
                tracing::warn!("{}: cannot stat segment for .cihnsw ({e:#}) — ignoring sidecar", self.path.display());
                return;
            }
        }
        before_sidecar_read();
        match QuantHnsw::load(&hpath, stamp, self.raw_len(), self.dim) {
            Ok(h) if h.n_nodes() == self.raw_len() => {
                // Revalidate path identity after reading the sidecar and before
                // publishing the graph: a swap during load must not pair this
                // mapping with another segment's (or a swapped path's) graph.
                if segment_sidecar_stamp(&self.path).ok() == Some(stamp) {
                    self.quant_hnsw = Some(h);
                } else {
                    tracing::warn!("{}: segment changed during .cihnsw load — ignoring sidecar", self.path.display());
                }
            }
            Ok(h) => {
                tracing::warn!(
                    "{}: stale .cihnsw ({} nodes, {} rows) — ignoring",
                    hpath.display(),
                    h.n_nodes(),
                    self.raw_len()
                );
            }
            Err(e) => {
                tracing::warn!("{}: unreadable .cihnsw ({e:#}) — ignoring", hpath.display());
            }
        }
    }

    /// Write one segment file at `path` (tmp+rename): every row through a
    /// [`SegmentWriter`]. v3 segments at or above the HNSW threshold also get
    /// an HNSW sidecar. For callers that hold their rows anyway (tests, small
    /// segments); the pipeline feeds the writer itself.
    pub fn create_segment(
        path: &Path,
        dim: usize,
        rows: Vec<(VecRowMeta, Vec<f32>)>,
    ) -> anyhow::Result<()> {
        let mut w = SegmentWriter::new(path.parent().unwrap_or(Path::new(".")), dim)?;
        for (m, v) in rows {
            w.push(&m.as_row(), &v)?;
        }
        w.finish(path)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// v1 (`CIVEC001`, unpadded) reader: owned memory.
    fn parse_v1(path: PathBuf, buf: &[u8]) -> anyhow::Result<Self> {
        let bad = || anyhow!("{}: corrupt .civec file", path.display());
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> anyhow::Result<&[u8]> {
            let s = buf.get(*off..*off + n).ok_or_else(bad)?;
            *off += n;
            Ok(s)
        };
        ensure!(take(&mut off, 8)? == MAGIC_V1, "bad .civec magic");
        let dim = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
        let n_rows = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
        let n_deleted = u32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()) as usize;
        ensure!(dim > 0, "dim must be > 0");

        let meta_len = u64::from_le_bytes(take(&mut off, 8)?.try_into().unwrap()) as usize;
        let metas: Vec<VecRowMeta> = bincode::deserialize(take(&mut off, meta_len)?)
            .map_err(|_| bad())?;
        ensure!(metas.len() == n_rows, "meta count != n_rows");

        let vec_bytes = n_rows
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(bad)?;
        let vec_raw = take(&mut off, vec_bytes)?;
        let mut vectors = Vec::with_capacity(n_rows * dim);
        for c in vec_raw.chunks_exact(4) {
            vectors.push(f32::from_le_bytes(c.try_into().unwrap()));
        }

        let code_bytes = dim.div_ceil(8);
        let codes = take(&mut off, n_rows.checked_mul(code_bytes).ok_or_else(bad)?)?.to_vec();

        let tomb_len = u64::from_le_bytes(take(&mut off, 8)?.try_into().unwrap()) as usize;
        let tombs: Vec<u32> = bincode::deserialize(take(&mut off, tomb_len)?)
            .map_err(|_| bad())?;
        let mut tombstones: BTreeSet<u32> = tombs.into_iter().collect();
        ensure!(
            tombstones.len() == n_deleted,
            "n_deleted header != tombstone count"
        );
        tombstones.extend(read_tomb_side(&path));

        Ok(VecIndex {
            path,
            dim,
            metas: MetaStore::owned(metas),
            store: Storage::Owned { vectors, codes },
            tombstones,
            hnsw: None,
            quant_hnsw: None,
            file_handle_stamp: None,
            repo_ranges_cache: std::sync::OnceLock::new(),
            #[cfg(test)]
            ann_queries: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Serializes the full current state (rows + tombstones) as v2 via
    /// tmp+rename. Callers with a mapped store must drop the mapping first
    /// (`save_tombstones` does) — Windows refuses to replace a mapped file.
    fn write_file(&self) -> anyhow::Result<()> {
        let metas = self.metas.encode()?;
        let tombs: Vec<u32> = self.tombstones.iter().copied().collect();
        let tombs = bincode::serialize(&tombs)?;
        let vectors = self.vectors().ok_or_else(|| anyhow!("int8 segments are written by create_segment"))?;
        let codes = self.codes();
        let header_len = 8 + 4 + 4 + 4 + 8;
        let vec_off = align8(header_len + metas.len());

        let mut out = Vec::with_capacity(vec_off + vectors.len() * 4 + codes.len() + 8 + tombs.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.raw_len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.tombstones.len() as u32).to_le_bytes());
        out.extend_from_slice(&(metas.len() as u64).to_le_bytes());
        out.extend_from_slice(&metas);
        out.resize(vec_off, 0);
        for x in vectors {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(codes);
        out.extend_from_slice(&(tombs.len() as u64).to_le_bytes());
        out.extend_from_slice(&tombs);

        let tmp = self.path.with_extension("civec.tmp");
        {
            let mut f = fs::File::create(&tmp)
                .with_context(|| format!("create {}", tmp.display()))?;
            f.write_all(&out)?;
            f.sync_all().ok();
        }
        fs::rename(&tmp, &self.path)
            .with_context(|| format!("rename to {}", self.path.display()))?;
        Ok(())
    }

    /// Exact top-k cosine (dot on L2-normalized vectors). Returns
    /// `(row, score)` sorted by score desc, ties by row asc.
    ///
    /// Two candidate paths:
    /// - HNSW present: approximate `hnsw.search` with `ef = max(k*10, 100)`,
    ///   then exact f32 rescore of candidates, skipping tombstoned rows.
    /// - Otherwise: binary prescan keeps `max(k*8, 256)` candidates (capped
    ///   at live rows), rescored exactly.
    pub fn search(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        self.search_excluding(q, k, &BTreeSet::new())
    }

    /// [`search`](Self::search) that also skips the rows in `dead` — the
    /// tombstones a [`VecSet`] keeps outside the shared segment.
    pub fn search_excluding(&self, q: &[f32], k: usize, dead: &BTreeSet<u32>) -> Vec<(u32, f32)> {
        self.search_impl(q, k, dead, None)
    }

    /// Runs of consecutive rows of one repo, in row order: `(repo, rows)`.
    /// Found when the segment was opened; nothing is scanned here.
    pub fn repo_runs(&self) -> impl Iterator<Item = (&str, Range<u32>)> + '_ {
        self.metas.repo_runs().map(|rows| (self.metas.row(rows.start).repo, rows))
    }

    /// Runs of consecutive rows of one file inside `rows`, in row order:
    /// the metadata of the run's first row (its `repo` and `path` are the
    /// file's) and the run, clipped to `rows`. Writers lay rows out file by
    /// file, so this visits each file of the range once, not each row.
    pub fn file_runs(&self, rows: Range<u32>) -> impl Iterator<Item = (RowMeta<'_>, Range<u32>)> + '_ {
        self.metas.file_runs(rows).map(|run| (self.metas.row(run.start), run))
    }

    /// Local row runs of `repo` as `[start, end, first_row]` records, ascending
    /// and disjoint; empty slice when the repo has no rows here. The flat table
    /// is built once per segment in one allocation and cached for the segment's
    /// lifetime; per-query lookup borrows a slice with zero allocations.
    pub(crate) fn repo_ranges(&self, repo: &str) -> &[[u32; 3]] {
        let table = self.repo_ranges_cache.get_or_init(|| {
            let n_runs = self.repo_runs().count();
            let mut table = Vec::with_capacity(n_runs);
            for (_, r) in self.repo_runs() {
                table.push([r.start, r.end, r.start]);
            }
            table.sort_unstable_by(|a, b| {
                let ra = self.metas.row(a[2]).repo;
                let rb = self.metas.row(b[2]).repo;
                ra.cmp(rb).then(a[0].cmp(&b[0]))
            });
            table
        });
        let lo = table.partition_point(|rec| self.metas.row(rec[2]).repo < repo);
        let hi = table.partition_point(|rec| self.metas.row(rec[2]).repo <= repo);
        &table[lo..hi]
    }

    /// [`search_excluding`](Self::search_excluding) over the rows of `repo`
    /// only: the prescan walks that repo's row runs — one
    /// run after a compaction — instead of testing every row of the segment.
    pub fn search_in_repo(&self, q: &[f32], k: usize, dead: &BTreeSet<u32>, repo: &str) -> Vec<(u32, f32)> {
        let ranges = self.repo_ranges(repo);
        if ranges.is_empty() || k == 0 || q.len() != self.dim {
            return Vec::new();
        }
        let is_dead = |r: u32| self.tombstones.contains(&r) || dead.contains(&r);
        let qcode = encode_code(q);
        let cb = self.code_bytes();
        let codes = self.codes();
        let total: usize = ranges.iter().map(|r| (r[1] - r[0]) as usize).sum();
        let pool = (k * 8).max(256).min(total.max(1));
        let dist = |r: u32| hamming(&codes[r as usize * cb..(r as usize + 1) * cb], &qcode);
        let mut cands: Vec<(u32, u32)> = ranges
            .par_iter()
            .map(|r| prescan_best((r[0]..r[1]).filter(|&row| !is_dead(row)), pool, &dist))
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });
        if cands.len() > pool {
            cands.select_nth_unstable(pool - 1);
            cands.truncate(pool);
        }
        cands.sort_unstable();
        let mut scored: Vec<(u32, f32)> = cands.into_iter().map(|(_, r)| (r, self.score(q, r as usize))).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    /// [`search_excluding`](Self::search_excluding) restricted to rows for
    /// which `keep(row)` holds (a repo-scoped semantic leg — the
    /// prescan pool is then made of matching rows only, instead of a
    /// post-filter over a pool that a large corpus fills with other repos).
    pub fn search_where(&self, q: &[f32], k: usize, dead: &BTreeSet<u32>, keep: &(dyn Fn(u32) -> bool + Sync)) -> Vec<(u32, f32)> {
        self.search_impl(q, k, dead, Some(keep))
    }

    fn search_impl(&self, q: &[f32], k: usize, dead: &BTreeSet<u32>, keep: Option<&(dyn Fn(u32) -> bool + Sync)>) -> Vec<(u32, f32)> {
        let n = self.raw_len();
        let live = n.saturating_sub(self.tombstones.len().max(dead.len()));
        if k == 0 || live == 0 || q.len() != self.dim {
            return Vec::new();
        }
        let is_dead = |r: u32| {
            self.tombstones.contains(&r) || dead.contains(&r) || keep.is_some_and(|f| !f(r))
        };
        let dim = self.dim;

        if let (Some(h), Some(vectors)) = (&self.hnsw, self.vectors()) {
            let ef = (k * 10).max(100);
            let cands = h.search_flat(dim, vectors, q, ef);
            let mut scored: Vec<(u32, f32)> = cands
                .into_iter()
                .filter(|&r| !is_dead(r))
                .map(|r| (r, self.score(q, r as usize)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(k);
            return scored;
        }

        // Quantized ANN: graph walks query-to-int8-row dot products directly on
        // the mapping (no f32 plane), then rescored with the exact segment score.
        // Selective predicates keep the exact prescan over matching rows.
        if keep.is_none() {
            if let (Some(h), Storage::Quant(_)) = (&self.quant_hnsw, &self.store) {
                #[cfg(test)]
                self.ann_queries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Larger beam than legacy f32 HNSW: keeps recall@10 >= 0.95 on
                // quantized rows even on high-dimensional random vectors, while
                // int8 exact rescore stays on just ef candidates.
                let ef = (k * 80).max(800);
                let q_dist = |id: u32| 1.0 - self.score(q, id as usize);
                let cands = h.search_by(&q_dist, ef);
                let mut scored: Vec<(u32, f32)> = cands
                    .into_iter()
                    .filter(|&r| !is_dead(r))
                    .map(|r| (r, self.score(q, r as usize)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                scored.truncate(k);
                if scored.len() == k {
                    return scored;
                }
                // Heavy tombstoning left fewer than k ANN hits: exact prescan top-up.
                let fallback = self.prescan_search(q, k, live, &is_dead);
                return if fallback.len() > scored.len() { fallback } else { scored };
            }
        }

        self.prescan_search(q, k, live, &is_dead)
    }

    fn prescan_search(&self, q: &[f32], k: usize, live: usize, is_dead: &(dyn Fn(u32) -> bool + Sync)) -> Vec<(u32, f32)> {
        let n = self.raw_len();
        let qcode = encode_code(q);
        let cb = self.code_bytes();
        let codes = self.codes();

        // Prescan: hamming distance over binary codes; keep the best `pool`
        // with a partial selection instead of a full sort. The scan is
        // split into row ranges scored in parallel (each keeps its own
        // best `pool`), then the partial winners are merged: identical
        // result to the serial scan, since selection is by (distance, row).
        let pool = (k * 8).max(256).min(live);
        let select_pool = |mut v: Vec<(u32, u32)>| {
            if v.len() > pool {
                v.select_nth_unstable(pool - 1);
                v.truncate(pool);
            }
            v
        };
        let range_len = (n / rayon::current_num_threads().max(1)).max(PRESCAN_MIN_RANGE);
        let ranges: Vec<(u32, u32)> = (0..n)
            .step_by(range_len)
            .map(|s| (s as u32, (s + range_len).min(n) as u32))
            .collect();
        let dist = |r: u32| hamming(&codes[r as usize * cb..(r as usize + 1) * cb], &qcode);
        let mut cands: Vec<(u32, u32)> = if ranges.len() <= 1 {
            prescan_best((0..n as u32).filter(|&r| !is_dead(r)), pool, &dist)
        } else {
            let partial: Vec<Vec<(u32, u32)>> = ranges
                .par_iter()
                .map(|&(lo, hi)| prescan_best((lo..hi).filter(|&r| !is_dead(r)), pool, &dist))
                .collect();
            select_pool(partial.into_iter().flatten().collect())
        };
        cands.sort_unstable();

        // Rescore exactly (f32 dot, or scale * int8 dot for v3 rows).
        let mut scored: Vec<(u32, f32)> = cands.into_iter().map(|(_, r)| (r, self.score(q, r as usize))).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    /// Metadata of `row`, borrowed from the segment (decoded from the
    /// mapping on each call: keep it out of loops over every row, see
    /// [`file_runs`](Self::file_runs) and [`row_hash`](Self::row_hash)).
    pub fn row_meta(&self, row: u32) -> RowMeta<'_> {
        self.metas.row(row)
    }

    /// The chunk hash of `row`, without decoding the rest of its metadata.
    pub fn row_hash(&self, row: u32) -> [u8; 16] {
        self.metas.hash(row)
    }

    /// Rows tombstoned inside the file or its side file at open time.
    pub fn tombstones(&self) -> &BTreeSet<u32> {
        &self.tombstones
    }

    /// Tombstone every row matching `pred`. Returns rows newly deleted.
    pub fn delete_where(&mut self, pred: impl Fn(&RowMeta<'_>) -> bool) -> u64 {
        let mut n = 0u64;
        for row in 0..self.raw_len() as u32 {
            if !self.tombstones.contains(&row) && pred(&self.metas.row(row)) {
                self.tombstones.insert(row);
                n += 1;
            }
        }
        n
    }

    /// Persists tombstones: the full set goes to the small
    /// `<file>.tomb` side file (tmp+rename); the segment itself — possibly
    /// gigabytes, possibly mapped by other processes — is never rewritten.
    pub fn save_tombstones(&mut self) -> anyhow::Result<()> {
        write_tomb_side(&self.path, &self.tombstones)
    }

    /// Number of live (non-tombstoned) rows.
    pub fn len(&self) -> usize {
        self.metas.len() - self.tombstones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total row slots including tombstoned (pipeline rebuild iterates
    /// this; indexio-query uses it to guard the row-aligned BM25 sidecar).
    pub fn raw_len(&self) -> usize {
        self.metas.len()
    }

    pub fn is_deleted(&self, row: u32) -> bool {
        self.tombstones.contains(&row)
    }

    /// The row as f32 (dequantised for v3 segments).
    pub(crate) fn row_vector(&self, row: u32) -> Vec<f32> {
        let mut v = Vec::new();
        self.row_into(row, &mut v);
        v
    }

    /// The row as an int8 segment stores it: (scale, values, binary code).
    /// `None` for a row of an f32 segment.
    #[cfg(test)]
    pub(crate) fn stored_quant(&self, row: u32) -> Option<(f32, &[u8], &[u8])> {
        let Storage::Quant(m) = &self.store else { return None };
        let (r, cb) = (row as usize, self.dim.div_ceil(8));
        Some((m.scales()[r], m.row_bytes(r), &m.codes()[r * cb..(r + 1) * cb]))
    }

    /// [`row_vector`](Self::row_vector) into a buffer the caller keeps
    /// between rows: what a compaction carries, one row at a time.
    fn row_into(&self, row: u32, v: &mut Vec<f32>) {
        let r = row as usize;
        v.clear();
        match &self.store {
            Storage::Quant(m) => {
                let s = m.scales()[r];
                v.extend(m.row(r).iter().map(|&x| x as f32 * s));
            }
            _ => v.extend_from_slice(&self.vectors().expect("f32 store")[r * self.dim..(r + 1) * self.dim]),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }
}

fn align8(v: usize) -> usize {
    (v + 7) & !7
}

// ---------------------------------------------------------------------------
// Writing segments
// ---------------------------------------------------------------------------

/// int8 (or f32) rows a segment being written holds in memory before they
/// move to a scratch file, and the same for each of its smaller sections
/// (row metadata, scales, binary codes). An append of a few thousand chunks
/// stays under these and is written as before: one temp file, one rename.
const ROWS_IN_MEMORY: usize = 4 << 20;
const SIDE_IN_MEMORY: usize = 1 << 20;

/// Whether segments are written in the older f32 layout (v2): an A/B knob.
fn f32_layout() -> bool {
    std::env::var_os("INDEXIO_VEC_F32").is_some()
}

/// The sections of a segment file that hold one item per row.
#[derive(Clone, Copy, Debug)]
enum Section {
    /// The row records of the metadata block (its count is written apart).
    Metas,
    /// One f32 scale per row (v3 only).
    Scales,
    /// The rows: int8 (v3) or f32 (v2).
    Rows,
    /// One binary sign-bit code per row.
    Codes,
}

/// What fixes the layout of a segment file before any row is written to it.
struct Shape {
    /// v2 (f32 rows, no scales) instead of v3.
    f32_rows: bool,
    dim: usize,
    n_rows: usize,
    /// Bytes of the row records: the metadata block less its count.
    records: u64,
}

/// A writer that knows how many bytes went through it.
struct Counted<W: Write> {
    out: W,
    n: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.out.write(buf)?;
        self.n += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

impl Shape {
    fn section_len(&self, s: Section) -> u64 {
        let n = self.n_rows as u64;
        match s {
            Section::Metas => self.records,
            Section::Scales => n * 4,
            Section::Rows => n * self.dim as u64 * if self.f32_rows { 4 } else { 1 },
            Section::Codes => n * self.dim.div_ceil(8) as u64,
        }
    }

    /// Write the segment file at `path` (tmp + rename), front to back:
    /// `section` is asked for each per-row section in file order and writes
    /// it straight into the file, so nothing of the segment is held here.
    /// A section of the wrong length is an error and leaves no file.
    fn write(
        &self,
        path: &Path,
        mut section: impl FnMut(Section, &mut dyn Write) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        ensure!(self.dim > 0, "dim must be > 0");
        ensure!(u32::try_from(self.n_rows).is_ok(), "too many vector rows");
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).with_context(|| format!("create vec dir {}", dir.display()))?;
        }
        let tmp = path.with_extension("civec.tmp");
        let file = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = Counted { out: std::io::BufWriter::with_capacity(1 << 20, file), n: 0 };
        let mut body = || -> anyhow::Result<()> {
            let mut put = |s: Section, out: &mut Counted<std::io::BufWriter<fs::File>>| -> anyhow::Result<()> {
                let before = out.n;
                section(s, out)?;
                ensure!(
                    out.n - before == self.section_len(s),
                    "segment section {s:?} is {} bytes, expected {}",
                    out.n - before,
                    self.section_len(s)
                );
                Ok(())
            };
            let pad8 = |out: &mut Counted<std::io::BufWriter<fs::File>>| -> std::io::Result<()> {
                let pad = align8(out.n as usize) - out.n as usize;
                out.write_all(&[0u8; 8][..pad])
            };
            out.write_all(if self.f32_rows { MAGIC } else { MAGIC_V3 })?;
            out.write_all(&(self.dim as u32).to_le_bytes())?;
            out.write_all(&(self.n_rows as u32).to_le_bytes())?;
            out.write_all(&0u32.to_le_bytes())?;
            // the metadata block is bincode's `Vec<VecRowMeta>`: a count, then the records
            out.write_all(&(8 + self.records).to_le_bytes())?;
            out.write_all(&(self.n_rows as u64).to_le_bytes())?;
            put(Section::Metas, &mut out)?;
            pad8(&mut out)?;
            if !self.f32_rows {
                put(Section::Scales, &mut out)?;
            }
            put(Section::Rows, &mut out)?;
            if !self.f32_rows {
                pad8(&mut out)?;
            }
            put(Section::Codes, &mut out)?;
            // no tombstone yet: the length of, then, bincode's empty `Vec<u32>`
            out.write_all(&8u64.to_le_bytes())?;
            out.write_all(&0u64.to_le_bytes())?;
            out.flush()?;
            Ok(())
        };
        if let Err(e) = body() {
            drop(out);
            fs::remove_file(&tmp).ok();
            return Err(e);
        }
        out.out.get_ref().sync_all().ok();
        drop(out);
        fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        let side = tomb_side_path(path);
        if side.exists() {
            fs::remove_file(&side).ok();
        }
        Ok(())
    }
}

/// Writes one segment file a row at a time.
///
/// `create_segment` used to take every row as `(VecRowMeta, Vec<f32>)`,
/// quantize them into four vectors and copy those into one buffer holding
/// the whole file: 8.2 KB per row coming in plus twice the file going out
/// (12 GB for the 945k-row segment of a rebuild). Here a row is quantized
/// when it arrives and its four parts go to [`Spool`]s, so the writer holds
/// a few MB whatever the number of rows; [`finish`](Self::finish) lays the
/// file out from the spools. The file is the one `create_segment` wrote,
/// byte for byte.
pub struct SegmentWriter {
    dim: usize,
    f32_rows: bool,
    n_rows: u32,
    metas: Spool,
    scales: Spool,
    rows: Spool,
    codes: Spool,
    /// One row's bytes and one row's code, between rows.
    row: Vec<u8>,
    code: Vec<u8>,
}

impl SegmentWriter {
    /// A writer for rows of `dim` components. `dir` is where its scratch
    /// files go once the rows outgrow memory: the directory the segment
    /// will be written to.
    pub fn new(dir: &Path, dim: usize) -> anyhow::Result<Self> {
        Self::with_layout(dir, dim, f32_layout(), ROWS_IN_MEMORY, SIDE_IN_MEMORY)
    }

    /// [`new`](Self::new) with the layout (v2 when `f32_rows`) and the
    /// bytes held in memory per section spelled out.
    fn with_layout(dir: &Path, dim: usize, f32_rows: bool, rows_in_memory: usize, side_in_memory: usize) -> anyhow::Result<Self> {
        ensure!(dim > 0, "dim must be > 0");
        Ok(SegmentWriter {
            dim,
            f32_rows,
            n_rows: 0,
            metas: Spool::new(dir, "civec-metas", side_in_memory),
            scales: Spool::new(dir, "civec-scales", side_in_memory),
            rows: Spool::new(dir, "civec-rows", rows_in_memory),
            codes: Spool::new(dir, "civec-codes", side_in_memory),
            row: Vec::new(),
            code: Vec::new(),
        })
    }

    /// Rows pushed so far.
    pub fn rows(&self) -> u32 {
        self.n_rows
    }

    fn row_added(&mut self, meta: &RowMeta<'_>) -> anyhow::Result<u32> {
        crate::rowmeta::write_record(&mut SpoolWrite(&mut self.metas), meta)?;
        let row = self.n_rows;
        self.n_rows = row.checked_add(1).ok_or_else(|| anyhow!("too many vector rows"))?;
        Ok(row)
    }

    /// Append a row; returns its row id in the segment.
    pub fn push(&mut self, meta: &RowMeta<'_>, v: &[f32]) -> anyhow::Result<u32> {
        ensure!(v.len() == self.dim, "row {:?} has dim {}, expected {}", meta.path, v.len(), self.dim);
        encode_code_into(v, &mut self.code);
        self.codes.write(&self.code)?;
        if self.f32_rows {
            self.row.clear();
            for x in v {
                self.row.extend_from_slice(&x.to_le_bytes());
            }
        } else {
            let scale = quantize_into(v, &mut self.row);
            self.scales.write(&scale.to_le_bytes())?;
        }
        self.rows.write(&self.row)?;
        self.row_added(meta)
    }

    /// Append a row whose vector is the one of `row`, pushed earlier: the
    /// stored bytes are copied, which is what pushing the same vector again
    /// writes. A chunk whose text occurs twice in one embed pass takes its
    /// vector this way, so the pass keeps no vector to hand out again.
    pub fn push_copy_of(&mut self, meta: &RowMeta<'_>, row: u32) -> anyhow::Result<u32> {
        ensure!(row < self.n_rows, "row {row} is not written yet ({} rows)", self.n_rows);
        let row = u64::from(row);
        let row_bytes = self.dim * if self.f32_rows { 4 } else { 1 };
        self.row.resize(row_bytes, 0);
        self.rows.read_at(row * row_bytes as u64, &mut self.row)?;
        self.rows.write(&self.row)?;
        self.code.resize(self.dim.div_ceil(8), 0);
        self.codes.read_at(row * self.code.len() as u64, &mut self.code)?;
        self.codes.write(&self.code)?;
        if !self.f32_rows {
            let mut scale = [0u8; 4];
            self.scales.read_at(row * 4, &mut scale)?;
            self.scales.write(&scale)?;
        }
        self.row_added(meta)
    }

    /// Write the segment at `path` (tmp + rename), remove a tombstone side
    /// file left at that path, and write its int8 HNSW sidecar when at or
    /// above the configured threshold.
    pub fn finish(self, path: &Path) -> anyhow::Result<()> {
        self.finish_with_options(path, &IndexOptions::default())
    }

    /// [`finish`](Self::finish) with explicit HNSW options.
    pub fn finish_with_options(self, path: &Path, opts: &IndexOptions) -> anyhow::Result<()> {
        let SegmentWriter { dim, f32_rows, n_rows, mut metas, mut scales, mut rows, mut codes, .. } = self;
        fs::remove_file(segment_hnsw_path(path)).ok();
        let shape = Shape { f32_rows, dim, n_rows: n_rows as usize, records: metas.len() };
        shape.write(path, |section, out| {
            match section {
                Section::Metas => metas.copy_to(out)?,
                Section::Scales => scales.copy_to(out)?,
                Section::Rows => rows.copy_to(out)?,
                Section::Codes => codes.copy_to(out)?,
            }
            Ok(())
        })?;
        write_segment_hnsw(path, dim, n_rows as usize, f32_rows, opts.hnsw_threshold);
        Ok(())
    }
}

/// `<segment>.cihnsw` for a segment path (`foo.d001.civec` -> `foo.d001.cihnsw`;
/// for the legacy base `foo.civec` this is the historical `foo.cihnsw` path).
pub(crate) fn segment_hnsw_path(seg: &Path) -> PathBuf {
    seg.with_extension("cihnsw")
}

/// `(file length, mtime nanos)` identity from a metadata object (handle or path).
fn metadata_sidecar_stamp(meta: &fs::Metadata) -> (u64, u64) {
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    (meta.len(), mtime_ns)
}

fn file_sidecar_stamp(file: &fs::File) -> anyhow::Result<(u64, u64)> {
    Ok(metadata_sidecar_stamp(&file.metadata().context("stat open segment handle")?))
}

fn segment_sidecar_stamp(seg: &Path) -> anyhow::Result<(u64, u64)> {
    let meta = fs::metadata(seg).with_context(|| format!("stat {}", seg.display()))?;
    Ok(metadata_sidecar_stamp(&meta))
}

/// Build/replace or remove a segment's int8 HNSW sidecar after the segment
/// itself has been atomically written. A sidecar build or write failure never
/// fails the segment commit: the sidecar is rebuildable and search falls back
/// to the flat prescan without it.
fn write_segment_hnsw(path: &Path, dim: usize, n_rows: usize, f32_rows: bool, threshold: usize) {
    write_segment_hnsw_hooked(path, dim, n_rows, f32_rows, threshold, &|| {});
}

fn write_segment_hnsw_hooked(
    path: &Path,
    dim: usize,
    n_rows: usize,
    f32_rows: bool,
    threshold: usize,
    before_build: &dyn Fn(),
) {
    let hpath = segment_hnsw_path(path);
    if f32_rows || n_rows < threshold || n_rows == 0 {
        if hpath.exists() {
            fs::remove_file(&hpath).ok();
        }
        return;
    }
    let res = (|| -> anyhow::Result<()> {
        let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let handle_stamp = file_sidecar_stamp(&file)?;
        let check_file = file.try_clone().context("clone segment handle")?;
        let seg = VecIndex::open_v3(path.to_path_buf(), file)?;
        ensure!(seg.file_handle_stamp == Some(handle_stamp), "segment handle stamp mismatch");
        ensure!(seg.raw_len() == n_rows && seg.dim == dim, "written segment shape mismatch");
        if segment_sidecar_stamp(path).ok() != Some(handle_stamp) {
            tracing::warn!("{}: segment replaced before HNSW build — skipping sidecar", path.display());
            return Ok(());
        }
        before_build();
        let h = QuantHnsw::build(n_rows, dim, &|a, b| seg.quant_pair_dist(a, b));
        // Revalidate after build before publishing: the mmap'd handle itself
        // must not have been modified in place AND `path` must still name that
        // same segment. The sidecar is stamped with the pre-build handle stamp,
        // so even a later swap cannot make a reader accept it for another file.
        ensure!(file_sidecar_stamp(&check_file)? == handle_stamp, "mapped segment handle changed during HNSW build");
        if segment_sidecar_stamp(path).ok() != Some(handle_stamp) {
            tracing::warn!("{}: segment replaced during HNSW build — not publishing sidecar", path.display());
            return Ok(());
        }
        h.save(&hpath, handle_stamp).with_context(|| format!("save {}", hpath.display()))?;
        Ok(())
    })();
    if let Err(e) = res {
        tracing::warn!("{}: HNSW sidecar build failed ({e:#}) — using flat search", hpath.display());
    }
}

/// `io::Write` over a spool.
struct SpoolWrite<'a>(&'a mut Spool);

impl Write for SpoolWrite<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Write the rows `order` of open segments as one segment at `path`: what a
/// compaction carries, `(index into segs, local row)` in the new row order.
///
/// A compaction used to turn every row back into f32 (`row_vector`),
/// collect them all with an owned copy of their metadata and hand the lot
/// to `create_segment`: 8.2 KB per row carried, then twice the file. Here
/// the rows stay in the source mappings until they are written: a metadata
/// record is copied as it is stored, and a row goes through f32 and the
/// quantizer on its own, in one buffer, straight into the file. Only the
/// binary codes wait (in a [`Spool`]), since they follow the rows in the
/// file and come out of the same pass.
///
/// A row stored as int8 is copied as it stands: its scale, its values and
/// its binary code. Until 0.1.14 a compaction took every row through f32
/// and the quantizer again, and that trip is not the identity: the code bit
/// of a component stored as zero came back set, whatever the sign of the
/// component was when the row was embedded (about 6% of the code bits of a
/// real segment), so the binary prescan of a search ranked a compacted row
/// differently from the row as embedded. A copy keeps the answers of a
/// plane the same across compactions. Rows of an f32 segment are quantized
/// here for the first time.
pub(crate) fn write_carried(path: &Path, dim: usize, segs: &[&VecIndex], order: &[(u32, u32)]) -> anyhow::Result<()> {
    write_carried_as(path, dim, segs, order, f32_layout())
}

/// [`write_carried`] in the v2 layout when `f32_rows`.
fn write_carried_as(path: &Path, dim: usize, segs: &[&VecIndex], order: &[(u32, u32)], f32_rows: bool) -> anyhow::Result<()> {
    ensure!(dim > 0, "dim must be > 0");
    ensure!(segs.iter().all(|s| s.dim == dim), "vector segments disagree on dim");
    let dir = path.parent().unwrap_or(Path::new("."));
    // one row at a time: as f32, as int8, as a code
    let (mut v, mut q, mut code): (Vec<f32>, Vec<u8>, Vec<u8>) = (Vec::new(), Vec::new(), Vec::new());
    if f32_rows {
        // the knob's f32 layout
        let mut w = SegmentWriter::with_layout(dir, dim, true, ROWS_IN_MEMORY, SIDE_IN_MEMORY)?;
        for &(s, r) in order {
            let seg = segs[s as usize];
            seg.row_into(r, &mut v);
            w.push(&seg.row_meta(r), &v)?;
        }
        return w.finish(path);
    }
    let records = order.iter().map(|&(s, r)| segs[s as usize].metas.record_len(r) as u64).sum();
    let shape = Shape { f32_rows: false, dim, n_rows: order.len(), records };
    fs::remove_file(segment_hnsw_path(path)).ok();
    let mut codes = Spool::new(dir, "civec-codes", SIDE_IN_MEMORY);
    let code_bytes = dim.div_ceil(8);
    shape.write(path, |section, out| {
        match section {
            Section::Metas => {
                for &(s, r) in order {
                    segs[s as usize].metas.write_record(r, out)?;
                }
            }
            Section::Scales => {
                for &(s, r) in order {
                    let seg = segs[s as usize];
                    let scale = match &seg.store {
                        Storage::Quant(m) => m.scales()[r as usize],
                        _ => {
                            seg.row_into(r, &mut v);
                            quantize_into(&v, &mut q)
                        }
                    };
                    out.write_all(&scale.to_le_bytes())?;
                }
            }
            Section::Rows => {
                for &(s, r) in order {
                    if let Storage::Quant(m) = &segs[s as usize].store {
                        let r = r as usize;
                        out.write_all(m.row_bytes(r))?;
                        codes.write(&m.codes()[r * code_bytes..(r + 1) * code_bytes])?;
                        continue;
                    }
                    segs[s as usize].row_into(r, &mut v);
                    quantize_into(&v, &mut q);
                    out.write_all(&q)?;
                    encode_code_into(&v, &mut code);
                    codes.write(&code)?;
                }
            }
            Section::Codes => codes.copy_to(out)?,
        }
        Ok(())
    })?;
    write_segment_hnsw(path, dim, order.len(), false, IndexOptions::default().hnsw_threshold);
    Ok(())
}

/// `<segment>.tomb`: bincode `Vec<u32>` of tombstoned rows.
pub(crate) fn tomb_side_path(seg: &Path) -> PathBuf {
    let mut s = seg.as_os_str().to_owned();
    s.push(".tomb");
    PathBuf::from(s)
}

pub(crate) fn read_tomb_side(seg: &Path) -> Vec<u32> {
    let side = tomb_side_path(seg);
    match fs::read(&side) {
        Ok(buf) => bincode::deserialize::<Vec<u32>>(&buf).unwrap_or_else(|_| {
            tracing::warn!("{}: corrupt tombstone side file — ignoring", side.display());
            Vec::new()
        }),
        Err(_) => Vec::new(),
    }
}

pub(crate) fn write_tomb_side(seg: &Path, tombs: &BTreeSet<u32>) -> anyhow::Result<()> {
    let side = tomb_side_path(seg);
    // union with what another server wrote since this set was opened
    let mut all: BTreeSet<u32> = read_tomb_side(seg).into_iter().collect();
    all.extend(tombs.iter().copied());
    let bytes = bincode::serialize(&all.into_iter().collect::<Vec<u32>>())?;
    let tmp = {
        let mut s = side.as_os_str().to_owned();
        s.push(".tmp");
        PathBuf::from(s)
    };
    fs::write(&tmp, &bytes).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, &side).with_context(|| format!("rename to {}", side.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// VecSet: the segmented vector index
// ---------------------------------------------------------------------------

/// Extension merged-but-still-mapped segments are parked under.
pub const STALE_EXT: &str = "stale";

/// Segment files of `model_id` in `dir`: the legacy base `<model>.civec`
/// (if present) first, then `<model>.d<NNNN>.civec` ascending.
pub fn segment_paths(dir: &Path, model_id: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let base = VecIndex::file_path(dir, model_id);
    if base.exists() {
        out.push(base);
    }
    let prefix = format!("{model_id}.d");
    let mut deltas: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()) == Some("civec")
                    && p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(&prefix))
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    deltas.sort();
    out.extend(deltas);
    out
}

/// A fresh delta segment path. The name is `d<ms since epoch, 13
/// digits><pid, 6 digits><counter, 2 digits>`: several server processes
/// share one data dir (one per agent session) and refresh concurrently, so
/// a `max + 1` scheme could hand two of them the same name and have the
/// second overwrite the first's rows. Fixed widths keep the lexical order
/// chronological, which is all `segment_paths` relies on.
pub fn next_delta_path(dir: &Path, model_id: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SEQ: AtomicU32 = AtomicU32::new(0);
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let pid = std::process::id() % 1_000_000;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) % 100;
    dir.join(format!("{model_id}.d{ms:013}{pid:06}{seq:02}.civec"))
}

/// Cache stamp over every segment and tombstone side file: (total bytes,
/// newest mtime). Changes whenever a refresh touched the plane.
pub fn set_stamp(dir: &Path, model_id: &str) -> Option<(u64, Option<std::time::SystemTime>)> {
    set_stamp_paths(&segment_paths(dir, model_id))
}

/// [`set_stamp`] over an explicit segment list (the committed pairs of
/// `pipeline::plane_paths`).
pub fn set_stamp_paths(paths: &[PathBuf]) -> Option<(u64, Option<std::time::SystemTime>)> {
    if paths.is_empty() {
        return None;
    }
    let mut len = 0u64;
    let mut newest: Option<std::time::SystemTime> = None;
    for p in paths.iter().chain(paths.iter().map(|p| tomb_side_path(p)).collect::<Vec<_>>().iter()) {
        if let Ok(m) = fs::metadata(p) {
            len += m.len();
            if let Ok(t) = m.modified() {
                newest = Some(newest.map_or(t, |n| n.max(t)));
            }
        }
    }
    Some((len, newest))
}

/// All segments of one model, addressed by a global row id (segment
/// offsets are cumulative `raw_len`s). Rows never move: a refresh appends
/// a segment and tombstones rows through side files; compaction rewrites
/// the small segments into one. Segments are shared (`Arc`) so a reopen
/// after a refresh reuses every segment whose file is unchanged and only
/// reloads the side-file tombstones — a 1.6 GB base is parsed once per
/// process, not once per edit.
pub struct VecSet {
    segs: Vec<std::sync::Arc<VecIndex>>,
    stamps: Vec<(u64, Option<std::time::SystemTime>)>,
    /// Per segment: in-file tombstones ∪ side-file tombstones.
    tombs: Vec<BTreeSet<u32>>,
    offsets: Vec<u32>,
    dim: usize,
}

fn file_stamp(p: &Path) -> (u64, Option<std::time::SystemTime>) {
    match fs::metadata(p) {
        Ok(m) => (m.len(), m.modified().ok()),
        Err(_) => (0, None),
    }
}

/// The segments this process has open, by path.
///
/// The writers open the plane on their own (`pipeline::open_sets`: every
/// incremental embed, the coverage repair, a compaction, `index_stats`)
/// next to a query engine that already holds each of its segments, and
/// opening an immutable file a second time bought nothing. A set being
/// opened takes a segment from here when the file at that path still has
/// the length and mtime the segment was opened at: the rule `reopen_paths`
/// applies to the caller's previous set, extended to every set alive in
/// the process.
///
/// Only the immutable part is shared. The segment list is listed and the
/// tombstone side files are read on every open, so a set is as fresh as
/// one opened from nothing; a writer still sees every row another server
/// tombstoned or appended. Entries are weak: a segment is unmapped when the
/// last set holding it goes, exactly as before.
pub(crate) struct OpenSegments<T> {
    open: std::sync::Mutex<Vec<(PathBuf, (u64, Option<std::time::SystemTime>), std::sync::Weak<T>)>>,
}

impl<T> OpenSegments<T> {
    pub(crate) const fn new() -> Self {
        OpenSegments { open: std::sync::Mutex::new(Vec::new()) }
    }

    /// The open segment of the file at `path`, if it was opened at `stamp`.
    /// A file that could not be stat'ed matches nothing.
    pub(crate) fn get(&self, path: &Path, stamp: (u64, Option<std::time::SystemTime>)) -> Option<Arc<T>> {
        stamp.1?;
        let open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        open.iter().find(|(p, st, _)| p == path && *st == stamp).and_then(|(_, _, seg)| seg.upgrade())
    }

    /// Record `seg`, just opened from `path` at `stamp`; an older segment
    /// of that path and entries whose segment is gone are dropped.
    pub(crate) fn put(&self, path: &Path, stamp: (u64, Option<std::time::SystemTime>), seg: &Arc<T>) {
        if stamp.1.is_none() {
            return;
        }
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        open.retain(|(p, _, s)| s.strong_count() > 0 && p != path);
        open.push((path.to_path_buf(), stamp, Arc::downgrade(seg)));
    }
}

static OPEN_SEGMENTS: OpenSegments<VecIndex> = OpenSegments::new();

impl VecSet {
    /// Open every segment; `Ok(None)` when the model has no segment yet.
    pub fn open(dir: &Path, model_id: &str) -> anyhow::Result<Option<Self>> {
        Self::reopen(None, dir, model_id)
    }

    /// Open the current segment list, reusing `prev`'s parsed segments
    /// whose files are byte-identical (same length and mtime), then those
    /// of any other set open in this process ([`OpenSegments`]).
    pub fn reopen(prev: Option<&VecSet>, dir: &Path, model_id: &str) -> anyhow::Result<Option<Self>> {
        Self::reopen_paths(prev, dir, model_id, &segment_paths(dir, model_id))
    }

    /// [`reopen`](Self::reopen) over an explicit segment list.
    pub fn reopen_paths(
        prev: Option<&VecSet>,
        dir: &Path,
        model_id: &str,
        paths: &[PathBuf],
    ) -> anyhow::Result<Option<Self>> {
        if paths.is_empty() {
            return Ok(None);
        }
        let mut segs = Vec::with_capacity(paths.len());
        let mut stamps = Vec::with_capacity(paths.len());
        let mut tombs = Vec::with_capacity(paths.len());
        for (i, p) in paths.iter().enumerate() {
            let stamp = file_stamp(p);
            let reused = prev
                .and_then(|pv| {
                    pv.segs
                        .iter()
                        .zip(&pv.stamps)
                        .find(|(s, st)| s.path() == p.as_path() && **st == stamp)
                        .map(|(s, _)| std::sync::Arc::clone(s))
                })
                .or_else(|| OPEN_SEGMENTS.get(p, stamp));
            let seg = match reused {
                Some(s) => s,
                None => {
                    let seg = std::sync::Arc::new(if i == 0 && p == &VecIndex::file_path(dir, model_id) {
                        // the legacy base may carry an HNSW sidecar
                        VecIndex::open(dir, model_id)?.ok_or_else(|| anyhow!("{} vanished", p.display()))?
                    } else {
                        VecIndex::open_segment(p)?
                    });
                    OPEN_SEGMENTS.put(p, stamp, &seg);
                    seg
                }
            };
            let mut t = seg.tombstones().clone();
            t.extend(read_tomb_side(p));
            segs.push(seg);
            stamps.push(stamp);
            tombs.push(t);
        }
        let dim = segs[0].dim;
        ensure!(segs.iter().all(|s| s.dim == dim), "vector segments disagree on dim");
        let mut offsets = Vec::with_capacity(segs.len());
        let mut acc = 0u32;
        for s in &segs {
            offsets.push(acc);
            acc = acc
                .checked_add(s.raw_len() as u32)
                .ok_or_else(|| anyhow!("too many vector rows"))?;
        }
        Ok(Some(VecSet { segs, stamps, tombs, offsets, dim }))
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn segments(&self) -> &[std::sync::Arc<VecIndex>] {
        &self.segs
    }

    /// Total row slots across segments (tombstoned included).
    pub fn raw_len(&self) -> usize {
        self.segs.iter().map(|s| s.raw_len()).sum()
    }

    /// Live rows.
    pub fn len(&self) -> usize {
        self.segs
            .iter()
            .zip(&self.tombs)
            .map(|(s, t)| s.raw_len().saturating_sub(t.len()))
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// (segment index, local row) of a global row.
    pub fn locate(&self, row: u32) -> (usize, u32) {
        let i = match self.offsets.binary_search(&row) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        (i, row - self.offsets[i])
    }

    /// Global id of segment `seg`'s first row.
    pub fn offset(&self, seg: usize) -> u32 {
        self.offsets[seg]
    }

    /// Tombstoned local rows of segment `seg` (in-file ∪ side file).
    pub fn dead(&self, seg: usize) -> &BTreeSet<u32> {
        &self.tombs[seg]
    }

    /// Metadata of a global row, borrowed from its segment.
    pub fn row_meta(&self, row: u32) -> RowMeta<'_> {
        let (s, r) = self.locate(row);
        self.segs[s].row_meta(r)
    }

    /// `(repo, path)` of every file with a live row, from the segments'
    /// file runs: a file is visited once per run, not once per row (a file
    /// with rows in two segments comes up twice).
    pub fn live_files(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.segs.iter().zip(&self.tombs).flat_map(|(seg, dead)| {
            seg.file_runs(0..seg.raw_len() as u32)
                .filter(move |(_, rows)| dead.range(rows.clone()).count() < rows.len())
                .map(|(m, _)| (m.repo, m.path))
        })
    }

    /// Global rows of `repo` as ascending, disjoint ranges (tombstoned
    /// rows included): what a per-row `row_meta(g).repo == repo` test
    /// selects, without decoding a row.
    pub fn repo_rows(&self, repo: &str) -> Vec<Range<u32>> {
        let mut out: Vec<Range<u32>> = Vec::new();
        for (seg, &off) in self.segs.iter().zip(&self.offsets) {
            let ranges = seg.repo_ranges(repo);
            out.extend(ranges.iter().map(|r| (off + r[0])..(off + r[1])));
        }
        out
    }

    pub fn is_deleted(&self, row: u32) -> bool {
        let (s, r) = self.locate(row);
        self.tombs[s].contains(&r)
    }

    pub fn row_vector(&self, row: u32) -> Vec<f32> {
        let (s, r) = self.locate(row);
        self.segs[s].row_vector(r)
    }

    /// Global ids of every live row.
    pub fn live_rows(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len());
        for (i, s) in self.segs.iter().enumerate() {
            for r in 0..s.raw_len() as u32 {
                if !self.tombs[i].contains(&r) {
                    out.push(self.offsets[i] + r);
                }
            }
        }
        out
    }

    /// Top-k over all segments (cosine scores are comparable across them).
    pub fn search(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (i, s) in self.segs.iter().enumerate() {
            for (r, score) in s.search_excluding(q, k, &self.tombs[i]) {
                out.push((self.offsets[i] + r, score));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(k);
        out
    }

    /// [`search`](Self::search) over the rows of `repo` only, walking each
    /// segment's runs of that repo.
    pub fn search_repo(&self, q: &[f32], k: usize, repo: &str) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (i, s) in self.segs.iter().enumerate() {
            for (r, score) in s.search_in_repo(q, k, &self.tombs[i], repo) {
                out.push((self.offsets[i] + r, score));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(k);
        out
    }

    /// [`search`](Self::search) over the rows whose meta satisfies `keep`.
    /// Every row's metadata is decoded for the test: for a repo filter use
    /// [`search_repo`](Self::search_repo), which walks that repo's runs.
    pub fn search_where(&self, q: &[f32], k: usize, keep: &(dyn Fn(&RowMeta<'_>) -> bool + Sync)) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (i, s) in self.segs.iter().enumerate() {
            let pred = |r: u32| keep(&s.row_meta(r));
            for (r, score) in s.search_where(q, k, &self.tombs[i], &pred) {
                out.push((self.offsets[i] + r, score));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(k);
        out
    }

    /// Tombstone every live row matching `pred`; returns rows newly deleted.
    pub fn delete_where(&mut self, pred: impl Fn(&RowMeta<'_>) -> bool) -> u64 {
        let mut n = 0u64;
        for (i, s) in self.segs.iter().enumerate() {
            for r in 0..s.raw_len() as u32 {
                if !self.tombs[i].contains(&r) && pred(&s.row_meta(r)) {
                    self.tombs[i].insert(r);
                    n += 1;
                }
            }
        }
        n
    }

    /// Tombstone the given global rows; returns rows newly deleted.
    pub fn delete_rows(&mut self, rows: &std::collections::HashSet<u32>) -> u64 {
        let mut n = 0u64;
        for &g in rows {
            let (s, r) = self.locate(g);
            if self.tombs[s].insert(r) {
                n += 1;
            }
        }
        n
    }

    /// Persist every segment's tombstones (side files).
    pub fn save_tombstones(&self) -> anyhow::Result<()> {
        for (s, t) in self.segs.iter().zip(&self.tombs) {
            write_tomb_side(s.path(), t)?;
        }
        Ok(())
    }

    /// Write side files with `rows` added to the current tombstones,
    /// WITHOUT mutating this (possibly shared) set: the caller reopens.
    pub fn tombstone_on_disk(&self, rows: &std::collections::HashSet<u32>) -> anyhow::Result<()> {
        let mut per_seg: Vec<BTreeSet<u32>> = self.tombs.clone();
        for &g in rows {
            let (s, r) = self.locate(g);
            per_seg[s].insert(r);
        }
        for (i, s) in self.segs.iter().enumerate() {
            if per_seg[i].len() != self.tombs[i].len() {
                write_tomb_side(s.path(), &per_seg[i])?;
            }
        }
        Ok(())
    }

    /// Tombstoned fraction of all row slots.
    pub fn dead_fraction(&self) -> f64 {
        let raw = self.raw_len();
        if raw == 0 {
            0.0
        } else {
            1.0 - self.len() as f64 / raw as f64
        }
    }
}

/// (segments, row slots, tombstoned rows) of a model from the segment
/// headers and side files alone — no vector or meta parsing.
pub fn segment_stats(dir: &Path, model_id: &str) -> (usize, u64, u64) {
    let paths = segment_paths(dir, model_id);
    let mut rows = 0u64;
    let mut dead = 0u64;
    for p in &paths {
        if let Ok(f) = fs::File::open(p) {
            use std::io::Read as _;
            let mut head = [0u8; 20];
            if (&f).read_exact(&mut head).is_ok() && (&head[..8] == MAGIC || &head[..8] == MAGIC_V1 || &head[..8] == MAGIC_V3) {
                rows += u64::from(u32::from_le_bytes(head[12..16].try_into().unwrap()));
                dead += u64::from(u32::from_le_bytes(head[16..20].try_into().unwrap()));
            }
        }
        // the side file supersedes the in-file list (it is a superset)
        let side = read_tomb_side(p);
        if !side.is_empty() {
            dead = dead.max(side.len() as u64);
        }
    }
    (paths.len(), rows, dead)
}

/// Remove a segment file (and its side files); when another process still
/// has it mapped (Windows), park it under [`STALE_EXT`] instead — ignored
/// by [`segment_paths`], reaped by [`reap_stale`].
pub fn remove_or_park(seg: &Path) -> anyhow::Result<()> {
    let side = tomb_side_path(seg);
    fs::remove_file(&side).ok();
    if seg.extension().and_then(|e| e.to_str()) == Some("civec") {
        fs::remove_file(segment_hnsw_path(seg)).ok();
    }
    if let Err(e) = fs::remove_file(seg) {
        let parked = seg.with_extension(STALE_EXT);
        fs::rename(seg, &parked)
            .with_context(|| format!("cannot remove {} ({e}) nor park it", seg.display()))?;
    }
    Ok(())
}

/// Delete parked segments whose last mapping is gone.
pub fn reap_stale(dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for p in rd.flatten().map(|e| e.path()) {
            match p.extension().and_then(|e| e.to_str()) {
                Some(STALE_EXT) => {
                    fs::remove_file(&p).ok();
                }
                // `.civec.tmp` / `.cibm25.tmp` of a writer that died mid-write
                Some("tmp") if indexio_index::is_abandoned(&p) => {
                    fs::remove_file(&p).ok();
                }
                _ => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The writer before rows were streamed
// ---------------------------------------------------------------------------

/// What wrote segments before [`SegmentWriter`]: every row in memory, four
/// vectors of their parts, the file in one buffer. Kept, as it was, for the
/// tests that hold the streaming writers to the bytes it wrote. The
/// `INDEXIO_VEC_F32` knob is the `f32_rows` parameter here, so that a test
/// does not set a variable the whole test process reads.
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

    /// Per-row symmetric int8 quantisation: `(scale, q)` with `x ≈ q * scale`.
    fn quantize_row(v: &[f32]) -> (f32, Vec<i8>) {
        let amax = v.iter().fold(0f32, |m, &x| m.max(x.abs()));
        if amax == 0.0 {
            return (0.0, vec![0; v.len()]);
        }
        let scale = amax / 127.0;
        let inv = 127.0 / amax;
        let q = v.iter().map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8).collect();
        (scale, q)
    }

    /// Write one segment file at `path` (tmp+rename; reference layout, no HNSW).
    pub fn create_segment(
        path: &Path,
        dim: usize,
        rows: Vec<(VecRowMeta, Vec<f32>)>,
        f32_rows: bool,
    ) -> anyhow::Result<()> {
        ensure!(dim > 0, "dim must be > 0");
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).with_context(|| format!("create vec dir {}", dir.display()))?;
        }
        if f32_rows {
            // A/B knob: the older f32 layout (v2)
            let mut vectors: Vec<f32> = Vec::with_capacity(rows.len() * dim);
            let mut codes: Vec<u8> = Vec::with_capacity(rows.len() * dim.div_ceil(8));
            let mut metas = Vec::with_capacity(rows.len());
            for (m, v) in rows {
                ensure!(v.len() == dim, "row {:?} has dim {}, expected {dim}", m.path, v.len());
                codes.extend(encode_code(&v));
                vectors.extend_from_slice(&v);
                metas.push(m);
            }
            let idx = VecIndex {
                path: path.to_path_buf(),
                dim,
                metas: MetaStore::owned(metas),
                store: Storage::Owned { vectors, codes },
                tombstones: BTreeSet::new(),
                hnsw: None,
                quant_hnsw: None,
                file_handle_stamp: None,
                repo_ranges_cache: std::sync::OnceLock::new(),
                #[cfg(test)]
                ann_queries: std::sync::atomic::AtomicUsize::new(0),
            };
            idx.write_file()?;
            let side = tomb_side_path(path);
            if side.exists() {
                fs::remove_file(&side).ok();
            }
            return Ok(());
        }
        // v3: int8 rows with a per-row scale
        let mut scales: Vec<u8> = Vec::with_capacity(rows.len() * 4);
        let mut qrows: Vec<u8> = Vec::with_capacity(rows.len() * dim);
        let mut codes: Vec<u8> = Vec::with_capacity(rows.len() * dim.div_ceil(8));
        let mut metas = Vec::with_capacity(rows.len());
        for (m, v) in rows {
            ensure!(v.len() == dim, "row {:?} has dim {}, expected {dim}", m.path, v.len());
            codes.extend(encode_code(&v));
            let (scale, q) = quantize_row(&v);
            scales.extend_from_slice(&scale.to_le_bytes());
            qrows.extend(q.into_iter().map(|x| x as u8));
            metas.push(m);
        }
        let metas_bytes = bincode::serialize(&metas)?;
        let tombs = bincode::serialize(&Vec::<u32>::new())?;
        let header_len = 8 + 4 + 4 + 4 + 8;
        let scale_off = align8(header_len + metas_bytes.len());
        let code_off = align8(scale_off + scales.len() + qrows.len());
        let mut out = Vec::with_capacity(code_off + codes.len() + 8 + tombs.len());
        out.extend_from_slice(MAGIC_V3);
        out.extend_from_slice(&(dim as u32).to_le_bytes());
        out.extend_from_slice(&(metas.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(metas_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&metas_bytes);
        out.resize(scale_off, 0);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qrows);
        out.resize(code_off, 0);
        out.extend_from_slice(&codes);
        out.extend_from_slice(&(tombs.len() as u64).to_le_bytes());
        out.extend_from_slice(&tombs);
        let tmp = path.with_extension("civec.tmp");
        {
            let mut f = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
            f.write_all(&out)?;
            f.sync_all().ok();
        }
        fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        let side = tomb_side_path(path);
        if side.exists() {
            fs::remove_file(&side).ok();
        }
        Ok(())
    }

    /// Where the per-row sections of a v3 file lie: (scales, rows, codes).
    pub fn v3_sections(file: &[u8]) -> (usize, usize, usize) {
        assert_eq!(&file[..8], MAGIC_V3);
        let dim = u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(file[20..28].try_into().unwrap()) as usize;
        let scale_off = align8(28 + meta_len);
        let q_off = scale_off + 4 * n;
        (scale_off, q_off, align8(q_off + n * dim))
    }

    /// What a v3 segment file written by the quantizer becomes when a
    /// compaction takes its rows, in place, through f32 (`row_vector`) and
    /// the quantizer again. The trip is not the identity, and this is all
    /// of what it changes:
    ///
    ///  - the binary code is derived again from the int8 values, so the bit
    ///    of a component stored as zero is set whatever its sign was (the
    ///    code written at embed time has it clear for a small negative one);
    ///  - the scale becomes `(127 * scale) / 127` computed in f32. That is
    ///    `scale` again for every scale the quantizer writes (`amax / 127`:
    ///    checked over all the f32 of a binade); one in 129 of the other
    ///    f32 comes back one ulp away.
    ///
    /// Header, metadata, int8 values, padding and tail stay as they are.
    /// Returns the file after the trip, the scales that moved and the code
    /// bits that were set; panics if the file holds anything the two rules
    /// do not cover (a scale more than one ulp away, a bit cleared).
    pub fn through_f32(file: &[u8]) -> (Vec<u8>, usize, usize) {
        let dim = u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize;
        let code_bytes = dim.div_ceil(8);
        let (scale_off, q_off, code_off) = v3_sections(file);
        let mut out = file.to_vec();
        let (mut scales_moved, mut bits_set) = (0usize, 0usize);
        for row in 0..n {
            let at = scale_off + 4 * row;
            let scale = f32::from_le_bytes(file[at..at + 4].try_into().unwrap());
            let q = &file[q_off + row * dim..q_off + (row + 1) * dim];
            let x: Vec<f32> = q.iter().map(|&b| b as i8 as f32 * scale).collect();
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let again = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            if again.to_bits() != scale.to_bits() {
                assert_eq!((i64::from(again.to_bits()) - i64::from(scale.to_bits())).abs(), 1, "row {row}: more than one ulp");
                scales_moved += 1;
            }
            out[at..at + 4].copy_from_slice(&again.to_le_bytes());
            for (i, v) in x.iter().enumerate() {
                let (byte, bit) = (code_off + row * code_bytes + i / 8, 1u8 << (i % 8));
                let stored = out[byte] & bit != 0;
                if *v >= 0.0 && !stored {
                    assert_eq!(q[i], 0, "row {row}: only a component stored as zero changes sign");
                    out[byte] |= bit;
                    bits_set += 1;
                }
                assert!(*v >= 0.0 || !stored, "row {row}: a set bit is never cleared");
            }
        }
        (out, scales_moved, bits_set)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::chunk_hash;

    fn meta(repo: &str, path: &str) -> VecRowMeta {
        VecRowMeta {
            chunk_hash: chunk_hash(path.as_bytes()),
            repo: repo.to_string(),
            path: path.to_string(),
            start_line: 1,
            end_line: 10,
        }
    }

    fn norm(mut v: Vec<f32>) -> Vec<f32> {
        let n = dot(&v, &v).sqrt();
        if n > 0.0 {
            for x in &mut v {
                *x /= n;
            }
        }
        v
    }

    /// Deterministic PRNG (xorshift64) so tests need no rand dep.
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            // uniform in [-1, 1)
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 1.0
        }
    }

    /// The bounded prescan keeps exactly the pairs that collecting a pair
    /// for every row and selecting the smallest keeps, whatever the pool,
    /// the number of rows and the ties between distances.
    #[test]
    fn prescan_best_equals_selecting_over_every_row() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let cases: [(usize, usize, f32); 9] = [
            (0, 4, 8.0),
            (3, 4, 8.0),
            (5000, 1, 3.0),
            (5000, 256, 40.0),
            (20_000, 256, 6.0),
            (20_000, 700, 500.0),
            (3000, 3000, 9.0),
            (9000, 2999, 1.0),
            (PRESCAN_BATCH * 2 + 1, PRESCAN_BATCH, 2.0),
        ];
        for (n, pool, spread) in cases {
            let dists: Vec<u32> = (0..n).map(|_| ((rng.next_f32() + 1.0) * spread) as u32).collect();
            // rows with gaps, as a tombstone filter leaves them
            let rows: Vec<u32> = (0..n as u32).map(|r| r * 3 + 1).collect();
            let dist = |r: u32| dists[(r / 3) as usize];
            let mut want: Vec<(u32, u32)> = rows.iter().map(|&r| (dist(r), r)).collect();
            want.sort_unstable();
            want.truncate(pool);
            let mut got = prescan_best(rows.iter().copied(), pool, dist);
            got.sort_unstable();
            assert_eq!(got, want, "n={n} pool={pool} spread={spread}");
        }
        // distances falling and rising: the kept worst pair must not shut out better rows
        for rising in [false, true] {
            let n = 10_000u32;
            let dist = |r: u32| if rising { r } else { n - r };
            let mut want: Vec<(u32, u32)> = (0..n).map(|r| (dist(r), r)).collect();
            want.sort_unstable();
            want.truncate(300);
            let mut got = prescan_best(0..n, 300, dist);
            got.sort_unstable();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn hamming_and_code_sanity() {
        let a = encode_code(&[1.0, -1.0, 1.0, -1.0]);
        let b = encode_code(&[1.0, -1.0, 1.0, -1.0]);
        let c = encode_code(&[-1.0, 1.0, -1.0, 1.0]);
        assert_eq!(hamming(&a, &b), 0, "identical vectors -> distance 0");
        assert_eq!(hamming(&a, &c), 4, "opposite signs -> distance = dim");
    }

    #[test]
    fn vecindex_create_open_search_ordering() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = vec![
            (meta("r1", "a.rs"), norm(vec![1.0, 0.05, 0.0, 0.0])),
            (meta("r1", "b.rs"), norm(vec![0.0, 1.0, 0.0, 0.0])),
            (meta("r1", "c.rs"), norm(vec![0.0, 0.0, 1.0, 0.0])),
            (meta("r2", "d.rs"), norm(vec![0.0, 0.0, 0.0, 1.0])),
        ];
        let q = norm(vec![1.0, 0.1, 0.0, 0.0]);
        let expected = ["a.rs", "b.rs", "c.rs"]; // strict dot ordering

        let idx = VecIndex::create(tmp.path(), "hash-v1", 4, rows.clone()).unwrap();
        assert_eq!(idx.len(), 4);
        let hits = idx.search(&q, 3);
        let got: Vec<&str> = hits.iter().map(|(r, _)| idx.row_meta(*r).path).collect();
        assert_eq!(got, expected, "planted nearest neighbor must rank first");
        assert!(hits[0].1 > hits[1].1 && hits[1].1 > hits[2].1);

        // Reopen from disk and repeat.
        let idx2 = VecIndex::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert_eq!(idx2.len(), 4);
        let hits2 = idx2.search(&q, 3);
        let got2: Vec<&str> =
            hits2.iter().map(|(r, _)| idx2.row_meta(*r).path).collect();
        assert_eq!(got2, expected, "ordering must survive reopen");

        // Absent index -> Ok(None); k > n -> n results.
        assert!(VecIndex::open(tmp.path(), "no-such-model").unwrap().is_none());
        assert_eq!(idx2.search(&q, 100).len(), 4);
        assert!(idx2.search(&q, 0).is_empty());
    }

    #[test]
    fn int8_segment_matches_f32_ranking() {
        // a v3 segment (int8 rows) ranks like the f32 rows it was
        // built from, and its rows round-trip through a compaction exactly.
        let tmp = tempfile::tempdir().unwrap();
        // n below the prescan pool (256): every row is rescored, so any
        // difference from brute force is the quantisation alone
        let (dim, n, k) = (256usize, 250usize, 10usize);
        let mut rng = Rng(0xC0FFEE);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| (meta("r", &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect())))
            .collect();
        let seg = tmp.path().join("m.d1.civec");
        VecIndex::create_segment(&seg, dim, rows.clone()).unwrap();
        assert_eq!(&fs::read(&seg).unwrap()[..8], MAGIC_V3);
        let idx = VecIndex::open_segment(&seg).unwrap();
        assert!(matches!(idx.store, Storage::Quant(_)));
        let mut agree_top1 = 0;
        let mut overlap = 0;
        for _ in 0..20 {
            let q = norm((0..dim).map(|_| rng.next_f32()).collect());
            let hits = idx.search(&q, k);
            let mut brute: Vec<(u32, f32)> =
                rows.iter().enumerate().map(|(i, (_, v))| (i as u32, dot(&q, v))).collect();
            brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            brute.truncate(k);
            agree_top1 += usize::from(hits[0].0 == brute[0].0);
            overlap += hits.iter().filter(|(r, _)| brute.iter().any(|(b, _)| b == r)).count();
            // int8 scores are within 1e-2 of the exact dot
            for (r, s) in &hits {
                assert!((s - dot(&q, &rows[*r as usize].1)).abs() < 1e-2, "{s} vs exact");
            }
        }
        assert!(agree_top1 >= 19, "top-1 agreement {agree_top1}/20");
        assert!(overlap >= 196, "top-{k} overlap {overlap}/200");
        // exact round-trip: dequantise -> requantise gives the same bytes
        let carried: Vec<(VecRowMeta, Vec<f32>)> = (0..n as u32).map(|r| (idx.row_meta(r).to_owned_meta(), idx.row_vector(r))).collect();
        let seg2 = tmp.path().join("m.d2.civec");
        VecIndex::create_segment(&seg2, dim, carried).unwrap();
        let idx2 = VecIndex::open_segment(&seg2).unwrap();
        let (Storage::Quant(m1), Storage::Quant(m2)) = (&idx.store, &idx2.store) else { panic!("v3") };
        for r in 0..n {
            assert_eq!(m1.row(r), m2.row(r), "row {r} requantised differently");
            assert!((m1.scales()[r] - m2.scales()[r]).abs() <= f32::EPSILON * m1.scales()[r]);
        }
    }

    #[test]
    fn search_in_repo_matches_filtered_search_over_runs() {
        // rows of three repos interleaved (several runs per repo): the
        // run-scoped search returns exactly what the predicate search does
        let tmp = tempfile::tempdir().unwrap();
        let (dim, n) = (64usize, 600usize);
        let mut rng = Rng(0xBEEF);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                let repo = ["a", "b", "c"][(i / 50) % 3];
                (meta(repo, &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect()))
            })
            .collect();
        let seg = tmp.path().join("m.d1.civec");
        VecIndex::create_segment(&seg, dim, rows.clone()).unwrap();
        let idx = VecIndex::open_segment(&seg).unwrap();
        assert_eq!(idx.repo_runs().count(), 12);
        assert_eq!(idx.repo_ranges("b").len(), 4);
        assert!(idx.repo_ranges("zzz").is_empty());
        let dead = BTreeSet::from([7u32, 51, 52]);
        for _ in 0..10 {
            let q = norm((0..dim).map(|_| rng.next_f32()).collect());
            for repo in ["a", "b", "c"] {
                let scoped = idx.search_in_repo(&q, 10, &dead, repo);
                let filtered = idx.search_where(&q, 10, &dead, &|r| idx.row_meta(r).repo == repo);
                assert_eq!(scoped, filtered, "repo {repo}");
                assert!(scoped.iter().all(|(r, _)| idx.row_meta(*r).repo == repo && !dead.contains(r)));
            }
        }
        let set = VecSet::open(tmp.path(), "m").unwrap().unwrap();
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());
        assert_eq!(set.search_repo(&q, 5, "c"), set.search_where(&q, 5, &|m| m.repo == "c"));
    }

    #[test]
    fn cached_repo_ranges_match_runs_and_walks_across_segments() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (dim, rows_per_seg) = (32usize, 900usize);
        let mut rng = Rng(0x55AA_1234_9999);
        for s in 0..3 {
            let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..rows_per_seg)
                .map(|i| {
                    let repo = ["alpha", "beta", "gamma"][(i / 13 + s) % 3];
                    (meta(repo, &format!("s{s}_f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect()))
                })
                .collect();
            VecIndex::create_segment(&dir.join(format!("m.d{s}.civec")), dim, rows).unwrap();
        }
        let set = VecSet::open(dir, "m").unwrap().unwrap();
        for repo in ["alpha", "beta", "gamma", "missing"] {
            for seg in set.segments() {
                let uncached: Vec<(u32, u32)> = seg
                    .repo_runs()
                    .filter(|(r, _)| *r == repo)
                    .map(|(_, rows)| (rows.start, rows.end))
                    .collect();
                // Merge adjacent equal-boundary runs the same way the cache does.
                let mut merged: Vec<(u32, u32)> = Vec::new();
                for (s, e) in uncached {
                    if let Some(last) = merged.last_mut() {
                        if last.1 == s {
                            last.1 = e;
                            continue;
                        }
                    }
                    merged.push((s, e));
                }
                let got: Vec<(u32, u32)> = seg.repo_ranges(repo).iter().map(|r| (r[0], r[1])).collect();
                assert_eq!(got, merged);
                assert!(seg.repo_ranges_cache.get().is_some(), "cache populated lazily");
            }
            // Repeat lookups hit the cache and stay exact.
            for _ in 0..3 {
                let got = set.repo_rows(repo);
                let mut want: Vec<Range<u32>> = Vec::new();
                for g in 0..set.raw_len() as u32 {
                    if set.row_meta(g).repo == repo {
                        match want.last_mut() {
                            Some(last) if last.end == g => last.end = g + 1,
                            _ => want.push(g..(g + 1)),
                        }
                    }
                }
                assert_eq!(got, want, "cached repo_rows equals merged row walk for {repo}");
            }
            let query = norm((0..dim).map(|_| rng.next_f32()).collect());
            assert_eq!(set.search_repo(&query, 10, repo), set.search_where(&query, 10, &|m| m.repo == repo));
        }
    }

    #[test]
    fn prescan_matches_bruteforce_topk() {
        let tmp = tempfile::tempdir().unwrap();
        let (dim, n, k) = (64usize, 200usize, 7usize);
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                (
                    meta("r", &format!("f{i}.rs")),
                    norm((0..dim).map(|_| rng.next_f32()).collect()),
                )
            })
            .collect();
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());

        let idx = VecIndex::create(tmp.path(), "hash-v1", dim, rows.clone()).unwrap();
        let hits = idx.search(&q, k);

        // Brute-force reference over the same planted vectors.
        let mut brute: Vec<(u32, f32)> = rows
            .iter()
            .enumerate()
            .map(|(i, (_, v))| (i as u32, dot(&q, v)))
            .collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        brute.truncate(k);

        assert_eq!(
            hits, brute,
            "binary prescan must equal exact brute-force top-k on small index"
        );
    }

    /// below-threshold create writes NO .cihnsw and uses the
    /// flat BQ path (result must equal brute-force top-k).
    #[test]
    fn below_threshold_no_cihnsw_flat_path() {
        let tmp = tempfile::tempdir().unwrap();
        // 200 rows < BQ prescan pool (256), so the flat path is exact here
        // (same regime as prescan_matches_bruteforce_topk).
        let (dim, n, k) = (32usize, 200usize, 8usize);
        let mut rng = Rng(0x123456789ABCDEF);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                (
                    meta("r", &format!("f{i}.rs")),
                    norm((0..dim).map(|_| rng.next_f32()).collect()),
                )
            })
            .collect();
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());

        // Default threshold is 1,000,000 -> no graph for 300 rows.
        let idx = VecIndex::create(tmp.path(), "hash-v1", dim, rows.clone()).unwrap();
        assert!(
            !tmp.path().join("hash-v1.cihnsw").exists(),
            "below-threshold create must not write .cihnsw"
        );
        assert!(idx.hnsw.is_none(), "flat path expected");

        let hits = idx.search(&q, k);
        let mut brute: Vec<(u32, f32)> = rows
            .iter()
            .enumerate()
            .map(|(i, (_, v))| (i as u32, dot(&q, v)))
            .collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        brute.truncate(k);
        assert_eq!(hits, brute, "flat path must match brute force");

        // Reopen: still no graph, same results.
        let idx2 = VecIndex::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert!(idx2.hnsw.is_none());
        assert_eq!(idx2.search(&q, k), brute);
    }

    /// above-threshold create writes .cihnsw and the HNSW path
    /// ranks a planted nearest neighbor #1 (in-memory and after reopen).
    #[test]
    fn above_threshold_cihnsw_planted_nn() {
        let tmp = tempfile::tempdir().unwrap();
        let (dim, n) = (64usize, 300usize);
        let opts = IndexOptions {
            hnsw_threshold: 100, // lowered so 300 rows trigger the graph
        };
        let mut rng = Rng(0xFEEDFACE1234567);
        let mut rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                (
                    meta("r", &format!("f{i}.rs")),
                    norm((0..dim).map(|_| rng.next_f32()).collect()),
                )
            })
            .collect();
        // Plant a near-duplicate of the query at row 137.
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());
        let planted = norm(
            q.iter()
                .map(|&x| x + 0.001 * rng.next_f32())
                .collect(),
        );
        rows[137] = (meta("r", "planted.rs"), planted);

        let idx =
            VecIndex::create_with_options(tmp.path(), "hash-v1", dim, rows.clone(), &opts)
                .unwrap();
        assert!(
            tmp.path().join("hash-v1.cihnsw").exists(),
            "above-threshold create must write .cihnsw"
        );
        assert!(idx.hnsw.is_some(), "HNSW path expected");

        let hits = idx.search(&q, 10);
        assert_eq!(hits.len(), 10);
        assert_eq!(hits[0].0, 137, "planted nearest neighbor must rank #1");
        assert_eq!(idx.row_meta(hits[0].0).path, "planted.rs");

        // Reopen: graph loads from disk, same winner.
        let idx2 = VecIndex::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert!(idx2.hnsw.is_some(), "open must load the .cihnsw graph");
        let hits2 = idx2.search(&q, 10);
        assert_eq!(hits2[0].0, 137, "planted NN must rank #1 after reopen");
        assert_eq!(hits, hits2, "in-memory and reloaded graph must agree");

        // Recall sanity on the HNSW path: top-10 should match brute force
        // almost exactly on this small deterministic fixture.
        let mut brute: Vec<(u32, f32)> = rows
            .iter()
            .enumerate()
            .map(|(i, (_, v))| (i as u32, dot(&q, v)))
            .collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        brute.truncate(10);
        let truth: std::collections::BTreeSet<u32> = brute.iter().map(|h| h.0).collect();
        let got: std::collections::BTreeSet<u32> = hits2.iter().map(|h| h.0).collect();
        let recall = got.intersection(&truth).count() as f64 / 10.0;
        assert!(recall >= 0.9, "HNSW path recall {recall} too low on fixture");
    }

    /// tombstoned rows are never returned on the HNSW path.
    #[test]
    fn hnsw_path_excludes_tombstones() {
        let tmp = tempfile::tempdir().unwrap();
        let (dim, n) = (64usize, 200usize);
        let opts = IndexOptions {
            hnsw_threshold: 100,
        };
        let mut rng = Rng(0x0BAD5EED0BAD5EED);
        let mut rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                (
                    meta("r", &format!("f{i}.rs")),
                    norm((0..dim).map(|_| rng.next_f32()).collect()),
                )
            })
            .collect();
        // Plant the two closest vectors to the query; the closest is droppable.
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());
        rows[7] = (
            meta("drop", "nearest.rs"),
            norm(q.iter().map(|&x| x + 0.0005 * rng.next_f32()).collect()),
        );
        rows[42] = (
            meta("keep", "second.rs"),
            norm(q.iter().map(|&x| x + 0.002 * rng.next_f32()).collect()),
        );

        let mut idx =
            VecIndex::create_with_options(tmp.path(), "hash-v1", dim, rows, &opts).unwrap();
        assert!(idx.hnsw.is_some());
        assert_eq!(idx.search(&q, 5)[0].0, 7, "setup: row 7 is the NN");

        let deleted = idx.delete_where(|m| m.repo == "drop");
        assert_eq!(deleted, 1);
        let hits = idx.search(&q, 5);
        assert!(
            hits.iter().all(|(r, _)| *r != 7),
            "tombstoned row must never be returned via HNSW path"
        );
        assert_eq!(hits[0].0, 42, "second-planted row becomes #1");

        // Tombstones persist; HNSW path still excludes the row after reopen.
        idx.save_tombstones().unwrap();
        drop(idx);
        let idx2 = VecIndex::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert!(idx2.hnsw.is_some());
        let hits2 = idx2.search(&q, 5);
        assert!(hits2.iter().all(|(r, _)| *r != 7));
        assert_eq!(hits2[0].0, 42);
    }

    /// Shrinking a rebuild below the threshold removes a stale .cihnsw.
    #[test]
    fn rebuild_below_threshold_removes_stale_cihnsw() {
        let tmp = tempfile::tempdir().unwrap();
        let dim = 16usize;
        let opts = IndexOptions {
            hnsw_threshold: 100,
        };
        let mut rng = Rng(0x7777);
        let mkrows = |n: usize, rng: &mut Rng| -> Vec<(VecRowMeta, Vec<f32>)> {
            (0..n)
                .map(|i| {
                    (
                        meta("r", &format!("f{i}.rs")),
                        norm((0..dim).map(|_| rng.next_f32()).collect()),
                    )
                })
                .collect()
        };

        let idx =
            VecIndex::create_with_options(tmp.path(), "hash-v1", dim, mkrows(150, &mut rng), &opts)
                .unwrap();
        assert!(idx.hnsw.is_some());
        assert!(tmp.path().join("hash-v1.cihnsw").exists());
        drop(idx);

        // Rebuild with fewer rows: sidecar must be gone and results exact.
        let rows = mkrows(50, &mut rng);
        let idx =
            VecIndex::create_with_options(tmp.path(), "hash-v1", dim, rows.clone(), &opts)
                .unwrap();
        assert!(idx.hnsw.is_none());
        assert!(
            !tmp.path().join("hash-v1.cihnsw").exists(),
            "stale .cihnsw must be removed on below-threshold rebuild"
        );
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());
        let hits = idx.search(&q, 5);
        let mut brute: Vec<(u32, f32)> = rows
            .iter()
            .enumerate()
            .map(|(i, (_, v))| (i as u32, dot(&q, v)))
            .collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        brute.truncate(5);
        assert_eq!(hits, brute);
    }

    /// Two servers (two opened sets) tombstone different rows of one
    /// segment: neither write may undo the other's.
    #[test]
    fn side_file_tombstones_union_across_writers() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = vec![
            (meta("r", "a.rs"), norm(vec![1.0, 0.0, 0.0])),
            (meta("r", "b.rs"), norm(vec![0.0, 1.0, 0.0])),
            (meta("r", "c.rs"), norm(vec![0.0, 0.0, 1.0])),
        ];
        VecIndex::create(tmp.path(), "hash-v1", 3, rows).unwrap();
        let mut a = VecSet::open(tmp.path(), "hash-v1").unwrap().unwrap();
        let mut b = VecSet::open(tmp.path(), "hash-v1").unwrap().unwrap();
        a.delete_rows(&[0u32].into_iter().collect());
        a.save_tombstones().unwrap();
        // b's in-memory view still has row 0 live; its save must not resurrect it
        b.delete_rows(&[2u32].into_iter().collect());
        b.save_tombstones().unwrap();
        let c = VecSet::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert!(c.is_deleted(0) && c.is_deleted(2) && !c.is_deleted(1));
        // tombstone_on_disk (the non-mutating path) unions the same way
        b.tombstone_on_disk(&[1u32].into_iter().collect()).unwrap();
        let d = VecSet::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert_eq!(d.len(), 0);
    }

    #[test]
    fn delete_where_and_persistence() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = vec![
            (meta("keep", "a.rs"), norm(vec![1.0, 0.0, 0.0])),
            (meta("drop", "b.rs"), norm(vec![0.9, 0.1, 0.0])),
            (meta("drop", "c.rs"), norm(vec![0.8, 0.2, 0.0])),
            (meta("keep", "d.rs"), norm(vec![0.0, 1.0, 0.0])),
        ];
        let mut idx = VecIndex::create(tmp.path(), "hash-v1", 3, rows).unwrap();

        let q = norm(vec![1.0, 0.0, 0.0]);
        assert_eq!(idx.search(&q, 4).len(), 4);

        let deleted = idx.delete_where(|m| m.repo == "drop");
        assert_eq!(deleted, 2);
        assert_eq!(idx.len(), 2);
        // Tombstoned rows are excluded immediately (in-memory).
        let paths: Vec<&str> = idx
            .search(&q, 4)
            .iter()
            .map(|(r, _)| idx.row_meta(*r).path)
            .collect();
        assert_eq!(paths, ["a.rs", "d.rs"]);
        // Re-deleting is a no-op.
        assert_eq!(idx.delete_where(|m| m.repo == "drop"), 0);

        idx.save_tombstones().unwrap();
        drop(idx);

        // Tombstones survive reopen.
        let idx2 = VecIndex::open(tmp.path(), "hash-v1").unwrap().unwrap();
        assert_eq!(idx2.len(), 2);
        let paths2: Vec<&str> = idx2
            .search(&q, 4)
            .iter()
            .map(|(r, _)| idx2.row_meta(*r).path)
            .collect();
        assert_eq!(paths2, ["a.rs", "d.rs"]);
    }

    /// Rows the way writers lay them out (file by file) with empty and
    /// non-ASCII repo and path strings.
    fn varied_rows(n: usize, dim: usize, seed: u64) -> Vec<(VecRowMeta, Vec<f32>)> {
        const REPOS: [&str; 4] = ["alpha", "", "dépôt", "仓库"];
        const PATHS: [&str; 5] = ["src/lib.rs", "", "docs/überblick.md", "数据/模型.py", "🦀 dir/a b.rs"];
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(n);
        let mut file = 0usize;
        while out.len() < n {
            let repo = REPOS[(file / 7) % REPOS.len()];
            let path = format!("{}{}", PATHS[file % PATHS.len()], if file % 3 == 0 { String::new() } else { file.to_string() });
            for chunk in 0..1 + file % 4 {
                if out.len() == n {
                    break;
                }
                let v = norm((0..dim).map(|_| rng.next_f32()).collect());
                out.push((
                    VecRowMeta {
                        chunk_hash: chunk_hash(format!("{repo}/{path}#{chunk}").as_bytes()),
                        repo: repo.to_string(),
                        path: path.clone(),
                        start_line: chunk as u32 * 30 + 1,
                        end_line: chunk as u32 * 30 + 30,
                    },
                    v,
                ));
            }
            file += 1;
        }
        out
    }

    /// The metadata read in place from a mapped segment (v2 and v3) is the
    /// metadata that was written, row for row, and the run tables agree
    /// with the rows.
    #[test]
    fn mapped_row_meta_equals_what_was_written() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = varied_rows(700, 16, 0xfeed);
        let want: Vec<VecRowMeta> = rows.iter().map(|(m, _)| m.clone()).collect();

        // v3 (create_segment) and v2 (the full build's write_file)
        let v3 = tmp.path().join("m.d0000000000001.civec");
        VecIndex::create_segment(&v3, 16, rows.clone()).unwrap();
        drop(VecIndex::create(tmp.path(), "v2", 16, rows).unwrap());
        let opened = [VecIndex::open_segment(&v3).unwrap(), VecIndex::open(tmp.path(), "v2").unwrap().unwrap()];
        for idx in &opened {
            assert!(idx.metas.is_in_place(), "a mapped segment keeps no owned rows");
            assert_eq!(idx.raw_len(), want.len());
            for (r, w) in want.iter().enumerate() {
                assert_eq!(idx.row_meta(r as u32), w.as_row(), "row {r}");
                assert_eq!(idx.row_hash(r as u32), w.chunk_hash);
            }
            // file runs: consecutive, covering, one (repo, path) each
            let mut next = 0u32;
            for (m, run) in idx.file_runs(0..want.len() as u32) {
                assert_eq!(run.start, next);
                for r in run.clone() {
                    assert_eq!((want[r as usize].repo.as_str(), want[r as usize].path.as_str()), (m.repo, m.path));
                }
                if let Some(after) = want.get(run.end as usize) {
                    assert!(after.repo != m.repo || after.path != m.path, "run ended inside a file");
                }
                next = run.end;
            }
            assert_eq!(next as usize, want.len());
            // repo runs
            let mut next = 0u32;
            for (repo, run) in idx.repo_runs() {
                assert_eq!(run.start, next);
                assert!(run.clone().all(|r| want[r as usize].repo == repo));
                assert!(want.get(run.end as usize).is_none_or(|m| m.repo != repo));
                next = run.end;
            }
            assert_eq!(next as usize, want.len());
        }
    }

    /// A damaged metadata block fails at open with the errors the
    /// deserializer gave; nothing is handed out from it later.
    #[test]
    fn corrupt_meta_block_is_rejected_at_open() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = varied_rows(40, 8, 7);
        let good = tmp.path().join("good.civec");
        VecIndex::create_segment(&good, 8, rows).unwrap();
        let bytes = fs::read(&good).unwrap();
        let meta_len = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
        let (meta_at, meta_end) = (28usize, 28 + meta_len);
        let open_err = |name: &str, b: &[u8]| -> String {
            let p = tmp.path().join(name);
            fs::write(&p, b).unwrap();
            match VecIndex::open_segment(&p) {
                Ok(_) => panic!("{name}: a damaged segment opened"),
                Err(e) => format!("{e:#}"),
            }
        };

        // first string length runs past the block
        let mut b = bytes.clone();
        b[meta_at + 8 + 16..meta_at + 8 + 24].copy_from_slice(&(meta_len as u64 * 2).to_le_bytes());
        assert!(open_err("len.civec", &b).contains("corrupt .civec file"));

        // a string that is not UTF-8 (row 0's repo is "alpha")
        let mut b = bytes.clone();
        b[meta_at + 8 + 24] = 0xff;
        assert!(open_err("utf8.civec", &b).contains("corrupt .civec file"));

        // the last record cut short: the header's meta_len ends inside it
        let mut b = bytes.clone();
        b[20..28].copy_from_slice(&((meta_len - 5) as u64).to_le_bytes());
        assert!(open_err("cut.civec", &b).contains("corrupt .civec file"));

        // a row count the block cannot hold
        let mut b = bytes.clone();
        b[meta_at..meta_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(open_err("count.civec", &b).contains("corrupt .civec file"));

        // a well-formed block with fewer rows than the header announces
        let fewer = bincode::serialize(&varied_rows(39, 8, 7).into_iter().map(|(m, _)| m).collect::<Vec<_>>()).unwrap();
        let mut b = bytes.clone();
        b[meta_at..meta_at + fewer.len()].copy_from_slice(&fewer);
        assert!(open_err("fewer.civec", &b).contains("meta count != n_rows"));

        // a meta_len past the end of the file
        let mut b = bytes.clone();
        b[20..28].copy_from_slice(&(bytes.len() as u64 * 4).to_le_bytes());
        let _ = open_err("past.civec", &b);

        // the file cut inside the metadata block
        let _ = open_err("short.civec", &bytes[..meta_end - 9]);

        // and the untouched bytes still open
        assert_eq!(VecIndex::open_segment(&good).unwrap().raw_len(), 40);
    }

    /// `live_files` and `repo_rows` say what a walk over every live row's
    /// metadata says.
    #[test]
    fn set_file_and_repo_views_match_a_row_walk() {
        let tmp = tempfile::tempdir().unwrap();
        for (i, seed) in [3u64, 5, 9].into_iter().enumerate() {
            VecIndex::create_segment(&tmp.path().join(format!("m.d{i:013}.civec")), 8, varied_rows(150 + 40 * i, 8, seed)).unwrap();
        }
        let mut set = VecSet::open(tmp.path(), "m").unwrap().unwrap();
        assert_eq!(set.segments().len(), 3);
        // tombstone some whole files and some single rows
        let killed = set.delete_where(|m| m.path.ends_with('7') || m.start_line == 31);
        assert!(killed > 0);

        let mut want: BTreeSet<(String, String)> = BTreeSet::new();
        for g in set.live_rows() {
            let m = set.row_meta(g);
            want.insert((m.repo.to_string(), m.path.to_string()));
        }
        let got: BTreeSet<(String, String)> = set.live_files().map(|(r, p)| (r.to_string(), p.to_string())).collect();
        assert_eq!(got, want);
        let all: BTreeSet<(String, String)> =
            (0..set.raw_len() as u32).map(|g| set.row_meta(g)).map(|m| (m.repo.to_string(), m.path.to_string())).collect();
        assert!(got.len() < all.len(), "a fully tombstoned file is not live");

        for repo in ["alpha", "", "dépôt", "仓库", "absent"] {
            let rows = set.repo_rows(repo);
            assert!(rows.windows(2).all(|w| w[0].end <= w[1].start), "ascending and disjoint");
            let inside = |g: u32| rows.iter().any(|r| r.contains(&g));
            for g in 0..set.raw_len() as u32 {
                assert_eq!(inside(g), set.row_meta(g).repo == repo, "row {g} of {repo:?}");
            }
            let q = norm(vec![0.3, -0.2, 0.9, 0.1, 0.0, 0.4, -0.7, 0.2]);
            assert_eq!(set.search_repo(&q, 9, repo), set.search_where(&q, 9, &|m| m.repo == repo));
        }
        for seg in 0..3 {
            assert_eq!(set.offset(seg), set.segments()[..seg].iter().map(|s| s.raw_len() as u32).sum::<u32>());
        }
    }
    /// Sets opened while another set holds a segment share it; what makes a
    /// set fresh (the segment list, the tombstone side files) is still read
    /// on every open.
    #[test]
    fn sets_share_open_segments_and_stay_fresh() {
        let tmp = tempfile::tempdir().unwrap();
        for i in 0..2u64 {
            VecIndex::create_segment(&tmp.path().join(format!("m.d{i:013}.civec")), 8, varied_rows(60, 8, 20 + i)).unwrap();
        }
        let open = || VecSet::open(tmp.path(), "m").unwrap().unwrap();
        let a = open();
        let b = open();
        assert!((0..2).all(|i| Arc::ptr_eq(&a.segments()[i], &b.segments()[i])), "the second set re-opened a segment");

        // rows tombstoned through one set: the next open sees them, the
        // sets opened before keep their own view
        let doomed: std::collections::HashSet<u32> = [0, 5, a.offset(1) + 2].into_iter().collect();
        a.tombstone_on_disk(&doomed).unwrap();
        let c = open();
        assert!(Arc::ptr_eq(&a.segments()[0], &c.segments()[0]));
        assert_eq!(c.len(), a.len() - 3);
        assert!(doomed.iter().all(|&g| c.is_deleted(g) && !a.is_deleted(g) && !b.is_deleted(g)));
        let q = norm(vec![0.3, -0.2, 0.9, 0.1, 0.0, 0.4, -0.7, 0.2]);
        assert!(c.search(&q, 120).iter().all(|(g, _)| !doomed.contains(g)));

        // a segment written since joins the shared ones
        VecIndex::create_segment(&tmp.path().join("m.d0000000000002.civec"), 8, varied_rows(30, 8, 33)).unwrap();
        let d = open();
        assert_eq!((d.segments().len(), d.raw_len()), (3, 150));
        assert!(Arc::ptr_eq(&a.segments()[1], &d.segments()[1]));
        assert_eq!(d.len(), 147);

        // nothing outlives the sets: the mapping goes with the last one
        let seg0 = a.segments()[0].path().to_path_buf();
        let stamp = file_stamp(&seg0);
        assert!(OPEN_SEGMENTS.get(&seg0, stamp).is_some());
        drop((a, b, c, d));
        assert!(OPEN_SEGMENTS.get(&seg0, stamp).is_none());
        assert_eq!(open().len(), 147);
    }

    #[test]
    fn open_segments_match_on_path_and_stamp() {
        let reg: OpenSegments<String> = OpenSegments::new();
        let t = std::time::SystemTime::now();
        let later = t + std::time::Duration::from_secs(1);
        let (p, q) = (Path::new("a.civec"), Path::new("b.civec"));
        let seg = Arc::new("first".to_string());
        reg.put(p, (10, Some(t)), &seg);
        assert!(reg.get(p, (10, Some(t))).is_some_and(|s| Arc::ptr_eq(&s, &seg)));
        assert!(reg.get(p, (11, Some(t))).is_none(), "another length is another file");
        assert!(reg.get(p, (10, Some(later))).is_none(), "another mtime is another file");
        assert!(reg.get(q, (10, Some(t))).is_none());
        // a file that could not be stat'ed is neither recorded nor matched
        reg.put(q, (0, None), &seg);
        assert!(reg.get(q, (0, None)).is_none() && reg.get(p, (10, None)).is_none());
        // a rewritten file replaces its entry
        let newer = Arc::new("second".to_string());
        reg.put(p, (12, Some(later)), &newer);
        assert!(reg.get(p, (10, Some(t))).is_none());
        assert!(reg.get(p, (12, Some(later))).is_some_and(|s| Arc::ptr_eq(&s, &newer)));
        // entries are weak, and dead ones are dropped on the next insert
        drop(newer);
        assert!(reg.get(p, (12, Some(later))).is_none());
        reg.put(q, (1, Some(t)), &seg);
        assert_eq!(reg.open.lock().unwrap().len(), 1);
    }

    // ---- the streaming writers against the writer they replace ------------

    /// Rows that reach the corners of the quantizer: all-zero rows,
    /// components of both signs that round to zero, very large and very
    /// small rows, negative zero.
    fn awkward_rows(n: usize, dim: usize, seed: u64) -> Vec<(VecRowMeta, Vec<f32>)> {
        let mut rows = varied_rows(n, dim, seed);
        for (i, (_, v)) in rows.iter_mut().enumerate() {
            match i % 7 {
                1 => v.iter_mut().for_each(|x| *x = 0.0),
                2 => v.iter_mut().step_by(3).for_each(|x| *x *= 1e-4),
                3 => v.iter_mut().for_each(|x| *x *= 1e20),
                4 => v.iter_mut().for_each(|x| *x *= 1e-30),
                5 => {
                    v[0] = -0.0;
                    if dim > 1 {
                        v[1] = f32::MIN_POSITIVE;
                    }
                }
                _ => {}
            }
        }
        rows
    }

    /// Extensions of the files in `dir`, sorted.
    fn extensions(dir: &Path) -> Vec<String> {
        let mut out: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().is_file())
            .map(|e| e.path().extension().and_then(|x| x.to_str()).unwrap_or("").to_string())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// A segment written a row at a time is, byte for byte, the segment the
    /// in-memory writer built from the same rows: int8 and f32 layout,
    /// sections kept in memory and sections spooled to scratch files.
    #[test]
    fn streamed_segments_are_the_segments_built_in_memory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for (case, (n, dim)) in [(0usize, 8usize), (1, 1), (3, 13), (257, 64), (2000, 100)].into_iter().enumerate() {
            let rows = awkward_rows(n, dim, 40 + case as u64);
            let (want_path, got_path) = (dir.join("want.civec"), dir.join("got.civec"));
            for f32_rows in [false, true] {
                reference::create_segment(&want_path, dim, rows.clone(), f32_rows).unwrap();
                let want = fs::read(&want_path).unwrap();
                assert_eq!(&want[..8], if f32_rows { MAGIC } else { MAGIC_V3 });
                for (rows_mem, side_mem) in [(ROWS_IN_MEMORY, SIDE_IN_MEMORY), (0, 0), (1000, 50)] {
                    let mut w = SegmentWriter::with_layout(dir, dim, f32_rows, rows_mem, side_mem).unwrap();
                    for (i, (m, v)) in rows.iter().enumerate() {
                        assert_eq!(w.push(&m.as_row(), v).unwrap(), i as u32);
                    }
                    assert_eq!(w.rows() as usize, n);
                    assert_eq!(w.rows.on_disk(), n * dim * if f32_rows { 4 } else { 1 } > rows_mem);
                    w.finish(&got_path).unwrap();
                    assert!(fs::read(&got_path).unwrap() == want, "n={n} dim={dim} f32={f32_rows} in memory=({rows_mem}, {side_mem})");
                }
            }
            // the wrapper callers with rows in hand use
            reference::create_segment(&want_path, dim, rows.clone(), false).unwrap();
            VecIndex::create_segment(&got_path, dim, rows).unwrap();
            assert!(fs::read(&got_path).unwrap() == fs::read(&want_path).unwrap(), "create_segment, n={n} dim={dim}");
            // and it opens
            assert_eq!(VecIndex::open_segment(&got_path).unwrap().raw_len(), n);
        }
        // nothing but the segments is left: no temp file, no scratch file
        assert_eq!(extensions(dir), ["civec"]);
        // a row of the wrong size is refused as before
        let mut w = SegmentWriter::new(dir, 4).unwrap();
        let m = meta("r", "a.rs");
        let err = w.push(&m.as_row(), &[0.0; 3]).unwrap_err().to_string();
        assert_eq!(err, "row \"a.rs\" has dim 3, expected 4");
        assert!(SegmentWriter::new(dir, 0).is_err());
    }

    /// A row copied from an earlier one is that vector pushed again.
    #[test]
    fn a_row_copied_from_an_earlier_one_is_its_vector_pushed_again() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (n, dim) = (600usize, 48usize);
        let base = awkward_rows(n, dim, 77);
        // every third row repeats the vector of row i/2 (itself a repeat at times)
        let earlier = |i: usize| (i % 3 == 2).then_some(i / 2);
        let mut rows: Vec<(VecRowMeta, Vec<f32>)> = Vec::with_capacity(n);
        for (i, (meta, own)) in base.iter().enumerate() {
            let v = match earlier(i) {
                Some(j) => rows[j].1.clone(),
                None => own.clone(),
            };
            rows.push((meta.clone(), v));
        }
        let (want_path, got_path) = (dir.join("want.civec"), dir.join("got.civec"));
        for f32_rows in [false, true] {
            reference::create_segment(&want_path, dim, rows.clone(), f32_rows).unwrap();
            let want = fs::read(&want_path).unwrap();
            for in_memory in [ROWS_IN_MEMORY, 0, 4096] {
                let mut w = SegmentWriter::with_layout(dir, dim, f32_rows, in_memory, in_memory).unwrap();
                for (i, (m, v)) in rows.iter().enumerate() {
                    let row = match earlier(i) {
                        Some(j) => w.push_copy_of(&m.as_row(), j as u32).unwrap(),
                        None => w.push(&m.as_row(), v).unwrap(),
                    };
                    assert_eq!(row, i as u32);
                }
                assert!(w.push_copy_of(&rows[0].0.as_row(), n as u32).is_err(), "a row not written yet");
                w.finish(&got_path).unwrap();
                assert!(fs::read(&got_path).unwrap() == want, "f32={f32_rows} in memory={in_memory}");
            }
        }
        assert_eq!(extensions(dir), ["civec"]);
    }

    /// Scales no writer produces, for rows a compaction must still carry
    /// the way it always did.
    const ODD_SCALES: [f32; 9] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25, 0.0, -0.0, 1e-42, f32::MAX, f32::MIN_POSITIVE];

    /// A v3 segment at `path` whose stored rows are not all what the
    /// quantizer writes: some scales replaced by [`ODD_SCALES`], some rows
    /// scaled down so that their largest value is under 127, a -128.
    fn odd_segment(path: &Path, n: usize, dim: usize, seed: u64) -> VecIndex {
        VecIndex::create_segment(path, dim, awkward_rows(n, dim, seed)).unwrap();
        let mut bytes = fs::read(path).unwrap();
        let (scale_off, q_off, _) = reference::v3_sections(&bytes);
        for row in 0..n {
            match row % 5 {
                1 => {
                    let odd = ODD_SCALES[(row / 5) % ODD_SCALES.len()];
                    bytes[scale_off + 4 * row..scale_off + 4 * row + 4].copy_from_slice(&odd.to_le_bytes());
                }
                2 => {
                    for b in &mut bytes[q_off + row * dim..q_off + (row + 1) * dim] {
                        *b = ((*b as i8) / 3) as u8;
                    }
                }
                3 => bytes[q_off + row * dim] = -128i8 as u8,
                _ => {}
            }
        }
        fs::write(path, &bytes).unwrap();
        VecIndex::open_segment(path).unwrap()
    }

    /// A compaction copies the rows it carries: metadata, scale, int8
    /// values and binary code are the ones the inputs hold, damaged or not.
    #[test]
    fn carried_rows_are_copied_as_stored() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let dim = 96usize;
        let mut segs: Vec<VecIndex> = Vec::new();
        for (i, n) in [900usize, 1, 700].into_iter().enumerate() {
            let p = dir.join(format!("m.d{i:013}.civec"));
            VecIndex::create_segment(&p, dim, awkward_rows(n, dim, 500 + i as u64)).unwrap();
            segs.push(VecIndex::open_segment(&p).unwrap());
        }
        segs.push(odd_segment(&dir.join("m.d0000000000009.civec"), 400, dim, 77));
        let inputs: Vec<&VecIndex> = segs.iter().collect();
        // most rows, in an order that mixes the segments
        let mut order: Vec<(u32, u32)> = Vec::new();
        for (s, seg) in segs.iter().enumerate() {
            order.extend((0..seg.raw_len() as u32).filter(|r| r % 11 != 3).map(|r| (s as u32, r)));
        }
        let mut rng = Rng(0xABCD);
        for i in (1..order.len()).rev() {
            let j = (((rng.next_f32() + 1.0) / 2.0) * (i + 1) as f32) as usize;
            order.swap(i, j.min(i));
        }
        let new_path = dir.join("new.civec");
        write_carried(&new_path, dim, &inputs, &order).unwrap();
        let out = VecIndex::open_segment(&new_path).unwrap();
        assert_eq!(out.raw_len(), order.len());
        for (i, &(s, r)) in order.iter().enumerate() {
            let src = &segs[s as usize];
            let (m, n) = (out.row_meta(i as u32), src.row_meta(r));
            assert_eq!(
                (m.chunk_hash, m.repo, m.path, m.start_line, m.end_line),
                (n.chunk_hash, n.repo, n.path, n.start_line, n.end_line),
                "row {i}"
            );
            let (a, b) = (out.stored_quant(i as u32).unwrap(), src.stored_quant(r).unwrap());
            assert_eq!((a.0.to_bits(), a.1, a.2), (b.0.to_bits(), b.1, b.2), "row {i}");
        }
        drop(out);
        // no row carried: an empty segment, as before
        let old_path = dir.join("old.civec");
        write_carried(&new_path, dim, &inputs, &[]).unwrap();
        reference::create_segment(&old_path, dim, Vec::new(), false).unwrap();
        assert!(fs::read(&new_path).unwrap() == fs::read(&old_path).unwrap());
        drop(segs);
        fs::remove_file(&new_path).unwrap();
        fs::remove_file(&old_path).unwrap();
        assert_eq!(extensions(dir), ["civec"], "a scratch file was left");
    }

    /// A compaction that carries every row in place writes the file it
    /// read. The trip through f32 that compactions made until 0.1.14 did
    /// not: it set the code bits of the components stored as zero.
    #[test]
    fn a_compaction_leaves_a_row_as_it_is() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (n, dim) = (3000usize, 96usize);
        let fresh = dir.join("fresh.civec");
        VecIndex::create_segment(&fresh, dim, awkward_rows(n, dim, 4242)).unwrap();
        let seg = VecIndex::open_segment(&fresh).unwrap();
        let all: Vec<(u32, u32)> = (0..n as u32).map(|r| (0, r)).collect();
        let once = dir.join("once.civec");
        write_carried(&once, dim, &[&seg], &all).unwrap();
        let (stored, carried) = (fs::read(&fresh).unwrap(), fs::read(&once).unwrap());
        assert!(carried == stored, "a compaction changed a row it carried");
        // what the old trip would have done to the same file
        let (old, scales_moved, bits_set) = reference::through_f32(&stored);
        assert!(bits_set > 0 && old != stored, "no row shows what the old trip changed");
        assert_eq!(scales_moved, 0);
    }

    /// Rows of f32 segments (v2 files, segments held in memory) are
    /// quantized by a compaction exactly as before, and the f32 layout (the
    /// A/B knob) is written exactly as before from any input.
    #[test]
    fn carried_f32_rows_are_quantized_as_before() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let dim = 40usize;
        // a mapped v2 segment, a segment built in memory, a mapped v3 segment
        let v2_path = dir.join("m.d0000000000001.civec");
        reference::create_segment(&v2_path, dim, awkward_rows(300, dim, 1), true).unwrap();
        let mapped = VecIndex::open_segment(&v2_path).unwrap();
        assert!(matches!(mapped.store, Storage::Mapped(_)));
        let owned = VecIndex::create(&dir.join("owned"), "m", dim, awkward_rows(120, dim, 2)).unwrap();
        assert!(matches!(owned.store, Storage::Owned { .. }) && !owned.metas.is_in_place());
        let v3_path = dir.join("m.d0000000000003.civec");
        VecIndex::create_segment(&v3_path, dim, awkward_rows(200, dim, 3)).unwrap();
        let quant = VecIndex::open_segment(&v3_path).unwrap();

        let carry = |inputs: &[&VecIndex], f32_rows: bool| -> (Vec<u8>, Vec<u8>) {
            // rows of the inputs interleaved, a few left out
            let mut order: Vec<(u32, u32)> = Vec::new();
            let most = inputs.iter().map(|s| s.raw_len()).max().unwrap() as u32;
            for r in 0..most {
                for (s, seg) in inputs.iter().enumerate() {
                    if (r as usize) < seg.raw_len() && r % 9 != 4 {
                        order.push((s as u32, r));
                    }
                }
            }
            let (new_path, old_path) = (dir.join("new.civec"), dir.join("old.civec"));
            write_carried_as(&new_path, dim, inputs, &order, f32_rows).unwrap();
            let through_f32: Vec<(VecRowMeta, Vec<f32>)> = order
                .iter()
                .map(|&(s, r)| (inputs[s as usize].row_meta(r).to_owned_meta(), inputs[s as usize].row_vector(r)))
                .collect();
            reference::create_segment(&old_path, dim, through_f32, f32_rows).unwrap();
            (fs::read(&new_path).unwrap(), fs::read(&old_path).unwrap())
        };
        // f32 inputs into an int8 segment
        let (new, old) = carry(&[&mapped, &owned], false);
        assert!(new == old, "f32 rows quantized differently");
        assert_eq!(&new[..8], MAGIC_V3);
        // any input into the f32 layout
        let (new, old) = carry(&[&mapped, &owned, &quant], true);
        assert!(new == old, "the f32 layout differs");
        assert_eq!(&new[..8], MAGIC);
    }

    /// A v3 int8 segment written above the HNSW threshold gets a sidecar,
    /// walks quantized rows for search with recall >= 0.95, reloads from
    /// disk deterministically, and falls back cleanly on corrupt/stale files.
    #[test]
    fn v3_segment_hnsw_recall_tombstones_and_sidecar_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (dim, n, k) = (128usize, 2_000usize, 10usize);
        let mut rng = Rng(0x1234_9876_ABCD_5555);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| {
                let repo = ["r0", "r1", "r2"][(i / 17) % 3];
                (meta(repo, &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect()))
            })
            .collect();
        let queries: Vec<Vec<f32>> =
            (0..20).map(|_| norm((0..dim).map(|_| rng.next_f32()).collect())).collect();
        let seg = dir.join("m.d0001.civec");
        let hpath = segment_hnsw_path(&seg);

        let mut w = SegmentWriter::new(dir, dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(&seg, &IndexOptions { hnsw_threshold: 500 }).unwrap();
        assert!(hpath.exists(), "above-threshold v3 write wrote .cihnsw sidecar");
        assert_eq!(&fs::read(&seg).unwrap()[..8], MAGIC_V3);

        let idx = VecIndex::open_segment(&seg).unwrap();
        assert!(idx.quant_hnsw.is_some(), "open_segment loaded int8 HNSW");
        assert_eq!(idx.ann_queries.load(std::sync::atomic::Ordering::Relaxed), 0);

        let mut recall = 0.0;
        for q in &queries {
            let before = idx.ann_queries.load(std::sync::atomic::Ordering::Relaxed);
            let hits = idx.search(q, k);
            assert_eq!(
                idx.ann_queries.load(std::sync::atomic::Ordering::Relaxed),
                before + 1,
                "search used the HNSW path"
            );
            assert_eq!(hits.len(), k);
            let mut brute: Vec<(u32, f32)> =
                rows.iter().enumerate().map(|(i, (_, v))| (i as u32, dot(q, v))).collect();
            brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            brute.truncate(k);
            let got: std::collections::BTreeSet<u32> = hits.iter().map(|h| h.0).collect();
            let truth: std::collections::BTreeSet<u32> = brute.iter().map(|h| h.0).collect();
            recall += got.intersection(&truth).count() as f64 / k as f64;
        }
        recall /= queries.len() as f64;
        assert!(recall >= 0.95, "v3 HNSW recall@10 {recall:.4} < 0.95");

        // Reload from disk: identical answers, sorted by (score desc, row asc).
        let reloaded = VecIndex::open_segment(&seg).unwrap();
        assert!(reloaded.quant_hnsw.is_some());
        for q in &queries {
            let a = idx.search(q, k);
            let b = reloaded.search(q, k);
            assert_eq!(a, b, "in-memory and reloaded ANN results match");
            assert!(b.windows(2).all(|pair| {
                pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 < pair[1].0)
            }), "score desc, row asc tie order");
        }

        // Repo-scoped and filtered searches stay exact over repo runs and agree.
        let dead = BTreeSet::from([0u32, 1, 2, 50]);
        let before = reloaded.ann_queries.load(std::sync::atomic::Ordering::Relaxed);
        for repo in ["r0", "r1", "r2"] {
            let scoped = reloaded.search_in_repo(&queries[0], k, &dead, repo);
            let filtered =
                reloaded.search_where(&queries[0], k, &dead, &|r| reloaded.row_meta(r).repo == repo);
            assert_eq!(scoped, filtered, "repo {repo} filtered equality");
            assert!(scoped.iter().all(|&(r, _)| reloaded.row_meta(r).repo == repo && !dead.contains(&r)));
        }
        assert_eq!(reloaded.ann_queries.load(std::sync::atomic::Ordering::Relaxed), before);

        // Tombstoning heavy candidates triggers exact prescan top-up; dead rows never returned.
        let q = &queries[0];
        let ann_cands: BTreeSet<u32> = reloaded
            .quant_hnsw
            .as_ref()
            .unwrap()
            .search_by(&|id| 1.0 - reloaded.score(q, id as usize), 400)
            .into_iter()
            .collect();
        let topped = reloaded.search_excluding(q, k, &ann_cands);
        assert_eq!(topped.len(), k);
        assert!(topped.iter().all(|(r, _)| !ann_cands.contains(r)));

        // Persist side-file tombstones and reopen: ANN still loads and skips them.
        drop((idx, reloaded));
        let mut owned = VecIndex::open_segment(&seg).unwrap();
        let deleted = owned.delete_where(|m| m.repo == "r1");
        assert!(deleted > 0);
        owned.save_tombstones().unwrap();
        drop(owned);
        let tomb_open = VecIndex::open_segment(&seg).unwrap();
        assert!(tomb_open.quant_hnsw.is_some(), "sidecar survives tombstone side files");
        let hits = tomb_open.search(q, k);
        assert_eq!(hits.len(), k);
        assert!(hits.iter().all(|(r, _)| !tomb_open.is_deleted(*r)));

        // Corrupt sidecar: ignored on open, search falls back to flat prescan.
        let good_bytes = fs::read(&hpath).unwrap();
        fs::write(&hpath, b"CIHNSW2\0garbage").unwrap();
        let corrupt = VecIndex::open_segment(&seg).unwrap();
        assert!(corrupt.quant_hnsw.is_none());
        let c_before = corrupt.ann_queries.load(std::sync::atomic::Ordering::Relaxed);
        let corrupt_hits = corrupt.search(q, k);
        assert_eq!(corrupt.ann_queries.load(std::sync::atomic::Ordering::Relaxed), c_before);
        drop(corrupt);
        fs::remove_file(&hpath).unwrap();
        let no_side = VecIndex::open_segment(&seg).unwrap();
        assert_eq!(corrupt_hits, no_side.search(q, k), "corrupt sidecar fallback equals flat search");
        drop(no_side);

        // Stale sidecar (segment mtime changed since build): rejected on open.
        fs::write(&hpath, &good_bytes).unwrap();
        let f = fs::OpenOptions::new().write(true).open(&seg).unwrap();
        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(30);
        f.set_modified(future).unwrap();
        drop(f);
        let stale = VecIndex::open_segment(&seg).unwrap();
        assert!(stale.quant_hnsw.is_none(), "mtime-mismatched sidecar rejected");
        drop(stale);

        // remove_or_park removes the sidecar too.
        remove_or_park(&seg).unwrap();
        assert!(!hpath.exists(), "remove_or_park cleaned sidecar");
    }

    #[test]
    fn v3_segment_below_threshold_is_flat_and_clears_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (dim, n) = (32usize, 60usize);
        let mut rng = Rng(0x7777_1111);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| (meta("r", &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect())))
            .collect();
        let seg = dir.join("m.d9.civec");
        let hpath = segment_hnsw_path(&seg);

        let mut w = SegmentWriter::new(dir, dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(&seg, &IndexOptions { hnsw_threshold: 100 }).unwrap();
        assert!(!hpath.exists());
        let idx = VecIndex::open_segment(&seg).unwrap();
        assert!(idx.quant_hnsw.is_none());
        let q = norm((0..dim).map(|_| rng.next_f32()).collect());
        let mut brute: Vec<(u32, f32)> =
            rows.iter().enumerate().map(|(i, _)| (i as u32, idx.score(&q, i))).collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        brute.truncate(10);
        assert_eq!(idx.search(&q, 10), brute);

        // Rewrite at threshold then below threshold: sidecar is removed.
        drop(idx);
        let mut w = SegmentWriter::new(dir, dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(&seg, &IndexOptions { hnsw_threshold: 50 }).unwrap();
        assert!(hpath.exists());
        let mut w = SegmentWriter::new(dir, dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(&seg, &IndexOptions { hnsw_threshold: 100 }).unwrap();
        assert!(!hpath.exists(), "shrinking threshold removes stale sidecar");
        assert!(VecIndex::open_segment(&seg).unwrap().quant_hnsw.is_none());

        // Legacy base name with v3 rows loads via VecIndex::open too.
        let base = VecIndex::file_path(dir, "base");
        let mut w = SegmentWriter::new(dir, dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(&base, &IndexOptions { hnsw_threshold: 50 }).unwrap();
        let opened = VecIndex::open(dir, "base").unwrap().unwrap();
        assert!(matches!(opened.store, Storage::Quant(_)) && opened.quant_hnsw.is_some());
    }

    /// Opt-in production timing comparison (run in --release with --ignored --nocapture).
    /// Measures segment write, serial vs parallel int8 graph build (serial only
    /// for n <= 50_000), sidecar reload, and ANN vs flat prescan query latency/recall.
    #[test]
    #[ignore]
    fn quant_hnsw_timing_comparison() {
        use std::time::Instant;
        let n: usize = std::env::var("INDEXIO_ANN_BENCH_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50_000);
        let dim: usize = std::env::var("INDEXIO_ANN_BENCH_DIM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let tmp = tempfile::tempdir().unwrap();
        let mut rng = Rng(0xDEAD_BEEF_1234_5678);
        let rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| (meta("r", &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect())))
            .collect();

        let seg = tmp.path().join("bench.d1.civec");
        let mut w = SegmentWriter::new(tmp.path(), dim).unwrap();
        for (m, v) in &rows {
            w.push(&m.as_row(), v).unwrap();
        }
        let t_w = Instant::now();
        w.finish_with_options(&seg, &IndexOptions { hnsw_threshold: usize::MAX }).unwrap();
        let seg_write_ms = t_w.elapsed().as_secs_f64() * 1e3;

        let ser_ms = if n <= 50_000 {
            let f = fs::File::open(&seg).unwrap();
            let m_only = VecIndex::open_v3(seg.clone(), f).unwrap();
            let opts = HnswOptions::default();
            let t = Instant::now();
            let h = Hnsw::build_by(n, dim, &|a, b| m_only.quant_pair_dist(a, b), &opts);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            drop(h);
            ms
        } else {
            0.0
        };

        let t2b = Instant::now();
        write_segment_hnsw(&seg, dim, n, false, n);
        let sidecar_build_save_ms = t2b.elapsed().as_secs_f64() * 1e3;
        eprintln!("SIDE build_save_ms={sidecar_build_save_ms:.1}");
        let t3 = Instant::now();
        let idx = VecIndex::open_segment(&seg).unwrap();
        let open_ms = t3.elapsed().as_secs_f64() * 1e3;
        assert!(idx.quant_hnsw.is_some());

        let queries: Vec<Vec<f32>> =
            (0..20).map(|_| norm((0..dim).map(|_| rng.next_f32()).collect())).collect();
        let mut truths_f32 = Vec::new();
        let mut truths_i8 = Vec::new();
        for q in &queries {
            let mut bf: Vec<(u32, f32)> =
                rows.par_iter().enumerate().map(|(i, (_, v))| (i as u32, dot(q, v))).collect();
            bf.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            bf.truncate(10);
            truths_f32.push(bf.into_iter().map(|(id, _)| id).collect::<std::collections::BTreeSet<u32>>());
            let mut bi: Vec<(f32, u32)> =
                (0..n as u32).into_par_iter().map(|r| (idx.score(q, r as usize), r)).collect();
            bi.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            bi.truncate(10);
            truths_i8.push(bi.into_iter().map(|(_, id)| id).collect::<std::collections::BTreeSet<u32>>());
        }
        let ceil: f64 = (0..queries.len())
            .map(|i| truths_f32[i].intersection(&truths_i8[i]).count() as f64 / 10.0)
            .sum::<f64>()
            / queries.len() as f64;

        for q in &queries {
            let _ = idx.search(q, 10);
        }
        let t_ann = Instant::now();
        let mut rec_f32 = 0.0;
        let mut rec_i8 = 0.0;
        for (qi, q) in queries.iter().enumerate() {
            let hits = idx.search(q, 10);
            let got: std::collections::BTreeSet<u32> = hits.iter().map(|h| h.0).collect();
            rec_f32 += got.intersection(&truths_f32[qi]).count() as f64 / 10.0;
            rec_i8 += got.intersection(&truths_i8[qi]).count() as f64 / 10.0;
        }
        let ann_avg_us = t_ann.elapsed().as_secs_f64() * 1e6 / queries.len() as f64;
        rec_f32 /= queries.len() as f64;
        rec_i8 /= queries.len() as f64;

        let dead: BTreeSet<u32> = BTreeSet::new();
        for q in &queries {
            let _ = idx.prescan_search(q, 10, n, &|r| dead.contains(&r));
        }
        let t_flat = Instant::now();
        for q in &queries {
            let _ = idx.prescan_search(q, 10, n, &|r| dead.contains(&r));
        }
        let flat_avg_us = t_flat.elapsed().as_secs_f64() * 1e6 / queries.len() as f64;

        let side_bytes = fs::metadata(segment_hnsw_path(&seg)).unwrap().len();
        eprintln!(
            "BENCH n={n} dim={dim} seg_write_ms={seg_write_ms:.1} ser_int8_ms={ser_ms:.1} \
             sidecar_build_save_ms={sidecar_build_save_ms:.1} speedup={:.2} \
             open_segment_ms={open_ms:.2} sidecar_bytes={side_bytes} quant_ceil={ceil:.4} \
             ann_avg_us={ann_avg_us:.1} rec_f32={rec_f32:.4} rec_int8={rec_i8:.4} flat_avg_us={flat_avg_us:.1}",
            if ser_ms > 0.0 { ser_ms / sidecar_build_save_ms } else { 0.0 },
        );
        assert!(rec_f32 >= 0.95, "ANN recall@10 vs f32 {rec_f32:.4} < 0.95");
    }

    /// Write a v3 segment without a sidecar and pin its mtime deterministically.
    fn write_v3_pinned(path: &Path, dim: usize, rows: &[(VecRowMeta, Vec<f32>)], mtime_secs: u64) -> (u64, u64) {
        let mut w = SegmentWriter::new(path.parent().unwrap(), dim).unwrap();
        for (m, v) in rows {
            w.push(&m.as_row(), v).unwrap();
        }
        w.finish_with_options(path, &IndexOptions { hnsw_threshold: usize::MAX }).unwrap();
        let f = fs::OpenOptions::new().write(true).open(path).unwrap();
        let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(mtime_secs);
        f.set_modified(t).unwrap();
        drop(f);
        file_sidecar_stamp(&fs::File::open(path).unwrap()).unwrap()
    }

    fn planted_rows(dim: usize, n: usize, seed: u64, nn_row: usize, q: &[f32]) -> Vec<(VecRowMeta, Vec<f32>)> {
        let mut rng = Rng(seed);
        let mut rows: Vec<(VecRowMeta, Vec<f32>)> = (0..n)
            .map(|i| (meta("r", &format!("f{i}.rs")), norm((0..dim).map(|_| rng.next_f32()).collect())))
            .collect();
        rows[nn_row] = (
            meta("r", &format!("planted_{nn_row}.rs")),
            norm(q.iter().map(|&x| x * 0.999 + 0.001 * rng.next_f32()).collect()),
        );
        rows
    }

    #[test]
    fn sidecar_build_blocked_during_segment_swap_never_publishes_mismatched_graph() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (dim, n, threshold) = (64usize, 150usize, 50usize);
        let seg = dir.join("m.d1.civec");
        let q_a = norm((0..dim).map(|i| if i < 4 { 1.0 + i as f32 * 0.1 } else { 0.05 * i as f32 }).collect());
        let q_b = norm((0..dim).map(|i| if i % 5 == 0 { -2.0 } else { 0.3 * i as f32 }).collect());
        let rows_a = planted_rows(dim, n, 0xA1, 11, &q_a);
        let rows_b = planted_rows(dim, n, 0xB2, 77, &q_b);

        let stamp_a = write_v3_pinned(&seg, dim, &rows_a, 1_700_000_000);
        // Baseline sidecar A exists and loads before any swap.
        write_segment_hnsw(&seg, dim, n, false, threshold);
        assert!(segment_hnsw_path(&seg).exists());
        let base = VecIndex::open_segment(&seg).unwrap();
        assert!(base.quant_hnsw.is_some());
        drop(base);

        // Stage segment B at a separate stem with its own valid sidecar B.
        let stage_b = dir.join("stage_b.civec");
        let stamp_b = write_v3_pinned(&stage_b, dim, &rows_b, 1_700_003_600);
        assert_ne!(stamp_a, stamp_b, "controlled distinct stamps");
        assert_eq!(stamp_a.0, stamp_b.0, "same file length possible; same n_rows/dim anyway");
        write_segment_hnsw(&stage_b, dim, n, false, threshold);
        let sidecar_b_bytes = fs::read(segment_hnsw_path(&stage_b)).unwrap();

        // Variant 1: segment path swapped while sidecar build is blocked; old
        // sidecar A is left behind and must never load on new segment B.
        let parked_a = dir.join("parked_a.parked");
        let (tx, rx) = std::sync::mpsc::channel();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let b_worker = std::sync::Arc::clone(&barrier);
        let seg_w = seg.clone();
        let h = std::thread::spawn(move || {
            write_segment_hnsw_hooked(&seg_w, dim, n, false, threshold, &|| {
                tx.send(()).unwrap();
                b_worker.wait();
            });
        });
        rx.recv().unwrap(); // worker is blocked inside hook before HNSW build
        fs::rename(&seg, &parked_a).unwrap();
        fs::copy(&stage_b, &seg).unwrap();
        // fs::copy copies mtime on Windows or sets current mtime: pin exact B mtime.
        let fb = fs::OpenOptions::new().write(true).open(&seg).unwrap();
        fb.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_003_600)).unwrap();
        drop(fb);
        assert_eq!(segment_sidecar_stamp(&seg).unwrap(), stamp_b);
        barrier.wait(); // release blocked build
        h.join().unwrap();

        assert_eq!(segment_sidecar_stamp(&seg).unwrap(), stamp_b);
        let opened = VecIndex::open_segment(&seg).unwrap();
        assert!(opened.quant_hnsw.is_none(), "old sidecar A rejected on replacement segment B");
        let hits = opened.search(&q_b, 10);
        assert_eq!(hits[0].0, 77, "flat fallback returns segment B's planted NN");
        assert_eq!(opened.ann_queries.load(std::sync::atomic::Ordering::Relaxed), 0, "no ANN on mismatched sidecar");

        // Variant 2: another writer publishes valid sidecar B at the shared
        // sidecar path while stale build for old segment C is blocked; stale
        // build must neither overwrite sidecar B nor mispair.
        let seg_c = dir.join("m.d2.civec");
        let _stamp_c = write_v3_pinned(&seg_c, dim, &rows_a, 1_700_001_800);
        // Remove any sidecar left on seg_c, then pre-create a decoy sidecar A copy
        // so we can also prove stale build didn't overwrite it mid-flight.
        let hpath_c = segment_hnsw_path(&seg_c);
        fs::remove_file(&hpath_c).ok();
        let stage_b2 = dir.join("stage_b2.civec");
        fs::copy(dir.join("m.d1.civec"), &stage_b2).unwrap();
        let fb2 = fs::OpenOptions::new().write(true).open(&stage_b2).unwrap();
        fb2.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_003_600)).unwrap();
        drop(fb2);

        let (tx2, rx2) = std::sync::mpsc::channel();
        let bar2 = std::sync::Arc::new(std::sync::Barrier::new(2));
        let bw2 = std::sync::Arc::clone(&bar2);
        let seg_cw = seg_c.clone();
        let worker2 = std::thread::spawn(move || {
            write_segment_hnsw_hooked(&seg_cw, dim, n, false, threshold, &|| {
                tx2.send(()).unwrap();
                bw2.wait();
            });
        });
        rx2.recv().unwrap();
        // Publish sidecar B at hpath_c (as a concurrent writer finishing first),
        // and replace segment C with segment B rows at the same path.
        let cur_parked = dir.join("parked_c.parked");
        fs::rename(&seg_c, &cur_parked).unwrap();
        fs::copy(&stage_b2, &seg_c).unwrap();
        let fb3 = fs::OpenOptions::new().write(true).open(&seg_c).unwrap();
        fb3.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_003_600)).unwrap();
        drop(fb3);
        fs::write(&hpath_c, &sidecar_b_bytes).unwrap();
        bar2.wait();
        worker2.join().unwrap();

        assert_eq!(fs::read(&hpath_c).unwrap(), sidecar_b_bytes, "stale blocked build never overwrote sidecar B");
        let reopened = VecIndex::open_segment(&seg_c).unwrap();
        assert!(reopened.quant_hnsw.is_some(), "new segment B pairs with valid sidecar B");
        assert!(reopened.search(&q_b, 10)[0].0 == 77, "sidecar B graph finds B planted NN");
        assert!(reopened.ann_queries.load(std::sync::atomic::Ordering::Relaxed) > 0, "ANN path used on valid pair");
    }

    #[test]
    fn open_segment_blocked_load_never_pairs_old_mapping_with_replacement_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (dim, n, threshold) = (64usize, 150usize, 50usize);
        let seg = dir.join("m.d10.civec");
        let q_a = norm((0..dim).map(|i| if i < 3 { 2.0 + i as f32 } else { 0.02 * i as f32 }).collect());
        let q_b = norm((0..dim).map(|i| if i % 4 == 0 { -3.0 } else { 0.2 * i as f32 }).collect());
        let rows_a = planted_rows(dim, n, 0xC3, 13, &q_a);
        let rows_b = planted_rows(dim, n, 0xD4, 99, &q_b);

        let _sa = write_v3_pinned(&seg, dim, &rows_a, 1_700_010_000);
        write_segment_hnsw(&seg, dim, n, false, threshold);
        let good = VecIndex::open_segment(&seg).unwrap();
        assert!(good.quant_hnsw.is_some());
        drop(good);

        // Staged B segment and its valid sidecar B (stamp S_B).
        let stage_b = dir.join("load_stage_b.civec");
        let stamp_b = write_v3_pinned(&stage_b, dim, &rows_b, 1_700_013_600);
        write_segment_hnsw(&stage_b, dim, n, false, threshold);
        let sidecar_b_bytes = fs::read(segment_hnsw_path(&stage_b)).unwrap();
        let hpath = segment_hnsw_path(&seg);

        // Case 1: mapping of A captured, then path swaps to B while sidecar A
        // still sits at hpath. Sidecar A stamp matches handle A, so ONLY the
        // post-load path-vs-handle revalidation can catch this swap.
        let mut mapped_a = VecIndex::open_file(seg.clone()).unwrap();
        assert!(mapped_a.quant_hnsw.is_none());
        let orig_a_stamp = mapped_a.file_handle_stamp.unwrap();
        assert_eq!(segment_sidecar_stamp(&seg).unwrap(), orig_a_stamp);

        let (tx, rx) = std::sync::mpsc::channel();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let bw = std::sync::Arc::clone(&barrier);
        let h = std::thread::spawn(move || {
            mapped_a.load_quant_hnsw_sidecar_hooked(&|| {
                tx.send(()).unwrap();
                bw.wait();
            });
            mapped_a
        });
        rx.recv().unwrap();
        let parked = dir.join("case1_a.parked");
        fs::rename(&seg, &parked).unwrap();
        fs::copy(&stage_b, &seg).unwrap();
        let fb = fs::OpenOptions::new().write(true).open(&seg).unwrap();
        fb.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_013_600)).unwrap();
        drop(fb);
        assert_eq!(segment_sidecar_stamp(&seg).unwrap(), stamp_b);
        assert!(!fs::read(&hpath).unwrap().is_empty(), "sidecar A still in place");
        barrier.wait();
        let loaded_a = h.join().unwrap();
        assert!(loaded_a.quant_hnsw.is_none(), "post-load path revalidation rejected pairing of old mapping with swapped path");

        // Case 2: fresh old mapping D; during load path swaps to B and sidecar
        // path is replaced by sidecar B. Old handle stamp rejects sidecar B.
        let seg2 = dir.join("m.d11.civec");
        let stamp_d = write_v3_pinned(&seg2, dim, &rows_a, 1_700_010_000);
        write_segment_hnsw(&seg2, dim, n, false, threshold);
        let hpath2 = segment_hnsw_path(&seg2);
        let mut mapped_d = VecIndex::open_file(seg2.clone()).unwrap();
        assert_eq!(mapped_d.file_handle_stamp, Some(stamp_d));

        let (tx2, rx2) = std::sync::mpsc::channel();
        let bar2 = std::sync::Arc::new(std::sync::Barrier::new(2));
        let bw2 = std::sync::Arc::clone(&bar2);
        let h2 = std::thread::spawn(move || {
            mapped_d.load_quant_hnsw_sidecar_hooked(&|| {
                tx2.send(()).unwrap();
                bw2.wait();
            });
            mapped_d
        });
        rx2.recv().unwrap();
        let parked2 = dir.join("case2_d.parked");
        fs::rename(&seg2, &parked2).unwrap();
        fs::copy(&stage_b, &seg2).unwrap();
        let fb2 = fs::OpenOptions::new().write(true).open(&seg2).unwrap();
        fb2.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_013_600)).unwrap();
        drop(fb2);
        fs::write(&hpath2, &sidecar_b_bytes).unwrap();
        bar2.wait();
        let loaded_d = h2.join().unwrap();
        assert!(loaded_d.quant_hnsw.is_none(), "old mapping D never takes sidecar B");

        // Sanity: normal open_segment of B segment with sidecar B DOES load HNSW.
        // (hpath for seg has sidecar A stale -> rejected; hpath2 has sidecar B valid -> loaded.)
        let fresh_b = VecIndex::open_segment(&seg2).unwrap();
        assert!(fresh_b.quant_hnsw.is_some(), "normal open loads matching sidecar B");
        assert_eq!(fresh_b.search(&q_b, 10)[0].0, 99, "B graph returns B planted NN");
    }
}
