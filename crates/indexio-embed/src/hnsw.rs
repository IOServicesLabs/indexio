//! HNSW (Hierarchical Navigable Small World) ANN graphs over the vectors in
//! `.civec`: legacy `CIHNSW1` graphs walk f32 rows serially; `CIHNSW2` segment
//! sidecars (`QuantHnsw`) walk int8 rows directly via row-distance closures
//! and build with concurrent shared-graph parallel insertion.
//!
//! Pure safe Rust, no external dependencies. The graph is a rebuildable
//! sidecar — deleting `.cihnsw` only costs a rebuild, and `VecIndex` falls
//! back to the flat binary-quantized search path when it is absent.
//!
//! On-disk: `<data_dir>/vec/<model_id>.cihnsw`
//! ```text
//! magic "CIHNSW1" (8B) | u32 n_nodes | u32 m | u32 m0 | u32 entry_point
//! | per node: u8 level, then per level l=0..=level: u32 nbr_count + nbr_count x u32
//! ```
//! (little-endian; `entry_point` = `u32::MAX` when the graph is empty).
//!
//! Determinism: builds insert nodes in row order 0..n and draw each node's
//! level from a xorshift64 PRNG seeded from `(n, dim)` — no `rand` dep, so
//! identical input vectors always yield byte-identical graphs (the concurrent
//! sidecar builder varies interleaving, while result tie order stays deterministic).
//!
//! Distance: `1 - dot` on L2-normalized vectors (cosine distance; smaller =
//! better). Neighbor pruning uses the paper's diversity heuristic (algorithm
//! 4, as in hnswlib's `getNeighborsByHeuristic2`, no backfill); see [`select_neighbors`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

use anyhow::{anyhow, ensure, Context};
use rayon::prelude::*;

use crate::embed::dot;

/// Magic is the 7 visible bytes of "CIHNSW1" NUL-padded to the spec'd 8B.
const MAGIC: &[u8; 8] = b"CIHNSW1\0";
/// Per-segment int8 graph container wrapping a single `CIHNSW1` graph.
const QUANT_MAGIC: &[u8; 8] = b"CIHNSW2\0";
/// Parallel mini-batch size for int8 graph construction: nodes in a batch
/// search the same frozen graph snapshot, then apply edges concurrently.
/// Fixed size keeps builds deterministic regardless of rayon thread count.

/// Sentinel for "no entry point" (empty graph).
const NO_ENTRY: u32 = u32::MAX;
/// Hard cap on node levels (u8 on disk; generous headroom over ln-based draws).
const MAX_LEVEL: u8 = 64;

/// Build/search tuning for [`Hnsw`].
#[derive(Clone, Debug)]
pub struct HnswOptions {
    /// Max neighbors per node at levels >= 1.
    pub m: usize,
    /// Max neighbors per node at level 0.
    pub m0: usize,
    /// Beam width during graph construction.
    pub ef_construction: usize,
    /// Row count at/above which `VecIndex` builds a graph (used by
    /// `index::IndexOptions::default`; `INDEXIO_HNSW_THRESHOLD` overrides).
    /// Int8 segment sidecars use concurrent shared-graph parallel insertion;
    /// the legacy f32 full build (`Hnsw::build_flat`) remains serial.
    pub threshold: usize,
}

impl Default for HnswOptions {
    fn default() -> Self {
        HnswOptions {
            m: 16,
            m0: 32,
            ef_construction: 200,
            threshold: 1_000_000,
        }
    }
}

/// Deterministic xorshift64 PRNG (same recurrence as the crate's test RNG).
struct XorShift64(u64);

impl XorShift64 {
    fn seeded(n: usize, dim: usize) -> Self {
        let mut s = 0x9E3779B97F4A7C15u64;
        s ^= (n as u64).wrapping_mul(0xA24BAED4963EE407);
        s ^= (dim as u64).wrapping_mul(0x9FB21C651E98DF25);
        if s == 0 {
            s = 0x2545F4914F6CDD1D;
        }
        XorShift64(s)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in (0, 1] (never 0, so `-ln(u)` is finite).
    fn next_unit_open1(&mut self) -> f64 {
        // 53-bit mantissa in [0,1); flip to (0,1].
        1.0 - (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// (distance, node) ordered by distance then id — total order via `total_cmp`
/// keeps heap behavior deterministic across platforms.
#[derive(Clone, Copy, PartialEq)]
struct Scored(f32, u32);

impl Eq for Scored {}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// Epoch-marked visited set: O(1) clear per search, no per-call allocation
/// when reused across build inserts.
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(n: usize) -> Self {
        Visited {
            marks: vec![0; n],
            epoch: 0,
        }
    }

    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            // Wrapped (practically unreachable): re-zero to stay correct.
            self.marks.fill(0);
            self.epoch = 1;
        }
    }

    /// Returns true if already visited this epoch; marks it otherwise.
    fn check_and_mark(&mut self, id: u32) -> bool {
        let m = &mut self.marks[id as usize];
        if *m == self.epoch {
            true
        } else {
            *m = self.epoch;
            false
        }
    }
}

/// Per-node adjacency: `nbrs[l]` = neighbor ids at level `l` (0..=level).
#[derive(Clone, Debug, Default)]
struct NodeLevels {
    nbrs: Vec<Vec<u32>>,
}

impl NodeLevels {
    fn level(&self) -> u8 {
        (self.nbrs.len() as u8).saturating_sub(1)
    }
}

/// In-memory HNSW graph. Row `i` of the source vectors is node `i`.
pub struct Hnsw {
    m: u32,
    m0: u32,
    entry_point: u32,
    nodes: Vec<NodeLevels>,
}

/// Cosine distance on L2-normalized vectors: smaller = better.
#[inline]
fn dist(q: &[f32], v: &[f32]) -> f32 {
    1.0 - dot(q, v)
}

/// Neighbor selection per Malkov & Yashunin algorithm 4 (the diversity
/// heuristic, exactly as in hnswlib's `getNeighborsByHeuristic2`): walk
/// candidates in ascending distance to the query point and keep a candidate
/// only if it is closer to the query than to every already-selected neighbor
/// (a selected neighbor "covers" everything behind it). No backfill of
/// pruned candidates — measured on the recall fixture (5,000
/// random 128-dim vectors), the pruned-connection backfill variant dropped
/// recall@10 from 0.955 to 0.940, and `extendCandidates` added build time
/// for zero recall gain, so both are omitted.
///
/// `cands` must be sorted by (distance to query, id) ascending. `pair_dist(a, b)`
/// is the distance between stored rows `a` and `b`.
fn select_neighbors<D: Fn(u32, u32) -> f32 + ?Sized>(
    cands: &[(f32, u32)],
    mmax: usize,
    pair_dist: &D,
) -> Vec<u32> {
    if cands.len() <= mmax {
        return cands.iter().map(|&(_, id)| id).collect();
    }
    let mut selected: Vec<u32> = Vec::with_capacity(mmax);
    for &(d_q, id) in cands {
        if selected.len() >= mmax {
            break;
        }
        let diverse = selected.iter().all(|&r| pair_dist(id, r) >= d_q);
        if diverse {
            selected.push(id);
        }
    }
    selected
}

impl Hnsw {
    fn empty(m: usize, m0: usize) -> Self {
        Hnsw {
            m: m as u32,
            m0: m0 as u32,
            entry_point: NO_ENTRY,
            nodes: Vec::new(),
        }
    }

    /// Number of nodes (= rows) in the graph.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Builds a graph from row vectors (row `i` = node `i`). Deterministic:
    /// level assignment draws `level = floor(-ln(u) / ln(m))` with `u` from a
    /// xorshift64 PRNG seeded from `(n, dim)`.
    ///
    /// Vectors must be L2-normalized for distances to be cosine-meaningful.
    /// Defensive: empty or ragged (non-uniform dim) input yields an empty
    /// graph instead of panicking.
    pub fn build(vectors: &[Vec<f32>], opts: &HnswOptions) -> Self {
        if vectors.is_empty() {
            return Self::empty(opts.m, opts.m0);
        }
        let dim = vectors[0].len();
        if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
            return Self::empty(opts.m, opts.m0);
        }
        Self::build_by(
            vectors.len(),
            dim,
            &|a, b| dist(vectors[a as usize].as_slice(), vectors[b as usize].as_slice()),
            opts,
        )
    }

    /// Flat-layout builder for `VecIndex` (n_rows * dim row-major); avoids
    /// materializing per-row `Vec`s at index create time.
    pub(crate) fn build_flat(dim: usize, flat: &[f32], opts: &HnswOptions) -> Self {
        if dim == 0 || flat.is_empty() || flat.len() % dim != 0 {
            return Self::empty(opts.m, opts.m0);
        }
        let n = flat.len() / dim;
        Self::build_by(
            n,
            dim,
            &|a, b| {
                let (a, b) = (a as usize * dim, b as usize * dim);
                dist(&flat[a..a + dim], &flat[b..b + dim])
            },
            opts,
        )
    }

    /// Builder over any row-pair distance (node `i` is row `i`), deterministic
    /// for a deterministic `pair_dist`.
    pub(crate) fn build_by<D: Fn(u32, u32) -> f32 + ?Sized>(
        n: usize,
        dim: usize,
        pair_dist: &D,
        opts: &HnswOptions,
    ) -> Self {
        if n == 0 || dim == 0 {
            return Self::empty(opts.m, opts.m0);
        }
        let m = opts.m.max(1);
        let m0 = opts.m0.max(m);
        let ef_c = opts.ef_construction.max(1);
        let inv_ln_m = 1.0 / (m as f64).ln();

        let mut g = Hnsw {
            m: m as u32,
            m0: m0 as u32,
            entry_point: NO_ENTRY,
            nodes: Vec::with_capacity(n),
        };
        let mut rng = XorShift64::seeded(n, dim);
        let mut max_level = 0u8;
        let mut vis = Visited::new(n);

        for i in 0..n {
            let u = rng.next_unit_open1();
            let level = ((-u.ln() * inv_ln_m).floor() as u64).min(MAX_LEVEL as u64) as u8;
            g.nodes.push(NodeLevels {
                nbrs: vec![Vec::new(); level as usize + 1],
            });
            let id = i as u32;

            if g.entry_point == NO_ENTRY {
                g.entry_point = id;
                max_level = level;
                continue;
            }

            // Greedy descent from the entry point down to level+1 (ef = 1).
            let mut w = g.entry_point;
            let mut lc = max_level;
            while lc > level {
                let best = g.search_layer_by(&|nb| pair_dist(id, nb), w, 1, lc, &mut vis);
                w = best[0].1; // ef>=1 always yields the entry itself at worst
                lc -= 1;
            }

            // ef_construction beam at each level the new node joins.
            let top = max_level.min(level);
            for lc in (0..=top).rev() {
                let cands = g.search_layer_by(&|nb| pair_dist(id, nb), w, ef_c, lc, &mut vis);
                let mmax = if lc == 0 { m0 } else { m };
                let sel = select_neighbors(&cands, mmax, pair_dist);
                g.nodes[i].nbrs[lc as usize] = sel.clone();
                for &nb in &sel {
                    let nbrs = &mut g.nodes[nb as usize].nbrs[lc as usize];
                    nbrs.push(id);
                    if nbrs.len() > mmax {
                        // Prune back to M with the same diversity heuristic,
                        // distances measured to the owner node `nb`.
                        let mut d: Vec<(f32, u32)> =
                            nbrs.iter().map(|&x| (pair_dist(nb, x), x)).collect();
                        d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                        *nbrs = select_neighbors(&d, mmax, pair_dist);
                    }
                }
                // Entry point for the next lower level: nearest candidate.
                w = cands[0].1;
            }

            if level > max_level {
                max_level = level;
                g.entry_point = id;
            }
        }
        g
    }

    /// Beam search on one level over a distance from the query to each node.
    fn search_layer_by<F: Fn(u32) -> f32 + ?Sized>(
        &self,
        q_dist: &F,
        ep: u32,
        ef: usize,
        lc: u8,
        vis: &mut Visited,
    ) -> Vec<(f32, u32)> {
        let ef = ef.max(1);
        vis.reset();
        vis.check_and_mark(ep);
        let d_ep = q_dist(ep);
        // candidates: min-heap (closest first); results: max-heap (worst on top).
        let mut cand: BinaryHeap<Reverse<Scored>> = BinaryHeap::new();
        let mut res: BinaryHeap<Scored> = BinaryHeap::new();
        cand.push(Reverse(Scored(d_ep, ep)));
        res.push(Scored(d_ep, ep));

        while let Some(Reverse(c)) = cand.pop() {
            let worst = res.peek().map(|s| s.0).unwrap_or(f32::INFINITY);
            if res.len() >= ef && c.0 > worst {
                break;
            }
            for &nb in &self.nodes[c.1 as usize].nbrs[lc as usize] {
                if vis.check_and_mark(nb) {
                    continue;
                }
                let d = q_dist(nb);
                let worst = res.peek().map(|s| s.0).unwrap_or(f32::INFINITY);
                if res.len() < ef || d < worst {
                    cand.push(Reverse(Scored(d, nb)));
                    res.push(Scored(d, nb));
                    if res.len() > ef {
                        res.pop();
                    }
                }
            }
        }
        let mut out: Vec<(f32, u32)> = res.into_iter().map(|s| (s.0, s.1)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }

    fn search_inner_by<F: Fn(u32) -> f32 + ?Sized>(&self, q_dist: &F, ef: usize) -> Vec<u32> {
        self.search_scored_by(q_dist, ef).into_iter().map(|(_, id)| id).collect()
    }

    /// Approximate top-`ef` candidate row ids for query `q` (L2-normalized;
    /// dot = cosine). `vectors` must be the same rows the graph was built
    /// from (row i = node i). Returns ids sorted by ascending distance.
    /// Defensive: returns empty on empty input or node-count mismatch.
    pub fn search(&self, vectors: &[Vec<f32>], q: &[f32], ef: usize) -> Vec<u32> {
        if vectors.len() != self.nodes.len() {
            return Vec::new();
        }
        self.search_inner_by(&|i| dist(q, vectors[i as usize].as_slice()), ef)
    }

    /// Flat-layout search for `VecIndex` (n_rows * dim row-major).
    pub(crate) fn search_flat(&self, dim: usize, flat: &[f32], q: &[f32], ef: usize) -> Vec<u32> {
        if dim == 0 || q.len() != dim || flat.len() != self.nodes.len() * dim {
            return Vec::new();
        }
        self.search_inner_by(
            &|i| {
                let at = i as usize * dim;
                dist(q, &flat[at..at + dim])
            },
            ef,
        )
    }

    /// Search with query-to-node distances; returns `(distance, local id)` sorted
    /// by (distance, id) ascending.
    pub(crate) fn search_scored_by<F: Fn(u32) -> f32 + ?Sized>(&self, q_dist: &F, ef: usize) -> Vec<(f32, u32)> {
        if self.entry_point == NO_ENTRY || ef == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let mut vis = Visited::new(self.nodes.len());
        let mut w = self.entry_point;
        let top = self.nodes[w as usize].level();
        for lc in (1..=top).rev() {
            let best = self.search_layer_by(q_dist, w, 1, lc, &mut vis);
            w = best[0].1;
        }
        self.search_layer_by(q_dist, w, ef, 0, &mut vis)
    }

    /// Concurrent shared-graph parallel insert over `pair_dist` (row `i` is
    /// node `i`), like hnswlib's parallel build: workers pull node ids from an
    /// atomic counter and insert directly into one shared graph so they see
    /// each other's links immediately (no batch barriers or frozen snapshots).
    /// Each node slot is an `RwLock` and no path ever holds more than one node
    /// lock at a time (vector distances touch no graph locks), so it is
    /// deadlock-free. Topology depends on thread interleaving; search tie
    /// ordering on a built/loaded graph is deterministic. Used for int8 sidecar
    /// builds; `Hnsw::build` / `build_by` stay serial and byte-deterministic.
    pub(crate) fn build_concurrent<D: Fn(u32, u32) -> f32 + Sync>(
        n: usize,
        dim: usize,
        pair_dist: &D,
        opts: &HnswOptions,
    ) -> Self {
        if n == 0 || dim == 0 {
            return Self::empty(opts.m, opts.m0);
        }
        if n < 256 {
            return Self::build_by(n, dim, pair_dist, opts);
        }
        let m = opts.m.max(1);
        let m0 = opts.m0.max(m);
        let ef_c = opts.ef_construction.max(1);
        let inv_ln_m = 1.0 / (m as f64).ln();
        let mut rng = XorShift64::seeded(n, dim);
        let levels: Vec<u8> = (0..n)
            .map(|_| {
                let u = rng.next_unit_open1();
                ((-u.ln() * inv_ln_m).floor() as u64).min(MAX_LEVEL as u64) as u8
            })
            .collect();

        let mut slots: Vec<RwLock<Option<NodeLevels>>> = Vec::with_capacity(n);
        for &level in &levels {
            slots.push(RwLock::new(Some(NodeLevels { nbrs: vec![Vec::new(); level as usize + 1] })));
        }
        // Node 0 pre-linked with empty lists anchors the shared graph.
        let entry: RwLock<(u32, u8)> = RwLock::new((0u32, levels[0]));
        let next = AtomicUsize::new(1);
        let workers = rayon::current_num_threads().max(1);

        (0..workers).into_par_iter().for_each(|_| {
            let mut vis = Visited::new(n);
            loop {
                let id_usize = next.fetch_add(1, Ordering::Relaxed);
                if id_usize >= n {
                    break;
                }
                let id = id_usize as u32;
                let level = levels[id_usize];
                let (ep0, max_l) = *entry.read().unwrap_or_else(|e| e.into_inner());
                let mut w = ep0;
                let mut lc = max_l;
                while lc > level {
                    let best = concurrent_search_layer(&slots, &|nb| pair_dist(id, nb), w, 1, lc, &mut vis);
                    w = best[0].1;
                    lc -= 1;
                }
                let top = max_l.min(level);
                let mut own: Vec<Vec<u32>> = vec![Vec::new(); level as usize + 1];
                for l in (0..=top).rev() {
                    let cands =
                        concurrent_search_layer(&slots, &|nb| pair_dist(id, nb), w, ef_c, l, &mut vis);
                    let mmax = if l == 0 { m0 } else { m };
                    own[l as usize] = select_neighbors(&cands, mmax, pair_dist);
                    w = cands[0].1;
                }
                // Publish this node's own neighbor lists before exposing it via backedges.
                {
                    let mut guard = slots[id_usize].write().unwrap_or_else(|e| e.into_inner());
                    *guard = Some(NodeLevels { nbrs: own.clone() });
                }
                for l in (0..=top).rev() {
                    let lc_u8 = l as u8;
                    let mmax = if l == 0 { m0 } else { m };
                    for &nb in &own[l as usize] {
                        let mut guard = slots[nb as usize].write().unwrap_or_else(|e| e.into_inner());
                        if let Some(node) = guard.as_mut() {
                            if let Some(nbrs) = node.nbrs.get_mut(lc_u8 as usize) {
                                nbrs.push(id);
                                if nbrs.len() > mmax {
                                    let mut d: Vec<(f32, u32)> =
                                        nbrs.iter().map(|&x| (pair_dist(nb, x), x)).collect();
                                    d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                                    *nbrs = select_neighbors(&d, mmax, pair_dist);
                                }
                            }
                        }
                    }
                }
                if level > max_l {
                    let mut ent = entry.write().unwrap_or_else(|e| e.into_inner());
                    if level > ent.1 {
                        *ent = (id, level);
                    }
                }
            }
        });

        let (entry_point, _) = *entry.read().unwrap_or_else(|e| e.into_inner());
        let nodes: Vec<NodeLevels> = slots
            .into_iter()
            .map(|lock| {
                lock.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .unwrap_or_default()
            })
            .collect();
        Hnsw { m: m as u32, m0: m0 as u32, entry_point, nodes }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.m.to_le_bytes());
        out.extend_from_slice(&self.m0.to_le_bytes());
        out.extend_from_slice(&self.entry_point.to_le_bytes());
        for node in &self.nodes {
            out.push(node.level());
            for nbrs in &node.nbrs {
                out.extend_from_slice(&(nbrs.len() as u32).to_le_bytes());
                for &nb in nbrs {
                    out.extend_from_slice(&nb.to_le_bytes());
                }
            }
        }
        out
    }

    fn from_bytes(buf: &[u8]) -> anyhow::Result<Self> {
        let bad = || anyhow!("corrupt .cihnsw graph");
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> anyhow::Result<&[u8]> {
            let s = buf.get(*off..off.checked_add(n).ok_or_else(bad)?).ok_or_else(bad)?;
            *off += n;
            Ok(s)
        };
        let u32_at = |off: &mut usize| -> anyhow::Result<u32> {
            Ok(u32::from_le_bytes(take(off, 4)?.try_into().unwrap()))
        };

        ensure!(take(&mut off, 8)? == MAGIC, "bad .cihnsw magic");
        let n_nodes = u32_at(&mut off)? as usize;
        let m = u32_at(&mut off)?;
        let m0 = u32_at(&mut off)?;
        let entry_point = u32_at(&mut off)?;
        ensure!(
            n_nodes == 0 || entry_point < n_nodes as u32,
            "entry_point out of range"
        );

        let mut nodes = Vec::new();
        for _ in 0..n_nodes {
            let level = take(&mut off, 1)?[0];
            ensure!(level <= MAX_LEVEL, "level {level} exceeds cap");
            let mut nbrs = Vec::with_capacity(level as usize + 1);
            for _ in 0..=level {
                let cnt = u32_at(&mut off)? as usize;
                let raw = take(
                    &mut off,
                    cnt.checked_mul(4).ok_or_else(bad)?,
                )?;
                let mut list = Vec::with_capacity(cnt);
                for c in raw.chunks_exact(4) {
                    let id = u32::from_le_bytes(c.try_into().unwrap());
                    ensure!((id as usize) < n_nodes, "neighbor id out of range");
                    list.push(id);
                }
                nbrs.push(list);
            }
            nodes.push(NodeLevels { nbrs });
        }
        for node in &nodes {
            for (lc, list) in node.nbrs.iter().enumerate() {
                for &nb in list {
                    ensure!(nodes[nb as usize].nbrs.len() > lc, "neighbor level out of range");
                }
            }
        }
        ensure!(off == buf.len(), "trailing bytes in .cihnsw");

        Ok(Hnsw {
            m,
            m0,
            entry_point: if n_nodes == 0 { NO_ENTRY } else { entry_point },
            nodes,
        })
    }

    /// Serializes the graph via tmp+rename (atomic).
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        write_atomic(path, &self.to_bytes())
    }

    /// Loads a graph written by [`Hnsw::save`].
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let buf = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(&buf).with_context(|| format!("load {}", path.display()))
    }
}

fn concurrent_search_layer<F: Fn(u32) -> f32 + ?Sized>(
    slots: &[RwLock<Option<NodeLevels>>],
    q_dist: &F,
    ep: u32,
    ef: usize,
    lc: u8,
    vis: &mut Visited,
) -> Vec<(f32, u32)> {
    let ef = ef.max(1);
    vis.reset();
    vis.check_and_mark(ep);
    let d_ep = q_dist(ep);
    let mut cand: BinaryHeap<Reverse<Scored>> = BinaryHeap::new();
    let mut res: BinaryHeap<Scored> = BinaryHeap::new();
    cand.push(Reverse(Scored(d_ep, ep)));
    res.push(Scored(d_ep, ep));

    while let Some(Reverse(c)) = cand.pop() {
        let worst = res.peek().map(|s| s.0).unwrap_or(f32::INFINITY);
        if res.len() >= ef && c.0 > worst {
            break;
        }
        let guard = slots[c.1 as usize].read().unwrap_or_else(|e| e.into_inner());
        if let Some(nbrs) = guard.as_ref().and_then(|node| node.nbrs.get(lc as usize)) {
            // Hold only this read lock; q_dist never touches the graph locks.
            for &nb in nbrs {
                if vis.check_and_mark(nb) {
                    continue;
                }
                let d = q_dist(nb);
                let worst = res.peek().map(|s| s.0).unwrap_or(f32::INFINITY);
                if res.len() < ef || d < worst {
                    cand.push(Reverse(Scored(d, nb)));
                    res.push(Scored(d, nb));
                    if res.len() > ef {
                        res.pop();
                    }
                }
            }
        }
    }
    let mut out: Vec<(f32, u32)> = res.into_iter().map(|s| (s.0, s.1)).collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    out
}

/// Per-writer unique temp path next to `path` (pid + nanos + atomic counter),
/// opened with `create_new` so two writers can never share or truncate the same
/// temp file. Ends in `.tmp` so the stale-temp sweeper still recognizes it.
fn create_unique_sidecar_tmp(path: &Path) -> anyhow::Result<(std::path::PathBuf, fs::File)> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..64 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut tmp_name = path.as_os_str().to_owned();
        tmp_name.push(format!(".{}.{}.{}.tmp", std::process::id(), nanos, seq));
        let tmp = std::path::PathBuf::from(tmp_name);
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("create {}", tmp.display())),
        }
    }
    Err(anyhow!("could not create a unique sidecar temp file"))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let (tmp, f) = create_unique_sidecar_tmp(path)?;
    let res = (|| {
        let mut f = f;
        f.write_all(bytes)?;
        f.sync_all().ok();
        drop(f);
        fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(())
    })();
    if res.is_err() {
        // Only ever remove this writer's own unique temp — never a shared `.tmp`.
        fs::remove_file(&tmp).ok();
    }
    res
}

/// ANN graph over an int8 segment's rows: one `Hnsw` graph over all nodes,
/// built with concurrent shared-graph parallel insertion and queried over stored
/// distances computed directly from the mapped int8 rows by the caller.
pub(crate) struct QuantHnsw {
    n_nodes: usize,
    dim: usize,
    graph: Hnsw,
}

impl QuantHnsw {
    /// Segment-graph build uses the shared `HnswOptions` m/m0/ef_construction
    /// defaults with concurrent shared-graph parallel insertion.
    pub(crate) fn build<P: Fn(u32, u32) -> f32 + Sync>(
        n_nodes: usize,
        dim: usize,
        pair_dist: &P,
    ) -> Self {
        let opts = HnswOptions::default();
        let graph = Hnsw::build_concurrent(n_nodes, dim, pair_dist, &opts);
        QuantHnsw { n_nodes: graph.n_nodes(), dim, graph }
    }

    pub(crate) fn n_nodes(&self) -> usize {
        self.graph.n_nodes()
    }

    /// Up to `ef` global row ids sorted by `(graph distance, row id)` ascending.
    pub(crate) fn search_by<F: Fn(u32) -> f32>(&self, q_dist: &F, ef: usize) -> Vec<u32> {
        self.graph
            .search_scored_by(q_dist, ef)
            .into_iter()
            .map(|(_, id)| id)
            .collect()
    }

    /// Persist alongside the segment; `seg_stamp` is `(len, mtime_nanos)`
    /// of the segment file this graph was built from.
    pub(crate) fn save(&self, path: &Path, seg_stamp: (u64, u64)) -> anyhow::Result<()> {
        let graph = self.graph.to_bytes();
        let mut out = Vec::with_capacity(40 + graph.len());
        out.extend_from_slice(QUANT_MAGIC);
        out.extend_from_slice(&seg_stamp.0.to_le_bytes());
        out.extend_from_slice(&seg_stamp.1.to_le_bytes());
        out.extend_from_slice(&(self.n_nodes as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(graph.len() as u64).to_le_bytes());
        out.extend_from_slice(&graph);
        write_atomic(path, &out)
    }

    /// Load and validate a sidecar against the current segment identity.
    pub(crate) fn load(
        path: &Path,
        seg_stamp: (u64, u64),
        expected_n: usize,
        expected_dim: usize,
    ) -> anyhow::Result<Self> {
        let buf = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let bad = || anyhow!("corrupt .cihnsw2 sidecar");
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> anyhow::Result<&[u8]> {
            let s = buf.get(*off..off.checked_add(n).ok_or_else(bad)?).ok_or_else(bad)?;
            *off += n;
            Ok(s)
        };
        let u32_at = |off: &mut usize| -> anyhow::Result<u32> {
            Ok(u32::from_le_bytes(take(off, 4)?.try_into().unwrap()))
        };
        let u64_at = |off: &mut usize| -> anyhow::Result<u64> {
            Ok(u64::from_le_bytes(take(off, 8)?.try_into().unwrap()))
        };

        ensure!(take(&mut off, 8)? == QUANT_MAGIC, "bad .cihnsw2 magic");
        let file_len = u64_at(&mut off)?;
        let mtime_ns = u64_at(&mut off)?;
        ensure!(file_len == seg_stamp.0 && mtime_ns == seg_stamp.1, "stale .cihnsw2 segment stamp");
        let n_nodes = u32_at(&mut off)? as usize;
        let dim = u32_at(&mut off)? as usize;
        ensure!(n_nodes == expected_n && dim == expected_dim && dim > 0, "sidecar shape mismatch");
        let graph_len = usize::try_from(u64_at(&mut off)?).map_err(|_| bad())?;
        let graph = Hnsw::from_bytes(take(&mut off, graph_len)?)?;
        ensure!(off == buf.len(), "trailing bytes in .cihnsw2");
        ensure!(graph.n_nodes() == n_nodes, "graph node count mismatch");
        Ok(QuantHnsw { n_nodes, dim, graph })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64 data PRNG (no rand dep), same recurrence as
    /// the index tests.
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

    fn norm(mut v: Vec<f32>) -> Vec<f32> {
        let n = dot(&v, &v).sqrt();
        if n > 0.0 {
            for x in &mut v {
                *x /= n;
            }
        }
        v
    }

    fn random_vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|_| norm((0..dim).map(|_| rng.next_f32()).collect()))
            .collect()
    }

    fn brute_force_topk(vectors: &[Vec<f32>], q: &[f32], k: usize) -> Vec<u32> {
        let mut scored: Vec<(u32, f32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, dot(q, v)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored.into_iter().map(|(i, _)| i).collect()
    }

    /// recall@10 >= 0.95 vs exact brute force on 5,000 random
    /// 128-dim L2-normalized vectors, using the production ef = max(k*10, 100).
    #[test]
    fn recall_at_10_vs_brute_force_5000x128() {
        let (n, dim, k) = (5_000usize, 128usize, 10usize);
        let vectors = random_vectors(n, dim, 0x9E3779B97F4A7C15);
        let queries = random_vectors(20, dim, 0xDEADBEEFCAFEF00D);

        let h = Hnsw::build(&vectors, &HnswOptions::default());
        assert_eq!(h.n_nodes(), n);

        let ef = (k * 10).max(100);
        let mut total = 0f64;
        for q in &queries {
            let approx = h.search(&vectors, q, ef);
            assert_eq!(approx.len(), ef, "ef candidates expected on full graph");
            let top10: std::collections::BTreeSet<u32> =
                approx.iter().copied().take(k).collect();
            let truth: std::collections::BTreeSet<u32> =
                brute_force_topk(&vectors, q, k).into_iter().collect();
            let hit = top10.intersection(&truth).count();
            total += hit as f64 / k as f64;
        }
        let recall = total / queries.len() as f64;
        assert!(
            recall >= 0.95,
            "recall@10 {recall:.4} below 0.95 (queries={})",
            queries.len()
        );
    }

    /// save/load round-trip yields identical search results.
    #[test]
    fn save_load_roundtrip_identical_results() {
        let tmp = tempfile::tempdir().unwrap();
        let (n, dim) = (1_000usize, 64usize);
        let vectors = random_vectors(n, dim, 0x1111222233334444);
        let queries = random_vectors(5, dim, 0x5555666677778888);

        let h = Hnsw::build(&vectors, &HnswOptions::default());
        let path = tmp.path().join("hash-v1.cihnsw");
        h.save(&path).unwrap();
        let h2 = Hnsw::load(&path).unwrap();
        assert_eq!(h2.n_nodes(), n);

        for (i, q) in queries.iter().enumerate() {
            for ef in [10usize, 100usize] {
                let a = h.search(&vectors, q, ef);
                let b = h2.search(&vectors, q, ef);
                assert_eq!(a, b, "query {i} ef {ef}: results must survive round-trip");
            }
        }

        // Corrupt files are errors, not panics.
        fs::write(&path, b"CIHNSW1\0garbage").unwrap();
        assert!(Hnsw::load(&path).is_err());
        fs::write(&path, b"NOMAGIC!").unwrap();
        assert!(Hnsw::load(&path).is_err());
    }

    /// Deterministic builds: identical input -> byte-identical graph file.
    #[test]
    fn build_is_deterministic() {
        let tmp = tempfile::tempdir().unwrap();
        let vectors = random_vectors(500, 32, 0xABCDEF0123456789);
        let opts = HnswOptions::default();
        let h1 = Hnsw::build(&vectors, &opts);
        let h2 = Hnsw::build(&vectors, &opts);
        let p1 = tmp.path().join("a.cihnsw");
        let p2 = tmp.path().join("b.cihnsw");
        h1.save(&p1).unwrap();
        h2.save(&p2).unwrap();
        assert_eq!(
            fs::read(&p1).unwrap(),
            fs::read(&p2).unwrap(),
            "same vectors + seed(n, dim) must serialize identically"
        );
    }

    /// Defensive API behavior on degenerate input (no panics).
    #[test]
    fn degenerate_inputs_are_safe() {
        let opts = HnswOptions::default();
        let empty = Hnsw::build(&[], &opts);
        assert_eq!(empty.n_nodes(), 0);
        assert!(empty.search(&[], &[1.0, 2.0], 10).is_empty());

        // Ragged rows -> empty graph, no panic.
        let ragged = Hnsw::build(&[vec![1.0, 0.0], vec![1.0]], &opts);
        assert_eq!(ragged.n_nodes(), 0);

        // Node-count mismatch -> empty result.
        let vectors = random_vectors(50, 8, 42);
        let h = Hnsw::build(&vectors, &opts);
        assert!(h.search(&vectors[..10], &[0.0; 8], 10).is_empty());
    }

    #[test]
    fn quant_hnsw_concurrent_build_recall_roundtrip_and_stale_rejection() {
        let tmp = tempfile::tempdir().unwrap();
        let (n, dim, k) = (5_000usize, 128usize, 10usize);
        let vectors = random_vectors(n, dim, 0xABCD1234EF567890);
        let queries = random_vectors(20, dim, 0x1029384756ABCDEF);
        let pair_dist = |a: u32, b: u32| dist(&vectors[a as usize], &vectors[b as usize]);

        let h = QuantHnsw::build(n, dim, &pair_dist);
        assert_eq!(h.n_nodes(), n);
        let path = tmp.path().join("seg.cihnsw");
        let stamp = (12_345_678u64, 987_654_321u64);
        h.save(&path, stamp).unwrap();

        let loaded = QuantHnsw::load(&path, stamp, n, dim).unwrap();
        let ef = (k * 80).max(800);
        let mut recall = 0.0;
        for q in &queries {
            let approx = loaded.search_by(&|id| dist(q, &vectors[id as usize]), ef);
            let b = h.search_by(&|id| dist(q, &vectors[id as usize]), ef);
            assert_eq!(approx, b, "reloaded sidecar gives identical candidates");
            assert_eq!(approx.len(), ef);
            let mut rescored: Vec<(f32, u32)> =
                approx.iter().map(|&id| (dist(q, &vectors[id as usize]), id)).collect();
            rescored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let top: std::collections::BTreeSet<u32> =
                rescored.into_iter().take(k).map(|(_, id)| id).collect();
            let truth: std::collections::BTreeSet<u32> = brute_force_topk(&vectors, q, k).into_iter().collect();
            recall += top.intersection(&truth).count() as f64 / k as f64;
        }
        recall /= queries.len() as f64;
        assert!(recall >= 0.95, "parallel int8 ANN recall@10 {recall:.4} < 0.95");

        let h2 = QuantHnsw::build(n, dim, &pair_dist);
        let path2 = tmp.path().join("seg2.cihnsw");
        h2.save(&path2, stamp).unwrap();
        assert_eq!(h2.n_nodes(), n);
        assert_eq!(loaded.search_by(&|id| dist(&queries[0], &vectors[id as usize]), ef),
            h.search_by(&|id| dist(&queries[0], &vectors[id as usize]), ef));

        assert!(QuantHnsw::load(&path, (stamp.0 + 1, stamp.1), n, dim).is_err(), "stale stamp rejected");
        assert!(QuantHnsw::load(&path, stamp, n - 1, dim).is_err(), "stale row count rejected");
        let mut raw = fs::read(&path).unwrap();
        raw.truncate(raw.len() - 7);
        fs::write(&path, raw).unwrap();
        assert!(QuantHnsw::load(&path, stamp, n, dim).is_err(), "truncated sidecar rejected");
    }

    #[test]
    fn concurrent_sidecar_saves_unique_temps_and_clean_only_own() {
        let tmp = tempfile::tempdir().unwrap();
        let (n, dim) = (800usize, 32usize);
        let v1 = random_vectors(n, dim, 0x1111_AAAA);
        let v2 = random_vectors(n, dim, 0x2222_BBBB);
        let g1 = QuantHnsw::build(n, dim, &|a, b| dist(&v1[a as usize], &v1[b as usize]));
        let g2 = QuantHnsw::build(n, dim, &|a, b| dist(&v2[a as usize], &v2[b as usize]));
        let stamp = (987_654_321u64, 123_456_789_000u64);
        let hpath = tmp.path().join("shared.cihnsw");

        let decoy = {
            let mut s = hpath.as_os_str().to_owned();
            s.push(".tmp");
            std::path::PathBuf::from(s)
        };
        fs::write(&decoy, b"another writers shared tmp").unwrap();
        let decoy2 = tmp.path().join("legacy.pid.123.tmp");
        fs::write(&decoy2, b"another writers unique tmp").unwrap();

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for i in 0..8 {
                let g = if i % 2 == 0 { &g1 } else { &g2 };
                let hp = &hpath;
                handles.push(s.spawn(move || g.save(hp, stamp)));
            }
            for h in handles {
                h.join().expect("writer thread did not panic").expect("concurrent sidecar save failed");
            }
        });

        // Final file is always a complete graph from one of the writers.
        let loaded = QuantHnsw::load(&hpath, stamp, n, dim).unwrap();
        assert_eq!(loaded.n_nodes(), n);
        assert_eq!(fs::read(&decoy).unwrap(), b"another writers shared tmp", "decoy shared temp untouched");
        assert_eq!(fs::read(&decoy2).unwrap(), b"another writers unique tmp", "other unique temp untouched");

        let leftover_tmps: Vec<std::path::PathBuf> = fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".tmp")) && p != &decoy && p != &decoy2)
            .collect();
        assert!(leftover_tmps.is_empty(), "leaked sidecar temp files: {leftover_tmps:?}");

        // A failing rename (destination is a non-empty directory) cleans ONLY
        // its own temp and never touches decoys, the published sidecar, or dir contents.
        let bad_dest = tmp.path().join("blocked.cihnsw");
        fs::create_dir_all(&bad_dest).unwrap();
        fs::write(bad_dest.join("keep.txt"), b"keep me").unwrap();
        assert!(g1.save(&bad_dest, stamp).is_err(), "rename over non-empty directory must fail");
        assert_eq!(fs::read(bad_dest.join("keep.txt")).unwrap(), b"keep me");
        assert_eq!(fs::read(&decoy).unwrap(), b"another writers shared tmp");
        assert!(QuantHnsw::load(&hpath, stamp, n, dim).is_ok(), "published sidecar still intact");
        let leftover_tmps: Vec<std::path::PathBuf> = fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".tmp")) && p != &decoy && p != &decoy2)
            .collect();
        assert!(leftover_tmps.is_empty(), "failed writer leaked temp files: {leftover_tmps:?}");
    }
}
