//! ShardSet: newest-first collection of shards with fan-out reads and
//! compaction (merge of a run of shards into one compound shard).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use indexio_types::codec::PostingCursor;
use indexio_types::DocMeta;
use roaring::RoaringBitmap;
use tracing::info;

use crate::format::TOMBSTONES_LEN;
use crate::merge::{self, Compound};
use crate::policy::{self, ShardStat};
use crate::{invalid, Shard};

/// Extension merged-but-still-mapped shards are parked under (see `merge`).
const STALE_EXT: &str = "stale";

/// A temp file untouched for an hour: its writer is gone.
pub fn is_abandoned(path: &Path) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age.as_secs() > 3600)
}

pub struct ShardSet {
    /// Newest-first (by created_unix in the shard header); in a layered set
    /// ([`open_layers`](Self::open_layers)) newest-first within each layer,
    /// top layer first. Over a shared `base` these are the top layer only.
    shards: Vec<Shard>,
    /// A shared lower layer ([`open_over`](Self::open_over)): a team server
    /// keeps one base set and puts every user's overlay on top of it, so the
    /// base's mappings, live view and key map are built once for everyone.
    /// Its shards follow this set's own in the shard index space.
    base: Option<Arc<ShardSet>>,
    /// Live-doc view, computed on first use and dropped by every mutation
    /// (`delete_docs`, `merge`). Every fan-out lookup used to rescan all
    /// shards to build this; on a 40-repo set that was the dominant cost
    /// of a query (one full scan per n-gram). Over a `base`: the top layer's.
    visible: OnceLock<VisibleCache>,
    /// (repo, path) -> live doc of `visible`, built on first `locate`/`visible_at`
    /// lookup only. Per-repo iteration uses `repo_rows` and never builds this.
    keys: OnceLock<Keys>,
    /// repo -> live doc rows (indices into `cache().docs`, no path HashMaps),
    /// built on first `visible_in_repo_iter`/`visible_repos` use.
    repo_rows: OnceLock<RepoRows>,
    /// What the top layer takes out of the base (built on first use).
    over: OnceLock<Over>,
    /// The whole view materialized over a `base` (only for callers that
    /// need it as one slice or set; the hot paths stream instead).
    full: OnceLock<VisibleCache>,
    /// What this view hides on top of tombstones (team overlays, ACLs).
    view: Visibility,
    /// Opened from several directories: never compacted as one.
    layered: bool,
    #[cfg(test)]
    pub(crate) work_stats: ViewWorkStats,
}

/// Docs a view hides beyond tombstones and newest-wins (team worktree
/// overlays): a `hidden` (repo, path) is a file the overlay deleted, so the
/// base doc under it must not surface; `allow` limits the view to the repos
/// a token may see. Every lookup goes through the visible set, so both
/// apply to search, symbols, calls, spans and the semantic legs alike.
#[derive(Clone, Default)]
pub struct Visibility {
    pub hidden: HashSet<(String, String)>,
    pub allow: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>,
}

/// Cached result of the newest-wins / tombstone-aware doc scan.
struct VisibleCache {
    docs: Vec<(usize, u32, DocMeta)>,
    ids: HashSet<(usize, u32)>,
    /// Summed `raw_len` of `docs`.
    raw: u64,
}

impl VisibleCache {
    fn new(docs: Vec<(usize, u32, DocMeta)>) -> Self {
        let ids = docs.iter().map(|(si, d, _)| (*si, *d)).collect();
        let raw = docs.iter().map(|(_, _, dm)| dm.raw_len as u64).sum();
        VisibleCache { docs, ids, raw }
    }
}

/// Live docs by repo, then path, with per-repo totals.
#[derive(Default)]
struct Keys {
    repos: HashMap<String, RepoKeys>,
}

#[derive(Default)]
struct RepoKeys {
    docs: HashMap<String, (usize, u32)>,
}

/// Lightweight repo -> live-doc row index list over `VisibleCache::docs`.
/// Unlike `Keys`, building this allocates only one small Vec of row indices
/// per repo (plus the repo-name map entries): no per-repo `HashMap<String,
/// _>` of paths and no per-path String keys or hash-table buckets. Iteration
/// borrows `DocMeta` straight from `VisibleCache::docs`.
#[derive(Default)]
struct RepoRows {
    repos: HashMap<String, RepoRowList>,
}

#[derive(Default)]
struct RepoRowList {
    rows: Vec<usize>,
    raw: u64,
}

/// Test-only work counters proving lookups scale with requested work rather
/// than corpus size. Only compiled into unit tests.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct ViewWorkStats {
    /// Individual `(repo, path)` map probes made by `visible_at`.
    pub visible_at_probes: std::sync::atomic::AtomicUsize,
    /// Rows inspected while iterating one repo via `visible_in_repo_iter`
    /// (counts base rows skipped by shadowing too).
    pub repo_rows_visited: std::sync::atomic::AtomicUsize,
}

/// What a top layer takes out of its shared base.
struct Over {
    /// repo -> paths the top layer shadows (its own live docs) or hides.
    shadow: HashMap<String, HashSet<String>>,
    /// base shard -> shard-local repo id -> allowed by the view.
    allowed: Vec<Vec<bool>>,
    /// Neither applies: every live base doc is live here.
    trivial: bool,
    /// Live doc count and raw bytes of the whole view.
    totals: (usize, u64),
}

impl ShardSet {
    fn with_shards(
        shards: Vec<Shard>,
        base: Option<Arc<ShardSet>>,
        view: Visibility,
        layered: bool,
    ) -> Self {
        ShardSet {
            shards,
            base,
            visible: OnceLock::new(),
            keys: OnceLock::new(),
            repo_rows: OnceLock::new(),
            over: OnceLock::new(),
            full: OnceLock::new(),
            view,
            layered,
            #[cfg(test)]
            work_stats: ViewWorkStats::default(),
        }
    }

    pub fn open_dir(dir: &Path) -> io::Result<Self> {
        Ok(Self::with_shards(
            Self::load_dir(dir)?,
            None,
            Visibility::default(),
            false,
        ))
    }

    /// One view over several shard directories, `dirs[0]` on top: a doc of
    /// an upper layer shadows a doc with the same (repo, path) below it, and
    /// `view` hides what the upper layers deleted. The lower layers are only
    /// read (their tombstones honoured, never written), so a shared base
    /// can sit under any number of per-user layers.
    pub fn open_layers(dirs: &[PathBuf], view: Visibility) -> io::Result<Self> {
        let mut shards = Vec::new();
        for d in dirs {
            shards.extend(Self::load_dir(d)?);
        }
        Ok(Self::with_shards(shards, None, view, true))
    }

    /// [`open_layers`](Self::open_layers) with an already opened base as the
    /// bottom layer: the same view, but only the `upper` shards are mapped
    /// and scanned; the base's live view and key map are shared, not copied.
    /// The base must not itself be layered over another set.
    pub fn open_over(upper: &[PathBuf], base: Arc<ShardSet>, view: Visibility) -> io::Result<Self> {
        if base.base.is_some() {
            return Err(invalid("a shared base cannot itself sit over another set"));
        }
        let mut shards = Vec::new();
        for d in upper {
            shards.extend(Self::load_dir(d)?);
        }
        Ok(Self::with_shards(shards, Some(base), view, true))
    }

    /// Every shard with its index: the top layer, then a shared base's.
    fn each_shard(&self) -> impl Iterator<Item = (usize, &Shard)> {
        let n = self.shards.len();
        self.shards.iter().enumerate().chain(
            self.base
                .iter()
                .flat_map(move |b| b.shards.iter().enumerate().map(move |(i, s)| (i + n, s))),
        )
    }

    /// Every shard, top layer first (a shared base's included).
    pub fn all_shards(&self) -> impl Iterator<Item = &Shard> {
        self.each_shard().map(|(_, s)| s)
    }

    /// The shards of one directory, newest first.
    fn load_dir(dir: &Path) -> io::Result<Vec<Shard>> {
        let mut shards = Vec::new();
        if dir.exists() {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if path.is_dir() {
                    // Never delete `.cidx-spill-*` (or any directory) from a
                    // pure reader path: scratch dirs are ignored here, and
                    // reclaimed only by lock-probed writer/maintenance cleanup
                    // (`writer::cleanup_stale_spill_dirs`), which never reaps
                    // an active writer holding its OS lock.
                    continue;
                }
                match path.extension().and_then(|e| e.to_str()) {
                    Some("cidx") => shards.push(Shard::open(&path)?),
                    // A merged shard another process still had mapped when
                    // compaction ran (Windows refuses to unlink mapped
                    // files): parked by `merge`, reaped whenever possible.
                    Some(STALE_EXT) => {
                        let _ = fs::remove_file(&path);
                    }
                    // a writer that died between create and rename (seen:
                    // seven empty `.cidx.tmp` files weeks old); a live write
                    // finishes in seconds
                    Some("tmp") if is_abandoned(&path) => {
                        let _ = fs::remove_file(&path);
                    }
                    _ => {}
                }
            }
        }
        shards.sort_by(|a, b| {
            b.created_unix()
                .cmp(&a.created_unix())
                .then_with(|| b.path().cmp(a.path()))
        });
        Ok(shards)
    }

    /// The live docs of this set's own shards (the top layer over a base).
    fn cache(&self) -> &VisibleCache {
        self.visible
            .get_or_init(|| VisibleCache::new(self.scan_visible()))
    }

    fn keys(&self) -> &Keys {
        self.keys.get_or_init(|| {
            let mut k = Keys::default();
            for (si, docid, dm) in &self.cache().docs {
                let Some(r) = self.shards[*si].meta().repos.get(dm.repo_id as usize) else {
                    continue;
                };
                let repo = match k.repos.get_mut(r.as_str()) {
                    Some(p) => p,
                    None => k.repos.entry(r.clone()).or_default(),
                };
                repo.docs.insert(dm.path.clone(), (*si, *docid));
            }
            k
        })
    }

    fn repo_rows(&self) -> &RepoRows {
        self.repo_rows.get_or_init(|| {
            let cache = self.cache();
            let mut rr = RepoRows::default();
            for (i, (si, _, dm)) in cache.docs.iter().enumerate() {
                let Some(r) = self.shards[*si].meta().repos.get(dm.repo_id as usize) else {
                    continue;
                };
                let entry = rr.repos.entry(r.clone()).or_default();
                entry.rows.push(i);
                entry.raw += dm.raw_len as u64;
            }
            rr
        })
    }

    fn over(&self) -> &Over {
        self.over.get_or_init(|| {
            let base = self
                .base
                .as_ref()
                .expect("only a set over a base has an overlay");
            // Build shadow sets from lightweight per-repo rows (NOT Keys path maps).
            let top_rows = self.repo_rows();
            let own = self.cache();
            let mut shadow: HashMap<String, HashSet<String>> = HashMap::new();
            for (repo, rl) in &top_rows.repos {
                let set = shadow.entry(repo.clone()).or_default();
                for &i in &rl.rows {
                    set.insert(own.docs[i].2.path.clone());
                }
            }
            for (r, p) in &self.view.hidden {
                shadow.entry(r.clone()).or_default().insert(p.clone());
            }
            let allowed: Vec<Vec<bool>> = base
                .shards
                .iter()
                .map(|s| {
                    s.meta()
                        .repos
                        .iter()
                        .map(|r| self.repo_allowed(r))
                        .collect()
                })
                .collect();
            let trivial = shadow.is_empty() && allowed.iter().all(|a| a.iter().all(|x| *x));
            // base totals, less what the view takes out of them
            let (mut n, mut raw) = (own.docs.len(), own.raw);
            let base_rows = base.repo_rows();
            let base_cache = base.cache();
            for (repo, rl) in &base_rows.repos {
                if !self.repo_allowed(repo) {
                    continue;
                }
                n += rl.rows.len();
                raw += rl.raw;
                if let Some(paths) = shadow.get(repo.as_str()) {
                    for &i in &rl.rows {
                        let dm = &base_cache.docs[i].2;
                        if paths.contains(&dm.path) {
                            n -= 1;
                            raw -= dm.raw_len as u64;
                        }
                    }
                }
            }
            Over {
                shadow,
                allowed,
                trivial,
                totals: (n, raw),
            }
        })
    }

    fn repo_allowed(&self, repo: &str) -> bool {
        self.view.allow.as_ref().is_none_or(|f| f(repo))
    }

    /// Whether the live base doc at (`bsi`, repo id `rid`, `path`) survives
    /// the top layer (allowed, neither shadowed nor hidden).
    fn base_passes(&self, over: &Over, bsi: usize, rid: u32, path: &[u8]) -> bool {
        if over.trivial {
            return true;
        }
        if !over
            .allowed
            .get(bsi)
            .and_then(|a| a.get(rid as usize))
            .copied()
            .unwrap_or(false)
        {
            return false;
        }
        if over.shadow.is_empty() {
            return true;
        }
        let Some(repo) = self
            .base
            .as_ref()
            .and_then(|b| b.shards.get(bsi))
            .and_then(|s| s.meta().repos.get(rid as usize))
        else {
            return false;
        };
        match (over.shadow.get(repo.as_str()), std::str::from_utf8(path)) {
            (Some(paths), Ok(p)) => !paths.contains(p),
            _ => true,
        }
    }

    /// Whether (`shard_idx`, `docid`) is a live doc of this view: not
    /// tombstoned, newest of its (repo, path), allowed and not hidden.
    pub fn is_live(&self, shard_idx: usize, docid: u32) -> bool {
        let n = self.shards.len();
        match &self.base {
            None => self.cache().ids.contains(&(shard_idx, docid)),
            Some(_) if shard_idx < n => self.cache().ids.contains(&(shard_idx, docid)),
            Some(b) => {
                let bsi = shard_idx - n;
                if !b.is_live(bsi, docid) {
                    return false;
                }
                let over = self.over();
                if over.trivial {
                    return true;
                }
                match b.shards.get(bsi).and_then(|s| s.doc_key(docid)) {
                    Some((rid, path)) => self.base_passes(over, bsi, rid, path),
                    None => false,
                }
            }
        }
    }

    /// The live doc at (repo, path), through a map built on first use.
    pub fn locate(&self, repo: &str, path: &str) -> Option<(usize, u32)> {
        if let Some(r) = self.keys().repos.get(repo).and_then(|k| k.docs.get(path)) {
            return Some(*r);
        }
        let b = self.base.as_ref()?;
        let over = self.over();
        if !over.trivial
            && (!self.repo_allowed(repo) || over.shadow.get(repo).is_some_and(|p| p.contains(path)))
        {
            return None;
        }
        b.locate(repo, path)
            .map(|(si, d)| (si + self.shards.len(), d))
    }

    /// Build the lazily computed views now (an engine prepared off the
    /// call path is warmed before use).
    pub fn warm(&self) {
        let _ = self.keys();
        let _ = self.repo_rows();
        if let Some(b) = &self.base {
            b.warm();
            let _ = self.over();
        }
    }

    /// Live docs of the whole view, borrowed, in [`visible_slice`]
    /// order (top layer first), without materializing a view over a base.
    ///
    /// [`visible_slice`]: Self::visible_slice
    pub fn visible_iter(&self) -> Box<dyn Iterator<Item = (usize, u32, &DocMeta)> + '_> {
        let own = self.cache().docs.iter().map(|(si, d, dm)| (*si, *d, dm));
        let Some(b) = &self.base else {
            return Box::new(own);
        };
        let n = self.shards.len();
        let over = self.over();
        Box::new(
            own.chain(b.visible_slice().iter().filter_map(move |(bsi, d, dm)| {
                self.base_passes(over, *bsi, dm.repo_id, dm.path.as_bytes())
                    .then_some((bsi + n, *d, dm))
            })),
        )
    }

    /// (live doc count, summed raw bytes) of the whole view.
    pub fn visible_totals(&self) -> (usize, u64) {
        match &self.base {
            None => {
                let c = self.cache();
                (c.docs.len(), c.raw)
            }
            Some(_) => self.over().totals,
        }
    }

    /// The whole view of a set over a base, materialized once.
    fn full(&self) -> &VisibleCache {
        match &self.base {
            None => self.cache(),
            Some(_) => self.full.get_or_init(|| {
                VisibleCache::new(
                    self.visible_iter()
                        .map(|(si, d, dm)| (si, d, dm.clone()))
                        .collect(),
                )
            }),
        }
    }

    fn invalidate(&mut self) {
        self.visible = OnceLock::new();
        self.keys = OnceLock::new();
        self.repo_rows = OnceLock::new();
        self.over = OnceLock::new();
        self.full = OnceLock::new();
    }

    pub fn len(&self) -> usize {
        self.shards.len() + self.base.as_ref().map_or(0, |b| b.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// This set's own shards: over a shared base, the top layer only
    /// ([`all_shards`](Self::all_shards) covers both).
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }
    pub fn shard(&self, idx: usize) -> Option<&Shard> {
        match self.shards.get(idx) {
            Some(s) => Some(s),
            None => self.base.as_ref()?.shard(idx - self.shards.len()),
        }
    }

    /// Live doc count across all shards (tombstoned excluded).
    pub fn doc_count(&self) -> u64 {
        self.all_shards()
            .map(|s| s.doc_count() - s.tombstones().len())
            .sum()
    }

    pub fn doc(&self, shard_idx: usize, docid: u32) -> Option<DocMeta> {
        self.shard(shard_idx)?.doc(docid)
    }

    pub fn content(&self, shard_idx: usize, docid: u32) -> io::Result<Vec<u8>> {
        self.shard(shard_idx)
            .ok_or_else(|| invalid(format!("shard index {shard_idx} out of range")))?
            .content(docid)
    }

    pub fn is_tombstoned(&self, shard_idx: usize, docid: u32) -> bool {
        self.shard(shard_idx)
            .is_some_and(|s| s.tombstones().contains(docid))
    }

    pub fn delete_docs(&mut self, shard_idx: usize, docids: &[u32]) -> io::Result<()> {
        self.invalidate();
        self.shards
            .get_mut(shard_idx)
            .ok_or_else(|| invalid(format!("shard index {shard_idx} out of range")))?
            .delete_docs(docids)
    }

    /// All live docs, newest shard first (an owned copy of the cached
    /// view; prefer [`visible_slice`](Self::visible_slice) on hot paths).
    pub fn visible_docs(&self) -> Vec<(usize, u32, DocMeta)> {
        self.visible_iter()
            .map(|(si, d, dm)| (si, d, dm.clone()))
            .collect()
    }

    /// The live docs of `repo` at `paths` only (what a delta over a few
    /// changed files compares against): the same newest-wins/tombstone/
    /// shadowing/hidden/ACL rules and return order as filtering
    /// [`visible_docs`](Self::visible_docs) by `repo` and `paths`.
    ///
    /// Uses per-path [`locate`](Self::locate) key-map lookups instead of
    /// scanning the corpus: each call after lazy cache construction does
    /// `O(paths.len())` hash lookups plus `O(matches log matches)` ordering,
    /// regardless of whether the set is a plain `open_dir` or a layered set
    /// over a shared `base` (`open_over`).
    pub fn visible_at(&self, repo: &str, paths: &HashSet<String>) -> Vec<(usize, u32, DocMeta)> {
        if paths.is_empty() || !self.repo_allowed(repo) {
            return Vec::new();
        }
        let mut locs: Vec<(usize, u32)> = Vec::with_capacity(paths.len().min(64));
        for p in paths {
            #[cfg(test)]
            self.work_stats
                .visible_at_probes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some((si, d)) = self.locate(repo, p) {
                if self.is_live(si, d) {
                    locs.push((si, d));
                }
            }
        }
        // `locate` returns at most one doc per path, so `locs` has distinct
        // (si, d); sorting by (si, docid) restores `visible_iter` / `visible_docs`
        // order (top docs in cache order, then base docs in base order).
        locs.sort_unstable();
        locs.into_iter().filter_map(|(si, d)| self.doc(si, d).map(|dm| (si, d, dm))).collect()
    }

    /// Borrowed iterator over the live docs of one repo in this view, in the
    /// exact order of [`visible_iter`](Self::visible_iter) (and
    /// [`visible_docs`](Self::visible_docs)) filtered to `repo`. Uses the
    /// lightweight `RepoRows` per-repo row index cache (`Over` shadow/ACL
    /// checks for base rows) — never `Keys` full per-path HashMaps — so it
    /// never scans other repos' rows and borrows `DocMeta` from
    /// `VisibleCache` without cloning. Does not build `Keys` or `full()`.
    pub fn visible_in_repo_iter(&self, repo: &str) -> Box<dyn Iterator<Item = (usize, u32, &DocMeta)> + '_> {
        if !self.repo_allowed(repo) {
            return Box::new(std::iter::empty());
        }
        let cache = self.cache();
        let rr = self.repo_rows();
        let top = rr.repos.get(repo).into_iter().flat_map(move |rk| {
            rk.rows.iter().map(move |&i| {
                #[cfg(test)]
                self.work_stats
                    .repo_rows_visited
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (si, d, dm) = &cache.docs[i];
                (*si, *d, dm)
            })
        });
        let Some(b) = &self.base else {
            return Box::new(top);
        };
        let b_cache = b.cache();
        let b_rows = b.repo_rows();
        let over = self.over();
        let n = self.shards.len();
        let base_it = b_rows.repos.get(repo).into_iter().flat_map(move |rk| {
            rk.rows.iter().filter_map(move |&i| {
                #[cfg(test)]
                self.work_stats
                    .repo_rows_visited
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (bsi, d, dm) = &b_cache.docs[i];
                self.base_passes(over, *bsi, dm.repo_id, dm.path.as_bytes())
                    .then_some((*bsi + n, *d, dm))
            })
        });
        Box::new(top.chain(base_it))
    }

    /// Owned live docs of one repo: `(shard_idx, docid, DocMeta)` in the
    /// order of `visible_docs` filtered to `repo` (newest/top layer first).
    /// Clones `DocMeta` only for this repo's docs and builds `RepoRows`
    /// (row indices only), never per-path `Keys` HashMaps. Ideal for fresh
    /// ingest `prev_docs` lookups on a newly opened `ShardSet`.
    pub fn visible_in_repo(&self, repo: &str) -> Vec<(usize, u32, DocMeta)> {
        self.visible_in_repo_iter(repo)
            .map(|(si, d, dm)| (si, d, dm.clone()))
            .collect()
    }

    /// Combined entry point for callers taking an optional path scope (e.g.
    /// ingest `scope` or embed `paths`): `None` returns all live docs of
    /// `repo` (`visible_in_repo`), `Some(paths)` returns only those live docs
    /// at `paths` in `repo` (`visible_at`).
    pub fn visible_for_repo(&self, repo: &str, paths: Option<&HashSet<String>>) -> Vec<(usize, u32, DocMeta)> {
        match paths {
            None => self.visible_in_repo(repo),
            Some(p) => self.visible_at(repo, p),
        }
    }

    /// Sorted, deduplicated names of repos that have at least one live doc in
    /// this view (honours ACL, hidden deletes, overlays, tombstones). Uses
    /// `RepoRows`, never per-path `Keys` HashMaps.
    pub fn visible_repos(&self) -> Vec<String> {
        let mut out: std::collections::BTreeSet<String> = self
            .repo_rows()
            .repos
            .keys()
            .map(|r| r.clone())
            .collect();
        if let Some(b) = &self.base {
            let b_rows = b.repo_rows();
            let b_cache = b.cache();
            let over = self.over();
            for (repo, rl) in &b_rows.repos {
                if out.contains(repo.as_str()) || !self.repo_allowed(repo) {
                    continue;
                }
                let any_survives = rl.rows.iter().any(|&i| {
                    let (bsi, _, dm) = &b_cache.docs[i];
                    self.base_passes(over, *bsi, dm.repo_id, dm.path.as_bytes())
                });
                if any_survives {
                    out.insert(repo.clone());
                }
            }
        }
        out.into_iter().collect()
    }

    /// Borrowed live-doc view: newest shard first, newest-wins on
    /// (repo, path), tombstoned docs excluded.
    pub fn visible_slice(&self) -> &[(usize, u32, DocMeta)] {
        &self.full().docs
    }

    /// Borrowed (shard_idx, docid) set of [`visible_slice`](Self::visible_slice).
    pub fn visible_set(&self) -> &HashSet<(usize, u32)> {
        &self.full().ids
    }

    /// Duplicate suppression: same (repo, path) — the newest shard wins;
    /// tombstoned docs are skipped.
    fn scan_visible(&self) -> Vec<(usize, u32, DocMeta)> {
        // Dedupe on (set-wide repo id, path bytes borrowed from the maps):
        // superseded versions are skipped without decoding or allocating,
        // and only the docs that are returned are decoded (the old scan
        // built two Strings per doc of every shard).
        let mut repo_ids: HashMap<&str, u32> = HashMap::new();
        let mut hidden: HashSet<(u32, &[u8])> = HashSet::with_capacity(self.view.hidden.len());
        for (r, p) in &self.view.hidden {
            let n = repo_ids.len() as u32;
            let id = *repo_ids.entry(r.as_str()).or_insert(n);
            hidden.insert((id, p.as_bytes()));
        }
        let mut seen: HashSet<(u32, &[u8])> = HashSet::new();
        let mut out = Vec::new();
        for (si, shard) in self.shards.iter().enumerate() {
            // shard-local repo id -> (set-wide id, allowed)
            let local: Vec<(u32, bool)> = shard
                .meta()
                .repos
                .iter()
                .map(|r| {
                    let n = repo_ids.len() as u32;
                    let id = *repo_ids.entry(r.as_str()).or_insert(n);
                    (id, self.view.allow.as_ref().is_none_or(|f| f(r)))
                })
                .collect();
            let tomb = shard.tombstones();
            for docid in 0..shard.doc_count() as u32 {
                if tomb.contains(docid) {
                    continue;
                }
                let Some((rid, path)) = shard.doc_key(docid) else {
                    continue;
                };
                let Some(&(id, allowed)) = local.get(rid as usize) else {
                    continue;
                };
                if !allowed || hidden.contains(&(id, path)) || !seen.insert((id, path)) {
                    continue;
                }
                if let Some(dm) = shard.doc(docid) {
                    out.push((si, docid, dm));
                }
            }
        }
        out
    }

    /// Fan-out gram postings: one cursor per shard that contains the gram.
    /// Cursors are raw — filter with `is_tombstoned` when consuming.
    pub fn postings(&self, gram: &[u8]) -> Vec<(usize, PostingCursor<'_>)> {
        self.each_shard()
            .filter_map(|(i, s)| s.postings(gram).map(|c| (i, c)))
            .collect()
    }

    /// Live (docid, positions) pairs for a gram across all shards,
    /// tombstoned and duplicate-suppressed docs excluded.
    pub fn posting_docs(&self, gram: &[u8]) -> Vec<(usize, u32, Vec<u32>)> {
        let mut out = Vec::new();
        for (si, mut cursor) in self.postings(gram) {
            while let Some((docid, positions)) = cursor.next_entry() {
                if self.is_live(si, docid) {
                    out.push((si, docid, positions));
                }
            }
        }
        out
    }

    /// Summed posting payload bytes for `gram` over all shards (0 when no
    /// shard has it): a decode-free rarity estimate.
    pub fn posting_bytes(&self, gram: &[u8]) -> usize {
        self.all_shards().map(|s| s.posting_bytes(gram)).sum()
    }

    /// Live doc refs for a gram across all shards, positions skipped (no
    /// per-posting allocation): what the query planner's candidate
    /// intersection needs. Sorted by (shard_idx, docid).
    pub fn posting_doc_ids(&self, gram: &[u8]) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        for (si, mut cursor) in self.postings(gram) {
            while let Some(docid) = cursor.next_docid() {
                if self.is_live(si, docid) {
                    out.push((si, docid));
                }
            }
        }
        out
    }

    /// Whether EVERY shard in this view (including a shared `base`'s shards)
    /// has a complete casefold trigram index. Only then may query use the
    /// casefold plane alone; otherwise it must fall back to the legacy ASCII
    /// case-variant union over NGRAM postings.
    pub fn casefold_index_complete(&self) -> bool {
        self.each_shard().all(|(_, s)| s.has_casefold_index())
    }

    /// Alias of [`casefold_index_complete`](Self::casefold_index_complete),
    /// matching `Shard::has_casefold_index` naming.
    pub fn has_casefold_index(&self) -> bool {
        self.casefold_index_complete()
    }

    /// Raw casefold posting cursors from shards with a complete casefold
    /// index (`(shard_idx, cursor)`). Raw cursors: filter with `is_live` or
    /// use `casefold_posting_doc_ids` / `casefold_posting_docs`.
    pub fn casefold_postings(&self, folded_gram: &[u8]) -> Vec<(usize, PostingCursor<'_>)> {
        self.each_shard()
            .filter_map(|(i, s)| s.casefold_postings(folded_gram).map(|c| (i, c)))
            .collect()
    }

    /// Summed casefold posting payload bytes across shards with a complete
    /// casefold index: rarity estimate for planner ordering. (When
    /// `casefold_index_complete()` is true this sums all shards, matching
    /// [`posting_bytes`](Self::posting_bytes).)
    pub fn casefold_posting_bytes(&self, folded_gram: &[u8]) -> usize {
        self.each_shard()
            .map(|(_, s)| s.casefold_posting_bytes(folded_gram))
            .sum()
    }

    /// Live-filtered `(shard_idx, docid)` pairs for an ASCII-folded gram key
    /// across shards with a complete casefold index. Tombstoned and
    /// duplicate-suppressed (newest-wins / overlay shadowed / ACL-hidden)
    /// docs are excluded. Each live doc appears at most once per gram.
    /// Check [`casefold_index_complete`] (or use
    /// [`casefold_posting_doc_ids_complete`]) before treating these as the
    /// full candidate set.
    pub fn casefold_posting_doc_ids(&self, folded_gram: &[u8]) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        for (si, mut cursor) in self.casefold_postings(folded_gram) {
            while let Some(docid) = cursor.next_docid() {
                if self.is_live(si, docid) {
                    out.push((si, docid));
                }
            }
        }
        out
    }

    /// Live-filtered `(shard_idx, docid, positions)` entries for an
    /// ASCII-folded gram key (`positions` is empty, as for NGRAM doc
    /// postings). Only from complete-index shards; see
    /// [`casefold_posting_doc_ids`](Self::casefold_posting_doc_ids).
    pub fn casefold_posting_docs(&self, folded_gram: &[u8]) -> Vec<(usize, u32, Vec<u32>)> {
        let mut out = Vec::new();
        for (si, mut cursor) in self.casefold_postings(folded_gram) {
            while let Some((docid, positions)) = cursor.next_entry() {
                if self.is_live(si, docid) {
                    out.push((si, docid, positions));
                }
            }
        }
        out
    }

    /// Complete-guarded variant of
    /// [`casefold_posting_doc_ids`](Self::casefold_posting_doc_ids): `Some`
    /// live-filtered hits iff `casefold_index_complete()` is true (`None`
    /// signals the caller to run the legacy case-variant union fallback).
    pub fn casefold_posting_doc_ids_complete(&self, folded_gram: &[u8]) -> Option<Vec<(usize, u32)>> {
        if !self.casefold_index_complete() {
            return None;
        }
        Some(self.casefold_posting_doc_ids(folded_gram))
    }

    /// Complete-guarded variant of
    /// [`casefold_posting_docs`](Self::casefold_posting_docs): `Some`
    /// live-filtered hits iff `casefold_index_complete()` is true, else
    /// `None` (caller falls back to legacy case variants).
    pub fn casefold_posting_docs_complete(&self, folded_gram: &[u8]) -> Option<Vec<(usize, u32, Vec<u32>)>> {
        if !self.casefold_index_complete() {
            return None;
        }
        Some(self.casefold_posting_docs(folded_gram))
    }

    /// The (shard_idx, docid) set `visible_docs` yields, without the metas
    /// (an owned copy; prefer [`visible_set`](Self::visible_set)).
    pub fn visible_ids(&self) -> HashSet<(usize, u32)> {
        self.full().ids.clone()
    }

    /// Fan-out: (shard_idx, docid, kind, line, scope). Tombstoned and
    /// duplicate-suppressed docs excluded.
    pub fn symbol_postings(&self, name: &str) -> Vec<(usize, u32, u8, u32, String)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, k, line, scope) in shard.symbol_postings(name) {
                if self.is_live(si, docid) {
                    out.push((si, docid, k, line, scope));
                }
            }
        }
        out
    }

    /// Fan-out: (shard_idx, docid, caller, line), live docs only.
    pub fn call_postings(&self, callee: &str) -> Vec<(usize, u32, String, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, caller, line) in shard.call_postings(callee) {
                if self.is_live(si, docid) {
                    out.push((si, docid, caller, line));
                }
            }
        }
        out
    }

    /// Whether the located live doc at (`shard_idx`, `docid`) carries graph
    /// facts. False for tombstoned/shadowed/hidden docs and for legacy docs
    /// (missing graph section or HAS_GRAPH flag clear) — never an empty graph.
    pub fn has_graph(&self, shard_idx: usize, docid: u32) -> bool {
        self.is_live(shard_idx, docid) && self.shard(shard_idx).is_some_and(|s| s.has_graph(docid))
    }

    /// The `FileGraph` of a located live doc; `None` when the doc is not live
    /// in this view (ACL, overlay shadow, tombstone, newest-wins) or lacks
    /// graph data. Callers report fallback on `None`.
    pub fn file_graph(&self, shard_idx: usize, docid: u32) -> Option<indexio_types::FileGraph> {
        if !self.is_live(shard_idx, docid) {
            return None;
        }
        self.shard(shard_idx)?.file_graph(docid)
    }

    /// Live-filtered reference postings across all shards:
    /// `(shard_idx, docid, ref_idx)` with `ref_idx` indexing that doc's
    /// `file_graph.refs`. Entries of legacy docs without graph data are
    /// excluded, so missing graph data never masquerades as zero references
    /// for a doc (callers check coverage via `has_graph` / `locate`).
    pub fn ref_postings(&self, name: &str) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, ref_idx) in shard.ref_postings(name) {
                if self.is_live(si, docid) {
                    out.push((si, docid, ref_idx));
                }
            }
        }
        out
    }

    /// Live-filtered import postings across all shards:
    /// `(shard_idx, docid, import_idx)` with `import_idx` indexing that doc's
    /// `file_graph.imports`. `key` may be the raw module or any of the indexed
    /// normalized variants; query filters candidate false positives.
    pub fn import_postings(&self, key: &str) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, import_idx) in shard.import_postings(key) {
                if self.is_live(si, docid) {
                    out.push((si, docid, import_idx));
                }
            }
        }
        out
    }

    /// Whether every shard in this view (including a shared `base`'s shards)
    /// has a complete SYMBOL_ID index. When false, ID lookups here cannot
    /// prove absence and the caller must fall back to graph/legacy scans.
    pub fn symbol_id_index_complete(&self) -> bool {
        self.each_shard().all(|(_, s)| s.has_symbol_id_index())
    }

    /// Live-filtered stable graph-node ID lookup fan-out:
    /// `(shard_idx, docid, node_idx)` with `node_idx` indexing
    /// `set.file_graph(si, docid).nodes`. Tombstoned, superseded, shadowed and
    /// ACL-hidden docs are excluded (via `is_live`). Shards without a complete
    /// ID index contribute nothing; check [`symbol_id_index_complete`] or use
    /// [`symbol_id_lookup`] to distinguish partial coverage from complete
    /// absence. Covers graph-node `s` IDs only, never module `m` IDs or
    /// legacy-only outline IDs.
    ///
    /// [`symbol_id_index_complete`]: Self::symbol_id_index_complete
    /// [`symbol_id_lookup`]: Self::symbol_id_lookup
    pub fn symbol_id_postings(&self, id: &str) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            if !shard.has_symbol_id_index() {
                continue;
            }
            for (docid, node_idx) in shard.symbol_id_postings(id) {
                if self.is_live(si, docid) {
                    out.push((si, docid, node_idx));
                }
            }
        }
        out
    }

    /// One-call live-filtered ID lookup for query integration: `Some(hits)`
    /// iff every shard in this view has a complete ID index (`hits` may be
    /// empty, meaning the ID matches no live graph-backed node); `None` when
    /// coverage is incomplete and the caller must fall back to scanning
    /// graphs / legacy outlines.
    pub fn symbol_id_lookup(&self, id: &str) -> Option<Vec<(usize, u32, u32)>> {
        if !self.symbol_id_index_complete() {
            return None;
        }
        Some(self.symbol_id_postings(id))
    }

    /// Whether the located live doc at (`shard_idx`, `docid`) carries
    /// compiler facts (live-filtered via `is_live`: tombstones, newest-wins,
    /// overlays/shadowing, ACL/hidden all excluded).
    pub fn has_compiler(&self, shard_idx: usize, docid: u32) -> bool {
        self.is_live(shard_idx, docid)
            && self.shard(shard_idx).is_some_and(|s| s.has_compiler(docid))
    }

    /// Decoded `CompilerDoc` of a live doc only (`None` for tombstoned,
    /// superseded, shadowed or ACL-hidden docs, docs without compiler facts,
    /// or corrupt slots). `node_keys`/`ref_keys` align with that doc's
    /// `file_graph` nodes/refs. `None` means callers fall back to dynamic
    /// resolution.
    pub fn compiler_doc(&self, shard_idx: usize, docid: u32) -> Option<indexio_types::CompilerDoc> {
        if !self.is_live(shard_idx, docid) {
            return None;
        }
        self.shard(shard_idx)?.compiler_doc(docid)
    }

    /// Live-filtered exact compiler symbol fan-out across all shards:
    /// `(shard_idx, docid, node_idx)` with `node_idx` indexing
    /// `compiler_doc(si, docid).node_keys` (and `file_graph` nodes). Docs
    /// without compiler facts are absent from the result — per-doc coverage,
    /// never a whole-set completeness promise, so callers run dynamic
    /// resolution fallback for uncovered docs.
    pub fn compiler_symbol_postings(&self, key: &str) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, node_idx) in shard.compiler_symbol_postings(key) {
                if self.is_live(si, docid) {
                    out.push((si, docid, node_idx));
                }
            }
        }
        out
    }

    /// Live-filtered reverse compiler reference fan-out: `(shard_idx, docid,
    /// ref_idx)` for live docs whose `compiler_doc.ref_keys[ref_idx]` equals
    /// `key` (exact compiler symbol key, including overload disambiguators or
    /// external symbol keys). `ref_idx` also indexes `FileGraph.refs` when the
    /// importer aligned lengths. Live-filtered via `is_live` (tombstones,
    /// newest-wins supersession, overlay/base shadowing, ACL `allow` and
    /// `hidden` deletes all excluded). Docs without compiler facts are never
    /// returned — per-doc coverage, no whole-set gate, so query unions these
    /// exact hits with its dynamic name/import candidates.
    pub fn compiler_ref_postings(&self, key: &str) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (si, shard) in self.each_shard() {
            for (docid, ref_idx) in shard.compiler_ref_postings(key) {
                if self.is_live(si, docid) {
                    out.push((si, docid, ref_idx));
                }
            }
        }
        out
    }

    /// Whether the located live doc at (`shard_idx`, `docid`) carries service
    /// JSON facts (live-filtered via `is_live`).
    pub fn has_service(&self, shard_idx: usize, docid: u32) -> bool {
        self.is_live(shard_idx, docid)
            && self.shard(shard_idx).is_some_and(|s| s.has_service(docid))
    }

    /// Opaque service JSON bytes of a live doc only (`None` when doc not live
    /// in this view or lacks service facts / corrupt slot).
    pub fn service_json(&self, shard_idx: usize, docid: u32) -> Option<Vec<u8>> {
        if !self.is_live(shard_idx, docid) {
            return None;
        }
        self.shard(shard_idx)?.service_json(docid)
    }

    /// The shards to merge, `lo..hi` in newest-first order: a run of
    /// adjacent ages (so the compound shard, dated by its newest input,
    /// orders exactly where they did), chosen by size tiers and long enough
    /// to leave `max_shards`. See [`policy::merge_window`].
    fn merge_window(&self, max_shards: usize) -> (usize, usize) {
        let stats: Vec<ShardStat> = self
            .shards
            .iter()
            .map(|s| ShardStat {
                bytes: s.file_len().saturating_sub(TOMBSTONES_LEN as u64),
                docs: s.doc_count(),
                dead: s.tombstones().len(),
                created: s.created_unix(),
            })
            .collect();
        policy::merge_window(&stats, max_shards)
    }

    /// If shard_count > max_shards, merge a run of adjacent shards (see
    /// [`policy::merge_window`]) into one compound shard, leaving at most
    /// `max_shards`: fewer when the run takes older shards in by the
    /// size-ratio rule. Applies tombstones (deleted docs are dropped) and
    /// newest-wins dedup within the merged group. Atomic swap: the compound
    /// shard is fully written (its own atomic rename) before the merged
    /// files are removed; the set is then updated in place.
    pub fn merge(&mut self, out_dir: &Path, max_shards: usize) -> io::Result<()> {
        if self.layered {
            return Err(invalid(
                "a layered shard set is compacted one layer at a time",
            ));
        }
        if max_shards == 0 || self.shards.len() <= max_shards {
            return Ok(());
        }
        self.invalidate();
        let (lo, hi) = self.merge_window(max_shards);
        let keep_n = self.shards.len() - (hi - lo);
        let merged: Vec<usize> = (lo..hi).collect();
        info!(
            merged = merged.len(),
            kept = keep_n,
            from = lo,
            "merging shards"
        );

        // The compound is dated by its newest input, so that kept (newer)
        // shards still win duplicate suppression, and is fully written and
        // renamed into place before any input is removed. `origin[new
        // docid] = (index in the run, old docid)`.
        let run: Vec<&Shard> = self.shards[lo..hi].iter().collect();
        let Compound {
            path: compound_path,
            origin,
        } = merge::write_compound(&run, out_dir)?;
        drop(run);
        // Docs tombstoned in an input by another process while we were
        // merging would otherwise come back to life in the compound.
        let landed: Vec<RoaringBitmap> = self.shards[lo..hi]
            .iter()
            .map(|s| s.tombstones_on_disk() - s.tombstones())
            .collect();
        let late: Vec<u32> = origin
            .iter()
            .enumerate()
            .filter(|(_, &(ri, d))| landed[ri].contains(d))
            .map(|(new_id, _)| new_id as u32)
            .collect();
        if !late.is_empty() {
            let mut compound = Shard::open(&compound_path)?;
            compound.delete_docs(&late)?;
            info!(
                forwarded = late.len(),
                "tombstones applied to the compound shard after the merge"
            );
        }
        let merged_paths: Vec<PathBuf> = merged
            .iter()
            .map(|&si| self.shards[si].path().to_path_buf())
            .collect();
        // Drop merged shards (munmap) before unlinking their files. A file
        // some other process still has mapped cannot be unlinked on
        // Windows; park it under STALE_EXT (renaming a mapped file is
        // allowed), where `open_dir` ignores it and reaps it later.
        let kept: Vec<Shard> = std::mem::take(&mut self.shards)
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !(lo..hi).contains(i))
            .map(|(_, s)| s)
            .collect();
        for p in &merged_paths {
            if let Err(e) = fs::remove_file(p) {
                let parked = p.with_extension(STALE_EXT);
                fs::rename(p, &parked).map_err(|e2| {
                    io::Error::new(
                        e.kind(),
                        format!(
                            "cannot remove merged shard {} ({e}) nor park it ({e2})",
                            p.display()
                        ),
                    )
                })?;
            }
        }
        let mut shards = kept;
        shards.push(Shard::open(&compound_path)?);
        shards.sort_by(|a, b| {
            b.created_unix()
                .cmp(&a.created_unix())
                .then_with(|| b.path().cmp(a.path()))
        });
        self.shards = shards;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use indexio_types::{BlobId, ExtractedArtifact, Lang};
    use std::sync::atomic::Ordering;

    fn write_repo_shard(dir: &Path, created: u64, repos: &[String], per_repo: usize, tag: u64) -> PathBuf {
        use crate::ShardWriter;
        let mut w = ShardWriter::new(dir).unwrap();
        w.set_created_unix(created);
        for (r, rname) in repos.iter().enumerate() {
            for i in 0..per_repo {
                let path = format!("src/file_{i:04}.rs");
                let content = format!("fn {rname}_{tag}_{i}() {{}}\n").into_bytes();
                let dm = DocMeta {
                    blob: BlobId::from_content(&content),
                    repo_id: r as u32,
                    path,
                    lang: Lang::Rust,
                    raw_len: content.len() as u32,
                };
                let art = ExtractedArtifact {
                    raw_len: content.len() as u32,
                    lang: Lang::Rust,
                    ..Default::default()
                };
                w.add_doc(&dm, &content, &art).unwrap();
            }
        }
        w.finish(repos).unwrap()
    }

    #[test]
    fn work_counters_prove_lookups_scale_with_requested_work_not_corpus() {
        for (repos_n, per_repo) in [(20usize, 60usize), (20, 300)] {
            let dir = tempfile::tempdir().unwrap();
            let repos: Vec<String> = (0..repos_n).map(|r| format!("repo-{r:02}")).collect();
            write_repo_shard(dir.path(), 1000, &repos, per_repo, 0);
            write_repo_shard(dir.path(), 2000, &repos, per_repo, 1);
            let set = ShardSet::open_dir(dir.path()).unwrap();
            set.warm();
            let total_live = set.visible_docs().len();
            assert_eq!(total_live, repos_n * per_repo, "shard 1 supersedes all paths of shard 0");

            set.work_stats.visible_at_probes.store(0, Ordering::Relaxed);
            let mut paths = HashSet::new();
            for i in 0..7usize {
                paths.insert(format!("src/file_{i:04}.rs"));
            }
            paths.insert("src/does_not_exist.rs".to_string());
            paths.insert("src/file_9999.rs".to_string()); // exists? no, per_repo <= 300
            let got = set.visible_at("repo-07", &paths);
            assert_eq!(
                set.work_stats.visible_at_probes.load(Ordering::Relaxed) as usize,
                paths.len(),
                "visible_at must probe exactly paths.len() map entries"
            );
            let exp_expected: Vec<_> = set
                .visible_in_repo("repo-07")
                .into_iter()
                .filter(|(_, _, dm)| paths.contains(&dm.path))
                .collect();
            let sig = |v: &[(usize, u32, DocMeta)]| {
                v.iter().map(|(si, d, m)| (*si, *d, m.path.clone(), m.blob.0, m.raw_len)).collect::<Vec<_>>()
            };
            assert_eq!(sig(&got), sig(&exp_expected));
            assert_eq!(got.len(), 7);
            assert!(got.iter().all(|(_, _, m)| paths.contains(&m.path)));

            // Per-repo iterator inspects ONLY that repo's rows: visited == yielded.
            set.work_stats.repo_rows_visited.store(0, Ordering::Relaxed);
            let docs_of_one_repo: Vec<_> = set.visible_in_repo_iter("repo-07").collect();
            let visited = set.work_stats.repo_rows_visited.load(Ordering::Relaxed) as usize;
            assert_eq!(visited, docs_of_one_repo.len());
            assert_eq!(visited, per_repo);
            assert!(visited * 15 < total_live, "repo iteration visited {visited} of {total_live} live docs");

            // Disallowed repo via ACL early-outs without touching key maps.
            let restricted = ShardSet::open_layers(
                std::slice::from_ref(&dir.path().to_path_buf()),
                Visibility {
                    hidden: HashSet::new(),
                    allow: Some(std::sync::Arc::new(|r| r != "repo-07")),
                },
            )
            .unwrap();
            restricted.warm();
            restricted.work_stats.visible_at_probes.store(0, Ordering::Relaxed);
            restricted.work_stats.repo_rows_visited.store(0, Ordering::Relaxed);
            assert!(restricted.visible_at("repo-07", &paths).is_empty());
            assert!(restricted.visible_in_repo("repo-07").is_empty());
            assert_eq!(restricted.work_stats.visible_at_probes.load(Ordering::Relaxed), 0);
            assert_eq!(restricted.work_stats.repo_rows_visited.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn work_counters_for_base_overlay_count_only_target_repo_base_rows() {
        let dir_base = tempfile::tempdir().unwrap();
        let dir_up = tempfile::tempdir().unwrap();
        let repos: Vec<String> = (0..30).map(|r| format!("r{r}")).collect();
        write_repo_shard(dir_base.path(), 1000, &repos, 100, 0);
        write_repo_shard(dir_up.path(), 2000, &repos[..3], 20, 9);
        let base = std::sync::Arc::new(ShardSet::open_dir(dir_base.path()).unwrap());
        let set = ShardSet::open_over(&[dir_up.path().to_path_buf()], base, Visibility::default()).unwrap();
        set.warm();

        set.work_stats.repo_rows_visited.store(0, Ordering::Relaxed);
        let got: Vec<_> = set.visible_in_repo_iter("r17").map(|(si, d, dm)| (si, d, dm.clone())).collect();
        let visited = set.work_stats.repo_rows_visited.load(Ordering::Relaxed) as usize;
        assert_eq!(visited, 100, "only r17's 100 base rows inspected (r17 not in upper)");
        assert_eq!(got.len(), 100);

        // r0 is in upper (20 live rows there) and shadows r0's base rows; base
        // iteration still only inspects r0's 100 base rows, never other repos.
        set.work_stats.repo_rows_visited.store(0, Ordering::Relaxed);
        let r0: Vec<_> = set.visible_in_repo_iter("r0").collect();
        assert_eq!(set.work_stats.repo_rows_visited.load(Ordering::Relaxed), 120);
        assert_eq!(r0.len(), 100, "20 upper docs + 80 unshadowed base docs of r0");

        // visible_at probes exactly paths.len() even when most paths miss
        set.work_stats.visible_at_probes.store(0, Ordering::Relaxed);
        let paths: HashSet<String> = (0..12).map(|i| format!("src/file_{i:04}.rs")).collect();
        let at = set.visible_at("r17", &paths);
        assert_eq!(set.work_stats.visible_at_probes.load(Ordering::Relaxed), 12);
        assert_eq!(at.len(), 12);
    }

    #[test]
    fn readers_never_reap_spill_scratch_dirs_even_when_ancient() {
        use std::time::{Duration, SystemTime};
        let dir = tempfile::tempdir().unwrap();
        write_repo_shard(dir.path(), 1000, &["r".to_string()], 3, 0);
        let ancient = dir.path().join(".cidx-spill-ancienttest");
        fs::create_dir(&ancient).unwrap();
        fs::write(ancient.join("batch-00000000.bin.tmp"), b"partial").unwrap();

        let mut opts = OpenOptions::new();
        opts.read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            opts.custom_flags(0x0200_0000); // FILE_FLAG_BACKUP_SEMANTICS
        }
        let f = opts.open(&ancient).unwrap();
        let old = SystemTime::now() - Duration::from_secs(7200);
        f.set_times(std::fs::FileTimes::new().set_modified(old)).unwrap();
        assert!(is_abandoned(&ancient));

        let base = std::sync::Arc::new(ShardSet::open_dir(dir.path()).unwrap());
        assert_eq!(base.len(), 1, "scratch dirs never counted as shards");
        assert!(ancient.exists(), "open_dir must never delete scratch dirs");
        let layered = ShardSet::open_layers(&[dir.path().to_path_buf()], Visibility::default()).unwrap();
        assert_eq!(layered.len(), 1);
        assert!(ancient.exists(), "open_layers must never delete scratch dirs");
        let over = ShardSet::open_over(&[dir.path().to_path_buf()], base, Visibility::default()).unwrap();
        assert_eq!(over.len(), 2); // upper (1 shard) + base (1 shard)
        assert!(ancient.exists(), "open_over must never delete scratch dirs");
        // Lock-less ancient dir CAN be reclaimed by maintenance cleanup:
        crate::cleanup_stale_spill_dirs(dir.path());
        assert!(!ancient.exists(), "maintenance cleanup reaps lock-less ancient dir");
    }

    #[test]
    fn per_repo_apis_never_build_keys_path_hashmaps_but_locate_still_exact() {
        let base_dir = tempfile::tempdir().unwrap();
        let up_dir = tempfile::tempdir().unwrap();
        let repos: Vec<String> = (0..20).map(|r| format!("repo-{r:02}")).collect();
        write_repo_shard(base_dir.path(), 1000, &repos, 40, 1);
        write_repo_shard(up_dir.path(), 2000, &repos[..5], 10, 2);
        let base = std::sync::Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
        let mut over = ShardSet::open_over(&[up_dir.path().to_path_buf()], base.clone(), Visibility::default()).unwrap();

        assert!(over.keys.get().is_none() && over.repo_rows.get().is_none());
        assert!(base.keys.get().is_none());

        // Per-repo iteration, owned per-repo lookup, visible_repos, and Over
        // (shadow/ACL/totals/is_live on base docs) must all avoid Keys.
        for r in &repos[..8] {
            let docs = over.visible_in_repo(r);
            assert!(!docs.is_empty());
            assert_eq!(over.visible_in_repo_iter(r).count(), docs.len());
        }
        assert!(over.visible_repos().len() >= 20);
        let _ = over.visible_totals();
        let _ = over.is_live(over.shards().len(), 0);

        assert!(over.keys.get().is_none(), "per-repo/Over paths must not initialize Keys on top");
        assert!(base.keys.get().is_none(), "per-repo/Over paths must not initialize Keys on base");
        assert!(over.repo_rows.get().is_some() && base.repo_rows.get().is_some());

        // Plain open_dir same check
        let plain = ShardSet::open_dir(base_dir.path()).unwrap();
        let _ = plain.visible_repos();
        let _ = plain.visible_in_repo("repo-01");
        assert!(plain.keys.get().is_none(), "plain per-repo calls must not build Keys");
        assert!(plain.repo_rows.get().is_some());

        // locate/visible_at still build Keys lazily and return exact results
        let before_at = plain.visible_in_repo("repo-01");
        assert!(plain.keys.get().is_none());
        let (si, d) = plain.locate("repo-01", "src/file_0005.rs").unwrap();
        assert!(plain.keys.get().is_some(), "locate builds Keys as before");
        let mut one_path = HashSet::new();
        one_path.insert("src/file_0005.rs".to_string());
        let at = plain.visible_at("repo-01", &one_path);
        assert_eq!(at.len(), 1);
        assert_eq!((at[0].0, at[0].1), (si, d));
        assert!(before_at.iter().any(|(s, dd, m)| (*s, *dd, m.blob.0) == (si, d, at[0].2.blob.0)));

        // Invalidation on mutation resets both caches
        over.invalidate();
        assert!(over.keys.get().is_none() && over.repo_rows.get().is_none());
    }
}
