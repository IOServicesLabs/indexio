//! Multi-repo / overlay metadata scaling: `visible_at` per-path key lookups
//! and per-repo live-doc APIs (`visible_in_repo`, `visible_in_repo_iter`,
//! `visible_for_repo`, `visible_repos`) vs full-view filtering across
//! `open_dir`, `open_layers` and `open_over` with ACL/hidden/shadow/tombstones.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use indexio_index::{Shard, ShardSet, ShardWriter, Visibility};
use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

type Doc = (usize, u32, DocMeta);
/// Order- and metadata-sensitive projection (`DocMeta` has no `PartialEq`).
type Sig = Vec<(usize, u32, [u8; 16], u32, String, u16, u32)>;

fn sig(docs: &[Doc]) -> Sig {
    docs.iter()
        .map(|(si, d, m)| (*si, *d, m.blob.0, m.repo_id, m.path.clone(), m.lang.as_u16(), m.raw_len))
        .collect()
}

struct DocSpec {
    repo_idx: usize,
    path: String,
    tag: u64,
}

/// Write one multi-repo shard with a deliberately rotated shard-local repo
/// table so `dm.repo_id` differs from repo pool index.
fn write_shard(
    dir: &Path,
    created: u64,
    pool_repos: &[String],
    local_repo_order: &[usize],
    docs: &[DocSpec],
) -> PathBuf {
    let repos: Vec<String> = local_repo_order.iter().map(|&i| pool_repos[i].clone()).collect();
    let local_id: std::collections::HashMap<usize, u32> = local_repo_order
        .iter()
        .enumerate()
        .map(|(rid, &pool_idx)| (pool_idx, rid as u32))
        .collect();
    let mut w = ShardWriter::new(dir).unwrap();
    w.set_created_unix(created);
    for ds in docs {
        let content = format!("repo={} path={} tag={}\n", pool_repos[ds.repo_idx], ds.path, ds.tag).into_bytes();
        let m = DocMeta {
            blob: BlobId::from_content(&content),
            repo_id: *local_id.get(&ds.repo_idx).unwrap(),
            path: ds.path.clone(),
            lang: Lang::Rust,
            raw_len: content.len() as u32,
        };
        let art = ExtractedArtifact {
            raw_len: content.len() as u32,
            lang: Lang::Rust,
            ..Default::default()
        };
        w.add_doc(&m, &content, &art).unwrap();
    }
    w.finish(&repos).unwrap()
}

fn repo_of(set: &ShardSet, si: usize, dm: &DocMeta) -> String {
    set.shard(si)
        .unwrap()
        .meta()
        .repos
        .get(dm.repo_id as usize)
        .cloned()
        .unwrap_or_default()
}

fn check_set(set: &ShardSet, pool_repos: &[String], global_paths: &HashSet<String>) {
    let all_live = set.visible_docs();
    let repos_in_live: BTreeSet<String> = all_live.iter().map(|(si, _, dm)| repo_of(set, *si, dm)).collect();
    assert_eq!(set.visible_repos(), repos_in_live.iter().cloned().collect::<Vec<_>>(), "visible_repos mismatch");

    let mut repos_to_check: Vec<String> = pool_repos.to_vec();
    repos_to_check.push("repo-that-does-not-exist".to_string());
    if !pool_repos.iter().any(|r| r.is_empty()) {
        repos_to_check.push(String::new());
    }

    for repo in &repos_to_check {
        let exp_repo: Vec<Doc> = all_live
            .iter()
            .filter(|(si, _, dm)| repo_of(set, *si, dm) == repo.as_str())
            .cloned()
            .collect();

        // Per-repo owned and borrowed iteration
        let in_repo = set.visible_in_repo(repo);
        assert_eq!(sig(&in_repo), sig(&exp_repo), "visible_in_repo repo={repo}");
        let iter_docs: Vec<Doc> = set.visible_in_repo_iter(repo).map(|(si, d, dm)| (si, d, dm.clone())).collect();
        assert_eq!(sig(&iter_docs), sig(&exp_repo), "visible_in_repo_iter repo={repo}");
        assert_eq!(sig(&set.visible_for_repo(repo, None)), sig(&exp_repo));
        for (si, d, dm) in &in_repo {
            assert!(set.is_live(*si, *d), "returned doc is live");
            assert_eq!(&repo_of(set, *si, dm), repo);
        }

        let mut path_cases: Vec<HashSet<String>> = vec![
            HashSet::new(),
            global_paths.clone(),
            ["src/lib.rs".to_string(), "README.md".to_string()].into_iter().collect(),
            ["src/hidden_target.rs".to_string(), "src/nonexistent_zzz.rs".to_string()].into_iter().collect(),
        ];
        // Paths belonging exclusively to one different repo -> must yield nothing for `repo`
        let foreign_only: HashSet<String> = (0..pool_repos.len())
            .filter(|&r| pool_repos[r] != *repo)
            .map(|r| format!("src/foreign_only_{r}.rs"))
            .collect();
        path_cases.push(foreign_only);
        // Deterministic sample of paths + random-looking extras
        let mut sample: HashSet<String> = global_paths.iter().step_by(5).take(23).cloned().collect();
        sample.insert("src/foreign_only_0.rs".to_string());
        sample.insert("src/foreign_only_1.rs".to_string());
        sample.insert("src/does_not_exist_12345.rs".to_string());
        path_cases.push(sample);

        for paths in &path_cases {
            let exp_at: Vec<Doc> = exp_repo
                .iter()
                .filter(|(_, _, dm)| paths.contains(&dm.path))
                .cloned()
                .collect();
            let got_at = set.visible_at(repo, paths);
            assert_eq!(sig(&got_at), sig(&exp_at), "visible_at repo={repo} paths_len={} set shards={}", paths.len(), set.len());
            assert_eq!(sig(&set.visible_for_repo(repo, Some(paths))), sig(&exp_at));
            for (si, d, dm) in &got_at {
                assert!(set.is_live(*si, *d));
                assert_eq!(&repo_of(set, *si, dm), repo);
                assert!(paths.contains(&dm.path));
            }
        }
    }
}

struct Fixture {
    _base_dir: tempfile::TempDir,
    _upper_dir: tempfile::TempDir,
    _upper2_dir: tempfile::TempDir,
    base_path: PathBuf,
    upper_path: PathBuf,
    upper2_path: PathBuf,
    pool_repos: Vec<String>,
    global_paths: HashSet<String>,
}

fn make_fixture() -> Fixture {
    let base_dir = tempfile::tempdir().unwrap();
    let upper_dir = tempfile::tempdir().unwrap();
    let upper2_dir = tempfile::tempdir().unwrap();
    let mut pool_repos: Vec<String> = (0..22).map(|r| format!("repo-{r:02}")).collect();
    pool_repos.push("rüst workspace".to_string());

    let mut base_docs = Vec::new();
    let mut global_paths: HashSet<String> = HashSet::new();
    for (r, _) in pool_repos.iter().enumerate() {
        let mut rpaths = vec![
            "src/lib.rs".to_string(),
            "src/main.rs".to_string(),
            "README.md".to_string(),
            "Cargo.toml".to_string(),
            format!("src/foreign_only_{r}.rs"),
            "src/hidden_target.rs".to_string(),
        ];
        for i in 0..10 {
            rpaths.push(format!("src/gen_{i}.rs"));
        }
        for (i, p) in rpaths.iter().enumerate() {
            global_paths.insert(p.clone());
            base_docs.push(DocSpec { repo_idx: r, path: p.clone(), tag: 100 + i as u64 });
        }
    }
    let n_rot: Vec<usize> = (0..pool_repos.len()).rev().collect();
    write_shard(base_dir.path(), 1000, &pool_repos, &n_rot, &base_docs[..base_docs.len() / 2]);
    write_shard(base_dir.path(), 1100, &pool_repos, &(0..pool_repos.len()).collect::<Vec<_>>(), &base_docs[base_docs.len() / 2..]);
    let p3 = write_shard(base_dir.path(), 1200, &pool_repos, &(0..pool_repos.len()).collect::<Vec<_>>(), &[
        DocSpec { repo_idx: 0, path: "src/lib.rs".into(), tag: 999 },
        DocSpec { repo_idx: 1, path: "src/main.rs".into(), tag: 998 },
        DocSpec { repo_idx: 2, path: "src/gen_0.rs".into(), tag: 997 },
        DocSpec { repo_idx: 2, path: "src/gen_1.rs".into(), tag: 996 },
    ]);
    Shard::open(&p3).unwrap().delete_docs(&[2]).unwrap();

    // Upper shards: modify some base paths, add brand-new paths, tombstone an upper doc.
    let mut up_docs = Vec::new();
    for r in 0..8usize {
        up_docs.push(DocSpec { repo_idx: r, path: "src/lib.rs".into(), tag: 500 + r as u64 });
        up_docs.push(DocSpec { repo_idx: r, path: format!("src/upper_only_{r}.rs"), tag: 700 + r as u64 });
        global_paths.insert(format!("src/upper_only_{r}.rs"));
    }
    // A repo NOT in base at all (index 21 beyond base subset? base has all repos; add fresh repo name to pool via shard repos? keep pool)
    let up_order: Vec<usize> = (0..pool_repos.len()).collect();
    write_shard(upper_dir.path(), 2000, &pool_repos, &up_order, &up_docs[..9]);
    let up_p2 = write_shard(upper_dir.path(), 2100, &pool_repos, &up_order, &up_docs[9..]);
    // Tombstone an upper doc so it cannot shadow base (hidden shadow only from live top docs!)
    Shard::open(&up_p2).unwrap().delete_docs(&[0]).unwrap();
    // Second upper layer dir for open_over with multiple upper directories
    let mut u2_docs = Vec::new();
    for r in 2..6usize {
        u2_docs.push(DocSpec { repo_idx: r, path: "README.md".into(), tag: 1500 + r as u64 });
    }
    write_shard(upper2_dir.path(), 3000, &pool_repos, &up_order, &u2_docs);

    Fixture {
        base_path: base_dir.path().to_path_buf(),
        upper_path: upper_dir.path().to_path_buf(),
        upper2_path: upper2_dir.path().to_path_buf(),
        _base_dir: base_dir,
        _upper_dir: upper_dir,
        _upper2_dir: upper2_dir,
        pool_repos,
        global_paths,
    }
}

#[test]
fn equivalent_results_across_open_dir_open_layers_open_over_and_views() {
    let f = make_fixture();
    let mut hidden = HashSet::new();
    hidden.insert(("repo-01".to_string(), "README.md".to_string()));
    hidden.insert(("repo-03".to_string(), "src/gen_2.rs".to_string()));
    hidden.insert(("repo-05".to_string(), "src/hidden_target.rs".to_string()));
    let view1 = Visibility {
        hidden: hidden.clone(),
        allow: Some(Arc::new(|repo: &str| repo != "repo-04" && repo != "repo-09")),
    };
    let mut hidden2 = HashSet::new();
    hidden2.insert(("repo-00".to_string(), "src/lib.rs".to_string()));
    let view2 = Visibility {
        hidden: hidden2,
        allow: Some(Arc::new(|repo: &str| !repo.is_empty() && repo != "repo-02")),
    };

    let base = Arc::new(ShardSet::open_dir(&f.base_path).unwrap());

    let sets = vec![
        ShardSet::open_dir(&f.base_path).unwrap(),
        ShardSet::open_layers(&[f.upper_path.clone(), f.base_path.clone()], Visibility::default()).unwrap(),
        ShardSet::open_layers(&[f.upper_path.clone(), f.base_path.clone()], view1.clone()).unwrap(),
        ShardSet::open_layers(&[f.upper2_path.clone(), f.upper_path.clone(), f.base_path.clone()], view2.clone()).unwrap(),
        ShardSet::open_over(&[f.upper_path.clone()], base.clone(), Visibility::default()).unwrap(),
        ShardSet::open_over(&[f.upper_path.clone()], base.clone(), view1).unwrap(),
        ShardSet::open_over(&[f.upper2_path.clone(), f.upper_path.clone()], base.clone(), view2.clone()).unwrap(),
        ShardSet::open_layers(&[f.upper_path.clone()], view2).unwrap(),
    ];

    for set in &sets {
        // Cross-check visible_docs itself still works and each set is non-trivial
        assert!(!set.visible_docs().is_empty());
        check_set(set, &f.pool_repos, &f.global_paths);
    }

    // open_layers and open_over with equivalent upper/base dirs must agree on scoped APIs.
    let layered = &sets[1];
    let over_base = &sets[4];
    assert_eq!(
        layered.visible_at("repo-00", &f.global_paths).into_iter().map(|(_, _, m)| m.path).collect::<BTreeSet<_>>(),
        over_base.visible_at("repo-00", &f.global_paths).into_iter().map(|(_, _, m)| m.path).collect::<BTreeSet<_>>()
    );
}

#[test]
fn tombstoned_upper_doc_does_not_shadow_base_and_hidden_deletes_apply() {
    // Explicit single-doc checks on visibility mechanics via visible_at.
    let dir = tempfile::tempdir().unwrap();
    let repos = vec!["r".to_string()];
    let base_p = write_shard(dir.path(), 100, &repos, &[0], &[DocSpec { repo_idx: 0, path: "a.rs".into(), tag: 1 }]);
    let _ = base_p;
    let base = Arc::new(ShardSet::open_dir(dir.path()).unwrap());
    assert_eq!(base.locate("r", "a.rs").is_some(), true);

    let up_dir = tempfile::tempdir().unwrap();
    let up_p = write_shard(up_dir.path(), 200, &repos, &[0], &[DocSpec { repo_idx: 0, path: "a.rs".into(), tag: 2 }]);
    Shard::open(&up_p).unwrap().delete_docs(&[0]).unwrap(); // tombstoned in upper -> base survives

    let over = ShardSet::open_over(&[up_dir.path().to_path_buf()], base.clone(), Visibility::default()).unwrap();
    let paths: HashSet<String> = ["a.rs".to_string()].into_iter().collect();
    let got = over.visible_at("r", &paths);
    assert_eq!(got.len(), 1);
    assert!(got[0].0 >= over.shards().len(), "base doc surfaced since upper doc is tombstoned");

    // Non-tombstoned upper shadows base
    let up2_dir = tempfile::tempdir().unwrap();
    write_shard(up2_dir.path(), 300, &repos, &[0], &[DocSpec { repo_idx: 0, path: "a.rs".into(), tag: 3 }]);
    let over2 = ShardSet::open_over(&[up2_dir.path().to_path_buf()], base, Visibility::default()).unwrap();
    let got2 = over2.visible_at("r", &paths);
    assert_eq!(got2.len(), 1);
    assert!(got2[0].0 < over2.shards().len(), "live upper doc shadows base");
    assert!(got2[0].2.path == "a.rs");

    // Hidden delete hides both upper and base
    let mut hidden = HashSet::new();
    hidden.insert(("r".to_string(), "a.rs".to_string()));
    let over3 = ShardSet::open_over(
        &[up2_dir.path().to_path_buf()],
        Arc::new(ShardSet::open_dir(dir.path()).unwrap()),
        Visibility { hidden, allow: None },
    ).unwrap();
    assert!(over3.visible_at("r", &paths).is_empty());
}

#[test]
fn caches_invalidate_on_delete_docs_and_merge() {
    let dir = tempfile::tempdir().unwrap();
    let repos = vec!["r1".to_string(), "r2".to_string()];
    let mut docs = Vec::new();
    for r in 0..2 {
        for i in 0..15 {
            docs.push(DocSpec { repo_idx: r, path: format!("f{i}.rs"), tag: 10 + r as u64 });
        }
    }
    write_shard(dir.path(), 1000, &repos, &[0, 1], &docs[..15]);
    write_shard(dir.path(), 1100, &repos, &[1, 0], &docs[15..]);
    let mut paths = HashSet::new();
    for i in 0..5 { paths.insert(format!("f{i}.rs")); }

    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    // Warm all lazy caches
    set.warm();
    assert!(!set.visible_at("r1", &paths).is_empty());
    assert!(!set.visible_in_repo("r1").is_empty());

    // Tombstone 2 docs of r1 via ShardSet::delete_docs
    let victims: Vec<u32> = (0..set.shards()[0].doc_count() as u32)
        .filter(|d| set.shards()[0].doc(*d).unwrap().repo_id == set.shards()[0].meta().repos.iter().position(|r| r == "r1").unwrap() as u32)
        .take(2)
        .collect();
    set.delete_docs(0, &victims).unwrap();
    let live = set.visible_docs();
    let exp: Vec<Doc> = live.iter().filter(|(si, _, m)| repo_of(&set, *si, m) == "r1" && paths.contains(&m.path)).cloned().collect();
    assert_eq!(sig(&set.visible_at("r1", &paths)), sig(&exp));
    let exp_repo: Vec<Doc> = live.iter().filter(|(si, _, m)| repo_of(&set, *si, m) == "r1").cloned().collect();
    assert_eq!(sig(&set.visible_in_repo("r1")), sig(&exp_repo));

    // Compact (non-layered set) and re-verify after merge invalidation
    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    let live2 = set.visible_docs();
    let exp2: Vec<Doc> = live2.iter().filter(|(si, _, m)| repo_of(&set, *si, m) == "r1" && paths.contains(&m.path)).cloned().collect();
    assert_eq!(sig(&set.visible_at("r1", &paths)), sig(&exp2));
    let exp_repo2: Vec<Doc> = live2.iter().filter(|(si, _, m)| repo_of(&set, *si, m) == "r1").cloned().collect();
    assert_eq!(sig(&set.visible_in_repo("r1")), sig(&exp_repo2));
}

#[test]
fn benchmark_scoped_and_per_repo_lookups_beat_full_view_scans() {
    let base_dir = tempfile::tempdir().unwrap();
    let up_dir = tempfile::tempdir().unwrap();
    let repos: Vec<String> = (0..60).map(|r| format!("repo-{r:03}")).collect();
    // 30,000 base docs across 3 shards (disjoint paths per shard except some overlaps)
    for s in 0..3usize {
        let mut docs = Vec::new();
        for r in 0..60usize {
            for i in 0..170usize {
                docs.push(DocSpec { repo_idx: r, path: format!("src/s{s}_f{i}.rs"), tag: s as u64 });
            }
        }
        write_shard(base_dir.path(), 1000 + s as u64, &repos, &(0..60).collect::<Vec<_>>(), &docs);
    }
    // Upper overlay with 3,000 docs over subset of repos
    let mut up_docs = Vec::new();
    for r in 0..30usize {
        for i in 0..100usize {
            up_docs.push(DocSpec { repo_idx: r, path: format!("src/s0_f{i}.rs"), tag: 99 });
        }
    }
    write_shard(up_dir.path(), 5000, &repos, &(0..60).collect::<Vec<_>>(), &up_docs);

    let base = Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
    let over = ShardSet::open_over(&[up_dir.path().to_path_buf()], base, Visibility::default()).unwrap();
    over.warm();

    let mut paths = HashSet::new();
    for i in 0..8 {
        paths.insert(format!("src/s0_f{i}.rs"));
    }
    let repo = "repo-007";
    let full_total = over.visible_docs().len();
    assert!(full_total > 20_000);

    // Measure full-view filter passes (old approach equivalent) vs scoped lookups.
    let full_iters = 15;
    let t0 = Instant::now();
    let mut sink = 0usize;
    for _ in 0..full_iters {
        let hits: Vec<_> = over
            .visible_docs()
            .into_iter()
            .filter(|(si, _, dm)| paths.contains(&dm.path) && repo_of(&over, *si, dm) == repo)
            .collect();
        sink += hits.len();
    }
    let full_elapsed = t0.elapsed();

    let scoped_iters = 3000;
    let t1 = Instant::now();
    for _ in 0..scoped_iters {
        let hits = over.visible_at(repo, &paths);
        sink += hits.len();
    }
    let scoped_elapsed = t1.elapsed();

    // Per-repo owned lookup vs full-view filter by repo
    let repo_iters = 400;
    let t2 = Instant::now();
    for _ in 0..repo_iters {
        let docs = over.visible_in_repo(repo);
        sink += docs.len();
    }
    let in_repo_elapsed = t2.elapsed();
    let full_repo_iters = 20;
    let t3 = Instant::now();
    for _ in 0..full_repo_iters {
        let docs: Vec<_> = over.visible_docs().into_iter().filter(|(si, _, dm)| repo_of(&over, *si, dm) == repo).collect();
        sink += docs.len();
    }
    let full_repo_elapsed = t3.elapsed();

    assert!(sink > 0);
    let avg_full_at = full_elapsed.as_secs_f64() / full_iters as f64;
    let avg_scoped_at = scoped_elapsed.as_secs_f64() / scoped_iters as f64;
    let avg_full_repo = full_repo_elapsed.as_secs_f64() / full_repo_iters as f64;
    let avg_in_repo = in_repo_elapsed.as_secs_f64() / repo_iters as f64;
    eprintln!(
        "REPO_SCALING live_docs={full_total} avg_full_at={avg_full_at:.6}s avg_scoped_at={avg_scoped_at:.6}s ratio_at={:.0}x avg_full_repo={avg_full_repo:.6}s avg_in_repo={avg_in_repo:.6}s ratio_repo={:.1}x",
        avg_full_at / avg_scoped_at.max(1e-9),
        avg_full_repo / avg_in_repo.max(1e-9),
    );

    // Generous non-flaky per-operation speedups (>50x expected for at, >3x for in_repo).
    assert!(avg_scoped_at * 10.0 < avg_full_at, "scoped_at {avg_scoped_at:?} vs full_at {avg_full_at:?}");
    assert!(avg_in_repo * 3.0 < avg_full_repo, "in_repo {avg_in_repo:?} vs full_repo {avg_full_repo:?}");
}
