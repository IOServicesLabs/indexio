//! `ShardWriter` peak heap is bounded by the spill budget, not the corpus:
//! measured with a counting allocator in its own test binary (one test fn
//! so nothing else allocates concurrently while it measures).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use indexio_core::grams::{extract, CommonGrams};
use indexio_index::ShardWriter;
use indexio_types::{BlobId, DocMeta, ExtractedArtifact, GraphNode, Lang, SymbolKind, SymbolRec};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(n: usize) {
    let now = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = System.realloc(p, l, new);
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            grew(new);
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn peak_heap_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    let out = f();
    (out, PEAK.load(Relaxed).saturating_sub(base))
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn make_inputs(docs: usize, doc_len: usize, seed: u64) -> Vec<(DocMeta, Vec<u8>, ExtractedArtifact)> {
    let mut rng = Lcg(seed);
    let words = [
        "alpha", "beta", "Gamma", "DELTA", "epsilon", "Zeta", "pub fn", "return", "struct",
        "impl", "Result", "HashMap", "Vec", "usize", "spawn", "async", "await",
    ];
    let mut out = Vec::with_capacity(docs);
    for i in 0..docs {
        let mut s = String::with_capacity(doc_len + 64);
        while s.len() < doc_len {
            s.push_str(words[(rng.next() as usize) % words.len()]);
            s.push(if rng.next() % 9 == 0 { '\n' } else { ' ' });
        }
        s.push_str(&format!(" unique_{} ", rng.next()));
        let content = s.into_bytes();
        let art = ExtractedArtifact {
            ngrams: extract(&content, &CommonGrams::empty()),
            symbols: (0..8)
                .map(|k| SymbolRec {
                    name: format!("fn_{}", (rng.next() % 100) as u32),
                    kind: SymbolKind::Fn,
                    line: k as u32 + 1,
                    col: 0,
                    scope: format!("Mod{}", i % 20),
                })
                .collect(),
            calls: Vec::new(),
            raw_len: content.len() as u32,
            lang: Lang::Rust,
            graph: indexio_types::FileGraph {
                nodes: vec![GraphNode {
                    parent: None,
                    name: format!("n{i}"),
                    qualified_name: format!("n{i}"),
                    kind: SymbolKind::Fn,
                    start_byte: 0,
                    end_byte: 8,
                    start_line: 1,
                    end_line: 1,
                    col: 0,
                    end_col: 8,
                    signature: "fn n()".into(),
                    param_count: 1,
                    flags: 0,
                }],
                ..Default::default()
            },
        };
        let meta = DocMeta {
            blob: BlobId::from_content(&content),
            repo_id: 0,
            path: format!("src/f{i:05}.rs"),
            lang: Lang::Rust,
            raw_len: content.len() as u32,
        };
        out.push((meta, content, art));
    }
    out
}

fn run_writer(
    inputs: &[(DocMeta, Vec<u8>, ExtractedArtifact)],
    threshold: usize,
    threads: usize,
) -> (std::path::PathBuf, tempfile::TempDir, usize) {
    let dir = tempfile::tempdir().unwrap();
    let (path, peak) = peak_heap_of(|| {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(1_700_000_000);
        w.set_spill_threshold_bytes(threshold);
        w.set_spill_threads(threads);
        for (m, c, a) in inputs {
            w.add_doc_with_graph(m, c, a, true).unwrap();
        }
        w.finish(&["repo".to_string()]).unwrap()
    });
    (path, dir, peak)
}

#[test]
fn shard_writer_peak_heap_scales_with_spill_budget_not_corpus() {
    const MB: f64 = (1 << 20) as f64;

    // Scenario A: 4,000 small docs (~16 MiB raw text, much larger gram lists),
    // above the 512-doc dict sample cap so dictionaries are trained too.
    let inputs_a = make_inputs(4000, 4096, 11);
    let raw_a: u64 = inputs_a.iter().map(|(_, c, _)| c.len() as u64).sum();
    let (p_un_a, _dir_un_a, peak_un_a) = run_writer(&inputs_a, usize::MAX, 1);
    let (p_sp_a, _dir_sp_a, peak_sp_a) = run_writer(&inputs_a, 2 << 20, 2);
    // Half corpus spilled: peak must stay roughly flat when corpus halves/doubles.
    let (_p_half, _dir_half, peak_sp_half) = run_writer(&inputs_a[..2000], 2 << 20, 2);

    println!(
        "A small docs: raw {:.2} MiB | unspilled peak {:.2} MiB | spilled peak {:.2} MiB | spilled half-corpus peak {:.2} MiB",
        raw_a as f64 / MB, peak_un_a as f64 / MB, peak_sp_a as f64 / MB, peak_sp_half as f64 / MB
    );
    assert_eq!(
        fs_bytes(&p_un_a),
        fs_bytes(&p_sp_a),
        "spilled and unspilled shard bytes must match on memory workload"
    );
    assert!(
        peak_sp_a < peak_un_a / 3,
        "spilled peak {peak_sp_a} should be < 1/3 of unspilled peak {peak_un_a}"
    );
    assert!(
        peak_sp_a < peak_sp_half + (12 << 20),
        "doubling corpus raised spilled peak from {peak_sp_half} to {peak_sp_a}"
    );

    // Scenario B: large docs (no dict) ~48 MiB raw content — legacy writer held
    // all 48 MiB of raw content plus posting maps simultaneously.
    let inputs_b = make_inputs(80, 600 << 10, 22);
    let raw_b: u64 = inputs_b.iter().map(|(_, c, _)| c.len() as u64).sum();
    let (p_un_b, _dir_un_b, peak_un_b) = run_writer(&inputs_b, usize::MAX, 1);
    let (p_sp_b, _dir_sp_b, peak_sp_b) = run_writer(&inputs_b, 4 << 20, 2);

    println!(
        "B large docs: raw {:.2} MiB | unspilled peak {:.2} MiB | spilled peak {:.2} MiB (ratio {:.1}x lower, {:.1}% of raw)",
        raw_b as f64 / MB, peak_un_b as f64 / MB, peak_sp_b as f64 / MB,
        peak_un_b as f64 / peak_sp_b.max(1) as f64,
        100.0 * peak_sp_b as f64 / raw_b as f64
    );
    assert_eq!(fs_bytes(&p_un_b), fs_bytes(&p_sp_b));
    assert!(
        peak_sp_b < peak_un_b / 3 && (peak_sp_b as u64) < raw_b / 4,
        "spilled peak {peak_sp_b} not bounded vs unspilled {peak_un_b} / raw {raw_b}"
    );
}

fn fs_bytes(p: &std::path::Path) -> [u8; 16] {
    BlobId::from_content(&std::fs::read(p).unwrap()).0
}
