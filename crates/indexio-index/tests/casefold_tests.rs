//! Casefold trigram plane (CASEFOLD_NGRAM_FST=19 / CASEFOLD_NGRAM_POST=20):
//! exact folded-gram semantics, ASCII-case recall vs legacy case-variant
//! union, non-ASCII bytes unchanged, live filtering, overlays, mixed old/new
//! shards, opt-out switch, corruption, merge parity, overhead measurement.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use indexio_core::grams::{extract, grams_of, CommonGrams};
use indexio_core::verify::find_literal;
use indexio_index::{kind, Shard, ShardSet, ShardWriter, Visibility};
use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

fn make_doc(repo_id: u32, path: &str, content: &[u8]) -> (DocMeta, ExtractedArtifact) {
    let mut art = ExtractedArtifact {
        ngrams: extract(content, &CommonGrams::empty()),
        symbols: Vec::new(),
        calls: Vec::new(),
        raw_len: content.len() as u32,
        lang: Lang::Rust,
        graph: Default::default(),
    };
    art.raw_len = content.len() as u32;
    let meta = DocMeta {
        blob: BlobId::from_content(content),
        repo_id,
        path: path.to_string(),
        lang: Lang::Rust,
        raw_len: content.len() as u32,
    };
    (meta, art)
}

/// Query's `case_variants`: every ASCII case spelling of `gram`.
fn case_variants(gram: &[u8]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![Vec::with_capacity(gram.len())];
    for &b in gram {
        if b.is_ascii_alphabetic() {
            let mut next = Vec::with_capacity(out.len() * 2);
            for v in &out {
                let mut lo = v.clone();
                lo.push(b.to_ascii_lowercase());
                next.push(lo);
                let mut up = v.clone();
                up.push(b.to_ascii_uppercase());
                next.push(up);
            }
            out = next;
        } else {
            for v in &mut out {
                v.push(b);
            }
        }
    }
    out
}

fn legacy_ci_posting_doc_ids(set: &ShardSet, folded_gram: &[u8]) -> BTreeSet<(usize, u32)> {
    let mut out = BTreeSet::new();
    for v in case_variants(folded_gram) {
        out.extend(set.posting_doc_ids(&v));
    }
    out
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
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn sample_contents() -> Vec<Vec<u8>> {
    let words = [
        "HelloWorld", "fooBar", "FOOBAR", "foobar", "Quux123", "fn main", "pub struct",
        "Größe", "Straße", "CAFÉ", "ÄÖÜ", "äöü", "中文标识符", "кириллица", "ASCII",
        "TestCase", "test_case", "IMPL", "Impl", "self::", "crate::", "hash_map", "HashMap",
        "Deserialize", "Serialize", "tokio::spawn", "async fn", "return Ok(())",
    ];
    let mut rng = Lcg(0xC0FFEE);
    let mut out = Vec::new();
    for d in 0..80usize {
        let mut s = String::new();
        let n = 10 + rng.below(80);
        for i in 0..n {
            s.push_str(words[rng.below(words.len())]);
            s.push(if i % 7 == 0 { '\n' } else { ' ' });
            if rng.below(10) == 0 {
                s.push_str(words[rng.below(words.len())].to_ascii_uppercase().as_str());
            }
        }
        // inject a couple of raw non-UTF8 bytes into half the docs
        let mut bytes = s.into_bytes();
        if d % 2 == 0 {
            bytes.extend_from_slice(&[0xff, b'H', 0x80, b'A', 0xc3, b'Z']);
        }
        out.push(bytes);
    }
    out.push(Vec::new());
    out.push(b"ab".to_vec());
    out.push(b"A".to_vec());
    out
}

fn dir_entries(path: &Path) -> Vec<(u32, u64)> {
    let data = fs::read(path).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (0..sc)
        .map(|i| {
            let e = 64 + i * 24;
            (
                u32::from_le_bytes(data[e..e + 4].try_into().unwrap()),
                u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()),
            )
        })
        .collect()
}

fn read_sections(path: &Path) -> (u64, u64, u32, Vec<(u32, Vec<u8>)>) {
    let data = fs::read(path).unwrap();
    let sc = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let dc = u64::from_le_bytes(data[16..24].try_into().unwrap());
    let created = u64::from_le_bytes(data[24..32].try_into().unwrap());
    let flags = u32::from_le_bytes(data[32..36].try_into().unwrap());
    let mut out = Vec::new();
    for i in 0..sc {
        let e = 64 + i * 24;
        let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
        let off = u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize;
        out.push((k, data[off..off + len].to_vec()));
    }
    (dc, created, flags, out)
}

fn write_sections(path: &Path, dc: u64, created: u64, flags: u32, sections: &[(u32, Vec<u8>)]) {
    let mut out = vec![0u8; 64];
    out[0..8].copy_from_slice(b"CIDXSHD1");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&dc.to_le_bytes());
    out[24..32].copy_from_slice(&created.to_le_bytes());
    out[32..36].copy_from_slice(&flags.to_le_bytes());
    let mut off = (64 + sections.len() * 24) as u64;
    for (k, body) in sections {
        off = (off + 7) & !7;
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        off += body.len() as u64;
    }
    for (_, body) in sections {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    fs::write(path, out).unwrap();
}

fn strip_to_sections(src: &Path, out_path: &Path, keep: impl Fn(u32) -> bool, drop_meta_field: Option<&str>) {
    let (dc, created, flags, secs) = read_sections(src);
    let secs: Vec<(u32, Vec<u8>)> = secs
        .into_iter()
        .filter(|(k, _)| keep(*k))
        .map(|(k, mut body)| {
            if let Some(field) = drop_meta_field.filter(|_| k == kind::META) {
                let mut v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                v.as_object_mut().unwrap().remove(field);
                body = serde_json::to_vec(&v).unwrap();
            }
            (k, body)
        })
        .collect();
    write_sections(out_path, dc, created, flags, &secs);
}

fn build_shard(dir: &Path, casefold: bool, created: u64, contents: &[Vec<u8>], supersede_every: usize) -> std::path::PathBuf {
    let mut w = ShardWriter::new(dir).unwrap();
    w.set_casefold_index(casefold);
    w.set_created_unix(created);
    for (i, content) in contents.iter().enumerate() {
        let path = if supersede_every > 0 && i % supersede_every == 0 {
            "src/dup.rs".to_string()
        } else {
            format!("src/f{i}.rs")
        };
        let (m, a) = make_doc(0, &path, content);
        w.add_doc(&m, content, &a).unwrap();
    }
    w.finish(&["r".to_string()]).unwrap()
}

fn intersect_ids(lists: &[Vec<(usize, u32)>]) -> BTreeSet<(usize, u32)> {
    if lists.is_empty() {
        return BTreeSet::new();
    }
    let mut acc: BTreeSet<(usize, u32)> = lists[0].iter().copied().collect();
    for l in &lists[1..] {
        let s: BTreeSet<(usize, u32)> = l.iter().copied().collect();
        acc.retain(|x| s.contains(x));
    }
    acc
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn default_is_opt_out_and_explicit_on_switch_forces_plane_and_layout() {
    let dir = tempfile::tempdir().unwrap();
    if std::env::var(indexio_index::CASEFOLD_INDEX_ENV).is_err() {
        let w = ShardWriter::new(dir.path()).unwrap();
        assert!(!w.casefold_index_enabled(), "casefold plane defaults to disabled (opt-in)");
    }
    // Unset-default ShardWriter (no set_casefold_index call) writes disabled plane.
    let default_path = {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        for (i, c) in sample_contents().iter().take(3).enumerate() {
            let (m, a) = make_doc(0, &format!("src/d{i}.rs"), c);
            w.add_doc(&m, c, &a).unwrap();
        }
        w.finish(&["r".into()]).unwrap()
    };
    {
        let s = Shard::open(&default_path).unwrap();
        assert!(!s.meta().casefold_complete && !s.has_casefold_index());
        assert!(s.casefold_posting_doc_ids(b"foo").is_empty());
        assert_eq!(s.casefold_posting_bytes(b"foo"), 0);
    }
    fs::remove_file(&default_path).unwrap();

    // Explicit set_casefold_index(true) on a default writer forces plane on.
    {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_casefold_index(true);
        assert!(w.casefold_index_enabled());
        let (m, a) = make_doc(0, "src/forced.rs", b"ForceCasefold OnPlane\n");
        w.add_doc(&m, b"ForceCasefold OnPlane\n", &a).unwrap();
        let p = w.finish(&["r".into()]).unwrap();
        let s = Shard::open(&p).unwrap();
        assert!(s.has_casefold_index() && s.meta().casefold_complete);
        assert!(!s.casefold_posting_doc_ids(b"for").is_empty());
        fs::remove_file(&p).unwrap();
    }

    let p = build_shard(dir.path(), false, 1000, &sample_contents(), 0);
    let entries = dir_entries(&p);
    let kinds: Vec<u32> = entries.iter().map(|e| e.0).collect();
    assert!(kinds.contains(&kind::CASEFOLD_NGRAM_FST));
    assert!(kinds.contains(&kind::CASEFOLD_NGRAM_POST));
    assert_eq!(kind::CASEFOLD_NGRAM_FST, 19);
    assert_eq!(kind::CASEFOLD_NGRAM_POST, 20);
    assert_eq!(kind::COUNT, 27);

    let s = Shard::open(&p).unwrap();
    assert!(!s.meta().casefold_complete);
    assert!(!s.has_casefold_index());
    assert_eq!(s.casefold_posting_bytes(b"foo"), 0);
    assert!(s.casefold_postings(b"foo").is_none());
    assert!(s.casefold_posting_doc_ids(b"foo").is_empty());
    assert!(s.casefold_posting_docs(b"foo").is_empty());

    let set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(!set.casefold_index_complete());
    assert!(!set.has_casefold_index());
    assert!(set.casefold_posting_doc_ids_complete(b"foo").is_none());
    assert!(set.casefold_posting_docs_complete(b"foo").is_none());
}

#[test]
fn folded_postings_exactly_equal_case_variant_union_and_randomized_recall() {
    let dir = tempfile::tempdir().unwrap();
    let contents = sample_contents();
    let p = build_shard(dir.path(), true, 1000, &contents, 0);
    let shard = Shard::open(&p).unwrap();
    assert!(shard.has_casefold_index());
    assert!(shard.meta().casefold_complete);
    let set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.casefold_index_complete());

    // 1) Exhaustive gram-level equality: for a large sample of folded grams,
    //    folded postings == union of case-variant postings on original NGRAM.
    let mut keys: BTreeSet<Vec<u8>> = BTreeSet::new();
    for content in &contents {
        for g in extract(content, &CommonGrams::empty()) {
            keys.insert(g.into_iter().map(|b| b.to_ascii_lowercase()).collect());
        }
    }
    let key_list: Vec<Vec<u8>> = keys.into_iter().collect();
    let mut rng = Lcg(99);
    let mut sample: Vec<Vec<u8>> = key_list.clone();
    // add random 3-byte keys (ASCII, mixed case, non-ASCII bytes)
    for _ in 0..2000 {
        let k: Vec<u8> = (0..3).map(|_| rng.below(256) as u8).collect();
        sample.push(k.iter().map(u8::to_ascii_lowercase).collect());
        // all-uppercase ASCII gram (only lowercase of it is a folded key)
        let up: Vec<u8> = (0..3).map(|_| b'A' + rng.below(26) as u8).collect();
        sample.push(up.iter().map(u8::to_ascii_lowercase).collect());
    }
    for g in &sample {
        assert!(g.iter().all(|b| !b.is_ascii_uppercase()), "test keys must be folded");
        let cf_docs: BTreeSet<(usize, u32)> = set.casefold_posting_doc_ids(g).into_iter().collect();
        let cf_raw_shard: BTreeSet<u32> = shard.casefold_posting_doc_ids(g).into_iter().collect();
        assert_eq!(cf_docs.len(), shard.casefold_posting_doc_ids(g).len(), "unique docids per folded key");
        let legacy_docs = legacy_ci_posting_doc_ids(&set, g);
        assert_eq!(cf_docs, legacy_docs, "folded plane vs case-variant union for {g:?}");
        // Raw shard docids match raw case-variant union on the single shard.
        let mut raw_variants = BTreeSet::new();
        for v in case_variants(g) {
            if let Some(mut c) = shard.postings(&v) {
                while let Some(d) = c.next_docid() {
                    raw_variants.insert(d);
                }
            }
        }
        assert_eq!(cf_raw_shard, raw_variants, "raw shard folded postings {g:?}");
        assert_eq!(set.casefold_postings(g).len() > 0, !raw_variants.is_empty());
        if raw_variants.is_empty() {
            assert_eq!(set.casefold_posting_bytes(g), 0);
        } else {
            assert_eq!(set.casefold_posting_bytes(g), shard.casefold_posting_bytes(g));
        }
        // *_complete variants return Some when complete
        assert_eq!(
            set.casefold_posting_doc_ids_complete(g).unwrap().into_iter().collect::<BTreeSet<_>>(),
            cf_docs
        );
    }

    // 2) Randomized needle-level recall vs case-insensitive verifier ground truth.
    // Preload live contents once so brute-force ground truth is a memory scan.
    let live_bodies: Vec<(usize, u32, Vec<u8>)> = set
        .visible_docs()
        .into_iter()
        .map(|(si, d, _)| (si, d, set.content(si, d).unwrap()))
        .collect();
    let needle_words = ["Hello", "helloworld", "FOOBAR", "foobar", "foo", "BAR", "Größe", "größe", "Ä", "ä", "CAFÉ", "中文", "Z", "ab", "tokio", "IMPL", "XyZq"];
    let mut tested_needles = 0usize;
    for w in &needle_words {
        let n = w.as_bytes();
        let folded_list = grams_of(&n.to_ascii_lowercase(), &CommonGrams::empty());
        if folded_list.is_empty() {
            let truth: BTreeSet<(usize, u32)> = live_bodies.iter()
                .filter(|(_, _, body)| !find_literal(body, n, true, 1).is_empty())
                .map(|(si, d, _)| (*si, *d))
                .collect();
            assert!(truth.len() <= set.visible_docs().len());
            continue;
        }
        let truth: BTreeSet<(usize, u32)> = live_bodies.iter()
            .filter(|(_, _, body)| !find_literal(body, n, true, 1).is_empty())
            .map(|(si, d, _)| (*si, *d))
            .collect();
        // Folded candidate set (all grams intersected)
        let lists: Vec<Vec<(usize, u32)>> = folded_list.iter().map(|g| set.casefold_posting_doc_ids(g)).collect();
        let cand = intersect_ids(&lists);
        // Legacy case-variant candidate set using original needle grams
        let orig_grams = grams_of(n, &CommonGrams::empty());
        let mut legacy_lists: Vec<BTreeSet<(usize, u32)>> = Vec::new();
        for og in &orig_grams {
            let mut vset = BTreeSet::new();
            for var in case_variants(og) {
                vset.extend(set.posting_doc_ids(&var));
            }
            legacy_lists.push(vset);
        }
        let mut legacy_cand: BTreeSet<(usize, u32)> = legacy_lists[0].clone();
        for l in &legacy_lists[1..] {
            legacy_cand.retain(|x| l.contains(x));
        }
        assert!(truth.is_subset(&cand), "folded recall must be 100% for needle {n:?}");
        assert_eq!(cand, legacy_cand, "folded candidates == legacy case-variant candidates for {n:?}");
        tested_needles += 1;
    }

    // Extra randomized ASCII needles generated from corpus substrings with random case.
    let mut random_hits_checked = 0usize;
    for _ in 0..1500 {
        let src = &contents[rng.below(contents.len())];
        if src.len() < 3 {
            continue;
        }
        let start = rng.below(src.len() - 2);
        let len = (3 + rng.below(12)).min(src.len() - start);
        let mut needle = src[start..start + len].to_vec();
        for b in &mut needle {
            if b.is_ascii_alphabetic() && rng.below(2) == 0 {
                *b = if b.is_ascii_lowercase() { b.to_ascii_uppercase() } else { b.to_ascii_lowercase() };
            }
        }
        if needle.len() < 3 {
            continue;
        }
        let folded_list = grams_of(&needle.to_ascii_lowercase(), &CommonGrams::empty());
        let lists: Vec<Vec<(usize, u32)>> = folded_list.iter().map(|g| set.casefold_posting_doc_ids(g)).collect();
        let cand = intersect_ids(&lists);
        let truth: BTreeSet<(usize, u32)> = live_bodies.iter()
            .filter(|(_, _, body)| !find_literal(body, &needle, true, 1).is_empty())
            .map(|(si, d, _)| (*si, *d))
            .collect();
        assert!(truth.is_subset(&cand), "random needle {:?} lost {} docs", needle, truth.difference(&cand).count());
        random_hits_checked += 1;
    }
    assert!(tested_needles > 10 && random_hits_checked > 1000);
}

#[test]
fn non_ascii_bytes_unchanged_and_match_eq_ignore_ascii_case() {
    let dir = tempfile::tempdir().unwrap();
    let docs = vec![
        b"CAF\xc3\x84TER".to_vec(),       // CAF + Ä + TER
        b"caf\xc3\x84ter".to_vec(),       // caf + Ä + ter -> ASCII fold matches row 0
        b"CAF\xc3\xa4TER".to_vec(),       // CAF + ä (UTF-8 a4) + TER -> ASCII fold does NOT fold ä
        b"Gr\xc3\xb6\xc3\x9fe".to_vec(),  // Größe
        b"gr\xc3\xb6\xc3\x9fe".to_vec(),  // größe
        vec![0xff, b'Q', 0xfe, b'Z', b'Z', 0x80],
        vec![0xff, b'q', 0xfe, b'z', b'z', 0x80],
    ];
    let mut w = ShardWriter::new(dir.path()).unwrap();
    w.set_casefold_index(true);
    for (i, c) in docs.iter().enumerate() {
        let (m, a) = make_doc(0, &format!("d{i}.bin"), c);
        w.add_doc(&m, c, &a).unwrap();
    }
    w.finish(&["r".into()]).unwrap();
    let set = ShardSet::open_dir(dir.path()).unwrap();

    // Non-ASCII bytes unchanged in folded keys.
    let fold_key = |g: &[u8]| -> Vec<u8> { g.iter().map(u8::to_ascii_lowercase).collect() };
    for g in extract(&[0xc3, 0x84, b'Q', 0xff], &CommonGrams::empty()) {
        let fk = fold_key(&g);
        assert_eq!(fk.len(), g.len());
        for (orig, f) in g.iter().zip(fk.iter()) {
            if *orig >= 0x80 {
                assert_eq!(orig, f, "non-ASCII byte must be unchanged");
            }
        }
    }

    for i in 0..docs.len() {
        for j in 0..docs.len() {
            // pair of docs that differ ONLY by ASCII case must share folded postings for all shared grams
            let pair_equiv = (i, j) == (0, 1) || (i, j) == (1, 0) || (i, j) == (3, 4) || (i, j) == (4, 3)
                || (i, j) == (5, 6) || (i, j) == (6, 5);
            if pair_equiv {
                for g in extract(&docs[i].to_ascii_lowercase(), &CommonGrams::empty()) {
                    let hits: BTreeSet<u32> = set.casefold_posting_doc_ids(&g).into_iter().map(|(_, d)| d).collect();
                    assert!(hits.contains(&(i as u32)) && hits.contains(&(j as u32)), "pair ({i},{j}) gram {g:?} -> {hits:?}");
                }
            }
        }
    }

    // Needle with non-ASCII: folded plane grams match `grams_of(lower)` and recall holds under find_literal.
    let needles: Vec<&[u8]> = vec![b"CAF\xc3\x84", b"caf\xc3\x84ter", b"gr\xc3\xb6\xc3\x9f", b"\xffQ\xfe", b"\xffq\xfe", b"\x84ter"];
    for n in needles {
        let lower = n.to_ascii_lowercase();
        // grams_of(lower, empty) equals folded grams of extract(lower) — check key mapping directly too
        let g_q = grams_of(&lower, &CommonGrams::empty());
        let g_extract_folded: BTreeSet<Vec<u8>> = extract(&lower, &CommonGrams::empty())
            .into_iter()
            .map(|g| fold_key(&g))
            .collect();
        assert_eq!(g_q.iter().cloned().collect::<BTreeSet<_>>(), g_extract_folded);
        if g_q.is_empty() {
            continue;
        }
        let lists: Vec<Vec<(usize, u32)>> = g_q.iter().map(|g| set.casefold_posting_doc_ids(g)).collect();
        let cand = intersect_ids(&lists);
        let truth: BTreeSet<(usize, u32)> = (0..docs.len() as u32)
            .filter(|&d| !find_literal(&docs[d as usize], n, true, 1).is_empty())
            .map(|d| (0usize, d))
            .collect();
        assert!(truth.is_subset(&cand), "needle {n:?} truth {truth:?} cand {cand:?}");
    }
    // Explicit non-ASCII distinction: 'Ä' grams must NOT match 'ä' doc alone.
    let cafa_lower = grams_of(b"caf\xc3\x84ter", &CommonGrams::empty());
    let cand_cafa = intersect_ids(&cafa_lower.iter().map(|g| set.casefold_posting_doc_ids(g)).collect::<Vec<_>>());
    assert_eq!(cand_cafa, [(0u32), (1u32)].into_iter().map(|d| (0usize, d)).collect());
}


#[test]
fn live_filtering_tombstones_supersession_acl_and_overlays() {
    let dir = tempfile::tempdir().unwrap();
    let c_old = b"OldUpperToken helloWorld sharedGram\n".to_vec();
    let c_keep = b"KeepToken otherWord uniqueKeep\n".to_vec();
    build_shard(dir.path(), true, 1_700_000_000, &[c_old.clone(), c_keep.clone()], 0);
    {
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_casefold_index(true);
        w.set_created_unix(1_700_000_100);
        let c_new = b"NewUpperToken helloWorld freshGram\n".to_vec();
        let (m, a) = make_doc(0, "src/f0.rs", &c_new);
        w.add_doc(&m, &c_new, &a).unwrap();
        let (mk, ak) = make_doc(0, "src/hidden_path.rs", b"hiddenDupToken keepgram\n");
        w.add_doc(&mk, b"hiddenDupToken keepgram\n", &ak).unwrap();
        w.finish(&["r".into()]).unwrap();
    }
    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.casefold_index_complete());
    let fold = |s: &str| s.as_bytes().to_ascii_lowercase();

    // Superseded src/f0.rs from old shard: "old" trigram absent from live lookup,
    // still present in raw Shard-level casefold postings.
    let old_unique = fold("old");
    assert!(set.casefold_posting_doc_ids(&old_unique).is_empty());
    assert_eq!(set.casefold_posting_doc_ids_complete(&old_unique), Some(Vec::new()));
    assert!(!shard_raw_casefold_hits(&set, &old_unique).is_empty());

    // Tombstone through ShardSet invalidates caches and persists on reopen.
    let keep_g = fold("uni");
    let before = set.casefold_posting_doc_ids(&keep_g);
    assert_eq!(before.len(), 1);
    assert_eq!(set.casefold_posting_docs(&keep_g).len(), 1);
    assert_eq!(set.casefold_posting_docs_complete(&keep_g).unwrap().len(), 1);
    let (si, d) = before[0];
    set.delete_docs(si, &[d]).unwrap();
    assert!(set.casefold_posting_doc_ids(&keep_g).is_empty());
    assert!(set.casefold_posting_docs(&keep_g).is_empty());
    assert!(set.casefold_posting_doc_ids_complete(&keep_g).unwrap().is_empty());
    drop(set);
    let set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.casefold_posting_doc_ids(&keep_g).is_empty());

    // Visibility hidden + ACL repo check: look up live docs only.
    let mut hidden = HashSet::new();
    hidden.insert(("r".to_string(), "src/hidden_path.rs".to_string()));
    let view = Visibility {
        hidden: hidden.clone(),
        allow: Some(Arc::new(|repo: &str| repo == "r")),
    };
    let vis_set = ShardSet::open_layers(&[dir.path().to_path_buf()], view).unwrap();
    assert!(vis_set.casefold_index_complete());
    assert!(vis_set.casefold_posting_doc_ids(&fold("hid")).is_empty());
    assert!(vis_set.casefold_posting_doc_ids(&fold("hid")).iter().all(|(si, d)| {
        let dm = vis_set.doc(*si, *d).unwrap();
        !hidden.contains(&(dm.repo_id.to_string(), dm.path.clone()))
    }));

    // Base + upper overlay: base global shard indices and shadowing honoured.
    let base_dir = tempfile::tempdir().unwrap();
    let upper_dir = tempfile::tempdir().unwrap();
    let mut wb = ShardWriter::new(base_dir.path()).unwrap();
    wb.set_casefold_index(true);
    wb.set_created_unix(1_700_000_000);
    let (mb, ab) = make_doc(0, "src/base_only.rs", b"BaseCasefoldMarker xyz\n");
    wb.add_doc(&mb, b"BaseCasefoldMarker xyz\n", &ab).unwrap();
    let (mb2, ab2) = make_doc(0, "src/shadowed.rs", b"ShadowedBaseToken\n");
    wb.add_doc(&mb2, b"ShadowedBaseToken\n", &ab2).unwrap();
    wb.finish(&["r".into()]).unwrap();

    let mut wu = ShardWriter::new(upper_dir.path()).unwrap();
    wu.set_casefold_index(true);
    wu.set_created_unix(1_700_000_500);
    let (mu, au) = make_doc(0, "src/shadowed.rs", b"UpperReplacementToken\n");
    wu.add_doc(&mu, b"UpperReplacementToken\n", &au).unwrap();
    wu.finish(&["r".into()]).unwrap();

    let base = Arc::new(ShardSet::open_dir(base_dir.path()).unwrap());
    let over = ShardSet::open_over(&[upper_dir.path().to_path_buf()], base, Visibility::default()).unwrap();
    assert!(over.casefold_index_complete());
    let base_hits = over.casefold_posting_doc_ids(b"bas");
    assert_eq!(base_hits.len(), 1);
    assert!(base_hits[0].0 >= over.shards().len());
    assert!(set_content_contains(&over, base_hits[0].0, base_hits[0].1, b"BaseCasefoldMarker"));
    let shadow_hits = over.casefold_posting_doc_ids(b"sha");
    assert!(shadow_hits.iter().all(|&(si, _)| si < over.shards().len()));
    // ACL restricting repo away hides base docs from casefold lookups too
    let deny_view = Visibility { hidden: HashSet::new(), allow: Some(Arc::new(|_| false)) };
    let denied = ShardSet::open_over(&[upper_dir.path().to_path_buf()], Arc::new(ShardSet::open_dir(base_dir.path()).unwrap()), deny_view).unwrap();
    assert!(denied.casefold_posting_doc_ids(b"bas").is_empty());
    assert!(denied.casefold_posting_doc_ids(b"upp").is_empty());
}

fn shard_raw_casefold_hits(set: &ShardSet, g: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for s in set.all_shards() {
        out.extend(s.casefold_posting_doc_ids(g));
    }
    out
}

fn set_content_contains(set: &ShardSet, si: usize, d: u32, needle: &[u8]) -> bool {
    find_literal(&set.content(si, d).unwrap(), needle, true, 1).len() == 1
}

#[test]
fn mixed_old_new_optout_and_older_compactor_shards_fallback_safely() {
    let base_contents = sample_contents();
    let full_src = tempfile::tempdir().unwrap();
    let full_p = build_shard(full_src.path(), true, 1_700_000_000, &base_contents[..60], 0);

    let mixed_dir = tempfile::tempdir().unwrap();
    fs::copy(&full_p, mixed_dir.path().join("full.cidx")).unwrap();

    // True pre-casefold shard: no 19/20 sections, no casefold_complete in META
    let pre_cf_p = mixed_dir.path().join("pre-casefold.cidx");
    strip_to_sections(&full_p, &pre_cf_p, |k| k < 19, Some("casefold_complete"));
    // Older compactor: no 19/20 sections, but META still says casefold_complete:true
    let oc_p = mixed_dir.path().join("older-compactor.cidx");
    strip_to_sections(&full_p, &oc_p, |k| k < 19, None);
    // Opt-out writer shard: sections 19/20 present (empty), META casefold_complete=false
    build_shard(mixed_dir.path(), false, 1_700_000_004, &base_contents[10..30], 0);

    let pre_shard = Shard::open(&pre_cf_p).unwrap();
    assert!(!pre_shard.meta().casefold_complete);
    assert!(!pre_shard.has_casefold_index());
    let oc_shard = Shard::open(&oc_p).unwrap();
    assert!(oc_shard.meta().casefold_complete);
    assert!(!oc_shard.has_casefold_index(), "missing sections 19/20 override META flag");

    let set = ShardSet::open_dir(mixed_dir.path()).unwrap();
    assert_eq!(set.len(), 4);
    assert!(!set.casefold_index_complete());
    assert!(!set.has_casefold_index());
    let full_si = (0..set.shards().len()).find(|&i| set.shards()[i].path() == mixed_dir.path().join("full.cidx")).unwrap();
    // Partial fan-out returns only complete shards' hits, never partial as full
    let foo_partial = set.casefold_posting_doc_ids(b"foo");
    assert!(foo_partial.iter().all(|&(si, _)| si == full_si));
    assert_eq!(set.casefold_posting_doc_ids_complete(b"foo"), None);
    assert_eq!(set.casefold_posting_docs_complete(b"foo"), None);

    // Legacy case-variant union fallback still gives full recall.
    for n in [b"HelloWorld".as_slice(), b"Gr\xc3\xb6\xc3\x9f", b"FOOBAR"] {
        let og = grams_of(n, &CommonGrams::empty());
        if og.is_empty() { continue; }
        let mut cand: BTreeSet<(usize, u32)> = BTreeSet::new();
        for v in case_variants(&og[0]) {
            cand.extend(set.posting_doc_ids(&v));
        }
        for gram in &og[1..] {
            let mut s = BTreeSet::new();
            for v in case_variants(gram) {
                s.extend(set.posting_doc_ids(&v));
            }
            cand.retain(|x| s.contains(x));
        }
        let truth: BTreeSet<(usize, u32)> = set.visible_docs().into_iter()
            .filter(|(si, d, _)| !find_literal(&set.content(*si, *d).unwrap(), n, true, 1).is_empty())
            .map(|(si, d, _)| (si, d))
            .collect();
        assert!(truth.is_subset(&cand));
    }

    drop(set);
    let mut set = ShardSet::open_dir(mixed_dir.path()).unwrap();
    set.merge(mixed_dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    assert!(!set.shards()[0].meta().casefold_complete);
    assert!(!set.shards()[0].has_casefold_index());
    assert!(set.casefold_posting_doc_ids_complete(b"foo").is_none());
}

#[test]
fn unknown_sections_and_corrupt_casefold_sections_never_mislead() {
    let dir = tempfile::tempdir().unwrap();
    let contents = sample_contents();
    let p = build_shard(dir.path(), true, 5000, &contents, 0);

    let (dc, created, hflags, secs) = read_sections(&p);
    let mut fut_secs = secs.clone();
    fut_secs.push((27, vec![0xaa; 123]));
    fut_secs.push((64, b"unknown".to_vec()));
    let fut = dir.path().join("future.cidx");
    write_sections(&fut, dc, created, hflags, &fut_secs);
    {
        let s = Shard::open(&fut).unwrap();
        assert!(s.has_casefold_index());
        assert!(!s.casefold_posting_doc_ids(b"foo").is_empty());
    }
    fs::remove_file(&fut).unwrap();

    // Corrupt CASEFOLD_NGRAM_FST bytes -> capability false even with META flag true.
    {
        let mut s2 = secs.clone();
        let pos = s2.iter().position(|(k, _)| *k == kind::CASEFOLD_NGRAM_FST).unwrap();
        s2[pos].1 = b"\x00\x01broken-fst".to_vec();
        let d2 = tempfile::tempdir().unwrap();
        write_sections(&d2.path().join("bad-fst.cidx"), dc, created, hflags, &s2);
        let s = Shard::open(&d2.path().join("bad-fst.cidx")).unwrap();
        assert!(s.meta().casefold_complete);
        assert!(!s.has_casefold_index());
        assert_eq!(s.casefold_posting_bytes(b"foo"), 0);
        assert!(s.casefold_postings(b"foo").is_none());
        drop(s);
        let set = ShardSet::open_dir(d2.path()).unwrap();
        assert!(!set.casefold_index_complete());
        assert_eq!(set.casefold_posting_doc_ids_complete(b"foo"), None);
        assert_eq!(set.casefold_posting_docs_complete(b"foo"), None);
    }

    // Missing CASEFOLD_NGRAM_POST only, META flag true -> incomplete.
    {
        let s2: Vec<_> = secs.iter().filter(|(k, _)| *k != kind::CASEFOLD_NGRAM_POST).cloned().collect();
        let d2 = tempfile::tempdir().unwrap();
        let p2 = d2.path().join("missing-post.cidx");
        write_sections(&p2, dc, created, hflags, &s2);
        let s = Shard::open(&p2).unwrap();
        assert!(!s.has_casefold_index());
        let set = ShardSet::open_dir(d2.path()).unwrap();
        assert!(set.casefold_posting_doc_ids_complete(b"foo").is_none());
    }

    // Corrupt POST payloads -> bounded cursor iteration, no panic or infinite loop.
    {
        let mut s2 = secs.clone();
        let pos = s2.iter().position(|(k, _)| *k == kind::CASEFOLD_NGRAM_POST).unwrap();
        let body = &mut s2[pos].1;
        let mut off = 0usize;
        let mut payloads = Vec::new();
        while off + 4 <= body.len() {
            let len = u32::from_le_bytes(body[off..off + 4].try_into().unwrap()) as usize;
            if off + 4 + len > body.len() { break; }
            payloads.push((off + 4, len));
            off += 4 + len;
        }
        assert!(payloads.len() > 10);
        let last = *payloads.last().unwrap();
        for (start, len) in [payloads[0], payloads[payloads.len() / 2], last] {
            for i in 0..len {
                body[start + i] = 0xff;
            }
        }
        let d2 = tempfile::tempdir().unwrap();
        let p2 = d2.path().join("bad-post.cidx");
        write_sections(&p2, dc, created, hflags, &s2);
        let s = Shard::open(&p2).unwrap();
        assert!(s.has_casefold_index());
        for g in [b"foo".as_slice(), b"bar", b"the", b"fn ", b"abc"] {
            let _ = s.casefold_posting_doc_ids(g);
            let _ = s.casefold_posting_docs(g);
            let _ = s.casefold_posting_bytes(g);
        }
        for g in extract(&contents[0], &CommonGrams::empty()) {
            let _ = s.casefold_posting_doc_ids(&g);
        }
        drop(s);
        let set = ShardSet::open_dir(d2.path()).unwrap();
        let _ = set.casefold_posting_doc_ids(b"foo");
    }
}

#[test]
fn merge_preserves_live_casefold_postings_and_complete_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let contents = sample_contents();
    for k in 0..3u64 {
        build_shard(dir.path(), true, 1_700_000_000 + k * 10, &contents[k as usize * 15..k as usize * 15 + 45], 7);
    }
    let mut paths: Vec<_> = fs::read_dir(dir.path()).unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("cidx"))
        .collect();
    paths.sort();
    for sh in paths {
        Shard::open(&sh).unwrap().delete_docs(&[0, 1]).unwrap();
    }
    let mut set = ShardSet::open_dir(dir.path()).unwrap();
    assert!(set.casefold_index_complete());

    let snapshot = |set: &ShardSet| -> BTreeMap<Vec<u8>, BTreeSet<(String, String)>> {
        let mut m: BTreeMap<Vec<u8>, BTreeSet<(String, String)>> = BTreeMap::new();
        for (si, d, dm) in set.visible_docs() {
            let body = set.content(si, d).unwrap();
            let mut lower = body.clone();
            lower.make_ascii_lowercase();
            let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
            for g in extract(&lower, &CommonGrams::empty()) {
                m.entry(g).or_default().insert((repo.clone(), dm.path.clone()));
            }
        }
        m
    };
    let to_keys = |set: &ShardSet, hits: Vec<(usize, u32)>| -> BTreeSet<(String, String)> {
        hits.into_iter().map(|(si, d)| {
            let dm = set.doc(si, d).unwrap();
            let repo = set.shard(si).unwrap().meta().repos[dm.repo_id as usize].clone();
            (repo, dm.path)
        }).collect()
    };
    let before = snapshot(&set);
    assert!(before.len() > 500);
    for (g, want) in &before {
        let got = to_keys(&set, set.casefold_posting_doc_ids_complete(g).unwrap());
        assert_eq!(&got, want);
    }

    set.merge(dir.path(), 1).unwrap();
    assert_eq!(set.len(), 1);
    assert!(set.casefold_index_complete());
    let after = snapshot(&set);
    assert_eq!(after, before);
    for (g, want) in &after {
        assert_eq!(&to_keys(&set, set.casefold_posting_doc_ids(g)), want);
    }
    assert_eq!(snapshot(&ShardSet::open_dir(dir.path()).unwrap()), after);
}

#[test]
fn storage_overhead_measurement_on_representative_source_shard() {
    let templates = [
        "use std::collections::HashMap;\nuse serde::{Deserialize, Serialize};\n\n#[derive(Debug, Clone, Serialize, Deserialize)]\npub struct Config { pub name: String, pub retries: usize, pub timeout_ms: u64, pub enabled: bool }\n",
        "impl Config { pub fn new(name: impl Into<String>) -> Self { Self { name: name.into(), retries: 3, timeout_ms: 1500, enabled: true } } pub fn with_retries(mut self, n: usize) -> Self { self.retries = n; self } }\n",
        "pub fn process_batch<T: AsRef<[u8]>>(items: &[T]) -> HashMap<String, usize> { let mut out = HashMap::new(); for item in items { let key = String::from_utf8_lossy(item.as_ref()).to_ascii_lowercase(); *out.entry(key).or_insert(0) += 1; } out }\n",
        "#[cfg(test)] mod tests { use super::*; #[test] fn config_defaults() { let c = Config::new(\"service\"); assert_eq!(c.retries, 3); assert!(c.enabled); } }\n",
    ];
    let mut rng = Lcg(777);
    let mut corpus = Vec::new();
    for d in 0..300usize {
        let mut s = String::new();
        for _ in 0..(6 + rng.below(10)) {
            s.push_str(templates[rng.below(templates.len())]);
            s.push_str(&format!("pub fn handler_{d}() -> u32 {{ {} }}\n", rng.below(10000)));
        }
        corpus.push(s.into_bytes());
    }
    let total_raw: usize = corpus.iter().map(|c| c.len()).sum();

    let d_on = tempfile::tempdir().unwrap();
    let d_off = tempfile::tempdir().unwrap();
    let p_on = build_shard(d_on.path(), true, 1000, &corpus, 0);
    let p_off = build_shard(d_off.path(), false, 1000, &corpus, 0);
    let file_on = fs::metadata(&p_on).unwrap().len();
    let file_off = fs::metadata(&p_off).unwrap().len();

    let entry_bytes = |p: &Path, k: u32| -> u64 {
        dir_entries(p).into_iter().find(|(kk, _)| *kk == k).map(|(_, l)| l).unwrap_or(0)
    };
    let ngram_fst = entry_bytes(&p_on, kind::NGRAM_FST);
    let ngram_post = entry_bytes(&p_on, kind::NGRAM_POST);
    let cf_fst = entry_bytes(&p_on, kind::CASEFOLD_NGRAM_FST);
    let cf_post = entry_bytes(&p_on, kind::CASEFOLD_NGRAM_POST);
    let ngram_bytes = ngram_fst + ngram_post;
    let cf_bytes = cf_fst + cf_post;
    let growth_pct = (file_on as f64 - file_off as f64) * 100.0 / file_off as f64;

    eprintln!(
        "CASEFOLD_OVERHEAD raw={} on_bytes={} off_bytes={} delta_bytes={} growth={:.2}% ngram_fst={} ngram_post={} ngram_total={} cf_fst={} cf_post={} cf_total={} cf_vs_ngram={:.3}x",
        total_raw, file_on, file_off, file_on - file_off, growth_pct,
        ngram_fst, ngram_post, ngram_bytes, cf_fst, cf_post, cf_bytes,
        cf_bytes as f64 / ngram_bytes as f64
    );

    assert!(file_on > file_off);
    assert!(cf_bytes > 0 && ngram_bytes > 0);
    assert!(cf_bytes < ngram_bytes * 2);
    assert!(cf_post < ngram_post * 2);
    assert!(Shard::open(&p_on).unwrap().has_casefold_index());
    assert!(!Shard::open(&p_off).unwrap().has_casefold_index());
}
