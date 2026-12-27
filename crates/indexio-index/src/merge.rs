//! Merge of a run of shards into one compound shard, in bounded memory.
//!
//! The compound is byte for byte the file the first merge wrote, which
//! rebuilt every doc in memory (its content, and a gram list of one heap
//! block per (doc, gram) inverted from the postings) and handed them to
//! [`ShardWriter`](crate::ShardWriter): 2.4 GB of heap to merge a 120 MB
//! shard. Here nothing is held per gram or per content byte:
//!
//! - docs are renumbered up front (a `u32` per input doc);
//! - STRINGS is rebuilt in the order the writer interned it (per doc: its
//!   path, the scopes of its symbols, the callers of its calls), from the
//!   string offsets of the symbol and call postings (8 bytes per posting
//!   entry of one input shard at a time);
//! - contents are decompressed and recompressed one doc at a time, straight
//!   into the output file;
//! - posting lists are merged key by key over the inputs' FSTs (which are
//!   sorted, like the map the writer built), docids renumbered; the FST is
//!   streamed into the output file and the postings into a spill file that
//!   is appended after it.
//!
//! Peak heap is the dictionary training set (at most 512 docs of 64 KiB),
//! or the largest doc, plus the tables above.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use fst::{MapBuilder, Streamer};
use indexio_types::codec::{encode_doc_postings, write_varint, PostingCursor};
use indexio_types::SymbolKind;
use tracing::info;

use crate::format::{
    self, kind, put_u16, put_u32, put_u64, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_GRAPH_ZSTD,
    DOC_FLAG_HAS_COMPILER, DOC_FLAG_HAS_GRAPH, DOC_FLAG_HAS_SERVICE, DOC_FLAG_SERVICE_ZSTD,
    DOC_REC_LEN,
};
use crate::shard::{decode_call_payload, decode_pair_payload, decode_sym_payload};
use crate::writer::{self, to_io, StringBlob, DICT_MIN_DOCS, DICT_SAMPLES, DICT_SAMPLE_BYTES};
use crate::{invalid, CompilerDoc, FileGraph, Shard, ShardMeta};

/// `remap` entry of a doc that is not kept.
const GONE: u32 = u32::MAX;

/// A compound shard written by [`write_compound`].
pub(crate) struct Compound {
    pub path: PathBuf,
    /// Per doc of the compound: (index into the merged run, docid there).
    /// Lets tombstones that land on an input during the merge be forwarded.
    pub origin: Vec<(usize, u32)>,
}

/// One input shard and where its docs go.
struct Source<'a> {
    shard: &'a Shard,
    /// Index of the shard in the run (newest first).
    run_idx: usize,
    /// Shard-local repo id -> repo id in the compound.
    repo_ids: Vec<u32>,
    /// Docid here -> docid in the compound, [`GONE`] for a doc that is
    /// tombstoned or superseded within the run.
    remap: Vec<u32>,
    /// Offset of a scope or caller string in this shard's STRINGS blob ->
    /// its offset in the compound's.
    strings: HashMap<u32, u32>,
}

impl Source<'_> {
    fn new_id(&self, docid: u32) -> Option<u32> {
        self.remap
            .get(docid as usize)
            .copied()
            .filter(|&d| d != GONE)
    }
}

/// The output file, written front to back; its head (header, directory and
/// DOCS) is filled in last.
struct Out {
    w: BufWriter<File>,
    pos: u64,
}

impl Write for Out {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.w.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }
}

impl Out {
    fn zeros(&mut self, mut n: u64) -> io::Result<()> {
        const ZEROS: [u8; 4096] = [0; 4096];
        while n > 0 {
            let k = n.min(ZEROS.len() as u64) as usize;
            self.write_all(&ZEROS[..k])?;
            n -= k as u64;
        }
        Ok(())
    }

    /// Pad to the next section boundary; the offset the section starts at.
    fn align(&mut self) -> io::Result<u64> {
        self.zeros(format::align8(self.pos) - self.pos)?;
        Ok(self.pos)
    }

    /// Write `data` as the next section; its (offset, length).
    fn section(&mut self, data: &[u8]) -> io::Result<(u64, u64)> {
        let off = self.align()?;
        self.write_all(data)?;
        Ok((off, data.len() as u64))
    }
}

/// A posting section on its way to the output file: its FST comes first in
/// the file and is only complete after the last posting list.
struct Spill {
    file: BufWriter<File>,
    len: u64,
}

impl Spill {
    fn create(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(Spill {
            file: BufWriter::new(file),
            len: 0,
        })
    }

    fn push(&mut self, data: &[u8]) -> io::Result<()> {
        self.file.write_all(data)?;
        self.len += data.len() as u64;
        Ok(())
    }

    /// Append everything pushed to `out` and start over.
    fn drain_into(&mut self, out: &mut Out) -> io::Result<u64> {
        self.file.flush()?;
        let len = self.len;
        let f = self.file.get_mut();
        f.seek(SeekFrom::Start(0))?;
        let copied = io::copy(&mut f.take(len), out)?;
        if copied != len {
            return Err(invalid("merge: posting spill file is short"));
        }
        let f = self.file.get_mut();
        f.set_len(0)?;
        f.seek(SeekFrom::Start(0))?;
        self.len = 0;
        Ok(len)
    }
}

/// Removes a temp file when the merge is over, however it ends (the output
/// has been renamed by then if it succeeded).
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Merge `run` (adjacent shards of a set, newest first) into one compound
/// shard in `out_dir`: tombstoned docs dropped, the newest doc of a
/// (repo, path) kept, the rest as [`ShardWriter`](crate::ShardWriter) would
/// have written the kept docs in oldest-shard-first order. The compound is
/// dated by its newest input. The inputs are left as they are.
pub(crate) fn write_compound(run: &[&Shard], out_dir: &Path) -> io::Result<Compound> {
    write_compound_inner(run, out_dir, None)
}

/// Streaming merge for `ShardWriter` segment shards (`run` newest-first, i.e.
/// last batch first). `sidecars[run_idx]` holds that segment's per-doc
/// scope/caller STRINGS offsets in original symbol/call order so STRINGS and
/// SYM/CALL offsets match `ShardWriter::finish_unspilled` byte for byte.
pub(crate) fn write_compound_for_writer(
    run: &[&Shard],
    out_dir: &Path,
    sidecars: &[PathBuf],
) -> io::Result<Compound> {
    write_compound_inner(run, out_dir, Some(sidecars))
}

fn write_compound_inner(
    run: &[&Shard],
    out_dir: &Path,
    sidecars: Option<&[PathBuf]>,
) -> io::Result<Compound> {
    // ---- repo table: the union, oldest shard first -------------------------
    let mut repos: Vec<String> = Vec::new();
    let mut repo_of: HashMap<&str, u32> = HashMap::new();
    let mut sources: Vec<Source> = Vec::with_capacity(run.len());
    for (run_idx, &shard) in run.iter().enumerate().rev() {
        let repo_ids = shard
            .meta()
            .repos
            .iter()
            .map(|name| {
                *repo_of.entry(name.as_str()).or_insert_with(|| {
                    repos.push(name.clone());
                    repos.len() as u32 - 1
                })
            })
            .collect();
        sources.push(Source {
            shard,
            run_idx,
            repo_ids,
            remap: Vec::new(),
            strings: HashMap::new(),
        });
    }

    // ---- kept docs: not tombstoned, the newest of its (repo, path) ---------
    {
        let mut seen: HashSet<(&str, &[u8])> = HashSet::new();
        for s in sources.iter_mut().rev() {
            // newest first
            let shard = s.shard;
            let tomb = shard.tombstones();
            s.remap = vec![GONE; shard.doc_count() as usize];
            for docid in 0..shard.doc_count() as u32 {
                if tomb.contains(docid) {
                    continue;
                }
                let Some((rid, path)) = shard.doc_key(docid) else {
                    continue;
                };
                let repo = shard
                    .meta()
                    .repos
                    .get(rid as usize)
                    .map_or("", |r| r.as_str());
                if seen.insert((repo, path)) {
                    s.remap[docid as usize] = 0; // kept; numbered below
                }
            }
        }
    }
    // Oldest shard first for a stable doc order in the compound.
    let mut origin: Vec<(usize, u32)> = Vec::new();
    for s in sources.iter_mut() {
        for (docid, slot) in s.remap.iter_mut().enumerate() {
            if *slot != GONE {
                *slot = origin.len() as u32;
                origin.push((s.run_idx, docid as u32));
            }
        }
    }
    let n = origin.len();
    if n >= GONE as usize {
        return Err(invalid("merge: too many docs for one shard"));
    }
    let created_unix = run.iter().map(|s| s.created_unix()).max().unwrap_or(0);

    // ---- DOCS (content frames still open) and STRINGS -----------------------
    let mut strings = StringBlob::default();
    let repo_offs: Vec<(u32, u32)> = repos
        .iter()
        .map(|r| (strings.intern_bytes(r.as_bytes()), r.len() as u32))
        .collect();
    let mut docs_sect: Vec<u8> = Vec::with_capacity(n * DOC_REC_LEN);
    let mut total_raw: u64 = 0;
    for s in sources.iter_mut() {
        let shard = s.shard;
        let (repo_ids, remap, moved) = (&s.repo_ids, &s.remap, &mut s.strings);
        // (docid in the compound, string offset here) of every symbol and
        // call of a kept doc, per doc in the order the writer interned
        // them: by name, then as listed (normal compaction); sidecar mode
        // uses recorded symbol/call order for byte-identical ShardWriter output.
        let mut scopes = Vec::new();
        let mut callers = Vec::new();
        let mut side_reader = match sidecars {
            Some(paths) => {
                let path = paths.get(s.run_idx).ok_or_else(|| {
                    invalid("writer merge: sidecar missing for segment")
                })?;
                Some(BufReader::new(File::open(path)?))
            }
            None => {
                scopes = string_refs(shard, remap, kind::SYM_FST, kind::SYM_POST, |p| {
                    decode_sym_payload(p)
                        .into_iter()
                        .map(|(d, _, _, off)| (d, off))
                        .collect()
                });
                callers = string_refs(shard, remap, kind::CALL_FST, kind::CALL_POST, |p| {
                    decode_call_payload(p)
                        .into_iter()
                        .map(|(d, off, _)| (d, off))
                        .collect()
                });
                scopes.sort_by_key(|r| r.0); // stable: the order within a doc stays
                callers.sort_by_key(|r| r.0);
                None
            }
        };
        let (mut si, mut ci) = (0, 0);
        for (docid, &new) in remap.iter().enumerate() {
            // Sidecar record must be read for EVERY doc (kept or GONE) to stay
            // aligned with segment docids.
            let side_rec = match &mut side_reader {
                Some(r) => Some(writer::read_cstr_record(r)?),
                None => None,
            };
            if new == GONE {
                continue;
            }
            let dm = shard
                .doc(docid as u32)
                .ok_or_else(|| invalid("merge: doc record missing"))?;
            let repo_id = *repo_ids
                .get(dm.repo_id as usize)
                .ok_or_else(|| invalid("merge: repo_id not mapped"))?;
            let path_off = strings.intern_bytes(dm.path.as_bytes());
            docs_sect.extend_from_slice(&dm.blob.0);
            put_u32(&mut docs_sect, repo_id);
            put_u32(&mut docs_sect, path_off);
            put_u32(&mut docs_sect, dm.path.len() as u32);
            put_u16(&mut docs_sect, dm.lang.as_u16());
            let src_flags = shard.doc_flags(docid as u32);
            let mut flags = if shard.has_graph(docid as u32) {
                src_flags & (DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD)
            } else {
                0
            };
            if shard.has_compiler(docid as u32) {
                flags |= src_flags & (DOC_FLAG_HAS_COMPILER | DOC_FLAG_COMPILER_ZSTD);
            }
            if shard.has_service(docid as u32) {
                flags |= src_flags & (DOC_FLAG_HAS_SERVICE | DOC_FLAG_SERVICE_ZSTD);
            }
            put_u16(&mut docs_sect, flags);
            put_u64(&mut docs_sect, 0); // content_off: set when the frame is written
            put_u32(&mut docs_sect, 0); // content_len: likewise
            put_u32(&mut docs_sect, dm.raw_len);
            total_raw += dm.raw_len as u64;
            if let Some((soffs, coffs)) = side_rec {
                for &off in soffs.iter().chain(coffs.iter()) {
                    if !moved.contains_key(&off) {
                        let text = shard.cstr_at(off).unwrap_or_default();
                        let dst = strings.intern_cstr(&text);
                        moved.insert(off, dst);
                    }
                }
            } else {
                for refs in [(&scopes, &mut si), (&callers, &mut ci)] {
                    let (list, at) = refs;
                    while let Some(&(_, off)) = list.get(*at).filter(|r| r.0 == new) {
                        moved.entry(off).or_insert_with(|| {
                            strings.intern_cstr(&shard.cstr_at(off).unwrap_or_default())
                        });
                        *at += 1;
                    }
                }
            }
        }
        drop(side_reader);
    }
    let mut strings_sect: Vec<u8> =
        Vec::with_capacity(4 + repo_offs.len() * 8 + strings.blob.len());
    put_u32(&mut strings_sect, repos.len() as u32);
    for (off, len) in &repo_offs {
        put_u32(&mut strings_sect, *off);
        put_u32(&mut strings_sect, *len);
    }
    strings_sect.extend_from_slice(&strings.blob);
    drop(strings);

    // ---- zstd dictionary (>100 docs), from the first docs -------------------
    let dict: Option<Vec<u8>> = if n > DICT_MIN_DOCS {
        let mut data: Vec<u8> = Vec::new();
        let mut sizes: Vec<usize> = Vec::new();
        for &(run_idx, docid) in origin.iter().take(DICT_SAMPLES) {
            let content = run[run_idx].content(docid)?;
            let take = content.len().min(DICT_SAMPLE_BYTES);
            data.extend_from_slice(&content[..take]);
            sizes.push(take);
        }
        writer::train_dict(&data, &sizes)
    } else {
        None
    };

    // ---- the file, front to back --------------------------------------------
    let (tmp_path, final_path) = writer::shard_paths(out_dir);
    let _tmp = RemoveOnDrop(tmp_path.clone());
    let spill_path = final_path.with_extension("post.tmp");
    let _spill = RemoveOnDrop(spill_path.clone());
    let mut out = Out {
        w: BufWriter::with_capacity(1 << 16, File::create(&tmp_path)?),
        pos: 0,
    };
    let mut spill = Spill::create(&spill_path)?;
    let mut sections: Vec<(u32, u64, u64)> = Vec::with_capacity(SECTIONS);
    let head_len = (format::HEADER_LEN + format::DIR_ENTRY_LEN * SECTIONS) as u64;

    // DOCS: its place is known, its content offsets are not yet
    let docs_off = format::align8(head_len);
    sections.push((kind::DOCS, docs_off, docs_sect.len() as u64));
    out.zeros(docs_off + docs_sect.len() as u64)?;

    let (off, len) = out.section(&strings_sect)?;
    sections.push((kind::STRINGS, off, len));
    drop(strings_sect);

    // CONTENT: one doc in memory at a time
    let content_off = out.align()?;
    for (new, &(run_idx, docid)) in origin.iter().enumerate() {
        let content = run[run_idx].content(docid)?; // raw bytes, recompressed with the new dictionary
        let frame = writer::compress(&content, dict.as_deref())?;
        let rec = new * DOC_REC_LEN;
        docs_sect[rec + 32..rec + 40].copy_from_slice(&(out.pos - content_off).to_le_bytes());
        docs_sect[rec + 40..rec + 44].copy_from_slice(&(frame.len() as u32).to_le_bytes());
        out.write_all(&frame)?;
    }
    sections.push((kind::CONTENT, content_off, out.pos - content_off));

    // NGRAM: docids only (positions an older shard may still carry are
    // dropped here, so a compaction also shrinks older shards)
    let mut ids: Vec<u32> = Vec::new();
    posting_sections(
        &sources,
        (kind::NGRAM_FST, kind::NGRAM_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            ids.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::NGRAM_POST, off) else {
                    continue;
                };
                let mut cursor = PostingCursor::new(list);
                while let Some(docid) = cursor.next_docid() {
                    ids.extend(s.new_id(docid));
                }
            }
            if !ids.is_empty() {
                // The writer only produces ascending lists. One that is not
                // (a damaged shard) is put in order, as the in-memory merge did
                // by construction: failing here would fail every later
                // compaction of this run and let the shard count grow.
                if ids.windows(2).any(|w| w[0] > w[1]) {
                    ids.sort_unstable();
                }
                payload.extend_from_slice(&encode_doc_postings(&ids));
            }
            Ok(())
        },
    )?;
    drop(ids);

    // SYM: varint(doc_delta), varint(line), u8 kind, varint(scope_off)
    // One key's postings at a time (new docid, line, kind, scope): in
    // order for shards the writer produced; a list that is not is put in
    // order by docid, keeping the order of a doc's own entries.
    let mut syms: Vec<(u32, u32, u8, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::SYM_FST, kind::SYM_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            syms.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::SYM_POST, off) else {
                    continue;
                };
                for (docid, line, k, scope_off) in decode_sym_payload(list) {
                    let Some(new) = s.new_id(docid) else { continue };
                    let scope = *s
                        .strings
                        .get(&scope_off)
                        .ok_or_else(|| invalid("merge: scope string not mapped"))?;
                    syms.push((new, line, k, scope));
                }
            }
            if syms.windows(2).any(|w| w[0].0 > w[1].0) {
                syms.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, line, k, scope) in &syms {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, line as u64);
                payload.push(SymbolKind::from_u8(k).as_u8());
                write_varint(payload, scope as u64);
            }
            Ok(())
        },
    )?;
    drop(syms);

    // CALL: varint(doc_delta), varint(caller_off), varint(line)
    let mut calls: Vec<(u32, u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::CALL_FST, kind::CALL_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            calls.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::CALL_POST, off) else {
                    continue;
                };
                for (docid, caller_off, line) in decode_call_payload(list) {
                    let Some(new) = s.new_id(docid) else { continue };
                    let caller = *s
                        .strings
                        .get(&caller_off)
                        .ok_or_else(|| invalid("merge: caller string not mapped"))?;
                    calls.push((new, caller, line));
                }
            }
            if calls.windows(2).any(|w| w[0].0 > w[1].0) {
                calls.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, caller, line) in &calls {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, caller as u64);
                write_varint(payload, line as u64);
            }
            Ok(())
        },
    )?;
    drop(calls);

    // ---- TOMBSTONES and META ----------------------------------------------
    let (off, len) = out.section(&writer::empty_tombstones()?)?;
    sections.push((kind::TOMBSTONES, off, len));

    let meta = ShardMeta {
        repos,
        doc_count: n as u64,
        total_raw_bytes: total_raw,
        gram_stats: Vec::new(),
        zstd_dict: dict,
        created: format::unix_to_iso(created_unix),
        // Every kept graph doc must come from an input with a complete ID
        // index: postings are remapped, never recomputed from graphs.
        symbol_id_complete: origin.iter().all(|&(ri, docid)| {
            let sh = run[ri];
            !sh.has_graph(docid) || sh.has_symbol_id_index()
        }),
        // Every kept doc must come from a casefold-complete input: folded
        // postings are remapped, never re-extracted from source text.
        casefold_complete: origin.iter().all(|&(ri, _docid)| run[ri].has_casefold_index()),
    };
    let (off, len) = out.section(&serde_json::to_vec(&meta).map_err(to_io)?)?;
    sections.push((kind::META, off, len));

    // GRAPH_DOC: streamed straight to the output in compound doc order.
    // Kept graph docs copy their verbatim source slot (raw or zstd) and keep
    // its flags; legacy docs get the default payload with HAS_GRAPH clear.
    // ref/import indices within a kept doc are unchanged because the
    // FileGraph payload itself is unchanged. Only the (n+1) u64 offset table
    // is held in memory and patched into the reserved space after writing.
    let default_graph_bytes = bincode::serialize(&FileGraph::default()).map_err(to_io)?;
    let graph_doc_off = out.align()?;
    let table_bytes = (n as u64)
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| invalid("merge: GRAPH_DOC table overflow"))?;
    out.zeros(table_bytes)?;
    let mut offsets: Vec<u64> = Vec::with_capacity(n + 1);
    let mut cur = table_bytes;
    offsets.push(cur);
    for &(run_idx, docid) in &origin {
        let slot: &[u8] = run[run_idx]
            .graph_slot_bytes(docid)
            .unwrap_or(default_graph_bytes.as_slice());
        out.write_all(slot)?;
        cur += slot.len() as u64;
        offsets.push(cur);
    }
    debug_assert_eq!(out.pos, graph_doc_off + cur);
    sections.push((kind::GRAPH_DOC, graph_doc_off, cur));
    let mut graph_table: Vec<u8> = Vec::with_capacity(table_bytes as usize);
    for o in &offsets {
        put_u64(&mut graph_table, *o);
    }
    drop(offsets);

    // REF: varint(doc_delta), varint(ref_idx into the doc's FileGraph.refs)
    let mut ref_idx_list: Vec<(u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::REF_FST, kind::REF_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            ref_idx_list.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::REF_POST, off) else {
                    continue;
                };
                for (docid, ri) in decode_pair_payload(list) {
                    let Some(new) = s.new_id(docid) else { continue };
                    ref_idx_list.push((new, ri));
                }
            }
            if ref_idx_list.windows(2).any(|w| w[0].0 > w[1].0) {
                ref_idx_list.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, ri) in &ref_idx_list {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, ri as u64);
            }
            Ok(())
        },
    )?;
    drop(ref_idx_list);

    // IMPORT: varint(doc_delta), varint(import_idx into FileGraph.imports)
    let mut imp_list: Vec<(u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::IMPORT_FST, kind::IMPORT_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            imp_list.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::IMPORT_POST, off) else {
                    continue;
                };
                for (docid, ii) in decode_pair_payload(list) {
                    let Some(new) = s.new_id(docid) else { continue };
                    imp_list.push((new, ii));
                }
            }
            if imp_list.windows(2).any(|w| w[0].0 > w[1].0) {
                imp_list.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, ii) in &imp_list {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, ii as u64);
            }
            Ok(())
        },
    )?;
    drop(imp_list);

    // SYMBOL_ID: varint(doc_delta), varint(node_idx into FileGraph.nodes).
    // Remapped from inputs with a complete ID index only; node indices do not
    // change because kept FileGraph slots are copied verbatim. Inputs lacking
    // a complete index are skipped so partial postings never look complete.
    let mut sid_list: Vec<(u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::SYMBOL_ID_FST, kind::SYMBOL_ID_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            sid_list.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                if !s.shard.has_symbol_id_index() {
                    continue;
                }
                let Some(list) = s.shard.posting_payload(kind::SYMBOL_ID_POST, off) else {
                    continue;
                };
                for (docid, ni) in decode_pair_payload(list) {
                    let Some(new) = s.new_id(docid) else { continue };
                    sid_list.push((new, ni));
                }
            }
            if sid_list.windows(2).any(|w| w[0].0 > w[1].0) {
                sid_list.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, ni) in &sid_list {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, ni as u64);
            }
            Ok(())
        },
    )?;
    drop(sid_list);

    // CASEFOLD_NGRAM: doc-only postings on ASCII-folded gram keys, remapped
    // like NGRAM (re-encoded without positions) from complete-index inputs
    // only. No source text is read or gram extraction re-run.
    let mut cf_ids: Vec<u32> = Vec::new();
    posting_sections(
        &sources,
        (kind::CASEFOLD_NGRAM_FST, kind::CASEFOLD_NGRAM_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            cf_ids.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                if !s.shard.has_casefold_index() {
                    continue;
                }
                let Some(list) = s.shard.posting_payload(kind::CASEFOLD_NGRAM_POST, off) else {
                    continue;
                };
                let mut cursor = PostingCursor::new(list);
                while let Some(docid) = cursor.next_docid() {
                    cf_ids.extend(s.new_id(docid));
                }
            }
            if cf_ids.windows(2).any(|w| w[0] > w[1]) {
                cf_ids.sort_unstable();
            }
            cf_ids.dedup();
            if !cf_ids.is_empty() {
                payload.extend_from_slice(&encode_doc_postings(&cf_ids));
            }
            Ok(())
        },
    )?;
    drop(cf_ids);

    // COMPILER_DOC (21): copy per-doc slots verbatim (raw bincode or zstd),
    // default empty CompilerDoc slot for docs without compiler facts.
    let default_compiler_bytes = bincode::serialize(&CompilerDoc::default()).map_err(to_io)?;
    let (compiler_doc_off, compiler_table) = slot_doc_section(
        run,
        &origin,
        kind::COMPILER_DOC,
        &default_compiler_bytes,
        Shard::compiler_slot_bytes,
        &mut out,
        &mut sections,
    )?;

    // COMPILER_SYMBOL (22/23): remap persisted pair postings by docid, keeping
    // node_idx unchanged because CompilerDoc and FileGraph slots are verbatim.
    // Partial per-doc coverage is expected; never gated on whole-shard coverage.
    let mut cs_list: Vec<(u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::COMPILER_SYMBOL_FST, kind::COMPILER_SYMBOL_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            cs_list.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::COMPILER_SYMBOL_POST, off) else {
                    continue;
                };
                for (docid, ni) in decode_pair_payload(list) {
                    if !s.shard.has_compiler(docid) {
                        continue;
                    }
                    let Some(new) = s.new_id(docid) else { continue };
                    cs_list.push((new, ni));
                }
            }
            if cs_list.windows(2).any(|w| w[0].0 > w[1].0) {
                cs_list.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, ni) in &cs_list {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, ni as u64);
            }
            Ok(())
        },
    )?;
    drop(cs_list);

    // SERVICE_DOC (24): copy opaque service JSON slots verbatim (zstd or raw).
    let (service_doc_off, service_table) = slot_doc_section(
        run,
        &origin,
        kind::SERVICE_DOC,
        &[],
        Shard::service_slot_bytes,
        &mut out,
        &mut sections,
    )?;

    // COMPILER_REF (25/26): remap persisted reverse reference pair postings
    // `(new_docid, ref_idx)` by docid; ref_idx unchanged because CompilerDoc
    // slots are copied verbatim and ref_keys are preserved verbatim.
    let mut cr_list: Vec<(u32, u32)> = Vec::new();
    posting_sections(
        &sources,
        (kind::COMPILER_REF_FST, kind::COMPILER_REF_POST),
        &mut out,
        &mut spill,
        &mut sections,
        |hits, payload| {
            cr_list.clear();
            for &(i, off) in hits {
                let s = &sources[i];
                let Some(list) = s.shard.posting_payload(kind::COMPILER_REF_POST, off) else {
                    continue;
                };
                for (docid, ri) in decode_pair_payload(list) {
                    if !s.shard.has_compiler(docid) {
                        continue;
                    }
                    let Some(new) = s.new_id(docid) else { continue };
                    cr_list.push((new, ri));
                }
            }
            if cr_list.windows(2).any(|w| w[0].0 > w[1].0) {
                cr_list.sort_by_key(|e| e.0);
            }
            let mut prev = 0u32;
            for &(new, ri) in &cr_list {
                write_varint(payload, (new - prev) as u64);
                prev = new;
                write_varint(payload, ri as u64);
            }
            Ok(())
        },
    )?;
    drop(cr_list);

    drop(spill);
    debug_assert_eq!(sections.len(), SECTIONS);

    // ---- the head: header, directory, DOCS -----------------------------------
    let mut head: Vec<u8> = Vec::with_capacity(docs_off as usize + docs_sect.len());
    head.extend_from_slice(&format::encode_header(&format::Header {
        section_count: sections.len() as u32,
        doc_count: n as u64,
        created_unix,
        flags: 0,
    }));
    for (k, off, len) in &sections {
        put_u32(&mut head, *k);
        put_u32(&mut head, 0); // pad
        put_u64(&mut head, *off);
        put_u64(&mut head, *len);
    }
    head.resize(docs_off as usize, 0);
    head.extend_from_slice(&docs_sect);
    out.flush()?;
    let mut file = out.w.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&head)?;
    file.seek(SeekFrom::Start(graph_doc_off))?;
    file.write_all(&graph_table)?;
    file.seek(SeekFrom::Start(compiler_doc_off))?;
    file.write_all(&compiler_table)?;
    file.seek(SeekFrom::Start(service_doc_off))?;
    file.write_all(&service_table)?;
    file.sync_all()?;
    drop(file);

    fs::rename(&tmp_path, &final_path)?;
    info!(path = ?final_path, docs = n, "compound shard written");
    Ok(Compound {
        path: final_path,
        origin,
    })
}

/// Sections of a shard file written by merge / ShardWriter.
const SECTIONS: usize = 26;

/// (docid in the compound, string offset) of every entry `entries` decodes
/// from the posting lists of one FST section of `shard`, kept docs only, in
/// key order and then as listed.
fn string_refs(
    shard: &Shard,
    remap: &[u32],
    fst_kind: u32,
    post_kind: u32,
    entries: impl Fn(&[u8]) -> Vec<(u32, u32)>,
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let Some(Ok(map)) = shard.section_slice(fst_kind).map(fst::Map::new) else {
        return out;
    };
    let mut stream = map.stream();
    while let Some((_, off)) = stream.next() {
        let Some(list) = shard.posting_payload(post_kind, off) else {
            continue;
        };
        for (docid, string_off) in entries(list) {
            if let Some(&new) = remap.get(docid as usize).filter(|&&d| d != GONE) {
                out.push((new, string_off));
            }
        }
    }
    out
}

/// Write one FST section and its posting section. The keys are the union
/// of the inputs' keys in order; `merged(hits, payload)` appends the posting
/// payload of one key, given the `(source index, posting offset)` of every
/// input that has the key, oldest shard first. A key whose payload stays
/// empty (none of its docs is kept) is left out.
/// Stream a `(n+1)` u64 offset-table slot section (COMPILER_DOC or SERVICE_DOC)
/// in compound doc order by copying verbatim source slots (or `default_slot`
/// when source doc lacks that section/feature). Returns `(section_off, table)`
/// for the final seek-and-patch pass and pushes the section directory entry.
fn slot_doc_section(
    run: &[&Shard],
    origin: &[(usize, u32)],
    slot_kind: u32,
    default_slot: &[u8],
    slots_of: fn(&Shard, u32) -> Option<&[u8]>,
    out: &mut Out,
    sections: &mut Vec<(u32, u64, u64)>,
) -> io::Result<(u64, Vec<u8>)> {
    let sec_off = out.align()?;
    let n = origin.len();
    let table_bytes = (n as u64)
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| invalid("merge: slot table overflow"))?;
    out.zeros(table_bytes)?;
    let mut offsets: Vec<u64> = Vec::with_capacity(n + 1);
    let mut cur = table_bytes;
    offsets.push(cur);
    for &(run_idx, docid) in origin {
        let slot: &[u8] = slots_of(run[run_idx], docid).unwrap_or(default_slot);
        out.write_all(slot)?;
        cur += slot.len() as u64;
        offsets.push(cur);
    }
    debug_assert_eq!(out.pos, sec_off + cur);
    sections.push((slot_kind, sec_off, cur));
    let mut table: Vec<u8> = Vec::with_capacity(table_bytes as usize);
    for o in &offsets {
        put_u64(&mut table, *o);
    }
    Ok((sec_off, table))
}

fn posting_sections(
    sources: &[Source],
    (fst_kind, post_kind): (u32, u32),
    out: &mut Out,
    spill: &mut Spill,
    sections: &mut Vec<(u32, u64, u64)>,
    mut merged: impl FnMut(&[(usize, u64)], &mut Vec<u8>) -> io::Result<()>,
) -> io::Result<()> {
    // an input whose FST does not open contributes nothing, as before
    let maps: Vec<(usize, fst::Map<&[u8]>)> = sources
        .iter()
        .enumerate()
        .filter_map(|(i, s)| Some((i, fst::Map::new(s.shard.section_slice(fst_kind)?).ok()?)))
        .collect();
    let mut op = fst::map::OpBuilder::new();
    for (_, map) in &maps {
        op = op.add(map);
    }
    let mut union = op.union();

    let fst_off = out.align()?;
    let mut builder = MapBuilder::new(&mut *out).map_err(to_io)?;
    let mut hits: Vec<(usize, u64)> = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    while let Some((key, values)) = union.next() {
        // the union lists a key's values by value, not by input
        hits.clear();
        hits.extend(values.iter().map(|v| (maps[v.index].0, v.value)));
        hits.sort_unstable();
        payload.clear();
        merged(&hits, &mut payload)?;
        if payload.is_empty() {
            continue;
        }
        builder.insert(key, spill.len).map_err(to_io)?;
        spill.push(&(payload.len() as u32).to_le_bytes())?;
        spill.push(&payload)?;
    }
    builder.finish().map_err(to_io)?;
    sections.push((fst_kind, fst_off, out.pos - fst_off));

    let post_off = out.align()?;
    let post_len = spill.drain_into(out)?;
    sections.push((post_kind, post_off, post_len));
    Ok(())
}

/// The merge up to 0.1.14, kept to show that [`write_compound`] writes the
/// same file: every kept doc is rebuilt in memory and handed to the writer.
#[cfg(test)]
pub(crate) fn write_compound_in_memory(run: &[&Shard], out_dir: &Path) -> io::Result<Compound> {
    use crate::ShardWriter;
    use indexio_types::{CallRec, ExtractedArtifact, SymbolRec};

    // Union repo string tables (oldest shard first), remap repo_ids.
    let mut repos: Vec<String> = Vec::new();
    let mut repo_ids: HashMap<String, u32> = HashMap::new();
    let mut repo_map: HashMap<(usize, u32), u32> = HashMap::new();
    for si in (0..run.len()).rev() {
        for (rid, name) in run[si].meta().repos.iter().enumerate() {
            let next = repos.len() as u32;
            let nid = *repo_ids.entry(name.clone()).or_insert_with(|| {
                repos.push(name.clone());
                next
            });
            repo_map.insert((si, rid as u32), nid);
        }
    }

    // Kept docs per merged shard: skip tombstoned, newest-wins on
    // (repo, path) within the merged group.
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut keep: HashMap<usize, Vec<bool>> = HashMap::new();
    for (si, shard) in run.iter().enumerate() {
        // newest first
        let mut kv = vec![false; shard.doc_count() as usize];
        for docid in 0..shard.doc_count() as u32 {
            if shard.tombstones().contains(docid) {
                continue;
            }
            let Some(dm) = shard.doc(docid) else { continue };
            let repo = shard
                .meta()
                .repos
                .get(dm.repo_id as usize)
                .cloned()
                .unwrap_or_default();
            if seen.insert((repo, dm.path)) {
                kv[docid as usize] = true;
            }
        }
        keep.insert(si, kv);
    }

    let mut writer = ShardWriter::new(out_dir)?;
    writer.set_casefold_index(true);
    writer.set_created_unix(run.iter().map(|s| s.created_unix()).max().unwrap_or(0));

    let mut origin: Vec<(usize, u32)> = Vec::new();
    for si in (0..run.len()).rev() {
        let shard = run[si];
        let kv = &keep[&si];
        let kept_ids: Vec<u32> = (0..shard.doc_count() as u32)
            .filter(|d| kv[*d as usize])
            .collect();
        if kept_ids.is_empty() {
            continue;
        }
        origin.extend(kept_ids.iter().map(|&d| (si, d)));
        let mut local_of: HashMap<u32, usize> = HashMap::new();
        let mut arts: Vec<ExtractedArtifact> = Vec::with_capacity(kept_ids.len());
        let mut graph_records: Vec<Option<(Vec<u8>, u16)>> = Vec::with_capacity(kept_ids.len());
        let mut extra_records: Vec<crate::writer::PendingExtras> = Vec::with_capacity(kept_ids.len());
        for (local, &docid) in kept_ids.iter().enumerate() {
            local_of.insert(docid, local);
            let mut art = ExtractedArtifact::default();
            let mut record = None;
            if let Some(slot) = shard.graph_slot_bytes(docid) {
                art.graph = shard.file_graph(docid).unwrap_or_default();
                let flags = shard.doc_flags(docid) & (DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD);
                record = Some((slot.to_vec(), flags));
            }
            let c_slot = shard.compiler_slot_bytes(docid).map(|s| s.to_vec());
            let c_flags = if c_slot.is_some() {
                shard.doc_flags(docid) & (DOC_FLAG_HAS_COMPILER | DOC_FLAG_COMPILER_ZSTD)
            } else {
                0
            };
            let c_doc = if c_flags & DOC_FLAG_HAS_COMPILER != 0 {
                shard.compiler_doc(docid)
            } else {
                None
            };
            let s_slot = shard.service_slot_bytes(docid).map(|s| s.to_vec());
            let s_flags = if s_slot.is_some() {
                shard.doc_flags(docid) & (DOC_FLAG_HAS_SERVICE | DOC_FLAG_SERVICE_ZSTD)
            } else {
                0
            };
            extra_records.push(crate::writer::PendingExtras::from_decoded(
                shard.has_compiler_ref_sections(),
                c_doc, c_slot, c_flags, s_slot, s_flags,
            ));
            arts.push(art);
            graph_records.push(record);
        }
        for (gram, off) in shard.fst_entries(kind::NGRAM_FST) {
            let Some(payload) = shard.posting_payload(kind::NGRAM_POST, off) else {
                continue;
            };
            let mut cursor = PostingCursor::new(payload);
            while let Some(docid) = cursor.next_docid() {
                if let Some(&local) = local_of.get(&docid) {
                    arts[local].ngrams.push(gram.clone());
                }
            }
        }
        for (name, off) in shard.fst_entries(kind::SYM_FST) {
            let Some(payload) = shard.posting_payload(kind::SYM_POST, off) else {
                continue;
            };
            let name = String::from_utf8_lossy(&name).into_owned();
            for (docid, line, k, scope_off) in decode_sym_payload(payload) {
                if let Some(&local) = local_of.get(&docid) {
                    arts[local].symbols.push(SymbolRec {
                        name: name.clone(),
                        kind: SymbolKind::from_u8(k),
                        line,
                        col: 0, // col is not stored in the shard format
                        scope: shard.cstr_at(scope_off).unwrap_or_default(),
                    });
                }
            }
        }
        for (callee, off) in shard.fst_entries(kind::CALL_FST) {
            let Some(payload) = shard.posting_payload(kind::CALL_POST, off) else {
                continue;
            };
            let callee = String::from_utf8_lossy(&callee).into_owned();
            for (docid, caller_off, line) in decode_call_payload(payload) {
                if let Some(&local) = local_of.get(&docid) {
                    arts[local].calls.push(CallRec {
                        callee: callee.clone(),
                        caller: shard.cstr_at(caller_off).unwrap_or_default(),
                        line,
                    });
                }
            }
        }
        for (local, &docid) in kept_ids.iter().enumerate() {
            let mut dm = shard
                .doc(docid)
                .ok_or_else(|| invalid("merge: doc record missing"))?;
            dm.repo_id = *repo_map
                .get(&(si, dm.repo_id))
                .ok_or_else(|| invalid("merge: repo_id not mapped"))?;
            let content = shard.content(docid)?;
            let mut art = std::mem::take(&mut arts[local]);
            art.lang = dm.lang;
            art.raw_len = dm.raw_len;
            let (slot, flags) = match &graph_records[local] {
                Some((slot, flags)) => (slot.clone(), *flags),
                None => (Vec::new(), 0),
            };
            writer.add_doc_with_full_slots(
                &dm,
                &content,
                &art,
                slot,
                flags,
                graph_records[local].is_some() && shard.has_symbol_id_index(),
                shard.has_casefold_index(),
                extra_records[local].clone(),
            )?;
        }
    }
    let path = writer.finish(&repos)?;
    Ok(Compound { path, origin })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ShardSet, ShardWriter};
    use indexio_types::{
        BlobId, CallRec, DocMeta, ExtractedArtifact, GraphImport, GraphNode, GraphRef, Lang,
        RefKind, SymbolRec,
    };
    use std::collections::{BTreeMap, BTreeSet};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
        fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
            of[self.below(of.len() as u64) as usize]
        }
    }

    const WORDS: [&str; 24] = [
        "fn",
        "let",
        "merge",
        "shard",
        "posting",
        "docid",
        "tombstone",
        "writer",
        "reader",
        "größe",
        "世界",
        "héllo",
        "struct",
        "impl",
        "return",
        "compound",
        "window",
        "delta",
        "index",
        "search",
        "result",
        "\t",
        "{}",
        "();",
    ];
    const NAMES: [&str; 12] = [
        "open",
        "close",
        "merge",
        "Shard",
        "ShardSet",
        "new",
        "len",
        "größe",
        "write_all",
        "",
        "next",
        "run",
    ];
    const SCOPES: [&str; 6] = [
        "",
        "Shard",
        "ShardSet",
        "mod_a::Inner",
        "größe",
        "impl Write for Out",
    ];
    const REPOS: [&str; 4] = ["alpha", "beta", "gamma", ""];
    const MODULES: [&str; 7] = [
        "crate::net",
        "./util.rs",
        "os.path",
        "std::io",
        "foo/bar",
        "tokio",
        "a.b.c",
    ];

    fn grams(content: &[u8]) -> Vec<Vec<u8>> {
        let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
        for w in content.windows(3) {
            set.insert(w.to_vec());
        }
        set.into_iter().collect()
    }

    fn doc(
        rng: &mut Lcg,
        repo_id: u32,
        path: String,
        words: u64,
    ) -> (DocMeta, Vec<u8>, ExtractedArtifact, bool) {
        let mut text = String::new();
        for i in 0..words {
            text.push_str(rng.pick(&WORDS));
            text.push(if i % 9 == 8 { '\n' } else { ' ' });
        }
        // some docs carry a number of their own: grams no other doc has
        if rng.below(3) == 0 {
            text.push_str(&format!("{}\n", rng.next()));
        }
        let content = text.into_bytes();
        let mut ngrams = grams(&content);
        if rng.below(8) == 0 && !ngrams.is_empty() {
            // an artifact that lists a gram twice: a doc twice in one posting list
            ngrams.insert(0, ngrams[0].clone());
        }
        let symbols = (0..rng.below(6))
            .map(|i| SymbolRec {
                name: rng.pick(&NAMES).to_string(),
                kind: SymbolKind::from_u8(rng.below(13) as u8),
                line: i as u32 * 3 + 1,
                col: 0,
                scope: rng.pick(&SCOPES).to_string(),
            })
            .collect();
        let calls = (0..rng.below(8))
            .map(|i| CallRec {
                callee: rng.pick(&NAMES).to_string(),
                caller: rng.pick(&SCOPES).to_string(),
                line: i as u32 + 2,
            })
            .collect();
        let lang = Lang::from_u16(rng.below(8) as u16);
        let meta = DocMeta {
            blob: BlobId::from_content(&content),
            repo_id,
            path,
            lang,
            raw_len: content.len() as u32,
        };
        let mut graph = FileGraph::default();
        for n in 0..rng.below(4) {
            graph.nodes.push(GraphNode {
                parent: if n == 0 {
                    None
                } else {
                    Some(rng.below(n) as u32)
                },
                name: rng.pick(&NAMES).to_string(),
                qualified_name: format!("{}::{}", rng.pick(&SCOPES), rng.pick(&NAMES)),
                kind: SymbolKind::from_u8(rng.below(13) as u8),
                start_byte: n as u32 * 10,
                end_byte: n as u32 * 10 + 9,
                start_line: n as u32 + 1,
                end_line: n as u32 + 1,
                col: 0,
                end_col: 9,
                signature: "fn f()".to_string(),
                param_count: rng.below(3) as u32,
                flags: rng.below(64) as u32,
            });
        }
        for r in 0..rng.below(10) {
            graph.refs.push(GraphRef {
                kind: RefKind::from_u8(rng.below(5) as u8),
                from_local: if graph.nodes.is_empty() {
                    None
                } else {
                    Some(rng.below(graph.nodes.len() as u64) as u32)
                },
                name: rng.pick(&NAMES).to_string(),
                qualifier: rng.pick(&SCOPES).to_string(),
                import_alias: if graph.imports.is_empty() {
                    None
                } else {
                    Some(rng.below(graph.imports.len() as u64) as u32)
                },
                target_local: None,
                line: r as u32 + 1,
                col: rng.below(20) as u32,
                end_col: 20,
                arg_count: rng.below(4) as u32,
                flags: 0,
            });
        }
        for im in 0..rng.below(5) {
            graph.imports.push(GraphImport {
                module: rng.pick(&MODULES).to_string(),
                imported_name: rng.pick(&NAMES).to_string(),
                local_alias: format!("alias_{im}"),
                line: im as u32 + 1,
                col: 0,
                flags: 0,
            });
        }
        // 1 in 6 graph-backed docs has an empty graph: must still be HAS_GRAPH
        let has_graph = rng.below(6) != 0;
        if has_graph && rng.below(6) == 0 {
            graph = FileGraph::default();
        } else if !has_graph && graph.nodes.is_empty() && graph.refs.is_empty() {
            // leave non-empty legacy artifacts mixed in too
        }
        let art = ExtractedArtifact {
            ngrams,
            symbols,
            calls,
            raw_len: content.len() as u32,
            lang,
            graph,
        };
        (meta, content, art, has_graph)
    }

    /// `shards` shards (oldest first on disk) of about `docs` docs each over
    /// a pool of `paths` paths per repo, so the same (repo, path) turns up
    /// in several shards and in several repos; then tombstones on a share of
    /// every shard. The set is returned newest first.
    fn random_set(
        dir: &Path,
        seed: u64,
        shards: usize,
        docs: u64,
        paths: u64,
        words: u64,
    ) -> ShardSet {
        let mut rng = Lcg(seed);
        for k in 0..shards {
            // every shard has its own repo table: a rotation of the pool
            let repos: Vec<String> = (0..1 + rng.below(4))
                .map(|i| REPOS[(k + i as usize) % REPOS.len()].to_string())
                .collect();
            let mut w = ShardWriter::new(dir).unwrap();
            // order by age without sleeping a second per shard
            w.set_created_unix(1_700_000_000 + k as u64 * 10);
            let n = if docs == 0 {
                0
            } else {
                docs / 2 + rng.below(docs)
            };
            for _ in 0..n {
                let repo_id = rng.below(repos.len() as u64) as u32;
                let path = format!("src/{}/f{}.rs", rng.pick(&SCOPES), rng.below(paths));
                let len = if rng.below(40) == 0 {
                    0
                } else {
                    1 + rng.below(words)
                };
                let (m, c, a, hg) = doc(&mut rng, repo_id, path, len);
                if hg && rng.below(3) == 0 {
                    let raw = bincode::serialize(&a.graph).unwrap();
                    w.add_doc_with_graph_slot(&m, &c, &a, raw, DOC_FLAG_HAS_GRAPH, true, true)
                        .unwrap();
                } else {
                    w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
                }
            }
            let path = w.finish(&repos).unwrap();
            let mut shard = Shard::open(&path).unwrap();
            let dead: Vec<u32> = (0..shard.doc_count() as u32)
                .filter(|_| rng.below(5) == 0)
                .collect();
            shard.delete_docs(&dead).unwrap();
        }
        ShardSet::open_dir(dir).unwrap()
    }

    /// A compound shard and the directory it lives in (dropped after it).
    struct Opened {
        shard: Shard,
        _dir: tempfile::TempDir,
    }

    /// Both merges of `set.shards()[lo..hi]`; asserts the files are equal.
    fn assert_same_compound(set: &ShardSet, lo: usize, hi: usize) -> Opened {
        let run: Vec<&Shard> = set.shards()[lo..hi].iter().collect();
        let a_dir = tempfile::tempdir().unwrap();
        let b_dir = tempfile::tempdir().unwrap();
        let a = write_compound_in_memory(&run, a_dir.path()).unwrap();
        let b = write_compound(&run, b_dir.path()).unwrap();
        assert_eq!(a.origin, b.origin, "doc order");
        let (fa, fb) = (fs::read(&a.path).unwrap(), fs::read(&b.path).unwrap());
        if fa != fb {
            let at = fa
                .iter()
                .zip(&fb)
                .position(|(x, y)| x != y)
                .unwrap_or(fa.len().min(fb.len()));
            panic!(
                "compound shards differ: {} vs {} bytes, first difference at {at}",
                fa.len(),
                fb.len()
            );
        }
        // nothing else is left behind (the spill and temp files are gone)
        let left: Vec<_> = fs::read_dir(b_dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left.len(), 1, "{left:?}");
        let shard = Shard::open(&b.path).unwrap();
        assert_eq!(shard.doc_count() as usize, b.origin.len());
        Opened { shard, _dir: b_dir }
    }

    #[test]
    fn the_streamed_compound_is_the_file_the_in_memory_merge_wrote() {
        for seed in 1..=6u64 {
            let dir = tempfile::tempdir().unwrap();
            // seeds differ in shape: few large shards, many small ones
            let (shards, docs) =
                [(3, 150), (6, 40), (9, 12), (2, 400), (5, 70), (12, 6)][seed as usize - 1];
            let set = random_set(dir.path(), seed, shards, docs, 60, 120);
            assert_eq!(set.len(), shards);
            // the whole set, the oldest and the youngest half, a single shard
            assert_same_compound(&set, 0, shards);
            assert_same_compound(&set, shards / 2, shards);
            assert_same_compound(&set, 0, shards / 2 + 1);
            assert_same_compound(&set, shards - 1, shards);
        }
    }

    #[test]
    fn the_compound_is_the_same_with_a_dictionary_and_long_docs() {
        // over 512 docs kept (the dictionary samples the first 512) and
        // docs past the 64 KiB a sample takes
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(99);
        for k in 0..3u32 {
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_created_unix(1_700_000_000 + k as u64);
            for i in 0..260u32 {
                let words = if i % 97 == 0 {
                    20_000
                } else {
                    30 + rng.below(200)
                };
                let (m, c, a, hg) = doc(&mut rng, 0, format!("src/{k}/f{i}.rs"), words);
                w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
            }
            w.finish(&["alpha".to_string()]).unwrap();
        }
        let set = ShardSet::open_dir(dir.path()).unwrap();
        let shard = assert_same_compound(&set, 0, 3).shard;
        assert_eq!(shard.doc_count(), 780);
        assert!(shard.meta().zstd_dict.is_some());
        assert!((0..780).any(|d| shard.doc(d).unwrap().raw_len > 64 * 1024));
    }

    #[test]
    fn the_compound_is_the_same_when_nothing_or_little_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(5);
        let mut paths = Vec::new();
        for k in 0..3u64 {
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_created_unix(1_700_000_000 + k);
            for i in 0..4 {
                let (m, c, a, hg) = doc(&mut rng, 0, format!("f{i}.rs"), 20);
                w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
            }
            paths.push(w.finish(&["alpha".to_string()]).unwrap());
        }
        // an empty shard in the run
        let mut w = ShardWriter::new(dir.path()).unwrap();
        w.set_created_unix(1_700_000_000 + 3);
        w.finish(&[]).unwrap();
        let set = ShardSet::open_dir(dir.path()).unwrap();
        // the same four paths in every shard: only the newest version of each is kept
        assert_eq!(assert_same_compound(&set, 0, 4).shard.doc_count(), 4);
        drop(set);
        // every doc tombstoned: an empty compound
        for p in &paths {
            Shard::open(p).unwrap().delete_docs(&[0, 1, 2, 3]).unwrap();
        }
        let set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(assert_same_compound(&set, 0, 4).shard.doc_count(), 0);
    }

    /// The merged set answers as the unmerged one did: same live docs with
    /// the same contents, same docs per gram, symbol and callee.
    #[test]
    fn a_merged_set_answers_like_the_unmerged_one() {
        fn view(set: &ShardSet) -> Vec<String> {
            let mut out = Vec::new();
            let name = |si: usize, docid: u32| {
                let dm = set.doc(si, docid).unwrap();
                format!(
                    "{}:{}",
                    set.shard(si).unwrap().meta().repos[dm.repo_id as usize],
                    dm.path
                )
            };
            for (si, docid, dm) in set.visible_iter() {
                let content = set.content(si, docid).unwrap();
                let hg = set.has_graph(si, docid);
                assert_eq!(hg, set.file_graph(si, docid).is_some());
                let graph_bytes = set
                    .file_graph(si, docid)
                    .map(|g| bincode::serialize(&g).unwrap());
                out.push(format!(
                    "doc {} {:?} {} {} graph={} {:?}",
                    name(si, docid),
                    dm.lang,
                    dm.raw_len,
                    BlobId::from_content(&content),
                    hg,
                    graph_bytes
                ));
            }
            let mut keys: BTreeSet<Vec<u8>> = BTreeSet::new();
            for shard in set.shards() {
                keys.extend(
                    shard
                        .fst_entries(kind::NGRAM_FST)
                        .into_iter()
                        .map(|(k, _)| k),
                );
            }
            for gram in &keys {
                let mut docs: Vec<String> = set
                    .posting_doc_ids(gram)
                    .into_iter()
                    .map(|(si, d)| name(si, d))
                    .collect();
                docs.sort();
                if !docs.is_empty() {
                    out.push(format!("gram {gram:?} {docs:?}"));
                }
            }
            for n in NAMES {
                let mut syms: Vec<String> = set
                    .symbol_postings(n)
                    .into_iter()
                    .map(|(si, d, k, line, scope)| format!("{} {k} {line} {scope}", name(si, d)))
                    .collect();
                syms.sort();
                out.push(format!("sym {n} {syms:?}"));
                let mut calls: Vec<String> = set
                    .call_postings(n)
                    .into_iter()
                    .map(|(si, d, caller, line)| format!("{} {caller} {line}", name(si, d)))
                    .collect();
                calls.sort();
                out.push(format!("call {n} {calls:?}"));
                let mut refs: Vec<String> = set
                    .ref_postings(n)
                    .into_iter()
                    .map(|(si, d, ri)| {
                        let g = set.file_graph(si, d).expect("ref posting on graph doc");
                        let r = g.refs.get(ri as usize).expect("ref_idx in bounds");
                        assert_eq!(r.name, n);
                        format!(
                            "{} #{ri} {:?} {} {} {}",
                            name(si, d),
                            r.kind,
                            r.line,
                            r.col,
                            r.arg_count
                        )
                    })
                    .collect();
                refs.sort();
                out.push(format!("ref {n} {refs:?}"));
            }
            for m in MODULES {
                let mut imps: Vec<String> = set
                    .import_postings(m)
                    .into_iter()
                    .map(|(si, d, ii)| {
                        let g = set.file_graph(si, d).expect("import posting on graph doc");
                        let imp = g.imports.get(ii as usize).expect("import_idx in bounds");
                        format!("{} #{ii} {}", name(si, d), imp.module)
                    })
                    .collect();
                imps.sort();
                out.push(format!("imp {m} {imps:?}"));
            }
            out.sort();
            out
        }
        for (seed, max_shards) in [(11u64, 1usize), (12, 3), (13, 5)] {
            let dir = tempfile::tempdir().unwrap();
            let mut set = random_set(dir.path(), seed, 8, 30, 50, 80);
            let before = view(&set);
            assert!(before.len() > 200);
            set.merge(dir.path(), max_shards).unwrap();
            assert!(set.len() <= max_shards);
            assert_eq!(view(&set), before, "seed {seed}");
            assert_eq!(
                view(&ShardSet::open_dir(dir.path()).unwrap()),
                before,
                "seed {seed}, reopened"
            );
        }
    }

    /// Rewrite a shard file keeping only sections with `k < 12` (the 11
    /// legacy sections) — the file an older compactor produces from new
    /// input. `clear_flags` also zeroes DOCS flags, as a pre-graph writer did.
    fn strip_graph_sections(src: &Path, clear_flags: bool) -> PathBuf {
        use crate::format::{align8, encode_header, get_u32 as gu32, get_u64 as gu64, Header};
        let data = fs::read(src).unwrap();
        let hdr = format::decode_header(&data).unwrap();
        let mut bodies: Vec<(u32, Vec<u8>)> = Vec::new();
        for i in 0..hdr.section_count as usize {
            let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
            let k = gu32(&data, e);
            if k >= kind::GRAPH_DOC {
                continue;
            }
            let off = gu64(&data, e + 8) as usize;
            let len = gu64(&data, e + 16) as usize;
            let mut body = data[off..off + len].to_vec();
            if k == kind::DOCS && clear_flags {
                for rec in body.chunks_exact_mut(DOC_REC_LEN) {
                    rec[30] = 0;
                    rec[31] = 0;
                }
            }
            bodies.push((k, body));
        }
        let header = encode_header(&Header {
            section_count: bodies.len() as u32,
            doc_count: hdr.doc_count,
            created_unix: hdr.created_unix,
            flags: hdr.flags,
        });
        let mut out = Vec::new();
        out.extend_from_slice(&header);
        let dir_len = bodies.len() * format::DIR_ENTRY_LEN;
        let mut off = (format::HEADER_LEN + dir_len) as u64;
        let mut dir_entries = Vec::new();
        for (k, body) in &bodies {
            off = align8(off);
            dir_entries.push((*k, off, body.len() as u64));
            off += body.len() as u64;
        }
        for (k, o, l) in &dir_entries {
            put_u32(&mut out, *k);
            put_u32(&mut out, 0);
            put_u64(&mut out, *o);
            put_u64(&mut out, *l);
        }
        let mut pos = (format::HEADER_LEN + dir_len) as u64;
        for ((_, body), (_, o, _)) in bodies.iter().zip(dir_entries.iter()) {
            while pos < *o {
                out.push(0);
                pos += 1;
            }
            out.extend_from_slice(body);
            pos += body.len() as u64;
        }
        let path = src.with_file_name(format!("legacy-{}.cidx", ulid::Ulid::new()));
        fs::write(&path, &out).unwrap();
        path
    }

    #[test]
    fn mixed_legacy_stripped_and_graph_shards_merge_identically() {
        let dir = tempfile::tempdir().unwrap();
        let set = random_set(dir.path(), 77, 6, 40, 25, 90);
        // Convert three of the six input shards into stripped legacy shards
        // (one keeping DOCS flags set to exercise absent-section safety, one
        // with flags cleared) and drop their originals.
        let victims: Vec<(PathBuf, bool)> = {
            let mut v = Vec::new();
            for (i, s) in set.shards().iter().enumerate().take(5) {
                if i % 2 == 0 {
                    let clear = i % 4 == 0;
                    v.push((s.path().to_path_buf(), clear));
                }
            }
            v
        };
        drop(set);
        for (p, clear) in victims {
            strip_graph_sections(&p, clear);
            fs::remove_file(&p).unwrap();
        }
        // one tombstone in an old-format shard and one in a graph shard
        {
            let mut s = ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(s.len(), 6);
            s.delete_docs(0, &[0]).unwrap();
            s.delete_docs(4, &[0, 1]).unwrap();
        }
        let mut set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(set.len(), 6);
        let legacy_with_flags = set.shards().iter().any(|s| {
            (0..s.doc_count() as u32)
                .any(|d| s.doc_flags(d) & DOC_FLAG_HAS_GRAPH != 0 && !s.has_graph(d))
        });
        assert!(
            legacy_with_flags,
            "test exercises HAS_GRAPH set but section absent"
        );

        // whole-set byte equality of streamed and in-memory merges, and of
        // partial runs mixing legacy and graph shards
        assert_same_compound(&set, 0, 6);
        assert_same_compound(&set, 1, 4);
        assert_same_compound(&set, 3, 6);

        fn graph_view(set: &ShardSet) -> Vec<String> {
            let mut out = Vec::new();
            for (si, d, dm) in set.visible_docs() {
                let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
                let g = set.file_graph(si, d);
                assert_eq!(set.has_graph(si, d), g.is_some());
                out.push(format!(
                    "doc {repo}:{} graph={} {:?}",
                    dm.path,
                    g.is_some(),
                    g.map(|gr| bincode::serialize(&gr).unwrap())
                ));
            }
            for n in NAMES {
                let mut v: Vec<String> = set
                    .ref_postings(n)
                    .into_iter()
                    .map(|(si, d, ri)| {
                        let g = set.file_graph(si, d).unwrap();
                        let r = &g.refs[ri as usize];
                        let dm = set.doc(si, d).unwrap();
                        let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
                        format!("{repo}:{} #{ri} {} {}", dm.path, r.name, r.line)
                    })
                    .collect();
                v.sort();
                out.push(format!("refs {n}: {v:?}"));
            }
            out.sort();
            out
        }
        let before = graph_view(&set);
        set.merge(dir.path(), 1).unwrap();
        assert_eq!(set.len(), 1);
        assert_eq!(graph_view(&set), before);
        assert_eq!(graph_view(&ShardSet::open_dir(dir.path()).unwrap()), before);
        // a merged compound still distinguishes legacy docs from graph docs
        let compound = &set.shards()[0];
        let legacy_docs = (0..compound.doc_count() as u32)
            .filter(|&d| !compound.has_graph(d))
            .count();
        let graph_docs = (0..compound.doc_count() as u32)
            .filter(|&d| compound.has_graph(d))
            .count();
        assert!(
            legacy_docs > 0 && graph_docs > 0,
            "mixed coverage preserved: {legacy_docs} legacy, {graph_docs} graph"
        );
    }

    /// Mixes uncompressed HAS_GRAPH records (HAS_GRAPH set, GRAPH_ZSTD clear),
    /// zstd-compressed records (HAS_GRAPH | GRAPH_ZSTD), empty-but-graph-backed
    /// records in both encodings, legacy-flag docs, and stripped old-format
    /// shards. Streamed and in-memory merges must be byte-identical and keep
    /// every kept doc's verbatim slot bytes and flags.
    #[test]
    fn mixed_raw_zstd_and_legacy_shards_preserve_slots_and_merge_identically() {
        let dir = tempfile::tempdir().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(4242);
        for k in 0..6u64 {
            let target_dir = if k == 2 { src_dir.path() } else { dir.path() };
            let mut w = ShardWriter::new(target_dir).unwrap();
            w.set_created_unix(1_700_000_000 + k * 10);
            let repos: Vec<String> = if k % 2 == 0 {
                vec!["alpha".into(), "beta".into()]
            } else {
                vec!["gamma".into(), "alpha".into()]
            };
            for i in 0..30u32 {
                let path = format!("src/f{}.rs", rng.below(40));
                let rid = rng.below(repos.len() as u64) as u32;
                let (m, c, a, hg) = doc(&mut rng, rid, path, 30);
                match (k + u64::from(i)) % 4 {
                    0 if hg => {
                        let raw = bincode::serialize(&a.graph).unwrap();
                        w.add_doc_with_graph_slot(&m, &c, &a, raw, DOC_FLAG_HAS_GRAPH, true, true)
                            .unwrap();
                    }
                    1 if hg => {
                        w.add_doc_with_graph(&m, &c, &a, true).unwrap();
                    }
                    2 if hg => {
                        let mut a_empty = a.clone();
                        a_empty.graph = FileGraph::default();
                        let raw = bincode::serialize(&a_empty.graph).unwrap();
                        w.add_doc_with_graph_slot(&m, &c, &a_empty, raw, DOC_FLAG_HAS_GRAPH, true, true)
                            .unwrap();
                    }
                    _ => {
                        w.add_doc_with_graph(&m, &c, &a, false).unwrap();
                    }
                }
            }
            let p = w.finish(&repos).unwrap();
            if k == 2 {
                let stripped = strip_graph_sections(&p, true);
                let dst = dir.path().join(stripped.file_name().unwrap());
                fs::rename(&stripped, dst).unwrap();
            } else {
                Shard::open(&p).unwrap().delete_docs(&[0, 3]).unwrap();
            }
        }

        let mut set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(set.len(), 6);
        assert_same_compound(&set, 0, 6);
        assert_same_compound(&set, 1, 5);
        assert_same_compound(&set, 0, 3);
        assert_same_compound(&set, 3, 6);

        let mut expected: HashMap<(String, String), (u16, Option<Vec<u8>>, Option<FileGraph>)> =
            HashMap::new();
        for sh in set.shards() {
            for d in 0..sh.doc_count() as u32 {
                if sh.tombstones().contains(d) {
                    continue;
                }
                let dm = sh.doc(d).unwrap();
                let repo = sh.meta().repos[dm.repo_id as usize].clone();
                if expected.contains_key(&(repo.clone(), dm.path.clone())) {
                    continue;
                }
                let flags = if sh.has_graph(d) {
                    sh.doc_flags(d) & (DOC_FLAG_HAS_GRAPH | DOC_FLAG_GRAPH_ZSTD)
                } else {
                    0
                };
                let slot = sh.graph_slot_bytes(d).map(|s| s.to_vec());
                let graph = sh.file_graph(d);
                expected.insert((repo, dm.path), (flags, slot, graph));
            }
        }

        set.merge(dir.path(), 1).unwrap();
        assert_eq!(set.len(), 1);
        let compound = &set.shards()[0];
        let (mut saw_raw, mut saw_zstd, mut saw_legacy) = (0usize, 0usize, 0usize);
        for (_, d, dm) in set.visible_docs() {
            let repo = &compound.meta().repos[dm.repo_id as usize];
            let (flags, slot, graph) = &expected[&(repo.clone(), dm.path.clone())];
            assert_eq!(
                compound.doc_flags(d),
                *flags,
                "flags preserved for {repo}:{}",
                dm.path
            );
            assert_eq!(compound.has_graph(d), (*flags & DOC_FLAG_HAS_GRAPH) != 0);
            if *flags & DOC_FLAG_HAS_GRAPH != 0 {
                assert_eq!(
                    compound.graph_slot_bytes(d),
                    slot.as_deref(),
                    "verbatim slot bytes preserved"
                );
                assert_eq!(compound.file_graph(d), *graph, "decoded graph identical");
            } else {
                assert_eq!(compound.file_graph(d), None);
            }
            if *flags & DOC_FLAG_GRAPH_ZSTD != 0 {
                saw_zstd += 1;
            } else if *flags & DOC_FLAG_HAS_GRAPH != 0 {
                saw_raw += 1;
            } else {
                saw_legacy += 1;
            }
        }
        assert!(
            saw_raw > 0 && saw_zstd > 0 && saw_legacy > 0,
            "raw={saw_raw} zstd={saw_zstd} legacy={saw_legacy}"
        );
    }

    /// Drop SYMBOL_ID_FST / SYMBOL_ID_POST (17/18) from `src`, simulating a
    /// graph shard written before stable-ID sections existed (or rewritten by
    /// an older compactor that ignores kinds > 16). `clear_meta` also removes
    /// `symbol_id_complete` from META JSON, as a pre-ID writer's META did.
    fn strip_symbol_id_sections(src: &Path, clear_meta: bool) -> PathBuf {
        use crate::format::{align8, encode_header, get_u32 as gu32, get_u64 as gu64, Header};
        let data = fs::read(src).unwrap();
        let hdr = format::decode_header(&data).unwrap();
        let mut bodies: Vec<(u32, Vec<u8>)> = Vec::new();
        for i in 0..hdr.section_count as usize {
            let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
            let k = gu32(&data, e);
            if k == kind::SYMBOL_ID_FST || k == kind::SYMBOL_ID_POST {
                continue;
            }
            let off = gu64(&data, e + 8) as usize;
            let len = gu64(&data, e + 16) as usize;
            let mut body = data[off..off + len].to_vec();
            if clear_meta && k == kind::META {
                let mut v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                v.as_object_mut().unwrap().remove("symbol_id_complete");
                body = serde_json::to_vec(&v).unwrap();
            }
            bodies.push((k, body));
        }
        let header = encode_header(&Header {
            section_count: bodies.len() as u32,
            doc_count: hdr.doc_count,
            created_unix: hdr.created_unix,
            flags: hdr.flags,
        });
        let mut out = Vec::new();
        out.extend_from_slice(&header);
        let dir_len = bodies.len() * format::DIR_ENTRY_LEN;
        let mut off = (format::HEADER_LEN + dir_len) as u64;
        let mut dir_entries = Vec::new();
        for (k, body) in &bodies {
            off = align8(off);
            dir_entries.push((*k, off, body.len() as u64));
            off += body.len() as u64;
        }
        for (k, o, l) in &dir_entries {
            put_u32(&mut out, *k);
            put_u32(&mut out, 0);
            put_u64(&mut out, *o);
            put_u64(&mut out, *l);
        }
        let mut pos = (format::HEADER_LEN + dir_len) as u64;
        for ((_, body), (_, o, _)) in bodies.iter().zip(dir_entries.iter()) {
            while pos < *o {
                out.push(0);
                pos += 1;
            }
            out.extend_from_slice(body);
            pos += body.len() as u64;
        }
        let path = src.with_file_name(format!("pre-id-{}.cidx", ulid::Ulid::new()));
        fs::write(&path, &out).unwrap();
        path
    }

    fn node_ids_in_graph(sh: &Shard, docid: u32) -> Vec<String> {
        let dm = sh.doc(docid).unwrap();
        let repo = &sh.meta().repos[dm.repo_id as usize];
        let g = sh.file_graph(docid).unwrap();
        let qnames = indexio_types::graph_qnames(&g);
        indexio_types::graph_ids(repo, &dm.path, &g, &qnames)
    }

    #[test]
    fn mixed_pre_id_and_id_shards_merge_byte_identically_and_flag_coverage() {
        for seed in [101u64, 202, 303] {
            let dir = tempfile::tempdir().unwrap();
            let mut rng = Lcg(seed);
            for k in 0..5u64 {
                let mut w = ShardWriter::new(dir.path()).unwrap();
                w.set_created_unix(1_700_000_000 + k * 10);
                let repos = vec!["alpha".to_string(), "beta".to_string()];
                for i in 0..25u32 {
                    let rid = rng.below(2) as u32;
                    let path = format!("src/f{}.rs", rng.below(35));
                    let (m, c, a, hg) = doc(&mut rng, rid, path, 30);
                    match (k + u64::from(i)) % 3 {
                        0 if hg => {
                            let raw = bincode::serialize(&a.graph).unwrap();
                            w.add_doc_with_graph_slot(&m, &c, &a, raw, DOC_FLAG_HAS_GRAPH, true, true)
                                .unwrap();
                        }
                        1 if hg => {
                            w.add_doc_with_graph(&m, &c, &a, true).unwrap();
                        }
                        _ => {
                            w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
                        }
                    }
                }
                let p = w.finish(&repos).unwrap();
                if k % 2 == 1 {
                    // pre-ID shard: sections 17/18 gone, half with META flag removed too
                    let clear_meta = k != 3;
                    strip_symbol_id_sections(&p, clear_meta);
                    fs::remove_file(&p).unwrap();
                } else {
                    Shard::open(&p).unwrap().delete_docs(&[1, 2]).unwrap();
                }
            }
            let mut set = ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(set.len(), 5);
            assert!(!set.symbol_id_index_complete());
            assert!(set.symbol_id_lookup("s00000000000000000000000000000000").is_none());
            assert_same_compound(&set, 0, 5);
            assert_same_compound(&set, 1, 4);

            let before_docs = set.visible_docs().len();
            set.merge(dir.path(), 1).unwrap();
            assert_eq!(set.len(), 1);
            let comp = &set.shards()[0];
            assert_eq!(comp.doc_count() as usize, before_docs);
            assert!(!comp.meta().symbol_id_complete);
            assert!(!comp.has_symbol_id_index());
            assert_eq!(comp.symbol_id_postings("anything"), Vec::new());
            // ID sections are still present on disk (20 sections), only flagged incomplete
            assert_eq!(
                comp.section_slice(kind::SYMBOL_ID_FST).is_some(),
                true
            );
            assert!(comp.section_slice(kind::SYMBOL_ID_POST).is_some());
            // graph data itself is untouched
            assert!((0..comp.doc_count() as u32).any(|d| comp.has_graph(d)));

            // Second-generation merge with new ID-complete shards: an incomplete
            // input keeps the compound incomplete and never leaks partial hits.
            drop(set);
            {
                let mut w = ShardWriter::new(dir.path()).unwrap();
                w.set_created_unix(1_800_000_000);
                let (m, c, a, _) = doc(&mut rng, 0, "src/new.rs".into(), 40);
                w.add_doc(&m, &c, &a).unwrap();
                w.finish(&["alpha".into()]).unwrap();
            }
            let mut set2 = ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(set2.len(), 2);
            assert_same_compound(&set2, 0, 2);
            set2.merge(dir.path(), 1).unwrap();
            assert_eq!(set2.len(), 1);
            let comp2 = &set2.shards()[0];
            assert!(!comp2.has_symbol_id_index());
            assert!(!comp2.meta().symbol_id_complete);
        }
    }

    #[test]
    fn old_only_shards_stripped_of_17_18_report_incomplete_and_keep_graphs() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(77);
        let mut w = ShardWriter::new(dir.path()).unwrap();
        for i in 0..6u32 {
            let (m, c, a, _) = doc(&mut rng, 0, format!("src/{i}.rs"), 30);
            w.add_doc(&m, &c, &a).unwrap();
        }
        let p = w.finish(&["alpha".into()]).unwrap();
        let full = Shard::open(&p).unwrap();
        assert!(full.has_symbol_id_index());
        let sample_ids: Vec<(String, Vec<(u32, u32)>)> = (0..6)
            .filter(|&d| full.has_graph(d))
            .flat_map(|d| node_ids_in_graph(&full, d))
            .map(|id| (id.clone(), full.symbol_id_postings(&id)))
            .collect();
        assert!(!sample_ids.is_empty());
        assert!(sample_ids.iter().all(|(_, v)| !v.is_empty()));
        drop(full);

        let stripped = strip_symbol_id_sections(&p, true);
        fs::remove_file(&p).unwrap();
        fs::rename(&stripped, &p).unwrap();
        let old = Shard::open(&p).unwrap();
        assert!(!old.meta().symbol_id_complete);
        assert!(!old.has_symbol_id_index());
        assert!(old.has_graph(0));
        assert!(old.file_graph(0).is_some());
        for (id, _) in &sample_ids {
            assert!(old.symbol_id_postings(id).is_empty());
        }
    }

    #[test]
    fn streamed_merge_remaps_id_postings_without_decompressing_graph_slots() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(9);
        let mut w = ShardWriter::new(dir.path()).unwrap();
        for i in 0..4u32 {
            let (m, c, a, _) = doc(&mut rng, 0, format!("src/{i}.rs"), 20);
            w.add_doc(&m, &c, &a).unwrap();
        }
        let p = w.finish(&["alpha".into()]).unwrap();
        let orig = Shard::open(&p).unwrap();
        let expected: Vec<(String, Vec<(u32, u32)>)> = {
            let mut ids: Vec<String> = (0..4u32)
                .filter(|&d| orig.has_graph(d))
                .flat_map(|d| node_ids_in_graph(&orig, d))
                .collect();
            assert!(!ids.is_empty());
            ids.sort();
            ids.dedup();
            ids.into_iter()
                .map(|id| (id.clone(), orig.symbol_id_postings(&id)))
                .collect()
        };
        drop(orig);

        // Corrupt the first bytes of every graph slot in place, keeping offsets
        // valid so HAS_GRAPH / graph_bounds still pass and the ID index is intact.
        {
            let data = fs::read(&p).unwrap();
            let hdr = format::decode_header(&data).unwrap();
            let mut gd_range = (0usize, 0usize);
            for i in 0..hdr.section_count as usize {
                let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
                if u32::from_le_bytes(data[e..e + 4].try_into().unwrap()) == kind::GRAPH_DOC {
                    gd_range = (
                        u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize,
                        u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize,
                    );
                }
            }
            let (goff, glen) = gd_range;
            assert_eq!(
                u64::from_le_bytes(data[goff..goff + 8].try_into().unwrap()),
                40
            );
            let mut raw = data;
            for d in 0..4usize {
                let a = u64::from_le_bytes(
                    raw[goff + d * 8..goff + d * 8 + 8].try_into().unwrap(),
                ) as usize;
                let b = u64::from_le_bytes(
                    raw[goff + (d + 1) * 8..goff + (d + 1) * 8 + 8].try_into().unwrap(),
                ) as usize;
                assert!(b - a >= 8 && b <= glen);
                for byte in &mut raw[goff + a..goff + a + 8] {
                    *byte = 0xff;
                }
            }
            fs::write(&p, &raw).unwrap();
        }

        let corrupt = Shard::open(&p).unwrap();
        assert!(corrupt.has_symbol_id_index());
        for d in 0..4u32 {
            assert!(corrupt.has_graph(d));
            assert_eq!(corrupt.file_graph(d), None, "slot {d} must be corrupt");
        }
        let out_dir = tempfile::tempdir().unwrap();
        let c = write_compound(&[&corrupt], out_dir.path()).unwrap();
        let compound = Shard::open(&c.path).unwrap();
        assert!(compound.meta().symbol_id_complete);
        assert!(compound.has_symbol_id_index());
        for (id, hits) in &expected {
            assert_eq!(&compound.symbol_id_postings(id), hits, "id {id}");
        }
        for d in 0..4u32 {
            assert_eq!(compound.file_graph(d), None, "corrupt slot copied verbatim");
        }
    }

    fn strip_section_kinds(src: &Path, drop_kinds: &[u32], clear_meta_field: Option<&str>) -> PathBuf {
        use crate::format::{align8, encode_header, get_u32 as gu32, get_u64 as gu64, Header};
        let data = fs::read(src).unwrap();
        let hdr = format::decode_header(&data).unwrap();
        let mut bodies: Vec<(u32, Vec<u8>)> = Vec::new();
        for i in 0..hdr.section_count as usize {
            let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
            let k = gu32(&data, e);
            if drop_kinds.contains(&k) {
                continue;
            }
            let off = gu64(&data, e + 8) as usize;
            let len = gu64(&data, e + 16) as usize;
            let mut body = data[off..off + len].to_vec();
            if let Some(field) = clear_meta_field.filter(|_| k == kind::META) {
                let mut v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                v.as_object_mut().unwrap().remove(field);
                body = serde_json::to_vec(&v).unwrap();
            }
            bodies.push((k, body));
        }
        let header = encode_header(&Header {
            section_count: bodies.len() as u32,
            doc_count: hdr.doc_count,
            created_unix: hdr.created_unix,
            flags: hdr.flags,
        });
        let mut out = Vec::new();
        out.extend_from_slice(&header);
        let dir_len = bodies.len() * format::DIR_ENTRY_LEN;
        let mut off = (format::HEADER_LEN + dir_len) as u64;
        let mut dir_entries = Vec::new();
        for (k, body) in &bodies {
            off = align8(off);
            dir_entries.push((*k, off, body.len() as u64));
            off += body.len() as u64;
        }
        for (k, o, l) in &dir_entries {
            put_u32(&mut out, *k);
            put_u32(&mut out, 0);
            put_u64(&mut out, *o);
            put_u64(&mut out, *l);
        }
        let mut pos = (format::HEADER_LEN + dir_len) as u64;
        for ((_, body), (_, o, _)) in bodies.iter().zip(dir_entries.iter()) {
            while pos < *o {
                out.push(0);
                pos += 1;
            }
            out.extend_from_slice(body);
            pos += body.len() as u64;
        }
        fs::write(src, &out).unwrap();
        src.to_path_buf()
    }

    #[test]
    fn casefold_mixed_optout_stripped_and_current_shards_merge_byte_identically() {
        for seed in [11u64, 42, 1234] {
            let dir = tempfile::tempdir().unwrap();
            let mut rng = Lcg(seed);
            for k in 0..6u64 {
                let mut w = ShardWriter::new(dir.path()).unwrap();
                w.set_created_unix(1_700_000_000 + k * 10);
                let casefold_on = !matches!(k, 1 | 3 | 4);
                w.set_casefold_index(casefold_on);
                let repos = vec!["alpha".to_string(), "beta".to_string()];
                for _i in 0..30u32 {
                    let rid = rng.below(2) as u32;
                    let path = format!("src/f{}.rs", rng.below(40));
                    let (m, c, mut a, hg) = doc(&mut rng, rid, path, 40);
                    for g in &mut a.ngrams {
                        for b in g.iter_mut() {
                            if rng.below(2) == 0 {
                                *b = b.to_ascii_uppercase();
                            }
                        }
                    }
                    w.add_doc_with_graph(&m, &c, &a, hg).unwrap();
                }
                let p = w.finish(&repos).unwrap();
                if k == 3 {
                    strip_section_kinds(&p, &[kind::CASEFOLD_NGRAM_FST, kind::CASEFOLD_NGRAM_POST], Some("casefold_complete"));
                } else if k == 4 {
                    Shard::open(&p).unwrap().delete_docs(&[0, 1, 5]).unwrap();
                } else {
                    Shard::open(&p).unwrap().delete_docs(&[2, 3]).unwrap();
                }
            }
            let mut set = ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(set.len(), 6);
            assert!(!set.casefold_index_complete());
            assert!(set.casefold_posting_doc_ids_complete(b"abc").is_none());
            assert!(set.casefold_posting_docs_complete(b"abc").is_none());
            assert_same_compound(&set, 0, 6);
            assert_same_compound(&set, 1, 5);
            assert_same_compound(&set, 2, 5);

            set.merge(dir.path(), 1).unwrap();
            assert_eq!(set.len(), 1);
            let comp = &set.shards()[0];
            assert!(!comp.meta().casefold_complete);
            assert!(!comp.has_casefold_index());
            assert!(comp.casefold_posting_doc_ids(b"fn ").is_empty());
            assert_eq!(comp.casefold_posting_bytes(b"fn "), 0);
            assert!(comp.casefold_postings(b"fn ").is_none());
            assert!(comp.postings(b"fn ").is_some());

            {
                let mut w = ShardWriter::new(dir.path()).unwrap();
                w.set_created_unix(1_800_000_000);
                let (m, c, a, _) = doc(&mut rng, 0, "src/extra.rs".into(), 50);
                w.add_doc(&m, &c, &a).unwrap();
                w.finish(&["alpha".into()]).unwrap();
            }
            drop(set);
            let mut set2 = ShardSet::open_dir(dir.path()).unwrap();
            assert_eq!(set2.len(), 2);
            assert_same_compound(&set2, 0, 2);
            set2.merge(dir.path(), 1).unwrap();
            assert!(!set2.shards()[0].has_casefold_index());
            assert!(set2.casefold_posting_doc_ids_complete(b"fn").is_none());
        }
    }

    #[test]
    fn casefold_superseded_incomplete_inputs_and_tombstoned_inputs_keep_complete_flag() {
        // Shard 0 (oldest, opt-out casefold) only holds src/same.rs, which
        // shard 1 (casefold on) supersedes: after dedup shard 0 contributes
        // zero kept docs, so the compound is genuinely 100% folded-covered.
        let dir2 = tempfile::tempdir().unwrap();
        for (k, cf) in [(0u64, false), (1, true), (2, true)] {
            let mut w = ShardWriter::new(dir2.path()).unwrap();
            w.set_casefold_index(cf);
            w.set_created_unix(1_700_000_000 + k);
            let (m, c, a, _) = make_named_art("src/same.rs", k);
            if k < 2 {
                w.add_doc(&m, &c, &a).unwrap();
            } else {
                let (m2, c2, a2, _) = make_named_art("src/other.rs", k + 10);
                w.add_doc(&m2, &c2, &a2).unwrap();
            }
            w.finish(&["r".into()]).unwrap();
        }
        let set = ShardSet::open_dir(dir2.path()).unwrap();
        assert!(!set.casefold_index_complete(), "opt-out oldest shard still open in set");
        assert_same_compound(&set, 0, 3);
        let dir3 = tempfile::tempdir().unwrap();
        let c = write_compound(&set.shards().iter().collect::<Vec<_>>(), dir3.path()).unwrap();
        let comp = Shard::open(&c.path).unwrap();
        assert!(comp.has_casefold_index(), "compound only kept docs from complete shards");
        drop(comp);

        // Same, but shard 0's docs all tombstoned (dropped by merge).
        let mut tomb_shard = Shard::open(set.shards().iter().find(|s| !s.has_casefold_index()).unwrap().path()).unwrap();
        tomb_shard.delete_docs(&[0]).unwrap();
        drop(tomb_shard);
        drop(set);
        let set = ShardSet::open_dir(dir2.path()).unwrap();
        let c2 = write_compound(&set.shards().iter().collect::<Vec<_>>(), dir3.path()).unwrap();
        assert!(Shard::open(&c2.path).unwrap().has_casefold_index());
    }

    fn make_named_art(path: &str, seed: u64) -> (indexio_types::DocMeta, Vec<u8>, indexio_types::ExtractedArtifact, bool) {
        let content = format!("Hello World {seed} UPPER lower mixed Größe\n").into_bytes();
        let mut ngrams = Vec::new();
        for i in 0..=content.len() - 3 {
            ngrams.push(content[i..i + 3].to_vec());
        }
        ngrams.sort();
        ngrams.dedup();
        let m = indexio_types::DocMeta {
            blob: indexio_types::BlobId::from_content(&content),
            repo_id: 0,
            path: path.to_string(),
            lang: indexio_types::Lang::Rust,
            raw_len: content.len() as u32,
        };
        let art = indexio_types::ExtractedArtifact {
            ngrams,
            symbols: Vec::new(),
            calls: Vec::new(),
            raw_len: content.len() as u32,
            lang: indexio_types::Lang::Rust,
            graph: FileGraph::default(),
        };
        (m, content, art, true)
    }

    #[test]
    fn casefold_complete_merge_answers_match_and_need_no_ngram_sections() {
        use indexio_core::grams::{extract, CommonGrams};
        let dir = tempfile::tempdir().unwrap();
        for k in 0..3u64 {
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_casefold_index(true);
            w.set_created_unix(1_700_000_000 + k);
            for i in 0..15u32 {
                let content = format!("Fn AlphaBeta {k} {i} GAMMA delta \u{00c4}\n").into_bytes();
                let mut a = indexio_types::ExtractedArtifact::default();
                a.ngrams = extract(&content, &CommonGrams::empty());
                a.lang = indexio_types::Lang::Rust;
                a.raw_len = content.len() as u32;
                let m = indexio_types::DocMeta {
                    blob: indexio_types::BlobId::from_content(&content),
                    repo_id: 0,
                    path: format!("src/{k}_{i}.rs"),
                    lang: indexio_types::Lang::Rust,
                    raw_len: content.len() as u32,
                };
                w.add_doc(&m, &content, &a).unwrap();
            }
            w.finish(&["r".into()]).unwrap();
        }
        let mut set = ShardSet::open_dir(dir.path()).unwrap();
        assert!(set.casefold_index_complete());

        // Build expected directly from visible docs by (si, docid) -> (repo, path).
        let mut expected: BTreeMap<Vec<u8>, BTreeSet<(String, String)>> = BTreeMap::new();
        for (si, d, dm) in set.visible_docs() {
            let content = set.content(si, d).unwrap();
            let mut lower = content.clone();
            lower.make_ascii_lowercase();
            let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
            for g in extract(&lower, &CommonGrams::empty()) {
                expected.entry(g).or_default().insert((repo.clone(), dm.path.clone()));
            }
        }
        assert!(!expected.is_empty());
        let check_all = |set: &ShardSet, expected: &BTreeMap<Vec<u8>, BTreeSet<(String, String)>>| {
            for (g, want) in expected {
                let mut got = BTreeSet::new();
                for (si, d, _pos) in set.casefold_posting_docs(g) {
                    let dm = set.doc(si, d).unwrap();
                    let repo = &set.shard(si).unwrap().meta().repos[dm.repo_id as usize];
                    got.insert((repo.clone(), dm.path.clone()));
                }
                assert_eq!(&got, want, "folded gram {:?}", String::from_utf8_lossy(g));
                assert!(set.casefold_posting_bytes(g) > 0);
            }
        };
        check_all(&set, &expected);
        set.merge(dir.path(), 1).unwrap();
        assert_eq!(set.len(), 1);
        assert!(set.casefold_index_complete());
        check_all(&set, &expected);
    }

    #[test]
    fn casefold_streamed_merge_remaps_casefold_sections_without_ngram_sections() {
        use indexio_core::grams::{extract, CommonGrams};
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for k in 0..3u64 {
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_casefold_index(true);
            for i in 0..10u32 {
                let content = format!("HelloHeLLo {k} {i} Größe UTF8 0x9F\n").into_bytes();
                let mut a = indexio_types::ExtractedArtifact::default();
                a.ngrams = extract(&content, &CommonGrams::empty());
                let m = indexio_types::DocMeta {
                    blob: indexio_types::BlobId::from_content(&content),
                    repo_id: 0,
                    path: format!("p{k}_{i}.rs"),
                    lang: indexio_types::Lang::Rust,
                    raw_len: content.len() as u32,
                };
                w.add_doc(&m, &content, &a).unwrap();
            }
            paths.push(w.finish(&["r".into()]).unwrap());
        }
        for p in &paths {
            strip_section_kinds(p, &[kind::NGRAM_FST, kind::NGRAM_POST], None);
        }
        drop(paths);
        let set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(set.len(), 3);
        assert!(set.casefold_index_complete());
        let out_dir = tempfile::tempdir().unwrap();
        let run: Vec<&Shard> = set.shards().iter().collect();
        let c = write_compound(&run, out_dir.path()).unwrap();
        let comp = Shard::open(&c.path).unwrap();
        assert!(comp.has_casefold_index());

        let mut expected: BTreeMap<Vec<u8>, BTreeSet<u32>> = BTreeMap::new();
        for d in 0..comp.doc_count() as u32 {
            let content = comp.content(d).unwrap();
            let mut lower = content.clone();
            lower.make_ascii_lowercase();
            for g in extract(&lower, &CommonGrams::empty()) {
                expected.entry(g).or_default().insert(d);
            }
        }
        for (g, want) in &expected {
            let got: BTreeSet<u32> = comp.casefold_posting_doc_ids(g).into_iter().collect();
            assert_eq!(&got, want);
            assert_eq!(comp.casefold_posting_doc_ids(g).len(), want.len());
        }
    }

    fn sample_compiler_doc(seed: u32) -> CompilerDoc {
        CompilerDoc {
            node_keys: vec![
                format!("scip . {seed} pkg mod#Foo#{}.()", seed % 3),
                "".to_string(),
                format!("scip . {seed} pkg mod#Foo#over+{}().", seed % 2),
            ],
            ref_keys: vec![
                format!("scip external pkg ext#Type#sym{seed}"),
                "lsif external://lib/Type.m".to_string(),
            ],
        }
    }

    #[test]
    fn compiler_service_mixed_slots_and_old_shards_merge_byte_identically() {
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Lcg(31415);
        for k in 0..5u64 {
            let mut w = ShardWriter::new(dir.path()).unwrap();
            w.set_created_unix(1_700_000_000 + k * 10);
            let repos = vec!["r0".to_string(), "r1".to_string()];
            for i in 0..22u32 {
                let slot = rng.below(30);
                let (mut m, c, a, _) = doc(&mut rng, (i % 2) as u32, format!("src/f{slot}.rs"), 40);
                m.repo_id = i % 2;
                let opts = crate::DocWriteOptions {
                    has_graph: Some(m.path.len() % 3 != 0),
                    compiler: if i % 5 == 4 { None } else { Some(sample_compiler_doc(i + (k as u32) * 100)) },
                    service_json: if i % 3 == 0 { None } else { Some(format!(r#"{{"svc":"http","port":{}}}"#, 8000 + i).into_bytes()) },
                    compress_compiler: i % 2 == 0,
                    compress_service: i % 4 == 0,
                };
                w.add_doc_with_options(&m, &c, &a, &opts).unwrap();
            }
            let p = w.finish(&repos).unwrap();
            if k == 2 || k == 4 {
                // pre-compiler shard without sections 21..24 (and clear flags on half? keep flags set to test safety)
                strip_section_kinds(&p, &[kind::COMPILER_DOC, kind::COMPILER_SYMBOL_FST, kind::COMPILER_SYMBOL_POST, kind::SERVICE_DOC, kind::COMPILER_REF_FST, kind::COMPILER_REF_POST], None);
            } else if k == 3 {
                // intermediate shard with compiler symbols/service (21..24) but no reverse refs (25/26)
                strip_section_kinds(&p, &[kind::COMPILER_REF_FST, kind::COMPILER_REF_POST], None);
            } else {
                Shard::open(&p).unwrap().delete_docs(&[0, 1]).unwrap();
            }
        }
        let mut set = ShardSet::open_dir(dir.path()).unwrap();
        assert_eq!(set.len(), 5);
        assert_same_compound(&set, 0, 5);
        assert_same_compound(&set, 1, 4);
        assert_same_compound(&set, 2, 5);
        let before = set.visible_docs().len();
        set.merge(dir.path(), 1).unwrap();
        assert_eq!(set.len(), 1);
        let comp = &set.shards()[0];
        assert_eq!(comp.doc_count() as usize, before);
        // Partial compiler coverage preserved: some docs have facts, some don't
        let (mut with_c, mut without_c, mut with_s) = (0, 0, 0);
        for (_, d, _dm) in set.visible_docs() {
            if set.has_compiler(0, d) { with_c += 1; } else { without_c += 1; }
            if set.has_service(0, d) { with_s += 1; }
            assert_eq!(comp.compiler_doc(d).is_some(), comp.has_compiler(d));
        }
        assert!(with_c > 0 && without_c > 0 && with_s > 0, "c={with_c} nc={without_c} s={with_s}");
        // Remapped postings resolve to live docs whose compiler_doc holds the queried key
        let cd_key = (0..comp.doc_count() as u32)
            .filter_map(|d| comp.compiler_doc(d))
            .find(|c| !c.node_keys[0].is_empty())
            .map(|c| c.node_keys[0].clone())
            .unwrap();
        let hits = set.compiler_symbol_postings(&cd_key);
        assert!(!hits.is_empty());
        for (si, d, ni) in hits {
            assert_eq!(set.compiler_doc(si, d).unwrap().node_keys[ni as usize], cd_key);
        }
    }

    #[test]
    fn merge_copies_compiler_service_and_remapped_postings_without_decoding_slots() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = ShardWriter::new(dir.path()).unwrap();
        let mut keys_by_doc = Vec::new();
        for i in 0..4u32 {
            let content = format!("fn body_{i}() {{}}\n").into_bytes();
            let art = indexio_types::ExtractedArtifact {
                raw_len: content.len() as u32,
                lang: Lang::Rust,
                graph: FileGraph {
                    nodes: (0..2).map(|ni| GraphNode {
                        parent: None, name: format!("n{ni}"), qualified_name: format!("n{ni}"),
                        kind: indexio_types::SymbolKind::Fn, start_byte: 0, end_byte: 4,
                        start_line: 1, end_line: 1, col: 0, end_col: 4, signature: String::new(),
                        param_count: 0, flags: 0,
                    }).collect(),
                    refs: Vec::new(), imports: Vec::new(),
                },
                ..Default::default()
            };
            let dm = indexio_types::DocMeta {
                blob: indexio_types::BlobId::from_content(&content), repo_id: 0,
                path: format!("src/c{i}.rs"), lang: Lang::Rust, raw_len: content.len() as u32,
            };
            let cd = CompilerDoc {
                node_keys: vec![format!("compiler#key#{i}"), format!("shared#key")],
                ref_keys: vec![format!("external#ref#{i}")],
            };
            let json = format!(r#"{{"doc":{i},"route":"/api/{i}"}}"#).into_bytes();
            w.add_doc_with_extensions(&dm, &content, &art, true, Some(&cd), Some(&json)).unwrap();
            keys_by_doc.push(cd.node_keys);
        }
        let p = w.finish(&["r".into()]).unwrap();

        // Corrupt GRAPH_DOC slot 0 and COMPILER_DOC slots 0 and 1 in place (offsets intact)
        {
            let data = fs::read(&p).unwrap();
            let hdr = format::decode_header(&data).unwrap();
            let mut ranges = HashMap::new();
            for i in 0..hdr.section_count as usize {
                let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
                let k = u32::from_le_bytes(data[e..e + 4].try_into().unwrap());
                ranges.insert(k, (u64::from_le_bytes(data[e + 8..e + 16].try_into().unwrap()) as usize, u64::from_le_bytes(data[e + 16..e + 24].try_into().unwrap()) as usize));
            }
            let mut raw = data;
            let corrupt_slot = |sect: u32, slot_idx: usize, raw_bytes: &mut Vec<u8>| {
                let goff = ranges[&sect].0;
                let a = u64::from_le_bytes(raw_bytes[goff + slot_idx * 8..goff + slot_idx * 8 + 8].try_into().unwrap()) as usize;
                let b = u64::from_le_bytes(raw_bytes[goff + (slot_idx + 1) * 8..goff + (slot_idx + 1) * 8 + 8].try_into().unwrap()) as usize;
                assert!(b - a >= 8);
                for byte in &mut raw_bytes[goff + a..goff + a + 8] { *byte = 0xff; }
            };
            corrupt_slot(kind::GRAPH_DOC, 0, &mut raw);
            corrupt_slot(kind::COMPILER_DOC, 0, &mut raw);
            corrupt_slot(kind::COMPILER_DOC, 1, &mut raw);
            fs::write(&p, &raw).unwrap();
        }

        let src = Shard::open(&p).unwrap();
        assert!(src.has_compiler(0) && src.compiler_doc(0).is_none(), "slot 0 bounds ok but payload corrupt");
        assert!(src.has_compiler(2) && src.compiler_doc(2).is_some());
        assert!(src.file_graph(0).is_none(), "graph slot 0 corrupt");
        let before_shared: Vec<(u32, u32)> = src.compiler_symbol_postings("shared#key");

        let out_dir = tempfile::tempdir().unwrap();
        let comp_out = write_compound(&[&src], out_dir.path()).unwrap();
        drop(src);
        let comp = Shard::open(&comp_out.path).unwrap();
        // Compaction remapped postings without decoding graph/compiler payloads:
        // slot 0/1 still corrupt yet postings present and remapped to same docs
        assert_eq!(comp.compiler_symbol_postings("shared#key"), before_shared);
        assert_eq!(comp.compiler_doc(2).unwrap(), CompilerDoc {
            node_keys: vec!["compiler#key#2".into(), "shared#key".into()],
            ref_keys: vec!["external#ref#2".into()],
        });
        assert!(comp.compiler_doc(0).is_none(), "corrupt compiler slot copied verbatim");
        // Service JSON (uncorrupted) decoded identically from merged slots
        assert_eq!(comp.service_json(1), Some(br#"{"doc":1,"route":"/api/1"}"#.to_vec()));
    }
}
