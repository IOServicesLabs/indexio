//! Shard: mmap reader with in-place tombstone updates.

use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use indexio_core::grams::CommonGrams;
use indexio_types::codec::{read_varint, PostingCursor};
use indexio_types::{BlobId, DocMeta, Lang};
use memmap2::MmapMut;
use roaring::RoaringBitmap;
use tracing::debug;

use crate::format::{
    self, get_u16, get_u32, get_u64, kind, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_GRAPH_ZSTD,
    DOC_FLAG_HAS_COMPILER, DOC_FLAG_HAS_GRAPH, DOC_FLAG_HAS_SERVICE, DOC_FLAG_SERVICE_ZSTD,
    DOC_REC_LEN, TOMBSTONES_LEN,
};
use crate::{invalid, CompilerDoc, FileGraph, ShardMeta};

/// How many grams `gram_stats` in META listed (shards up to 0.1.14).
const GRAM_STATS_TOP: usize = 10_000;

mod mmap_impl {
    use memmap2::MmapMut;

    /// Map a shard file read-write.
    ///
    /// # Safety (the only unsafe code in indexio-index)
    /// `memmap2` is unsafe because the OS cannot prevent another process
    /// from mutating the file while it is mapped. Shards are immutable
    /// after their atomic rename; the only in-place mutation is our own
    /// `delete_docs` (which writes through this same mapping), so the
    /// mapping cannot be invalidated by design. Callers never hold
    /// references across `delete_docs`.
    #[allow(unsafe_code)]
    pub fn map(file: &std::fs::File) -> std::io::Result<MmapMut> {
        unsafe { MmapMut::map_mut(file) }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DocRec {
    pub blob: [u8; 16],
    pub repo_id: u32,
    pub path_off: u32,
    pub path_len: u32,
    pub lang: u16,
    pub flags: u16,
    pub content_off: u64,
    pub content_len: u32,
    pub raw_len: u32,
}

pub struct Shard {
    path: PathBuf,
    mmap: MmapMut,
    doc_count: u64,
    created_unix: u64,
    /// Section (offset, len) indexed by section kind.
    sections: [Option<(usize, usize)>; kind::COUNT],
    /// Absolute offset of the STRINGS blob (after the repo table).
    strings_blob: usize,
    meta: ShardMeta,
    tomb: RoaringBitmap,
}

impl Shard {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let mmap = mmap_impl::map(&file)?;
        let hdr = format::decode_header(&mmap[..])?;
        let dir_len = hdr.section_count as usize * format::DIR_ENTRY_LEN;
        let dir_end = format::HEADER_LEN + dir_len;
        if mmap.len() < dir_end {
            return Err(invalid("shard: truncated section directory"));
        }
        let mut sections: [Option<(usize, usize)>; kind::COUNT] = [None; kind::COUNT];
        for i in 0..hdr.section_count as usize {
            let e = format::HEADER_LEN + i * format::DIR_ENTRY_LEN;
            let k = get_u32(&mmap, e) as usize;
            let off = get_u64(&mmap, e + 8) as usize;
            let len = get_u64(&mmap, e + 16) as usize;
            if off.checked_add(len).is_none_or(|end| end > mmap.len()) {
                return Err(invalid("shard: section out of bounds"));
            }
            if k < kind::COUNT {
                sections[k] = Some((off, len));
            }
        }
        for required in [kind::DOCS, kind::STRINGS, kind::CONTENT, kind::META] {
            if sections[required as usize].is_none() {
                return Err(invalid(format!("shard: missing section kind {required}")));
            }
        }

        let meta: ShardMeta = {
            let s = section_slice_raw(&mmap, &sections, kind::META)
                .ok_or_else(|| invalid("shard: missing META"))?;
            serde_json::from_slice(s).map_err(|e| invalid(format!("shard: bad META json: {e}")))?
        };
        if meta.doc_count != hdr.doc_count {
            return Err(invalid("shard: META doc_count disagrees with header"));
        }
        let tomb = match section_slice_raw(&mmap, &sections, kind::TOMBSTONES) {
            Some(s) => RoaringBitmap::deserialize_from(s)
                .map_err(|e| invalid(format!("shard: bad tombstones: {e}")))?,
            None => RoaringBitmap::new(),
        };
        let strings_blob = {
            let s = section_slice_raw(&mmap, &sections, kind::STRINGS)
                .ok_or_else(|| invalid("shard: missing STRINGS"))?;
            if s.len() < 4 {
                return Err(invalid("shard: STRINGS too small"));
            }
            let repo_count = get_u32(s, 0) as usize;
            let base = 4 + repo_count * 8;
            if s.len() < base {
                return Err(invalid("shard: STRINGS repo table truncated"));
            }
            sections[kind::STRINGS as usize].unwrap().0 + base
        };

        debug!(?path, docs = hdr.doc_count, "shard opened");
        Ok(Shard {
            path: path.to_path_buf(),
            mmap,
            doc_count: hdr.doc_count,
            created_unix: hdr.created_unix,
            sections,
            strings_blob,
            meta,
            tomb,
        })
    }

    pub(crate) fn section_slice(&self, k: u32) -> Option<&[u8]> {
        let (off, len) = self.sections.get(k as usize).copied().flatten()?;
        self.mmap.get(off..off.checked_add(len)?)
    }

    pub fn doc_count(&self) -> u64 {
        self.doc_count
    }

    pub(crate) fn created_unix(&self) -> u64 {
        self.created_unix
    }

    /// Size of the shard file (as mapped at open).
    pub(crate) fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn meta(&self) -> &ShardMeta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn rec(&self, docid: u32) -> Option<DocRec> {
        let docs = self.section_slice(kind::DOCS)?;
        let start = docid as usize * DOC_REC_LEN;
        let r = docs.get(start..start + DOC_REC_LEN)?;
        let mut blob = [0u8; 16];
        blob.copy_from_slice(&r[0..16]);
        Some(DocRec {
            blob,
            repo_id: get_u32(r, 16),
            path_off: get_u32(r, 20),
            path_len: get_u32(r, 24),
            lang: get_u16(r, 28),
            flags: get_u16(r, 30),
            content_off: get_u64(r, 32),
            content_len: get_u32(r, 40),
            raw_len: get_u32(r, 44),
        })
    }

    fn string_at(&self, off: u32, len: u32) -> Option<String> {
        let start = self.strings_blob.checked_add(off as usize)?;
        let end = start.checked_add(len as usize)?;
        let bytes = self.mmap.get(start..end)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Read a NUL-terminated string from the STRINGS blob (scope/caller).
    pub(crate) fn cstr_at(&self, off: u32) -> Option<String> {
        let start = self.strings_blob.checked_add(off as usize)?;
        let rest = self.mmap.get(start..)?;
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        Some(String::from_utf8_lossy(&rest[..end]).into_owned())
    }

    /// A doc's (shard-local repo id, path bytes) borrowed from the map: what
    /// the visible-docs scan dedupes on, without decoding the doc.
    pub(crate) fn doc_key(&self, docid: u32) -> Option<(u32, &[u8])> {
        if docid as u64 >= self.doc_count {
            return None;
        }
        let r = self.rec(docid)?;
        let start = self.strings_blob.checked_add(r.path_off as usize)?;
        let end = start.checked_add(r.path_len as usize)?;
        Some((r.repo_id, self.mmap.get(start..end)?))
    }

    pub fn doc(&self, docid: u32) -> Option<DocMeta> {
        if docid as u64 >= self.doc_count {
            return None;
        }
        let r = self.rec(docid)?;
        let path = self.string_at(r.path_off, r.path_len)?;
        Some(DocMeta {
            blob: BlobId(r.blob),
            repo_id: r.repo_id,
            path,
            lang: Lang::from_u16(r.lang),
            raw_len: r.raw_len,
        })
    }

    pub fn content(&self, docid: u32) -> io::Result<Vec<u8>> {
        let r = self
            .rec(docid)
            .filter(|_| (docid as u64) < self.doc_count)
            .ok_or_else(|| invalid(format!("shard: docid {docid} out of range")))?;
        let c = self
            .section_slice(kind::CONTENT)
            .ok_or_else(|| invalid("shard: missing CONTENT"))?;
        let start = r.content_off as usize;
        let frame = c
            .get(start..start + r.content_len as usize)
            .ok_or_else(|| invalid("shard: content frame out of bounds"))?;
        match &self.meta.zstd_dict {
            None => zstd::stream::decode_all(frame),
            Some(d) => {
                let mut dec = zstd::stream::Decoder::with_dictionary(frame, &d[..])?;
                let mut out = Vec::with_capacity(r.raw_len as usize);
                dec.read_to_end(&mut out)?;
                Ok(out)
            }
        }
    }

    /// Length-prefixed posting payload at `post_off` inside a POST section.
    pub(crate) fn posting_payload(&self, post_kind: u32, post_off: u64) -> Option<&[u8]> {
        let post = self.section_slice(post_kind)?;
        let off = post_off as usize;
        let len_bytes = post.get(off..off.checked_add(4)?)?;
        let len = u32::from_le_bytes(len_bytes.try_into().ok()?) as usize;
        post.get(off + 4..off.checked_add(4)?.checked_add(len)?)
    }

    fn fst_get(&self, fst_kind: u32, key: &[u8]) -> Option<u64> {
        let fst = self.section_slice(fst_kind)?;
        let map = fst::Map::new(fst).ok()?;
        map.get(key)
    }

    /// Byte length of the posting payload for `gram` (0 when absent): a
    /// decode-free proxy for its document frequency.
    pub fn posting_bytes(&self, gram: &[u8]) -> usize {
        let Some(off) = self.fst_get(kind::NGRAM_FST, gram) else {
            return 0;
        };
        self.posting_payload(kind::NGRAM_POST, off)
            .map_or(0, |p| p.len())
    }

    pub fn postings(&self, gram: &[u8]) -> Option<PostingCursor<'_>> {
        let off = self.fst_get(kind::NGRAM_FST, gram)?;
        let payload = self.posting_payload(kind::NGRAM_POST, off)?;
        Some(PostingCursor::new(payload))
    }

    /// Whether this shard carries a complete casefold trigram index: META
    /// `casefold_complete` set, both CASEFOLD_NGRAM sections present and the
    /// FST readable. False on pre-casefold shards, opt-out shards, stripped
    /// sections, and compounds with any kept doc from a non-casefold source.
    /// When false, callers must fall back to the case-variant union over the
    /// original NGRAM plane.
    pub fn has_casefold_index(&self) -> bool {
        self.meta.casefold_complete
            && self
                .section_slice(kind::CASEFOLD_NGRAM_FST)
                .is_some_and(|b| fst::Map::new(b).is_ok())
            && self.section_slice(kind::CASEFOLD_NGRAM_POST).is_some()
    }

    /// Byte length of the casefold posting payload for an ASCII-folded
    /// gram key (`0` when absent or `!has_casefold_index()`): decode-free
    /// rarity estimate on the folded plane. Raw (not tombstone-filtered),
    /// like [`posting_bytes`](Self::posting_bytes).
    pub fn casefold_posting_bytes(&self, folded_gram: &[u8]) -> usize {
        if !self.has_casefold_index() {
            return 0;
        }
        let Some(off) = self.fst_get(kind::CASEFOLD_NGRAM_FST, folded_gram) else {
            return 0;
        };
        self.posting_payload(kind::CASEFOLD_NGRAM_POST, off)
            .map_or(0, |p| p.len())
    }

    /// Raw casefold posting cursor for an ASCII-folded gram key; `None` when
    /// the shard lacks a complete casefold index or the key is absent. Raw
    /// (tombstones not filtered), same contract as
    /// [`postings`](Self::postings). Each doc appears at most once per key.
    pub fn casefold_postings(&self, folded_gram: &[u8]) -> Option<PostingCursor<'_>> {
        if !self.has_casefold_index() {
            return None;
        }
        let off = self.fst_get(kind::CASEFOLD_NGRAM_FST, folded_gram)?;
        let payload = self.posting_payload(kind::CASEFOLD_NGRAM_POST, off)?;
        Some(PostingCursor::new(payload))
    }

    /// Raw docids listed for `folded_gram` on this shard (unfiltered by
    /// tombstones, like reading [`casefold_postings`](Self::casefold_postings)
    /// to the end). Empty when incomplete or absent. Prefer
    /// `ShardSet::casefold_posting_doc_ids` for live-filtered fan-out.
    pub fn casefold_posting_doc_ids(&self, folded_gram: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(mut c) = self.casefold_postings(folded_gram) {
            while let Some(d) = c.next_docid() {
                out.push(d);
            }
        }
        out
    }

    /// Raw `(docid, positions)` entries for `folded_gram` (positions empty in
    /// shards written by this writer, as for NGRAM doc postings); tombstone
    /// filtering left to caller, empty when incomplete/absent.
    pub fn casefold_posting_docs(&self, folded_gram: &[u8]) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        if let Some(mut c) = self.casefold_postings(folded_gram) {
            while let Some(e) = c.next_entry() {
                out.push(e);
            }
        }
        out
    }

    pub fn symbol_postings(&self, name: &str) -> Vec<(u32, u8, u32, String)> {
        let mut out = Vec::new();
        let Some(off) = self.fst_get(kind::SYM_FST, name.as_bytes()) else {
            return out;
        };
        let Some(payload) = self.posting_payload(kind::SYM_POST, off) else {
            return out;
        };
        for (docid, line, kind, scope_off) in decode_sym_payload(payload) {
            let scope = self.cstr_at(scope_off).unwrap_or_default();
            out.push((docid, kind, line, scope));
        }
        out
    }

    pub fn call_postings(&self, callee: &str) -> Vec<(u32, String, u32)> {
        let mut out = Vec::new();
        let Some(off) = self.fst_get(kind::CALL_FST, callee.as_bytes()) else {
            return out;
        };
        let Some(payload) = self.posting_payload(kind::CALL_POST, off) else {
            return out;
        };
        for (docid, caller_off, line) in decode_call_payload(payload) {
            let caller = self.cstr_at(caller_off).unwrap_or_default();
            out.push((docid, caller, line));
        }
        out
    }

    /// Raw flags word of a doc record (0 for an out-of-range docid).
    pub fn doc_flags(&self, docid: u32) -> u16 {
        if docid as u64 >= self.doc_count {
            return 0;
        }
        self.rec(docid).map_or(0, |r| r.flags)
    }

    fn has_graph_flag(&self, docid: u32) -> bool {
        (docid as u64) < self.doc_count
            && self
                .rec(docid)
                .is_some_and(|r| r.flags & DOC_FLAG_HAS_GRAPH != 0)
    }

    fn slot_bounds(&self, section_kind: u32, docid: u32) -> Option<(usize, usize)> {
        if docid as u64 >= self.doc_count {
            return None;
        }
        let s = self.section_slice(section_kind)?;
        let table_len = (self.doc_count as usize).checked_add(1)?.checked_mul(8)?;
        if s.len() < table_len {
            return None;
        }
        let at = (docid as usize).checked_mul(8)?;
        let start = usize::try_from(get_u64(s, at)).ok()?;
        let end = usize::try_from(get_u64(s, at + 8)).ok()?;
        if start < table_len || start > end || end > s.len() {
            return None;
        }
        Some((start, end))
    }

    /// Byte range of docid's slot inside the GRAPH_DOC section, checked
    /// against the (n+1)-entry offset table and the section bounds.
    fn graph_bounds(&self, docid: u32) -> Option<(usize, usize)> {
        self.slot_bounds(kind::GRAPH_DOC, docid)
    }

    /// Verbatim GRAPH_DOC slot bytes for a graph-bearing doc (`HAS_GRAPH`
    /// flag set and slot offsets in bounds), without decompressing: raw
    /// bincode or one zstd frame depending on `DOC_FLAG_GRAPH_ZSTD`. Used by
    /// compaction to preserve source slots byte for byte.
    pub(crate) fn graph_slot_bytes(&self, docid: u32) -> Option<&[u8]> {
        if !self.has_graph(docid) {
            return None;
        }
        let (start, end) = self.graph_bounds(docid)?;
        self.section_slice(kind::GRAPH_DOC)?.get(start..end)
    }

    /// Whether this doc carries graph facts: HAS_GRAPH is set and GRAPH_DOC
    /// holds an in-bounds slot for it. Legacy docs and shards without graph
    /// sections return false — never "an empty graph".
    pub fn has_graph(&self, docid: u32) -> bool {
        self.has_graph_flag(docid) && self.graph_bounds(docid).is_some()
    }

    /// Decode the doc's `FileGraph`; `None` when the doc has no graph facts
    /// (legacy doc, missing GRAPH_DOC section, out-of-bounds offsets, or a
    /// corrupt zstd frame / corrupt bincode payload). Handles raw slots
    /// (`GRAPH_ZSTD` clear) and zstd-compressed slots (`GRAPH_ZSTD` set)
    /// transparently and is distinguishable from a present empty graph.
    pub fn file_graph(&self, docid: u32) -> Option<FileGraph> {
        let slot = self.graph_slot_bytes(docid)?;
        let raw: Cow<'_, [u8]> = if self.doc_flags(docid) & DOC_FLAG_GRAPH_ZSTD != 0 {
            Cow::Owned(decompress_graph_slot(slot)?)
        } else {
            Cow::Borrowed(slot)
        };
        bincode::deserialize(raw.as_ref()).ok()
    }

    /// Raw reference postings for a bare target name: `(docid, ref_idx)`
    /// where `ref_idx` indexes `file_graph(docid).refs`. Tombstone filtering
    /// is left to the caller (as for `symbol_postings`); entries of docs
    /// without graph data or out of doc range are dropped.
    pub fn ref_postings(&self, name: &str) -> Vec<(u32, u32)> {
        self.pair_postings(kind::REF_FST, kind::REF_POST, name.as_bytes())
    }

    /// Raw import postings for a module key (raw or one of the indexed
    /// normalized variants): `(docid, import_idx)` into `file_graph.imports`.
    pub fn import_postings(&self, key: &str) -> Vec<(u32, u32)> {
        self.pair_postings(kind::IMPORT_FST, kind::IMPORT_POST, key.as_bytes())
    }

    /// Whether this shard carries a complete, self-contained SYMBOL_ID index
    /// covering every `HAS_GRAPH` doc's graph nodes. False for shards written
    /// before sections 17/18 existed, for stripped sections, for compounds
    /// merged from inputs without complete ID indexes, and for an unreadable
    /// FST. When false, callers must fall back to scanning graph/legacy data.
    pub fn has_symbol_id_index(&self) -> bool {
        self.meta.symbol_id_complete
            && self
                .section_slice(kind::SYMBOL_ID_FST)
                .is_some_and(|b| fst::Map::new(b).is_ok())
            && self.section_slice(kind::SYMBOL_ID_POST).is_some()
    }

    /// Raw stable-symbol-ID postings: `(docid, node_idx)` where `node_idx`
    /// indexes `file_graph(docid).nodes` for a node whose stable ID equals
    /// `id` (`s` + 32 hex). Returns an empty list when [`has_symbol_id_index`]
    /// is false (never partial results). Tombstone filtering is left to the
    /// caller, as for `ref_postings`; `docid`s without the graph flag or out of
    /// range are dropped.
    ///
    /// [`has_symbol_id_index`]: Self::has_symbol_id_index
    pub fn symbol_id_postings(&self, id: &str) -> Vec<(u32, u32)> {
        if !self.has_symbol_id_index() {
            return Vec::new();
        }
        self.pair_postings(kind::SYMBOL_ID_FST, kind::SYMBOL_ID_POST, id.as_bytes())
    }

    fn pair_postings(&self, fst_kind: u32, post_kind: u32, key: &[u8]) -> Vec<(u32, u32)> {
        let Some(off) = self.fst_get(fst_kind, key) else {
            return Vec::new();
        };
        let Some(payload) = self.posting_payload(post_kind, off) else {
            return Vec::new();
        };
        decode_pair_payload(payload)
            .into_iter()
            .filter(|&(docid, _)| self.has_graph_flag(docid))
            .collect()
    }

    fn has_compiler_flag(&self, docid: u32) -> bool {
        (docid as u64) < self.doc_count
            && self
                .rec(docid)
                .is_some_and(|r| r.flags & DOC_FLAG_HAS_COMPILER != 0)
    }

    fn has_service_flag(&self, docid: u32) -> bool {
        (docid as u64) < self.doc_count
            && self
                .rec(docid)
                .is_some_and(|r| r.flags & DOC_FLAG_HAS_SERVICE != 0)
    }

    pub(crate) fn compiler_slot_bytes(&self, docid: u32) -> Option<&[u8]> {
        if !self.has_compiler(docid) {
            return None;
        }
        let (start, end) = self.slot_bounds(kind::COMPILER_DOC, docid)?;
        self.section_slice(kind::COMPILER_DOC)?.get(start..end)
    }

    pub(crate) fn service_slot_bytes(&self, docid: u32) -> Option<&[u8]> {
        if !self.has_service(docid) {
            return None;
        }
        let (start, end) = self.slot_bounds(kind::SERVICE_DOC, docid)?;
        self.section_slice(kind::SERVICE_DOC)?.get(start..end)
    }

    /// Whether reverse compiler reference sections (25/26) exist on this
    /// shard (informational: per-doc `compiler_ref_postings` simply returns
    /// empty on shards lacking them, and compaction remaps only present ones).
    pub fn has_compiler_ref_sections(&self) -> bool {
        self.section_slice(kind::COMPILER_REF_FST).is_some()
            && self.section_slice(kind::COMPILER_REF_POST).is_some()
    }

    /// Raw reverse compiler reference postings for an exact
    /// `CompilerDoc.ref_keys` target compiler symbol key: `(docid, ref_idx)`
    /// where `ref_idx` indexes `compiler_doc(docid).ref_keys` (aligned with
    /// `file_graph(docid).refs` when lengths match). Multiple refs in one doc
    /// to the same compiler key produce multiple `(docid, ref_idx)` entries.
    /// Only hits with an in-bounds `has_compiler` slot are returned; empty on
    /// old shards lacking sections 25/26. Tombstone/live filtering left to
    /// caller (or use `ShardSet::compiler_ref_postings`).
    pub fn compiler_ref_postings(&self, key: &str) -> Vec<(u32, u32)> {
        let Some(off) = self.fst_get(kind::COMPILER_REF_FST, key.as_bytes()) else {
            return Vec::new();
        };
        let Some(payload) = self.posting_payload(kind::COMPILER_REF_POST, off) else {
            return Vec::new();
        };
        decode_pair_payload(payload)
            .into_iter()
            .filter(|&(docid, _)| self.has_compiler(docid))
            .collect()
    }

    /// Whether COMPILER_DOC / COMPILER_SYMBOL sections (21–23) exist on this
    /// shard. Informational only: per-doc coverage is always indicated by
    /// `has_compiler(docid)` / `has_compiler_flag`, never required shard-wide.
    pub fn has_compiler_sections(&self) -> bool {
        self.section_slice(kind::COMPILER_DOC).is_some()
            && self.section_slice(kind::COMPILER_SYMBOL_FST).is_some()
            && self.section_slice(kind::COMPILER_SYMBOL_POST).is_some()
    }

    /// Whether doc carries compiler facts (`HAS_COMPILER` flag set and
    /// in-bounds COMPILER_DOC slot). False for legacy docs and pre-compiler
    /// shards, and for tombstoned status (tombstones not checked here).
    pub fn has_compiler(&self, docid: u32) -> bool {
        self.has_compiler_flag(docid)
            && self.slot_bounds(kind::COMPILER_DOC, docid).is_some()
    }

    /// Decode the doc's `CompilerDoc` (zstd or raw bincode per
    /// `DOC_FLAG_COMPILER_ZSTD`), bounded to 128 MiB decompressed. `None` when
    /// flag clear, section missing, out-of-bounds/oversized slot, or corrupt
    /// payload. Distinguishes a present empty `CompilerDoc` from absence.
    pub fn compiler_doc(&self, docid: u32) -> Option<CompilerDoc> {
        let slot = self.compiler_slot_bytes(docid)?;
        let raw: Cow<'_, [u8]> = if self.doc_flags(docid) & DOC_FLAG_COMPILER_ZSTD != 0 {
            Cow::Owned(decompress_slot_bounded(slot, MAX_COMPILER_DECOMPRESSED)?)
        } else {
            if slot.len() as u64 > MAX_COMPILER_DECOMPRESSED {
                return None;
            }
            Cow::Borrowed(slot)
        };
        bincode::deserialize(raw.as_ref()).ok()
    }

    /// Raw compiler symbol postings for an exact `CompilerDoc.node_keys` key:
    /// `(docid, node_idx)` where `node_idx` indexes
    /// `compiler_doc(docid).node_keys` (aligned with `file_graph` nodes).
    /// Entries without `HAS_COMPILER` flag or out of doc range are dropped.
    /// Empty on old shards without sections 22/23. Tombstone/live filtering
    /// is left to caller (or use `ShardSet::compiler_symbol_postings`).
    pub fn compiler_symbol_postings(&self, key: &str) -> Vec<(u32, u32)> {
        let Some(off) = self.fst_get(kind::COMPILER_SYMBOL_FST, key.as_bytes()) else {
            return Vec::new();
        };
        let Some(payload) = self.posting_payload(kind::COMPILER_SYMBOL_POST, off) else {
            return Vec::new();
        };
        decode_pair_payload(payload)
            .into_iter()
            .filter(|&(docid, _)| self.has_compiler(docid))
            .collect()
    }

    /// Whether doc carries service JSON facts (`HAS_SERVICE` flag set and
    /// in-bounds SERVICE_DOC slot). Tombstones not checked here.
    pub fn has_service(&self, docid: u32) -> bool {
        self.has_service_flag(docid)
            && self.slot_bounds(kind::SERVICE_DOC, docid).is_some()
    }

    /// Raw (decompressed if needed) opaque UTF-8 JSON bytes from SERVICE_DOC,
    /// bounded to 64 MiB. Never parsed here (`indexio-types` / index crate do
    /// not depend on service-graph). `None` when flag clear, section missing,
    /// out-of-bounds/oversized, or corrupt zstd frame.
    pub fn service_json(&self, docid: u32) -> Option<Vec<u8>> {
        let slot = self.service_slot_bytes(docid)?;
        if self.doc_flags(docid) & DOC_FLAG_SERVICE_ZSTD != 0 {
            decompress_slot_bounded(slot, MAX_SERVICE_DECOMPRESSED)
        } else if slot.len() as u64 <= MAX_SERVICE_DECOMPRESSED {
            Some(slot.to_vec())
        } else {
            None
        }
    }

    pub fn tombstones(&self) -> &RoaringBitmap {
        &self.tomb
    }

    /// The tombstone bitmap as it is on disk RIGHT NOW (the mapping is
    /// shared, so another process's `delete_docs` shows up here), unlike
    /// [`tombstones`](Self::tombstones), which is the bitmap read at open.
    pub fn tombstones_on_disk(&self) -> RoaringBitmap {
        section_slice_raw(&self.mmap, &self.sections, kind::TOMBSTONES)
            .and_then(|s| RoaringBitmap::deserialize_from(s).ok())
            .unwrap_or_else(|| self.tomb.clone())
    }

    /// The `top` grams by document frequency, most frequent first (ties in
    /// gram order): (gram as lossy UTF-8, docs listed for it). What META
    /// carried as `gram_stats` up to 0.1.14, counted from the posting lists
    /// when asked for (one pass over the n-gram index) instead of stored in
    /// every shard and decoded by every open.
    pub fn gram_stats(&self, top: usize) -> Vec<(String, u64)> {
        use fst::Streamer;
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let Some(Ok(map)) = self.section_slice(kind::NGRAM_FST).map(fst::Map::new) else {
            return Vec::new();
        };
        // the `top` best (most docs first, then gram order) seen so far; the
        // heap's maximum is the one a better entry replaces
        let mut best: BinaryHeap<(Reverse<u64>, Vec<u8>)> =
            BinaryHeap::with_capacity(top.min(1 << 16) + 1);
        let mut stream = map.stream();
        while let Some((gram, off)) = stream.next() {
            let Some(payload) = self.posting_payload(kind::NGRAM_POST, off) else {
                continue;
            };
            let mut cursor = PostingCursor::new(payload);
            let mut docs = 0u64;
            while cursor.next_docid().is_some() {
                docs += 1;
            }
            if docs == 0 || top == 0 {
                continue;
            }
            if best.len() == top {
                let worst = best.peek().expect("top > 0");
                if (Reverse(docs), gram) >= (worst.0, worst.1.as_slice()) {
                    continue;
                }
                best.pop();
            }
            best.push((Reverse(docs), gram.to_vec()));
        }
        best.into_sorted_vec()
            .into_iter()
            .map(|(Reverse(docs), gram)| (String::from_utf8_lossy(&gram).into_owned(), docs))
            .collect()
    }

    pub fn common_grams(&self) -> CommonGrams {
        let stats: Vec<(Vec<u8>, u64)> = self
            .gram_stats(GRAM_STATS_TOP)
            .into_iter()
            .map(|(g, c)| (g.into_bytes(), c))
            .collect();
        CommonGrams::from_stats(&stats, self.doc_count, 0.005)
    }

    /// Rewrite the TOMBSTONES section in place (pre-sized 64KiB; error if
    /// the serialized bitmap no longer fits).
    pub fn delete_docs(&mut self, docids: &[u32]) -> io::Result<()> {
        // Several processes tombstone docs of one shard (each agent session
        // refreshes its own repo; a sync touches them all). The mapping is
        // shared, so the section holds whatever was written last: union
        // with it instead of with the bitmap read at open, or a
        // concurrent writer's deletions would be silently undone.
        let mut bm = match section_slice_raw(&self.mmap, &self.sections, kind::TOMBSTONES)
            .and_then(|s| RoaringBitmap::deserialize_from(s).ok())
        {
            Some(on_disk) => on_disk | &self.tomb,
            None => self.tomb.clone(),
        };
        for &d in docids {
            bm.insert(d);
        }
        let mut bytes = Vec::with_capacity(self.tomb.serialized_size().max(64));
        bm.serialize_into(&mut bytes)?;
        if bytes.len() > TOMBSTONES_LEN {
            return Err(invalid(format!(
                "shard: tombstone bitmap {} bytes exceeds 64KiB section",
                bytes.len()
            )));
        }
        let (off, len) = self.sections[kind::TOMBSTONES as usize]
            .ok_or_else(|| invalid("shard: missing TOMBSTONES section"))?;
        if len < TOMBSTONES_LEN
            || off
                .checked_add(TOMBSTONES_LEN)
                .is_none_or(|e| e > self.mmap.len())
        {
            return Err(invalid("shard: TOMBSTONES section smaller than 64KiB"));
        }
        self.mmap[off..off + bytes.len()].copy_from_slice(&bytes);
        for b in &mut self.mmap[off + bytes.len()..off + TOMBSTONES_LEN] {
            *b = 0;
        }
        self.mmap.flush_range(off, TOMBSTONES_LEN)?; // msync
        self.tomb = bm;
        Ok(())
    }

    /// All entries of an FST section as (key, post_off) (tests, and the
    /// in-memory merge the streaming one is compared with).
    #[cfg(test)]
    pub(crate) fn fst_entries(&self, fst_kind: u32) -> Vec<(Vec<u8>, u64)> {
        use fst::Streamer;
        let mut out = Vec::new();
        let Some(fst) = self.section_slice(fst_kind) else {
            return out;
        };
        let Ok(map) = fst::Map::new(fst) else {
            return out;
        };
        let mut stream = map.stream();
        while let Some((k, v)) = stream.next() {
            out.push((k.to_vec(), v));
        }
        out
    }
}

/// Per-file graph decompression ceiling (512 MiB): generous for one source
/// file's graph, but a corrupt/hostile frame cannot expand without bound.
const MAX_GRAPH_DECOMPRESSED: u64 = 512 << 20;
const MAX_COMPILER_DECOMPRESSED: u64 = 128 << 20;
const MAX_SERVICE_DECOMPRESSED: u64 = 64 << 20;

fn decompress_slot_bounded(slot: &[u8], max: u64) -> Option<Vec<u8>> {
    let mut dec = zstd::stream::Decoder::new(slot).ok()?;
    let mut out = Vec::new();
    let n = io::copy(&mut (&mut dec).take(max + 1), &mut out).ok()?;
    if n > max {
        return None;
    }
    Some(out)
}

fn decompress_graph_slot(slot: &[u8]) -> Option<Vec<u8>> {
    decompress_slot_bounded(slot, MAX_GRAPH_DECOMPRESSED)
}

fn section_slice_raw<'a>(
    mmap: &'a [u8],
    sections: &[Option<(usize, usize)>; kind::COUNT],
    k: u32,
) -> Option<&'a [u8]> {
    let (off, len) = sections[k as usize]?;
    mmap.get(off..off + len)
}

/// Decode a SYM payload: entries varint(doc_delta), varint(line), u8 kind,
/// varint(scope_off). Stops cleanly on truncation.
pub(crate) fn decode_sym_payload(payload: &[u8]) -> Vec<(u32, u32, u8, u32)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut prev = 0u32;
    while pos < payload.len() {
        let Some(delta) = read_varint(payload, &mut pos) else {
            break;
        };
        prev = prev.wrapping_add(delta as u32);
        let Some(line) = read_varint(payload, &mut pos) else {
            break;
        };
        let Some(&k) = payload.get(pos) else { break };
        pos += 1;
        let Some(scope_off) = read_varint(payload, &mut pos) else {
            break;
        };
        out.push((prev, line as u32, k, scope_off as u32));
    }
    out
}

/// Decode a CALL payload: entries varint(doc_delta), varint(caller_off),
/// varint(line).
pub(crate) fn decode_call_payload(payload: &[u8]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut prev = 0u32;
    while pos < payload.len() {
        let Some(delta) = read_varint(payload, &mut pos) else {
            break;
        };
        prev = prev.wrapping_add(delta as u32);
        let Some(caller_off) = read_varint(payload, &mut pos) else {
            break;
        };
        let Some(line) = read_varint(payload, &mut pos) else {
            break;
        };
        out.push((prev, caller_off as u32, line as u32));
    }
    out
}

/// Decode a REF / IMPORT payload: varint(doc_delta), varint(ref/import idx).
/// Stops cleanly on truncation or overflow (checked docid accumulation).
pub(crate) fn decode_pair_payload(payload: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut prev = 0u32;
    while pos < payload.len() {
        let Some(delta) = read_varint(payload, &mut pos) else {
            break;
        };
        let Ok(delta) = u32::try_from(delta) else {
            break;
        };
        let Some(next) = prev.checked_add(delta) else {
            break;
        };
        let Some(idx) = read_varint(payload, &mut pos) else {
            break;
        };
        let Ok(idx) = u32::try_from(idx) else { break };
        prev = next;
        out.push((prev, idx));
    }
    out
}
