//! indexio-index: immutable single-file shard format — writer, mmap reader,
//! in-place tombstones, ShardSet fan-out and compaction (merge).
//!
//! Byte format:
//!   - magic "CIDXSHD1", 64-byte little-endian header, 24-byte directory
//!     entries, sections 8-byte aligned, kinds 1..=26. Readers ignore kinds
//!     above their known upper bound, and VERSION stays 1.
//!   - GRAPH_DOC (kind 12): (n+1) little-endian u64 offsets relative to the
//!     start of the section (first offset = (n+1)*8, last = section length),
//!     followed by one slot per doc. With `DOC_FLAG_HAS_GRAPH` set a slot is a
//!     `FileGraph` in bincode: raw when `DOC_FLAG_GRAPH_ZSTD` is clear (older
//!     graph shards) or one independent zstd frame when `DOC_FLAG_GRAPH_ZSTD`
//!     is set. Docs without `DOC_FLAG_HAS_GRAPH` hold raw
//!     `bincode(FileGraph::default())` and report absence via `has_graph` /
//!     `file_graph` rather than an empty graph.
//!   - REF_FST / REF_POST (13 / 14) and IMPORT_FST / IMPORT_POST (15 / 16):
//!     FST key -> u32 length-prefixed posting payload of
//!     `(varint(doc_delta), varint(ref_idx or import_idx))` entries, ordered
//!     by docid (repeats of one doc allowed with doc_delta 0). REF keys are
//!     bare `ref.name`; IMPORT keys are raw `import.module` plus conservative
//!     normalized variants.
//!   - SYMBOL_ID_FST / SYMBOL_ID_POST (17 / 18): FST key is the stable graph
//!     node ID (`s` + 32 hex chars from `indexio_types::compute_stable_id`) ->
//!     u32 length-prefixed posting payload of `(varint(doc_delta),
//!     varint(node_idx))` entries ordered by docid (doc_delta 0 repeats
//!     allowed), where `node_idx` indexes `file_graph(docid).nodes`. Only docs
//!     with `DOC_FLAG_HAS_GRAPH` are indexed. Coverage of all graph-bearing
//!     docs is signalled by `ShardMeta::symbol_id_complete`; readers must fall
//!     back to graph/legacy scans when it is false or sections 17/18 are absent.
//!   - CASEFOLD_NGRAM_FST / CASEFOLD_NGRAM_POST (19 / 20): same FST + block
//!     codec layout as NGRAM_FST / NGRAM_POST (4/5), with doc-only postings
//!     (`pos_count = 0`). Keys are the byte-wise ASCII-lowercased original
//!     distinct grams (for `CommonGrams::empty` trigrams, `to_ascii_lowercase`
//!     per byte; non-ASCII bytes unchanged), each distinct per doc. Only used
//!     when `ShardMeta::casefold_complete` and both sections are present.
//!   - COMPILER_DOC (21) and SERVICE_DOC (24): `(n+1)` u64 offset table plus
//!     per-doc slots like GRAPH_DOC. COMPILER_DOC slots are bincode
//!     `CompilerDoc` (zstd frame when `DOC_FLAG_COMPILER_ZSTD`, raw bincode
//!     when clear) for `DOC_FLAG_HAS_COMPILER` docs and
//!     `bincode(CompilerDoc::default())` otherwise. SERVICE_DOC slots are
//!     opaque UTF-8 JSON bytes (zstd frame when `DOC_FLAG_SERVICE_ZSTD`, raw
//!     bytes when clear) for `DOC_FLAG_HAS_SERVICE` docs and empty (0-byte)
//!     slots otherwise. `DOC_FLAG_COMPILER_ZSTD`/`SERVICE_ZSTD` are never set
//!     without their HAS_ bit.
//!   - COMPILER_SYMBOL_FST / COMPILER_SYMBOL_POST (22 / 23): exact non-empty
//!     `CompilerDoc.node_keys` string -> u32 length-prefixed payload of
//!     `(varint(doc_delta), varint(node_idx))` entries (same pair format as
//!     REF/SYMBOL_ID). Coverage is per doc via `HAS_COMPILER`, never a
//!     whole-set completeness promise: absent facts mean fallback.
//!   - COMPILER_REF_FST / COMPILER_REF_POST (25 / 26): exact non-empty
//!     `CompilerDoc.ref_keys` target compiler key -> u32 length-prefixed
//!     `(varint(doc_delta), varint(ref_idx))` entries (same pair format as
//!     COMPILER_SYMBOL). `ref_idx` indexes `compiler_doc(docid).ref_keys`
//!     (aligned with `FileGraph.refs` when lengths match). Per-doc coverage,
//!     no whole-set completeness gate; absent sections yield empty lists.
//!   - DOCS records:
//!     (blob[16], u32 repo_id, u32 path_off, u32 path_len, u16 lang,
//!     u16 flags, u64 content_off, u32 content_len, u32 raw_len); those
//!     fields sum to 48 bytes, so DOC_REC_LEN is 48.
//!   - content_off in a doc record is relative to the start of the CONTENT
//!     section. path_off/scope_off/caller_off are relative to the STRINGS
//!     blob (which starts after the repo table).
//!   - scope/caller strings are stored NUL-terminated in the STRINGS blob
//!     (their posting entries carry only an offset, no length).
//!   - TOMBSTONES is pre-sized to 64KiB: portable-serialized roaring bitmap
//!     at offset 0, zero-padded.

#![allow(clippy::type_complexity)]
#![deny(unsafe_code)]

mod format;
mod merge;
mod policy;
mod set;
mod shard;
mod writer;

pub use format::{
    kind, DOC_FLAG_COMPILER_ZSTD, DOC_FLAG_GRAPH_ZSTD, DOC_FLAG_HAS_COMPILER, DOC_FLAG_HAS_GRAPH,
    DOC_FLAG_HAS_SERVICE, DOC_FLAG_SERVICE_ZSTD,
};
pub use indexio_types::CompilerDoc;
pub use policy::{COMPACT_ABOVE, COMPACT_TO};
pub use set::{is_abandoned, ShardSet, Visibility};
pub use shard::Shard;
pub use writer::{
    cleanup_stale_spill_dirs, DocWriteOptions, ShardWriter, CASEFOLD_INDEX_ENV, DEFAULT_SPILL_BYTES,
    SPILL_BYTES_ENV, SPILL_THREADS_ENV,
};

// Re-exported: they appear in the public API.
pub use indexio_core::grams::CommonGrams;
pub use indexio_types::codec::PostingCursor;
pub use indexio_types::FileGraph;

use serde::{Deserialize, Serialize};

/// META section payload: UTF-8 JSON.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardMeta {
    pub repos: Vec<String>,
    pub doc_count: u64,
    pub total_raw_bytes: u64,
    /// Always empty. Shards up to 0.1.14 stored the top-10k grams by document
    /// frequency here (up to 100 kB of JSON per shard, 10k Strings in every
    /// process that opened it) and nothing but tests read them. The key stays
    /// in the JSON because 0.1.14 refuses a META without it: it is written
    /// as `[]` and whatever an older shard carries is skipped on read.
    /// [`Shard::gram_stats`] computes the list from the postings on demand.
    #[serde(default, deserialize_with = "skip_value")]
    pub gram_stats: Vec<(String, u64)>,
    /// Trained zstd dictionary, base64-encoded in JSON. Present iff the
    /// shard was built from >100 docs and training succeeded.
    #[serde(default, with = "b64_opt")]
    pub zstd_dict: Option<Vec<u8>>,
    /// ISO-8601 UTC creation time.
    pub created: String,
    /// Whether SYMBOL_ID_FST / SYMBOL_ID_POST (kinds 17/18) contain the
    /// postings for every `HAS_GRAPH` document's graph nodes in this shard.
    /// False on shards written before kind 17/18 existed and on compounds
    /// merged from any input with an incomplete or absent ID index (merge
    /// remaps persisted ID postings without decompressing graphs). Readers
    /// must fall back to scanning graphs when this is false or either section
    /// is missing. Only graph-node `s` IDs are covered; `m` module IDs and
    /// legacy-only outline IDs are never indexed here.
    #[serde(default)]
    pub symbol_id_complete: bool,
    /// Whether CASEFOLD_NGRAM_FST / CASEFOLD_NGRAM_POST (kinds 19/20) hold the
    /// folded gram postings for every document in this shard. False on
    /// shards written before kind 19/20 existed, shards using the default
    /// casefold-off writer (opt-in plane; explicit set_casefold_index(true)
    /// or INDEXIO_CASEFOLD_INDEX=1|true|on|yes enables it), and compounds
    /// merged from inputs with an incomplete or absent casefold index
    /// (merge remaps persisted folded
    /// postings, never re-extracting source text). Query uses the folded
    /// plane only when this is true and sections 19/20 are present on every
    /// shard (`ShardSet::casefold_index_complete`); otherwise it falls back
    /// to the legacy case-variant union over NGRAM postings.
    #[serde(default)]
    pub casefold_complete: bool,
}

/// Deserialize a value by skipping it (nothing is allocated for it).
fn skip_value<'de, D: serde::Deserializer<'de>, T: Default>(d: D) -> Result<T, D::Error> {
    serde::de::IgnoredAny::deserialize(d)?;
    Ok(T::default())
}

/// base64 serde for `Option<Vec<u8>>` (zstd_dict is base64 in JSON).
mod b64_opt {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            None => s.serialize_none(),
            Some(bytes) => s.serialize_some(&STANDARD.encode(bytes)),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u8>>, D::Error> {
        let opt: Option<String> = Option::deserialize(d)?;
        opt.map(|s| STANDARD.decode(s).map_err(serde::de::Error::custom))
            .transpose()
    }
}

pub(crate) fn invalid(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// META as 0.1.14 declares it: `gram_stats` is a required key.
    #[derive(Deserialize)]
    struct Meta0114 {
        repos: Vec<String>,
        doc_count: u64,
        total_raw_bytes: u64,
        gram_stats: Vec<(String, u64)>,
        #[serde(default, with = "b64_opt")]
        zstd_dict: Option<Vec<u8>>,
        created: String,
    }

    #[test]
    fn gram_stats_of_an_older_shard_are_skipped_on_read() {
        let json = r#"{"repos":["a"],"doc_count":3,"total_raw_bytes":9,"gram_stats":[["abc",3],["bcd",2]],"zstd_dict":"AAEC","created":"2026-01-01T00:00:00Z"}"#;
        let m: ShardMeta = serde_json::from_str(json).unwrap();
        assert!(m.gram_stats.is_empty());
        assert_eq!((m.repos.len(), m.doc_count, m.total_raw_bytes), (1, 3, 9));
        assert_eq!(m.zstd_dict.as_deref(), Some(&[0u8, 1, 2][..]));
        // a META without the key reads too
        let m: ShardMeta =
            serde_json::from_str(r#"{"repos":[],"doc_count":0,"total_raw_bytes":0,"created":""}"#)
                .unwrap();
        assert!(m.gram_stats.is_empty() && m.zstd_dict.is_none());
    }

    #[test]
    fn meta_written_now_reads_as_0_1_14_expects() {
        let meta = ShardMeta {
            repos: vec!["a".into(), "b".into()],
            doc_count: 7,
            total_raw_bytes: 1234,
            gram_stats: Vec::new(),
            zstd_dict: Some(vec![9, 8, 7]),
            created: "2026-11-20T00:00:00Z".into(),
            symbol_id_complete: true,
            casefold_complete: true,
        };
        let json = serde_json::to_string(&meta).unwrap();
        assert!(json.contains(r#""gram_stats":[]"#), "{json}");
        // 0.1.14-shaped reader ignores symbol_id_complete; pre-ID META defaults it to false
        let old: Meta0114 = serde_json::from_str(&json).unwrap();
        let pre_id: ShardMeta = serde_json::from_str(&serde_json::to_string(&serde_json::json!({
            "repos": meta.repos,
            "doc_count": meta.doc_count,
            "total_raw_bytes": meta.total_raw_bytes,
            "gram_stats": [],
            "created": meta.created,
        })).unwrap()).unwrap();
        assert!(!pre_id.symbol_id_complete);
        assert!(!pre_id.casefold_complete);
        assert_eq!(old.repos, meta.repos);
        assert_eq!((old.doc_count, old.total_raw_bytes), (7, 1234));
        assert!(old.gram_stats.is_empty());
        assert_eq!(old.zstd_dict, meta.zstd_dict);
        assert_eq!(old.created, meta.created);
    }
}
