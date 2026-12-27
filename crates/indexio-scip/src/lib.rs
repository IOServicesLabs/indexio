//! Standalone normalized ingestion of compiler-generated **SCIP protobuf**
//! (`index.scip`) and **LSIF JSON** (`.lsif` NDJSON dump) indexes into a single
//! deterministic model designed for later `indexio` graph/symbol ingestion.
//!
//! # What is preserved
//! - **Compiler symbol identities**, not bare names: exact SCIP symbol strings
//!   plus structured `scheme`, `Package { manager, name, version }`, and
//!   ordered descriptors (`SymbolRecord::scip_symbol`); LSIF monikers with
//!   `scheme`, `identifier`, `uniqueness`, `kind`, unified across `attach`
//!   edges, with moniker-less ranges keyed by document and span.
//! - **Cross-package and cross-repository metadata**: `PackageInfo` records
//!   (manager/name/version/uri/repository), `RepositoryInfo` from LSIF `source`
//!   and `packageInformation`, `ProjectInfo` vertices, external SCIP symbols
//!   (`external_symbols` and symbols only seen via references), and external
//!   LSIF moniker symbols without local definitions.
//! - **Documentation & signatures**: SCIP `documentation`, `override_documentation`,
//!   `signature_documentation` (including hyperlink `SignatureReference`s), and
//!   LSIF `hoverResult` markup/code blocks and tag `detail`.
//! - **Occurrences and relationships**: definitions, references, declarations
//!   (SCIP `ForwardDefinition` / LSIF `declaration`), full role bitsets, and
//!   orthogonal SCIP `Relationship` flags (`is_reference`, `is_implementation`,
//!   `is_type_definition`, `is_definition`).
//!
//! # Relationship direction (SCIP convention, shared by both formats)
//! A `SymbolRelationship` on symbol `S` with `is_implementation: true` and
//! `target: T` means **`S` is an implementation of `T`** (`Dog -> Animal`).
//! [`NormalizedIndex::implementations_of`] finds implementors of an interface,
//! and [`NormalizedIndex::references_of`] finds reference sites for a symbol's
//! `is_reference` equivalence group.
//!
//! # Source ranges and position encodings
//! `SourceRange` lines are always 0-based (`start_line_1based()` provided).
//! Columns are converted to UTF-8 byte columns (`ColumnUnit::Utf8Byte`) whenever
//! the source encoding is UTF-8 or embedded text (`Document.text` or LSIF
//! base64 `document.contents`) is available to convert exactly. When text is
//! embedded, absolute `start_byte`/`end_byte` offsets are also computed. Without
//! text and with UTF-16/UTF-32 source positions, native code-unit columns are
//! preserved and stated explicitly via `ColumnUnit` and an Info diagnostic.
//!
//! # Local SCIP symbols
//! SCIP `local <id>` symbols are only unique within a `Document`. Their
//! `SymbolRecord::key` is `local:<document_path>:<id>` so `local 1` in two files
//! never conflates; `SymbolRecord::raw_symbol` retains the original string.
//!
//! # Bounded input and error model
//! - [`InputLimits::max_input_bytes`] (default 256 MiB) is a hard cap on slice,
//!   file, or `Read` stream bytes; exceeding it returns
//!   `Err(LoadError::InputTooLarge)`. `Read` streams never read more than
//!   `max_input_bytes` into buffers plus a single 1-byte overflow probe.
//! - SCIP protobuf top-level messages are streamed field-by-field with
//!   `CodedInputStream` push-limit framing (no whole-`Index` in-memory parse).
//!   Oversized or corrupt `Document`/`SymbolInformation` payloads are skipped
//!   within their declared byte bounds, reported as `Diagnostic`s, and the rest
//!   of the stream continues; truncated outer framing stops cleanly and marks
//!   `NormalizedIndex::truncated = true`.
//! - LSIF is parsed line-by-line with a bounded line buffer
//!   (`max_lsif_line_bytes`, default 8 MiB). Oversized lines are drained and
//!   reported; invalid UTF-8 lines, JSON syntax errors, bad IDs, dangling edges,
//!   duplicate IDs, unknown labels, and unsupported-but-valid LSIF features all
//!   produce explicit deduplicated/capped `Diagnostic`s.
//!
//! # Determinism
//! Output collections (`packages`, `symbols`, `files`, relationships, monikers,
//! definitions, occurrences, `diagnostics`) are sorted by canonical keys and
//! deduplicated, with no `HashMap` iteration order in output. Same input bytes
//! (and in normal cases reordered input lines/documents) produce byte-identical
//! `serde_json` output.
//!
//! # Integration with `indexio-types`
//! This crate intentionally has no path dependency on workspace crates so it
//! builds independently while performance workstreams modify them. Methods on
//! `NormalizedIndex`:
//! - `to_indexio_file_graph(path)` / `to_indexio_file_graphs()` return shapes
//!   mirroring `indexio_types::graph::*` plus exact `symbol_key` side channels.
//! - `FileRecord::blob_id` equals
//!   `indexio_types::BlobId::from_content(text.as_bytes()).hex()` when embedded
//!   text exists; `indexio_types::Lang::from_name(&file.language)` maps language
//!   strings (LSIF `languageId` like `rust`/`typescript` or SCIP `language`).

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub mod diagnostic;
pub mod error;
pub mod limits;
pub mod model;
pub mod projection;
pub mod symbol;

mod builder;
mod io_util;
mod lsif;
mod lsif_parse;
mod range;
mod scip;

pub use error::LoadError;
pub use limits::{InputLimits, ReadOptions};
pub use model::{
    ColumnUnit, DescriptorSuffix, FileRecord, IndexFormat, IndexMetadata, IndexStats, LoadOutput,
    Moniker, NormalizedIndex, OccurrenceRecord, OccurrenceRole, PackageInfo, PositionEncoding,
    ProjectInfo, RepositoryInfo, ScipDescriptor, ScipPackageRef, ScipSymbol, SignatureReference,
    SourceRange, SymbolKind, SymbolLocation, SymbolRecord, SymbolRelationship, ToolInfo,
};

use scip::{
    read_scip_from_reader, read_scip_from_slice,
};

/// Reads a SCIP protobuf `Index` from an in-memory slice.
pub fn read_scip_bytes(
    bytes: &[u8],
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    read_scip_from_slice(bytes, options.clone())
}

/// Reads a SCIP protobuf `Index` from a `Read` stream with `max_input_bytes`
/// enforcement and streaming per-document normalization.
pub fn read_scip_reader<R: Read>(
    reader: R,
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    read_scip_from_reader(reader, options.clone())
}

/// Opens and reads a SCIP protobuf index file from disk.
pub fn read_scip_path(
    path: impl AsRef<Path>,
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let file = File::open(path.as_ref())?;
    read_scip_reader(BufReader::new(file), options)
}

/// Reads an LSIF NDJSON dump from a UTF-8 string slice.
pub fn read_lsif_str(text: &str, options: &ReadOptions) -> Result<LoadOutput, LoadError> {
    read_lsif_bytes(text.as_bytes(), options)
}

/// Reads an LSIF NDJSON dump from a byte slice.
pub fn read_lsif_bytes(
    bytes: &[u8],
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    if bytes.len() as u64 > options.limits.max_input_bytes {
        return Err(LoadError::InputTooLarge {
            limit: options.limits.max_input_bytes,
        });
    }
    let slice = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    lsif::read_lsif_from_reader(slice, options.clone())
}

/// Reads an LSIF NDJSON dump from a `Read` stream with bounded line buffering
/// and `max_input_bytes` enforcement.
pub fn read_lsif_reader<R: Read>(
    reader: R,
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    lsif::read_lsif_from_reader(reader, options.clone())
}

/// Opens and reads an LSIF dump file from disk.
pub fn read_lsif_path(
    path: impl AsRef<Path>,
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let file = File::open(path.as_ref())?;
    read_lsif_reader(BufReader::new(file), options)
}

/// Format detection: first non-whitespace byte `{` selects LSIF NDJSON,
/// otherwise SCIP protobuf (SCIP `Index` starts with a protobuf tag, never
/// ASCII `{`). UTF-8 BOM on LSIF is skipped.
pub fn detect_format(bytes_prefix: &[u8]) -> IndexFormat {
    let s = if bytes_prefix.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes_prefix[3..]
    } else {
        bytes_prefix
    };
    match s.iter().copied().find(|b| !b.is_ascii_whitespace()) {
        Some(b'{') => IndexFormat::Lsif,
        _ => IndexFormat::Scip,
    }
}

/// Reads either format from a slice, auto-detected by leading byte.
pub fn read_auto_bytes(
    bytes: &[u8],
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    if bytes.len() as u64 > options.limits.max_input_bytes {
        return Err(LoadError::InputTooLarge {
            limit: options.limits.max_input_bytes,
        });
    }
    match detect_format(bytes) {
        IndexFormat::Lsif => read_lsif_bytes(bytes, options),
        IndexFormat::Scip => read_scip_bytes(bytes, options),
    }
}

/// Reads either format from a `Read` stream, peeking only buffered bytes for
/// format detection and never seeking.
pub fn read_auto_reader<R: Read>(
    reader: R,
    options: &ReadOptions,
) -> Result<LoadOutput, LoadError> {
    let mut buf_reader = BufReader::new(reader);
    let mut peeked: Vec<u8> = Vec::new();
    {
        let available = buf_reader.fill_buf()?;
        let take = available.len().min(512);
        peeked.extend_from_slice(&available[..take]);
    }
    match detect_format(&peeked) {
        IndexFormat::Lsif => lsif::read_lsif_from_reader(&mut buf_reader, options.clone()),
        IndexFormat::Scip => read_scip_from_reader(&mut buf_reader, options.clone()),
    }
}
