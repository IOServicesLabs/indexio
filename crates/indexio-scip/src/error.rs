use std::io;

use thiserror::Error;

/// Hard failures that prevent reading an input stream at all: underlying I/O
/// errors or exceeding the global `max_input_bytes` byte budget.
///
/// Record-level corruption (a bad protobuf submessage, a malformed symbol
/// string, an invalid range, a broken LSIF JSON line or edge, or a truncated
/// top-level protobuf field) is reported in
/// [`crate::model::LoadOutput::diagnostics`] while valid records continue to
/// load and `NormalizedIndex::truncated` records lost data.
#[derive(Debug, Error)]
pub enum LoadError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("input exceeded maximum of {limit} bytes")]
    InputTooLarge { limit: u64 },

    #[error("malformed {format} top-level stream at byte offset {offset}: {message}")]
    MalformedStream {
        format: &'static str,
        offset: u64,
        message: String,
    },
}
