//! Machine-readable diagnostic codes emitted by the import planner.

pub const PATH_INVALID: &str = "plan.path_invalid";
pub const SECRET_PATH_SKIPPED: &str = "plan.secret_path_skipped";
pub const DUPLICATE_DOCUMENT_PATH: &str = "plan.duplicate_document_path";
pub const UNKNOWN_LANGUAGE: &str = "plan.unknown_language";
pub const RELATIONSHIP_LIMIT: &str = "plan.relationship_limit";
pub const DIAGNOSTIC_LIMIT: &str = "limit.diagnostics";
pub const MULTIPLE_DEFINITIONS_SAME_FILE: &str = "plan.multiple_definitions_same_file";
pub const SYMBOL_METADATA_MISSING: &str = "plan.symbol_metadata_missing";

pub const SOURCE_MISSING: &str = "source.missing";
pub const SOURCE_TOO_LARGE: &str = "source.too_large";
pub const SOURCE_BINARY_SKIPPED: &str = "source.binary_skipped";
pub const SOURCE_LOAD_ERROR: &str = "source.load_error";
pub const SOURCE_PATH_UNSAFE: &str = "source.path_unsafe";
pub const SOURCE_HASH_MISMATCH: &str = "source.hash_mismatch";
pub const SOURCE_TOKEN_MISMATCH: &str = "source.token_mismatch";
pub const SOURCE_STALE_REANCHORED: &str = "source.stale_reanchored";
pub const SOURCE_STALE_DROPPED: &str = "source.stale_position_dropped";
pub const SOURCE_AMBIGUOUS_REANCHOR_DROPPED: &str = "source.ambiguous_reanchor_dropped";
pub const SOURCE_RANGE_OUT_OF_BOUNDS: &str = "source.range_out_of_bounds";
pub const SOURCE_POSITION_CONVERSION_FAILED: &str = "source.position_conversion_failed";
