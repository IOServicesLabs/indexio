use serde::{Deserialize, Serialize};
use thiserror::Error;

use indexio_scip::model::{ColumnUnit, SourceRange};

#[derive(Clone, Debug)]
pub struct LineMap {
    line_starts: Vec<u32>,
    line_ends: Vec<u32>,
}

impl LineMap {
    /// Build line byte spans over raw source bytes; line contents exclude
    /// `\n` and preceding `\r`. A trailing newline adds an empty final line.
    pub fn new(source: &[u8]) -> Self {
        let mut line_starts = vec![0u32];
        let mut line_ends = Vec::new();
        for (pos, &b) in source.iter().enumerate() {
            if b == b'\n' {
                let last_start = *line_starts.last().unwrap() as usize;
                let end = if pos > last_start && source[pos - 1] == b'\r' {
                    pos - 1
                } else {
                    pos
                };
                line_ends.push(end as u32);
                line_starts.push((pos + 1) as u32);
            }
        }
        line_ends.push(source.len() as u32);
        Self {
            line_starts,
            line_ends,
        }
    }

    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    pub fn line_span_bytes(&self, line: u32) -> Option<(u32, u32)> {
        let ls = *self.line_starts.get(line as usize)?;
        let le = *self.line_ends.get(line as usize)?;
        Some((ls, le))
    }

    pub fn line_for_byte_offset(&self, byte_off: u32) -> u32 {
        let mut lo = 0usize;
        let mut hi = self.line_starts.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.line_starts[mid] <= byte_off {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo.saturating_sub(1) as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ByteSpan {
    pub start_line: u32,
    pub start_col: u32,
    pub end_line: u32,
    pub end_col: u32,
    pub start_byte: u32,
    pub end_byte: u32,
}

impl ByteSpan {
    pub fn start_line_1based(&self) -> u32 {
        self.start_line.saturating_add(1)
    }

    pub fn end_line_1based(&self) -> u32 {
        self.end_line.saturating_add(1)
    }

    pub fn len(&self) -> u32 {
        self.end_byte.saturating_sub(self.start_byte)
    }

    pub fn is_empty(&self) -> bool {
        self.start_byte == self.end_byte
    }

    pub fn to_source_range(&self) -> SourceRange {
        SourceRange {
            start_line: self.start_line,
            start_col: self.start_col,
            end_line: self.end_line,
            end_col: self.end_col,
            column_unit: ColumnUnit::Utf8Byte,
            start_byte: Some(self.start_byte),
            end_byte: Some(self.end_byte),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PositionError {
    #[error("position out of bounds: {0}")]
    OutOfBounds(String),
    #[error("position splits a multi-unit codepoint: {0}")]
    MidCodepoint(String),
    #[error("line is not valid UTF-8 for non-UTF-8 column conversion: {0}")]
    NonUtf8Line(String),
}

fn convert_char_position(
    line_bytes: &[u8],
    col: u32,
    unit: ColumnUnit,
    line: u32,
) -> Result<u32, PositionError> {
    match unit {
        ColumnUnit::Utf8Byte => {
            let c = col as usize;
            if c > line_bytes.len() {
                return Err(PositionError::OutOfBounds(format!(
                    "line {line} byte column {col} exceeds line byte length {}",
                    line_bytes.len()
                )));
            }
            if let Ok(s) = std::str::from_utf8(line_bytes) {
                if !s.is_char_boundary(c) {
                    return Err(PositionError::MidCodepoint(format!(
                        "line {line} UTF-8 byte column {col} is not a char boundary"
                    )));
                }
            }
            Ok(col)
        }
        ColumnUnit::Utf16CodeUnit => {
            let s = std::str::from_utf8(line_bytes).map_err(|_| {
                PositionError::NonUtf8Line(format!("line {line} is not valid UTF-8"))
            })?;
            let mut units = 0u32;
            for (byte_idx, ch) in s.char_indices() {
                if units == col {
                    return Ok(byte_idx as u32);
                }
                units += ch.len_utf16() as u32;
                if units > col {
                    return Err(PositionError::MidCodepoint(format!(
                        "line {line} UTF-16 column {col} splits surrogate pair"
                    )));
                }
            }
            if units == col {
                Ok(line_bytes.len() as u32)
            } else {
                Err(PositionError::OutOfBounds(format!(
                    "line {line} UTF-16 column {col} exceeds line length {units}"
                )))
            }
        }
        ColumnUnit::Utf32CodeUnit => {
            let s = std::str::from_utf8(line_bytes).map_err(|_| {
                PositionError::NonUtf8Line(format!("line {line} is not valid UTF-8"))
            })?;
            for (cp_idx, (byte_idx, _)) in s.char_indices().enumerate() {
                if cp_idx as u32 == col {
                    return Ok(byte_idx as u32);
                }
            }
            let total = s.chars().count() as u32;
            if total == col {
                Ok(line_bytes.len() as u32)
            } else {
                Err(PositionError::OutOfBounds(format!(
                    "line {line} UTF-32 column {col} exceeds line codepoint count {total}"
                )))
            }
        }
    }
}

/// Convert a `SourceRange` (in `range.column_unit` columns) to exact byte
/// offsets and UTF-8 byte columns on the supplied source bytes. Never clamps
/// out-of-bounds coordinates.
pub fn convert_source_range(
    line_map: &LineMap,
    source: &[u8],
    range: &SourceRange,
) -> Result<ByteSpan, PositionError> {
    let (sls, sle) = line_map.line_span_bytes(range.start_line).ok_or_else(|| {
        PositionError::OutOfBounds(format!("start line {} out of bounds ({} lines)", range.start_line, line_map.line_count()))
    })?;
    let (els, ele) = line_map.line_span_bytes(range.end_line).ok_or_else(|| {
        PositionError::OutOfBounds(format!("end line {} out of bounds ({} lines)", range.end_line, line_map.line_count()))
    })?;
    let sc_byte = convert_char_position(
        &source[sls as usize..sle as usize],
        range.start_col,
        range.column_unit,
        range.start_line,
    )?;
    let ec_byte = convert_char_position(
        &source[els as usize..ele as usize],
        range.end_col,
        range.column_unit,
        range.end_line,
    )?;
    let start_byte = sls + sc_byte;
    let end_byte = els + ec_byte;
    if end_byte < start_byte {
        return Err(PositionError::OutOfBounds(format!(
            "converted byte range inverted: {start_byte}..{end_byte}"
        )));
    }
    Ok(ByteSpan {
        start_line: range.start_line,
        start_col: sc_byte,
        end_line: range.end_line,
        end_col: ec_byte,
        start_byte,
        end_byte,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenMatch {
    pub line: u32,
    pub col: u32,
    pub start_byte: u32,
    pub end_byte: u32,
}

#[derive(Clone, Debug)]
pub struct TokenSearch {
    pub matches: Vec<TokenMatch>,
    pub truncated: bool,
}

pub fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_token_boundary(source: &[u8], start: usize, end: usize) -> bool {
    let before_ok = start == 0 || !is_ident_byte(source[start - 1]);
    let after_ok = end >= source.len() || !is_ident_byte(source[end]);
    before_ok && after_ok
}

/// Search for identifier-boundary occurrences of `token` on raw bytes,
/// stopping after `max_matches` with `truncated = true` if more exist.
pub fn find_token_candidates(
    line_map: &LineMap,
    source: &[u8],
    token: &str,
    max_matches: usize,
) -> TokenSearch {
    let tb = token.as_bytes();
    if tb.is_empty()
        || tb.len() > 256
        || token.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return TokenSearch {
            matches: Vec::new(),
            truncated: false,
        };
    }
    let mut matches = Vec::new();
    let mut i = 0usize;
    let first = tb[0];
    while i + tb.len() <= source.len() {
        let Some(rel) = source[i..].iter().position(|&b| b == first) else {
            break;
        };
        let pos = i + rel;
        if pos + tb.len() > source.len() {
            break;
        }
        if &source[pos..pos + tb.len()] == tb && is_token_boundary(source, pos, pos + tb.len()) {
            if matches.len() >= max_matches {
                return TokenSearch {
                    matches,
                    truncated: true,
                };
            }
            let line = line_map.line_for_byte_offset(pos as u32);
            let ls = line_map.line_span_bytes(line).map(|s| s.0).unwrap_or(0);
            matches.push(TokenMatch {
                line,
                col: (pos as u32) - ls,
                start_byte: pos as u32,
                end_byte: (pos + tb.len()) as u32,
            });
        }
        i = pos + 1;
    }
    TokenSearch {
        matches,
        truncated: false,
    }
}

/// Choose a re-anchored token candidate only when one position is strictly
/// best by `(line_distance, column_distance)` and search completeness suffices
/// to prove that. Ambiguous overloads/nearby duplicates return `None`.
pub fn choose_reanchor(
    search: &TokenSearch,
    original_line: u32,
    original_byte_col: u32,
) -> Option<TokenMatch> {
    if search.matches.is_empty() {
        return None;
    }
    let mut best_dist: Option<(u64, u64)> = None;
    let mut best_pos: Option<(u32, u32, TokenMatch)> = None;
    let mut ambiguous = false;
    for m in &search.matches {
        let ld = (m.line as u64).abs_diff(original_line as u64);
        let cd = (m.col as u64).abs_diff(original_byte_col as u64);
        let d = (ld, cd);
        match best_dist {
            None => {
                best_dist = Some(d);
                best_pos = Some((m.line, m.col, *m));
                ambiguous = false;
            }
            Some(bd) if d < bd => {
                best_dist = Some(d);
                best_pos = Some((m.line, m.col, *m));
                ambiguous = false;
            }
            Some(bd) if d == bd => {
                ambiguous = true;
            }
            _ => {}
        }
    }
    if ambiguous {
        return None;
    }
    if search.truncated && best_dist.map(|d| d.0).unwrap_or(1) > 0 {
        // Candidate cap cut off scanning before proving closest match.
        return None;
    }
    best_pos.map(|(_, _, m)| m)
}
