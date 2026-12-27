use crate::model::{ColumnUnit, PositionEncoding, SourceRange};

/// Precomputed line start/end byte offsets for UTF-8 source text. Line contents
/// exclude trailing `\r\n` or `\n` terminators. A trailing newline produces an
/// empty final line at `text.len()`, matching LSP/SCIP position conventions.
pub(crate) struct LineIndex {
    line_starts: Vec<u32>,
    line_ends: Vec<u32>,
}

impl LineIndex {
    pub fn new(text: &str) -> Self {
        let mut line_starts = vec![0u32];
        let mut line_ends = Vec::new();
        let bytes = text.as_bytes();
        for (pos, _) in text.match_indices('\n') {
            let end = if pos > *line_starts.last().unwrap() as usize && bytes[pos - 1] == b'\r' {
                pos - 1
            } else {
                pos
            };
            line_ends.push(end as u32);
            line_starts.push((pos + 1) as u32);
        }
        line_ends.push(text.len() as u32);
        Self {
            line_starts,
            line_ends,
        }
    }

    pub fn line_count_u32(&self) -> u32 {
        self.line_starts.len().min(u32::MAX as usize) as u32
    }

    fn line_slice<'b>(&self, text: &'b str, line: u32) -> Option<(u32, &'b str)> {
        let ls = *self.line_starts.get(line as usize)?;
        let le = *self.line_ends.get(line as usize)?;
        Some((ls, &text[ls as usize..le as usize]))
    }

    pub fn byte_offset_at(
        &self,
        text: &str,
        line: u32,
        col: u32,
        encoding: PositionEncoding,
    ) -> Result<u32, PosConvertError> {
        let (ls, slice) = self
            .line_slice(text, line)
            .ok_or_else(|| PosConvertError::OutOfBounds(format!("line {line} out of bounds")))?;
        match encoding {
            PositionEncoding::Utf8 | PositionEncoding::Unspecified => {
                let c = col as usize;
                if c > slice.len() {
                    return Err(PosConvertError::OutOfBounds(format!(
                        "character {col} exceeds line byte length {}",
                        slice.len()
                    )));
                }
                if !slice.is_char_boundary(c) {
                    return Err(PosConvertError::MidCodepoint(format!(
                        "character {col} is not on a UTF-8 codepoint boundary"
                    )));
                }
                Ok(ls + col)
            }
            PositionEncoding::Utf16 => {
                let mut u16_units = 0u32;
                for (byte_idx, ch) in slice.char_indices() {
                    if u16_units == col {
                        return Ok(ls + byte_idx as u32);
                    }
                    u16_units += ch.len_utf16() as u32;
                    if u16_units > col {
                        return Err(PosConvertError::MidCodepoint(format!(
                            "UTF-16 character {col} splits a surrogate pair"
                        )));
                    }
                }
                if u16_units == col {
                    Ok(ls + slice.len() as u32)
                } else {
                    Err(PosConvertError::OutOfBounds(format!(
                        "UTF-16 character {col} exceeds line length {u16_units} code units"
                    )))
                }
            }
            PositionEncoding::Utf32 => {
                for (cp_idx, (byte_idx, _)) in slice.char_indices().enumerate() {
                    if cp_idx as u32 == col {
                        return Ok(ls + byte_idx as u32);
                    }
                }
                let total_cps = slice.chars().count() as u32;
                if total_cps == col {
                    Ok(ls + slice.len() as u32)
                } else {
                    Err(PosConvertError::OutOfBounds(format!(
                        "UTF-32 character {col} exceeds line length {total_cps} codepoints"
                    )))
                }
            }
        }
    }

    pub fn column_in_utf8_bytes(
        &self,
        text: &str,
        line: u32,
        col: u32,
        encoding: PositionEncoding,
    ) -> Result<u32, PosConvertError> {
        let abs = self.byte_offset_at(text, line, col, encoding)?;
        let ls = self.line_starts[line as usize];
        Ok(abs - ls)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PosConvertError {
    OutOfBounds(String),
    MidCodepoint(String),
}

impl PosConvertError {
    pub fn is_mid_codepoint(&self) -> bool {
        matches!(self, PosConvertError::MidCodepoint(_))
    }

    pub fn message(&self) -> &str {
        match self {
            PosConvertError::OutOfBounds(m) | PosConvertError::MidCodepoint(m) => m,
        }
    }
}

/// Validate raw integer coordinates into half-open non-negative 32-bit
/// positions with `start <= end`.
pub(crate) fn validate_coords(
    start_line: i64,
    start_char: i64,
    end_line: i64,
    end_char: i64,
) -> Result<(u32, u32, u32, u32), String> {
    if start_line < 0 || start_char < 0 || end_line < 0 || end_char < 0 {
        return Err(format!(
            "negative coordinate: [{start_line}, {start_char}, {end_line}, {end_char}]"
        ));
    }
    if start_line > u32::MAX as i64
        || start_char > u32::MAX as i64
        || end_line > u32::MAX as i64
        || end_char > u32::MAX as i64
    {
        return Err(format!(
            "coordinate exceeds u32 range: [{start_line}, {start_char}, {end_line}, {end_char}]"
        ));
    }
    if end_line < start_line || (end_line == start_line && end_char < start_char) {
        return Err(format!(
            "inverted range: [{start_line}, {start_char}]..[{end_line}, {end_char}]"
        ));
    }
    Ok((
        start_line as u32,
        start_char as u32,
        end_line as u32,
        end_char as u32,
    ))
}

/// Convert validated raw coordinates into a normalized `SourceRange` and
/// compute absolute byte offsets whenever a `LineIndex` is available. Without
/// text, UTF-8 columns are exact and UTF-16/UTF-32 columns keep their unit.
pub(crate) fn convert_range(
    coords: (u32, u32, u32, u32),
    encoding: PositionEncoding,
    line_source: Option<(&str, &LineIndex)>,
) -> Result<SourceRange, PosConvertError> {
    let (sl, sc, el, ec) = coords;
    match line_source {
        Some((text, li)) => {
            let start_byte = li.byte_offset_at(text, sl, sc, encoding)?;
            let end_byte = li.byte_offset_at(text, el, ec, encoding)?;
            let start_col = li.column_in_utf8_bytes(text, sl, sc, encoding)?;
            let end_col = li.column_in_utf8_bytes(text, el, ec, encoding)?;
            Ok(SourceRange {
                start_line: sl,
                start_col,
                end_line: el,
                end_col,
                column_unit: ColumnUnit::Utf8Byte,
                start_byte: Some(start_byte),
                end_byte: Some(end_byte),
            })
        }
        None => {
            let unit = match encoding {
                PositionEncoding::Utf8 | PositionEncoding::Unspecified => ColumnUnit::Utf8Byte,
                PositionEncoding::Utf16 => ColumnUnit::Utf16CodeUnit,
                PositionEncoding::Utf32 => ColumnUnit::Utf32CodeUnit,
            };
            Ok(SourceRange {
                start_line: sl,
                start_col: sc,
                end_line: el,
                end_col: ec,
                column_unit: unit,
                start_byte: None,
                end_byte: None,
            })
        }
    }
}
