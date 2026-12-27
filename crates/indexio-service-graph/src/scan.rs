use crate::model::{FactMeta, Language, Position, Precision, SourceLocation, SourceRange};

pub(crate) struct LineIndex {
    starts: Vec<usize>,
}

impl LineIndex {
    pub(crate) fn new(source: &str) -> Self {
        let mut starts = vec![0];
        for (idx, byte) in source.bytes().enumerate() {
            if byte == b'\n' {
                starts.push(idx + 1);
            }
        }
        Self { starts }
    }

    pub(crate) fn position(&self, offset: usize) -> Position {
        let line_idx = match self.starts.binary_search(&offset) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        };
        Position {
            line: (line_idx + 1) as u32,
            column: (offset.saturating_sub(self.starts[line_idx])) as u32 + 1,
        }
    }
}

pub(crate) struct ExtractContext<'a> {
    pub repo: &'a str,
    pub path: String,
    pub source: &'a str,
    pub masked: String,
    pub language: Language,
    lines: LineIndex,
}

impl<'a> ExtractContext<'a> {
    pub(crate) fn new(
        repo: &'a str,
        path: &str,
        source: &'a str,
        masked: String,
        language: Language,
    ) -> Self {
        Self {
            repo,
            path: normalize_path(path),
            source,
            masked,
            language,
            lines: LineIndex::new(source),
        }
    }

    pub(crate) fn meta(
        &self,
        start: usize,
        end: usize,
        framework: &str,
        confidence: f32,
    ) -> FactMeta {
        let source_len = self.source.len();
        let mut s = start.min(source_len);
        let mut e = end.min(source_len).max(s);
        while s > 0 && !self.source.is_char_boundary(s) {
            s -= 1;
        }
        while e > s && !self.source.is_char_boundary(e) {
            e -= 1;
        }
        let evidence = self.source[s..e]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(220)
            .collect();
        FactMeta {
            location: SourceLocation {
                repo: self.repo.to_string(),
                path: self.path.clone(),
                range: SourceRange {
                    start_byte: s,
                    end_byte: e,
                    start: self.lines.position(s),
                    end: self.lines.position(e),
                },
            },
            language: self.language,
            framework: framework.to_string(),
            confidence: confidence.clamp(0.0, 1.0),
            precision: Precision::Heuristic,
            evidence,
        }
    }
}

pub(crate) fn normalize_path(path: &str) -> String {
    let mut normalized = path.replace('\\', "/");
    while let Some(rest) = normalized.strip_prefix("./") {
        normalized = rest.to_string();
    }
    while normalized.contains("//") {
        normalized = normalized.replace("//", "/");
    }
    normalized
}

pub(crate) fn floor_char_boundary(text: &str, offset: usize) -> usize {
    let mut boundary = offset.min(text.len());
    while !text.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

pub(crate) fn mask_comments(source: &str, slash: bool, hash: bool) -> String {
    mask_comments_inner(source, slash, hash, false)
}

pub(crate) fn mask_rust_comments(source: &str) -> String {
    mask_comments_inner(source, true, false, true)
}

fn mask_comments_inner(source: &str, slash: bool, hash: bool, rust_lifetimes: bool) -> String {
    let bytes = source.as_bytes();
    let mut out = bytes.to_vec();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'r' {
            if let Some((end, _, _)) = raw_string_bounds(source, i) {
                i = end;
                continue;
            }
        }
        if rust_lifetimes && bytes[i] == b'\'' {
            if let Some(end_ident) = rust_lifetime_end(bytes, i) {
                out[i] = b' ';
                i = end_ident;
                continue;
            }
        }
        if is_string_quote(bytes, i) {
            i = quoted_end(bytes, i).min(bytes.len());
            continue;
        }
        if slash && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
            continue;
        }
        if slash && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out[i] = b' ';
            out[i + 1] = b' ';
            i += 2;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    out[i] = b' ';
                    out[i + 1] = b' ';
                    i += 2;
                    break;
                }
                if bytes[i] != b'\n' && bytes[i] != b'\r' {
                    out[i] = b' ';
                }
                i += 1;
            }
            continue;
        }
        if hash && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| source.to_string())
}

fn raw_string_bounds(source: &str, start: usize) -> Option<(usize, usize, usize)> {
    let bytes = source.as_bytes();
    let mut j = start + 1;
    let mut hashes = 0;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'"' {
        return None;
    }
    let content_start = j + 1;
    let closing = format!("\"{}", "#".repeat(hashes));
    let end_inner = source[content_start..].find(&closing)?;
    let content_end = content_start + end_inner;
    Some((content_end + closing.len(), content_start, content_end))
}

fn rust_lifetime_end(bytes: &[u8], index: usize) -> Option<usize> {
    if index + 1 >= bytes.len()
        || !(bytes[index + 1].is_ascii_alphabetic() || bytes[index + 1] == b'_')
    {
        return None;
    }
    let mut end_ident = index + 2;
    while end_ident < bytes.len()
        && (bytes[end_ident].is_ascii_alphanumeric() || bytes[end_ident] == b'_')
    {
        end_ident += 1;
    }
    if end_ident < bytes.len() && bytes[end_ident] == b'\'' {
        return None;
    }
    if end_ident >= bytes.len()
        || (bytes[end_ident].is_ascii_whitespace()
            || matches!(
                bytes[end_ident],
                b',' | b'<'
                    | b'>'
                    | b'('
                    | b')'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'&'
                    | b'*'
                    | b';'
                    | b'+'
                    | b'='
            ))
    {
        Some(end_ident)
    } else {
        None
    }
}

fn is_string_quote(bytes: &[u8], index: usize) -> bool {
    index < bytes.len() && matches!(bytes[index], b'"' | b'\'' | b'`')
}

fn quoted_end(bytes: &[u8], start: usize) -> usize {
    let quote = bytes[start];
    let triple = quote != b'`'
        && start + 2 < bytes.len()
        && bytes[start + 1] == quote
        && bytes[start + 2] == quote;
    if triple {
        let mut i = start + 3;
        while i + 2 < bytes.len() {
            if bytes[i] == quote && bytes[i + 1] == quote && bytes[i + 2] == quote {
                return i + 3;
            }
            if bytes[i] == b'\\' {
                i += 2;
            } else {
                i += 1;
            }
        }
        return bytes.len();
    }
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        if bytes[i] == b'\n' && quote != b'`' {
            return i;
        }
        i += 1;
    }
    bytes.len()
}

#[derive(Debug, Clone)]
pub(crate) struct Literal {
    pub value: String,
    pub start: usize,
    pub end: usize,
    pub content_start: usize,
    pub content_end: usize,
}

pub(crate) fn find_literals(source: &str, masked: &str, triple: bool) -> Vec<Literal> {
    let bytes = masked.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'r' {
            if let Some((end, content_start, content_end)) = raw_string_bounds(masked, i) {
                out.push(Literal {
                    value: source
                        .get(content_start..content_end)
                        .unwrap_or("")
                        .to_string(),
                    start: i,
                    end,
                    content_start,
                    content_end,
                });
                i = end;
                continue;
            }
        }
        if is_string_quote(bytes, i) {
            let end = quoted_end(bytes, i).min(bytes.len());
            let is_triple = triple
                && bytes[i] != b'`'
                && i + 2 < end
                && bytes[i + 1] == bytes[i]
                && bytes[i + 2] == bytes[i];
            let open_len = if is_triple { 3 } else { 1 };
            if end >= i + 2 * open_len {
                let content_start = i + open_len;
                let content_end = end - open_len;
                let raw = source.get(content_start..content_end).unwrap_or("");
                out.push(Literal {
                    value: unescape_literal(raw),
                    start: i,
                    end,
                    content_start,
                    content_end,
                });
            }
            i = end.max(i + 1);
            continue;
        }
        i += 1;
    }
    out
}

fn unescape_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some('`') => out.push('`'),
            Some('$') => out.push('$'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

pub(crate) fn literal_value(text: &str) -> Option<String> {
    let trimmed = text.trim();
    let base = trimmed.strip_prefix('r').unwrap_or(trimmed);
    if !(base.starts_with('"')
        || base.starts_with('\'')
        || base.starts_with('`')
        || trimmed.starts_with("r\""))
        && !(trimmed.starts_with('r') && base.starts_with('"'))
    {
        return None;
    }
    let lits = find_literals(trimmed, trimmed, true);
    lits.into_iter()
        .find(|lit| lit.start == 0 && lit.end == trimmed.len())
        .map(|lit| lit.value)
}

/// Returns the byte position immediately after the matching delimiter.
pub(crate) fn matching_delimiter(
    text: &str,
    open_pos: usize,
    open: u8,
    close: u8,
) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut i = open_pos;
    while i < bytes.len() {
        if bytes[i] == b'r' {
            if let Some((end, _, _)) = raw_string_bounds(text, i) {
                i = end;
                continue;
            }
        }
        if is_string_quote(bytes, i) {
            i = quoted_end(bytes, i);
            continue;
        }
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
        i += 1;
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ArgSpan {
    pub start: usize,
    pub end: usize,
}

pub(crate) fn split_args(text: &str, absolute_start: usize, absolute_end: usize) -> Vec<ArgSpan> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut start = absolute_start;
    let mut depth = 0usize;
    let mut i = absolute_start;
    let limit = absolute_end.min(bytes.len());
    while i < limit {
        if is_string_quote(bytes, i) {
            i = quoted_end(&bytes[..limit], i).min(limit);
            continue;
        }
        if bytes[i] == b'-' && i + 1 < limit && bytes[i + 1] == b'>' {
            i += 2;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b')' | b']' | b'}' | b'>' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                spans.push(trim_span(text, start, i));
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < limit {
        spans.push(trim_span(text, start, limit));
    }
    spans.retain(|span| span.start < span.end && !text[span.start..span.end].trim().is_empty());
    spans
}

fn trim_span(text: &str, mut start: usize, mut end: usize) -> ArgSpan {
    let bytes = text.as_bytes();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    ArgSpan { start, end }
}
