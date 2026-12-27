use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SourceError {
    #[error("unsafe repository-relative path: {path}")]
    UnsafePath { path: String },
    #[error("source path resolves outside repository root: {path}")]
    OutsideRoot { path: String },
    #[error("source file exceeds byte limit {limit}: {path}")]
    TooLarge { path: String, limit: u64 },
    #[error("failed reading source {path}: {message}")]
    Io { path: String, message: String },
}

/// Source of repository file bytes keyed by already-normalized repo-relative
/// path. Return `Ok(None)` when the file does not exist on this provider.
pub trait SourceProvider {
    fn read_source(&self, rel_path: &str) -> Result<Option<Vec<u8>>, SourceError>;
}

impl<F> SourceProvider for F
where
    F: Fn(&str) -> Result<Option<Vec<u8>>, SourceError>,
{
    fn read_source(&self, rel_path: &str) -> Result<Option<Vec<u8>>, SourceError> {
        (self)(rel_path)
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h1), Some(h2)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push((h1 * 16 + h2) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Convert `file://` URI (or plain path) into forward-slash filesystem path.
pub fn uri_or_path_to_fs_string(uri_or_path: &str) -> String {
    let raw = uri_or_path.replace('\\', "/");
    let decoded = if let Some(rest) = raw.strip_prefix("file://") {
        percent_decode(rest).replace('\\', "/")
    } else if let Some(rest) = raw.strip_prefix("file:") {
        percent_decode(rest).replace('\\', "/")
    } else {
        return raw;
    };
    let mut path_part = if let Some(stripped) = decoded.strip_prefix("localhost/") {
        format!("/{stripped}")
    } else {
        decoded
    };
    let b = path_part.as_bytes();
    if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
        path_part.remove(0);
    }
    path_part
}

/// Lexical normalization of an already repo-relative path. Rejects leading
/// slashes/drives, NULs, and any `..` that escapes above the root. Normalizes
/// `.` and interior duplicate slashes.
pub fn normalize_plain_relative(rel: &str) -> Result<String, String> {
    if rel.is_empty() || rel.contains('\0') {
        return Err("path is empty or contains NUL".to_string());
    }
    let slashed = rel.replace('\\', "/");
    if slashed.starts_with('/') || slashed.starts_with("//") {
        return Err("path starts with '/' (absolute path is not repo-relative)".to_string());
    }
    let b = slashed.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return Err("path has a Windows drive prefix (not repo-relative)".to_string());
    }
    let mut stack: Vec<&str> = Vec::new();
    for comp in slashed.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." {
            if stack.pop().is_none() {
                return Err("path '..' escapes repository root".to_string());
            }
            continue;
        }
        if comp.chars().any(char::is_control) {
            return Err(format!("path component contains control character: {comp:?}"));
        }
        stack.push(comp);
    }
    if stack.is_empty() {
        return Err("path normalizes to empty repository path".to_string());
    }
    Ok(stack.join("/"))
}

fn strip_root_prefix(candidate: &str, roots: &[PathBuf]) -> Option<String> {
    let norm = normalize_slashes(candidate);
    for root in roots {
        let r = uri_or_path_to_fs_string(&root.to_string_lossy());
        let r = r.trim_end_matches('/');
        if r.is_empty() {
            continue;
        }
        if let Some(rest) = norm.strip_prefix(r) {
            if let Some(stripped) = rest.strip_prefix('/') {
                if !stripped.is_empty() {
                    return Some(stripped.to_string());
                }
            }
        }
        // Case-insensitive fallback for Windows drive roots.
        if r.len() >= 2 && r.as_bytes()[1] == b':' {
            let nl = norm.to_lowercase();
            let rl = r.to_lowercase();
            if let Some(rest) = nl.strip_prefix(&rl) {
                if let Some(stripped) = rest.strip_prefix('/') {
                    if !stripped.is_empty() {
                        let offset = norm.len() - stripped.len();
                        return Some(norm[offset..].to_string());
                    }
                }
            }
        }
    }
    None
}

fn normalize_slashes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev = false;
    for ch in s.chars() {
        if ch == '/' {
            if prev {
                continue;
            }
            prev = true;
        } else {
            prev = false;
        }
        out.push(ch);
    }
    out
}

/// Produce a secure canonical repo-relative path (`/` separators, no leading
/// slash, no escaping `..`) from compiler path/URI and root hints.
pub fn normalize_repo_relative(
    raw_path: &str,
    uri: Option<&str>,
    strip_roots: &[PathBuf],
    max_path_bytes: usize,
) -> Result<String, String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Some(u) = uri {
        if u.starts_with("file:") {
            candidates.push(uri_or_path_to_fs_string(u));
        }
    }
    if !raw_path.is_empty() {
        let p = if raw_path.starts_with("file:") {
            uri_or_path_to_fs_string(raw_path)
        } else {
            raw_path.to_string()
        };
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if candidates.is_empty() {
        return Err("file record has no usable path or URI".to_string());
    }

    let mut last_err = "no candidate path accepted".to_string();
    for cand in candidates {
        let rooted = strip_root_prefix(&cand, strip_roots).unwrap_or(cand);
        match normalize_plain_relative(&rooted) {
            Ok(rel) => {
                if rel.len() > max_path_bytes {
                    last_err = format!("normalized path length {} exceeds max_path_bytes {max_path_bytes}", rel.len());
                    continue;
                }
                return Ok(rel);
            }
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

/// Filesystem-backed `SourceProvider` rooted at one repository directory.
/// Reads are bounded and symlinks escaping the canonical root are refused.
pub struct FsSourceProvider {
    root: PathBuf,
    canonical_root: Option<PathBuf>,
    max_file_bytes: u64,
    enforce_canonical_containment: bool,
}

impl FsSourceProvider {
    pub fn new(root: impl Into<PathBuf>, max_file_bytes: u64) -> Self {
        let root = root.into();
        let canonical_root = fs::canonicalize(&root).ok();
        Self {
            root,
            canonical_root,
            max_file_bytes,
            enforce_canonical_containment: true,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Toggle symlink canonical containment checking (enabled by default).
    pub fn with_canonical_containment(mut self, enabled: bool) -> Self {
        self.enforce_canonical_containment = enabled;
        self
    }
}

impl SourceProvider for FsSourceProvider {
    fn read_source(&self, rel_path: &str) -> Result<Option<Vec<u8>>, SourceError> {
        let clean = normalize_plain_relative(rel_path)
            .map_err(|_| SourceError::UnsafePath { path: rel_path.to_string() })?;
        let full = self.root.join(&clean);
        let mut file = match File::open(&full) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(SourceError::Io {
                    path: rel_path.to_string(),
                    message: e.to_string(),
                })
            }
        };

        if self.enforce_canonical_containment {
            let canon_file = fs::canonicalize(&full).map_err(|e| SourceError::Io {
                path: rel_path.to_string(),
                message: format!("canonicalize failed: {e}"),
            })?;
            match &self.canonical_root {
                Some(croot) if canon_file.starts_with(croot) => {}
                Some(_) => {
                    return Err(SourceError::OutsideRoot { path: rel_path.to_string() });
                }
                None => {
                    return Err(SourceError::OutsideRoot { path: rel_path.to_string() });
                }
            }
        }

        let meta_len = file
            .metadata()
            .map(|m| m.len())
            .map_err(|e| SourceError::Io {
                path: rel_path.to_string(),
                message: e.to_string(),
            })?;
        if meta_len > self.max_file_bytes {
            return Err(SourceError::TooLarge {
                path: rel_path.to_string(),
                limit: self.max_file_bytes,
            });
        }

        let initial_cap = meta_len.min(1024 * 1024) as usize;
        let mut buf = Vec::with_capacity(initial_cap);
        file.by_ref()
            .take(self.max_file_bytes.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| SourceError::Io {
                path: rel_path.to_string(),
                message: e.to_string(),
            })?;
        if buf.len() as u64 > self.max_file_bytes {
            return Err(SourceError::TooLarge {
                path: rel_path.to_string(),
                limit: self.max_file_bytes,
            });
        }
        Ok(Some(buf))
    }
}

/// In-memory `SourceProvider` for preloaded source maps or tests.
#[derive(Clone, Debug, Default)]
pub struct MapSourceProvider {
    files: BTreeMap<String, Vec<u8>>,
}

impl MapSourceProvider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, rel_path: &str, content: impl Into<Vec<u8>>) {
        let clean = normalize_plain_relative(rel_path).unwrap_or_else(|_| rel_path.to_string());
        self.files.insert(clean, content.into());
    }

    pub fn with_file(mut self, rel_path: &str, content: impl Into<Vec<u8>>) -> Self {
        self.insert(rel_path, content);
        self
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

impl SourceProvider for MapSourceProvider {
    fn read_source(&self, rel_path: &str) -> Result<Option<Vec<u8>>, SourceError> {
        Ok(self.files.get(rel_path).cloned())
    }
}
