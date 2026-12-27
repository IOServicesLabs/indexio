use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{extract_file, ConfigFact, ServiceFact};

pub const SERVICE_DOC_VERSION: u32 = 1;
pub const SERVICE_DOC_EXTRACTOR_TAG: &str = "indexio-service-graph/text-v1";
pub const SERVICE_DOC_MEDIA_TYPE: &str = "application/vnd.indexio.service-graph+json;version=1";

pub const DEFAULT_MAX_SERVICE_DOC_BYTES: usize = 8 * 1024 * 1024;
pub const HARD_MAX_SERVICE_DOC_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_MAX_FACTS_PER_FILE: usize = 20_000;
pub const HARD_MAX_FACTS_PER_FILE: usize = 100_000;
pub const DEFAULT_MAX_DOC_STRING_BYTES: usize = 8 * 1024;
pub const HARD_MAX_DOC_STRING_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceDocLimits {
    pub max_bytes: usize,
    pub max_facts: usize,
    pub max_string_bytes: usize,
}

impl Default for ServiceDocLimits {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_SERVICE_DOC_BYTES,
            max_facts: DEFAULT_MAX_FACTS_PER_FILE,
            max_string_bytes: DEFAULT_MAX_DOC_STRING_BYTES,
        }
    }
}

impl ServiceDocLimits {
    pub fn clamped(self) -> Self {
        Self {
            max_bytes: self.max_bytes.clamp(1, HARD_MAX_SERVICE_DOC_BYTES),
            max_facts: self.max_facts.clamp(1, HARD_MAX_FACTS_PER_FILE),
            max_string_bytes: self.max_string_bytes.clamp(256, HARD_MAX_DOC_STRING_BYTES),
        }
    }
}

/// Canonical opaque JSON payload stored under storage's `SERVICE_DOC` extended-doc kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileServiceDoc {
    pub version: u32,
    pub extractor: String,
    pub repo: String,
    pub path: String,
    /// Source content identity, e.g. `DocMeta.blob.hex()` / `BlobId::hex()`.
    pub content_id: String,
    pub source_len: u64,
    pub facts: Vec<ServiceFact>,
    /// `fnv1a64:<16 hex digits>` over canonical unsigned payload fields.
    pub checksum: String,
}

impl FileServiceDoc {
    pub fn extract(
        repo: &str,
        path: &str,
        content_id: &str,
        content: &str,
        limits: ServiceDocLimits,
    ) -> Result<Self, ServiceDocError> {
        let mut facts = extract_file(repo, path, content);
        strip_config_values(&mut facts);
        Self::new_with_limits(repo, path, content_id, content.len() as u64, facts, limits)
    }

    pub fn new(
        repo: &str,
        path: &str,
        content_id: &str,
        source_len: u64,
        facts: Vec<ServiceFact>,
        limits: ServiceDocLimits,
    ) -> Result<Self, ServiceDocError> {
        Self::new_with_limits(repo, path, content_id, source_len, facts, limits)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ServiceDocError> {
        self.to_bytes_with_limits(ServiceDocLimits::default())
    }

    pub fn to_bytes_with_limits(
        &self,
        limits: ServiceDocLimits,
    ) -> Result<Vec<u8>, ServiceDocError> {
        serialize_file_service_doc_with_limits(self, limits)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ServiceDocError> {
        deserialize_file_service_doc(bytes, ServiceDocLimits::default())
    }

    fn new_with_limits(
        repo: &str,
        path: &str,
        content_id: &str,
        source_len: u64,
        facts: Vec<ServiceFact>,
        limits: ServiceDocLimits,
    ) -> Result<Self, ServiceDocError> {
        let limits = limits.clamped();
        let canonical_path =
            canonical_repo_path(path).ok_or(ServiceDocError::InvalidField { field: "path" })?;
        let mut doc = Self {
            version: SERVICE_DOC_VERSION,
            extractor: SERVICE_DOC_EXTRACTOR_TAG.to_string(),
            repo: repo.to_string(),
            path: canonical_path,
            content_id: content_id.to_string(),
            source_len,
            facts,
            checksum: String::new(),
        };
        for fact in &mut doc.facts {
            let raw_path = fact.meta().location.path.clone();
            let canonical = canonical_repo_path(&raw_path)
                .ok_or(ServiceDocError::InvalidField { field: "path" })?;
            fact.meta_mut().location.path = canonical;
        }
        doc.canonicalize_and_validate(&limits)?;
        Ok(doc)
    }

    pub(crate) fn canonicalize_and_validate(
        &mut self,
        limits: &ServiceDocLimits,
    ) -> Result<(), ServiceDocError> {
        let limits = limits.clamped();
        validate_envelope_fields(self, &limits)?;
        for fact in &self.facts {
            validate_fact_for_doc(fact, self, &limits)?;
        }
        self.facts.sort_by_cached_key(|fact| {
            (
                fact.sort_key(),
                serde_json::to_vec(fact).unwrap_or_default(),
            )
        });
        self.facts
            .dedup_by(|a, b| serde_json::to_vec(a).ok() == serde_json::to_vec(b).ok());
        self.checksum = compute_checksum(self)?;
        Ok(())
    }

    pub(crate) fn checksum_valid(&self) -> Result<bool, ServiceDocError> {
        Ok(self.checksum == compute_checksum(self)?)
    }
}

pub(crate) fn strip_config_values(facts: &mut [ServiceFact]) {
    for fact in facts {
        if let ServiceFact::Config(ConfigFact { value, .. }) = fact {
            *value = None;
        }
    }
}

pub fn serialize_file_service_doc(doc: &FileServiceDoc) -> Result<Vec<u8>, ServiceDocError> {
    serialize_file_service_doc_with_limits(doc, ServiceDocLimits::default())
}

pub fn serialize_file_service_doc_with_limits(
    doc: &FileServiceDoc,
    limits: ServiceDocLimits,
) -> Result<Vec<u8>, ServiceDocError> {
    let limits = limits.clamped();
    let mut canonical = doc.clone();
    canonical.canonicalize_and_validate(&limits)?;
    let bytes = serde_json::to_vec(&canonical).map_err(json_error)?;
    if bytes.len() > limits.max_bytes {
        return Err(ServiceDocError::TooManyBytes {
            actual: bytes.len(),
            max: limits.max_bytes,
        });
    }
    Ok(bytes)
}

pub fn deserialize_file_service_doc(
    bytes: &[u8],
    limits: ServiceDocLimits,
) -> Result<FileServiceDoc, ServiceDocError> {
    let limits = limits.clamped();
    if bytes.len() > limits.max_bytes {
        return Err(ServiceDocError::TooManyBytes {
            actual: bytes.len(),
            max: limits.max_bytes,
        });
    }
    if bytes.is_empty() {
        return Err(ServiceDocError::InvalidJson("empty input".to_string()));
    }
    let mut doc: FileServiceDoc = serde_json::from_slice(bytes).map_err(json_error)?;
    if doc.version != SERVICE_DOC_VERSION {
        return Err(ServiceDocError::UnsupportedVersion(doc.version));
    }
    if doc.facts.len() > limits.max_facts {
        return Err(ServiceDocError::TooManyFacts {
            actual: doc.facts.len(),
            max: limits.max_facts,
        });
    }
    validate_envelope_fields(&doc, &limits)?;
    if !doc.checksum_valid()? {
        return Err(ServiceDocError::ChecksumMismatch);
    }
    doc.canonicalize_and_validate(&limits)?;
    Ok(doc)
}

fn validate_envelope_fields(
    doc: &FileServiceDoc,
    limits: &ServiceDocLimits,
) -> Result<(), ServiceDocError> {
    validate_repo(&doc.repo)?;
    match canonical_repo_path(&doc.path) {
        Some(path) if path == doc.path => {}
        _ => return Err(ServiceDocError::InvalidField { field: "path" }),
    }
    if doc.content_id.is_empty()
        || doc.content_id.len() > 128
        || !doc
            .content_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-'))
    {
        return Err(ServiceDocError::InvalidField {
            field: "content_id",
        });
    }
    check_text("extractor", &doc.extractor, 128, false, limits)?;
    if doc.facts.len() > limits.max_facts {
        return Err(ServiceDocError::TooManyFacts {
            actual: doc.facts.len(),
            max: limits.max_facts,
        });
    }
    if doc.checksum.len() > 64 {
        return Err(ServiceDocError::InvalidField { field: "checksum" });
    }
    Ok(())
}

fn validate_fact_for_doc(
    fact: &ServiceFact,
    doc: &FileServiceDoc,
    limits: &ServiceDocLimits,
) -> Result<(), ServiceDocError> {
    let meta = fact.meta();
    if meta.location.repo != doc.repo || meta.location.path != doc.path {
        return Err(ServiceDocError::FactLocationMismatch);
    }
    let range = &meta.location.range;
    if range.start_byte > range.end_byte || range.end_byte as u64 > doc.source_len {
        return Err(ServiceDocError::InvalidRange);
    }
    if range.start.line == 0
        || range.end.line == 0
        || range.start.column == 0
        || range.end.column == 0
        || range.end < range.start
    {
        return Err(ServiceDocError::InvalidRange);
    }
    if range.start.line == range.end.line
        && u64::from(range.end.column - range.start.column)
            != (range.end_byte - range.start_byte) as u64
    {
        return Err(ServiceDocError::InvalidRange);
    }
    if !meta.confidence.is_finite() || !(0.0..=1.0).contains(&meta.confidence) {
        return Err(ServiceDocError::InvalidConfidence);
    }
    check_text("framework", &meta.framework, 128, false, limits)?;
    check_text(
        "evidence",
        &meta.evidence,
        limits.max_string_bytes,
        true,
        limits,
    )?;

    match fact {
        ServiceFact::HttpRoute(f) => {
            check_text("method", &f.method, 32, false, limits)?;
            check_text("path", &f.path, limits.max_string_bytes, false, limits)?;
            check_text(
                "raw_path",
                &f.raw_path,
                limits.max_string_bytes,
                true,
                limits,
            )?;
            if let Some(host) = &f.host {
                check_text("host", host, 512, false, limits)?;
            }
            if let Some(base) = &f.base_url {
                check_text("base_url", base, limits.max_string_bytes, true, limits)?;
            }
            if let Some(handler) = &f.handler {
                check_text("handler", handler, 1024, false, limits)?;
            }
        }
        ServiceFact::Rpc(f) => {
            check_text("service", &f.service, 1024, false, limits)?;
            if let Some(method) = &f.method {
                check_text("method", method, 256, false, limits)?;
            }
            if let Some(package) = &f.package {
                check_text("package", package, 1024, true, limits)?;
            }
            for ty in [&f.request_type, &f.response_type].into_iter().flatten() {
                check_text("type", ty, 1024, false, limits)?;
            }
        }
        ServiceFact::DependencyInjection(f) => {
            check_text("key", &f.key, 1024, false, limits)?;
            if let Some(value) = &f.implementation {
                check_text("implementation", value, 1024, false, limits)?;
            }
            if let Some(value) = &f.qualifier {
                check_text("qualifier", value, 512, true, limits)?;
            }
        }
        ServiceFact::Config(f) => {
            check_text("key", &f.key, 1024, false, limits)?;
            if let Some(env) = &f.env_key {
                check_text("env_key", env, 512, false, limits)?;
            }
            if let Some(value) = &f.value {
                check_text("value", value, limits.max_string_bytes, true, limits)?;
            }
        }
        ServiceFact::Sql(f) => {
            check_text("table", &f.table, 1024, false, limits)?;
        }
    }
    Ok(())
}

fn check_text(
    field: &'static str,
    value: &str,
    max_bytes: usize,
    allow_empty: bool,
    _limits: &ServiceDocLimits,
) -> Result<(), ServiceDocError> {
    if (!allow_empty && value.trim().is_empty())
        || value.len() > max_bytes
        || value.contains('\0')
        || value
            .chars()
            .any(|c| c.is_control() && c != '\t' && c != '\n')
    {
        return Err(ServiceDocError::InvalidField { field });
    }
    Ok(())
}

fn validate_repo(repo: &str) -> Result<(), ServiceDocError> {
    if repo.trim().is_empty()
        || repo.len() > 512
        || repo.contains('\0')
        || repo.chars().any(|c| c.is_control())
    {
        return Err(ServiceDocError::InvalidField { field: "repo" });
    }
    Ok(())
}

pub(crate) fn canonical_repo_path(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.contains('\0') || raw.chars().any(|c| c.is_control()) {
        return None;
    }
    let mut path = raw.replace('\\', "/");
    while let Some(rest) = path.strip_prefix("./") {
        path = rest.to_string();
    }
    while path.contains("//") {
        path = path.replace("//", "/");
    }
    if path.starts_with('/') || path.ends_with('/') {
        return None;
    }
    if path
        .split('/')
        .any(|part| part.is_empty() || part == ".." || part == ".")
    {
        return None;
    }
    (path.len() <= 4096).then_some(path)
}

#[derive(Serialize)]
struct ChecksumPayload<'a> {
    version: u32,
    extractor: &'a str,
    repo: &'a str,
    path: &'a str,
    content_id: &'a str,
    source_len: u64,
    facts: &'a [ServiceFact],
}

fn compute_checksum(doc: &FileServiceDoc) -> Result<String, ServiceDocError> {
    let payload = ChecksumPayload {
        version: doc.version,
        extractor: &doc.extractor,
        repo: &doc.repo,
        path: &doc.path,
        content_id: &doc.content_id,
        source_len: doc.source_len,
        facts: &doc.facts,
    };
    let bytes = serde_json::to_vec(&payload).map_err(json_error)?;
    Ok(format!("fnv1a64:{:016x}", fnv1a64(&bytes)))
}

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn json_error(err: serde_json::Error) -> ServiceDocError {
    let message: String = err.to_string().chars().take(160).collect();
    ServiceDocError::InvalidJson(message)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ServiceDocError {
    TooManyBytes { actual: usize, max: usize },
    TooManyFacts { actual: usize, max: usize },
    InvalidJson(String),
    UnsupportedVersion(u32),
    ChecksumMismatch,
    FactLocationMismatch,
    InvalidRange,
    InvalidConfidence,
    InvalidField { field: &'static str },
}

impl fmt::Display for ServiceDocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyBytes { actual, max } => {
                write!(f, "service doc is {actual} bytes, limit is {max}")
            }
            Self::TooManyFacts { actual, max } => {
                write!(f, "service doc has {actual} facts, limit is {max}")
            }
            Self::InvalidJson(msg) => write!(f, "invalid service doc JSON: {msg}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported service doc version {version}")
            }
            Self::ChecksumMismatch => write!(f, "service doc checksum mismatch"),
            Self::FactLocationMismatch => {
                write!(f, "fact location does not match file envelope")
            }
            Self::InvalidRange => write!(f, "invalid source range in service doc"),
            Self::InvalidConfidence => write!(f, "invalid confidence in service doc"),
            Self::InvalidField { field } => write!(f, "invalid service doc field `{field}`"),
        }
    }
}

impl std::error::Error for ServiceDocError {}
