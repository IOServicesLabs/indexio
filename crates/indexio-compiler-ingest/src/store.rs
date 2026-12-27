//! Bounded, atomic, content-and-context-addressed snapshot store for
//! compiler-derived artifacts and per-repo/path manifests.
//!
//! Layout under `data_dir`:
//! - `manifests/<blake3(repo) hex>.manifest` — one atomic-swapped bincode+zstd-free
//!   (bounded raw bincode) manifest per repo, containing a `BTreeMap<path, ManifestEntry>`.
//!   Repo names never appear in file paths. `BTreeMap` ordering makes identical
//!   logical manifests byte-identical.
//! - `artifacts/<facts_hex[0..2]>/<facts_hex>-<blob_hex>.cza` — content-and-context
//!   addressed payload files (bounded zstd-compressed bincode `ArtifactEnvelope`
//!   containing `ExtractedArtifact` + compact `CompilerDoc` + hashed context).
//!
//! Publish order is artifacts first, manifest last via atomic temp+rename in the
//! same directory. A failed publish never touches the prior repo manifest file.
//! Readers never take the write lock: they read a complete old or new manifest and
//! immutable-path-addressed artifacts. Unreferenced old payloads are left on disk
//! so concurrent readers holding an older manifest never lose their backing file.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use bincode::Options;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use indexio_scip::PackageInfo;
use indexio_types::{BlobId, CompilerDoc, ExtractedArtifact};

use crate::metadata::{CompilerKeyOrigin, CompilerRelationship, METADATA_SCHEMA_VERSION};
use crate::plan::{ImportPlan, PlannedDoc};
use crate::sink::CompilerDocWriter;
use crate::source::normalize_plain_relative;

pub const MANIFEST_FORMAT_VERSION: u16 = 1;
pub const ARTIFACT_ENVELOPE_SCHEMA_VERSION: u16 = 1;
pub const FACTS_DIGEST_DOMAIN_TAG: u32 = 0x4346_4453; // "CFDS"

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn publish_mutex() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn lock_publish() -> std::sync::MutexGuard<'static, ()> {
    publish_mutex().lock().unwrap_or_else(|p| p.into_inner())
}

fn bincode_opts() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

fn encode_bounded<T: Serialize + ?Sized>(value: &T, limit: u64) -> Result<Vec<u8>, StoreError> {
    bincode_opts().with_limit(limit).serialize(value).map_err(|e| match &*e {
        bincode::ErrorKind::SizeLimit => StoreError::LimitExceeded {
            what: "bincode serialize size",
            limit,
            actual: limit.saturating_add(1),
        },
        _ => StoreError::Encode(e.to_string()),
    })
}

fn decode_bounded<T: serde::de::DeserializeOwned>(bytes: &[u8], limit: u64) -> Result<T, String> {
    if bytes.len() as u64 > limit {
        return Err(format!("encoded buffer {} exceeds limit {limit}", bytes.len()));
    }
    bincode_opts()
        .with_limit(limit)
        .deserialize(bytes)
        .map_err(|e| e.to_string())
}

fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("store size/count limit exceeded for {what}: limit {limit}, actual at least {actual}")]
    LimitExceeded { what: &'static str, limit: u64, actual: u64 },
    #[error("invalid repo name: {0}")]
    InvalidRepo(String),
    #[error("invalid repository-relative path: {0}")]
    InvalidPath(String),
    #[error("invalid store input: {0}")]
    InvalidInput(String),
    #[error("corrupt repo manifest: {reason}")]
    CorruptManifest { reason: String },
    #[error("corrupt or unverified artifact payload: {reason}")]
    CorruptPayload { reason: String },
    #[error("unsupported store format version for {kind}: {version}")]
    UnsupportedVersion { kind: &'static str, version: u64 },
    #[error("encode error: {0}")]
    Encode(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreOptions {
    pub max_uncompressed_artifact_bytes: usize,
    pub max_compressed_artifact_bytes: u64,
    pub max_manifest_bytes: u64,
    pub max_entries_per_repo: usize,
    pub max_repo_bytes: usize,
    pub zstd_level: i32,
}

impl Default for StoreOptions {
    fn default() -> Self {
        Self {
            max_uncompressed_artifact_bytes: 64 * 1024 * 1024,
            max_compressed_artifact_bytes: 32 * 1024 * 1024,
            max_manifest_bytes: 64 * 1024 * 1024,
            max_entries_per_repo: 2_000_000,
            max_repo_bytes: 1024,
            zstd_level: 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub blob: BlobId,
    pub raw_len: u32,
    pub facts_digest: String,
    pub planner_generation: u64,
    pub schema_version: u16,
    pub artifact_path: String,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub payload_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ManifestFile {
    format_version: u16,
    repo: String,
    entries: BTreeMap<String, ManifestEntry>,
}

/// Context bound into `facts_digest` beyond `artifact` and compact `compiler`.
/// Stored in the payload envelope so lookup can recompute and self-verify the
/// digest without needing the original `ImportPlan`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactsDigestContext {
    pub domain_tag: u32,
    pub planner_generation: u64,
    pub plan_schema_version: u16,
    pub metadata_schema_version: u16,
    pub compact_include_reanchored: bool,
    pub compact_include_span_keys: bool,
    /// Sorted by compiler symbol key: (key, package_key, key_origin, defined_in_doc).
    pub symbol_packages: Vec<(String, Option<String>, CompilerKeyOrigin, bool)>,
    /// Resolved package metadata for referenced packages, sorted by package key.
    pub packages: Vec<PackageInfo>,
    /// Sorted, deduplicated relationships for the document and touching its symbols.
    pub relationships: Vec<CompilerRelationship>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArtifactEnvelope {
    pub schema_version: u16,
    pub blob: BlobId,
    pub facts_digest: String,
    pub artifact: ExtractedArtifact,
    pub compiler: CompilerDoc,
    pub context: FactsDigestContext,
}

#[derive(Clone, Debug)]
pub struct VerifiedArtifact {
    pub artifact: ExtractedArtifact,
    pub compiler: CompilerDoc,
    pub blob: BlobId,
    pub facts_digest: String,
    pub planner_generation: u64,
    pub schema_version: u16,
}

impl VerifiedArtifact {
    /// Write this verified artifact into a real `ShardWriter` via
    /// `add_doc_with_options` with `service_json: None`.
    pub fn write_to_writer(
        &self,
        writer: &mut indexio_index::ShardWriter,
        meta: &indexio_types::DocMeta,
        content: &[u8],
        has_graph: Option<bool>,
    ) -> std::io::Result<u32> {
        let opts = indexio_index::DocWriteOptions {
            has_graph,
            compiler: Some(self.compiler.clone()),
            service_json: None,
            compress_compiler: true,
            compress_service: true,
        };
        writer.add_doc_with_options(meta, content, &self.artifact, &opts)
    }

    /// Write via a `CompilerDocWriter` adapter (e.g. `ShardWriterAdapter`).
    pub fn write_to_adapter<W: CompilerDocWriter>(
        &self,
        writer: &mut W,
        meta: &indexio_types::DocMeta,
        content: &[u8],
        has_graph: bool,
    ) -> Result<u32, W::Error> {
        writer.add_doc_with_compiler(meta, content, &self.artifact, has_graph, Some(&self.compiler))
    }
}

#[derive(Clone, Debug)]
pub enum LookupStatus {
    Hit(Box<VerifiedArtifact>),
    Missing,
    StaleSource {
        expected_blob: BlobId,
        current_blob: BlobId,
    },
    StaleGeneration {
        expected: u64,
        actual: u64,
    },
    Corrupt {
        is_manifest: bool,
        reason: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InvalidationReport {
    pub deleted: Vec<String>,
    pub stale_blob: Vec<String>,
    pub stale_generation: Vec<String>,
}

impl InvalidationReport {
    pub fn total_removed(&self) -> usize {
        self.deleted.len() + self.stale_blob.len() + self.stale_generation.len()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PublishReport {
    pub repo: String,
    pub upserted_paths: Vec<String>,
    pub payloads_written: usize,
    pub payloads_reused: usize,
}

pub struct RepoManifestItem {
    pub path: String,
    pub entry: ManifestEntry,
}

struct StoreInner {
    root: PathBuf,
    options: StoreOptions,
}

#[derive(Clone)]
pub struct CompilerStore {
    inner: std::sync::Arc<StoreInner>,
}

fn validate_repo(repo: &str, max_bytes: usize) -> Result<(), StoreError> {
    if repo.is_empty() || repo.len() > max_bytes || repo.contains('\0') {
        return Err(StoreError::InvalidRepo(format!(
            "repo must be non-empty, NUL-free, <= {max_bytes} bytes (got {} bytes)",
            repo.len()
        )));
    }
    Ok(())
}

fn is_canonical_rel_path(path: &str) -> bool {
    normalize_plain_relative(path).map(|p| p == path).unwrap_or(false)
}

fn is_lower_hex_len(s: &str, len: usize) -> bool {
    is_lower_hex(s, len)
}

/// Canonical context hashed into facts_digest (deterministic regardless of
/// caller Vec order).
pub fn build_facts_context(plan: &ImportPlan, doc: &PlannedDoc) -> FactsDigestContext {
    let mut sym_map: BTreeMap<String, (Option<String>, CompilerKeyOrigin, bool)> = BTreeMap::new();
    for s in &doc.metadata.symbols {
        sym_map.insert(
            s.compiler_key.clone(),
            (s.package_key.clone(), s.key_origin, s.defined_in_doc),
        );
    }
    let symbol_packages: Vec<_> = sym_map
        .into_iter()
        .map(|(k, (p, o, d))| (k, p, o, d))
        .collect();

    let mut pkg_keys: BTreeSet<String> = BTreeSet::new();
    for (_, pk, _, _) in &symbol_packages {
        if let Some(pk) = pk {
            pkg_keys.insert(pk.clone());
        }
    }
    let mut pkg_map: BTreeMap<String, PackageInfo> = BTreeMap::new();
    for p in &plan.packages {
        if pkg_keys.contains(&p.key) {
            pkg_map.insert(p.key.clone(), p.clone());
        }
    }
    let packages: Vec<PackageInfo> = pkg_map.into_values().collect();

    let doc_sym_keys: BTreeSet<&str> = doc.metadata.symbols.iter().map(|s| s.compiler_key.as_str()).collect();
    let mut rel_set: BTreeSet<CompilerRelationship> = BTreeSet::new();
    for r in &doc.metadata.relationships {
        rel_set.insert(r.clone());
    }
    for r in &plan.relationships {
        if doc_sym_keys.contains(r.source_compiler_key.as_str())
            || doc_sym_keys.contains(r.target_compiler_key.as_str())
        {
            rel_set.insert(r.clone());
        }
    }

    FactsDigestContext {
        domain_tag: FACTS_DIGEST_DOMAIN_TAG,
        planner_generation: plan.planner_generation,
        plan_schema_version: plan.schema_version,
        metadata_schema_version: METADATA_SCHEMA_VERSION,
        compact_include_reanchored: plan.compact_key_policy.include_token_reanchored_keys,
        compact_include_span_keys: plan.compact_key_policy.include_span_keys,
        symbol_packages,
        packages,
        relationships: rel_set.into_iter().collect(),
    }
}

fn digest_tuple_bytes(
    artifact: &ExtractedArtifact,
    compiler: &CompilerDoc,
    context: &FactsDigestContext,
    limit: u64,
) -> Result<Vec<u8>, StoreError> {
    encode_bounded(&(artifact, compiler, context), limit)
}

fn facts_digest_hex_for(
    artifact: &ExtractedArtifact,
    compiler: &CompilerDoc,
    context: &FactsDigestContext,
    limit: u64,
) -> Result<String, StoreError> {
    let bytes = digest_tuple_bytes(artifact, compiler, context, limit)?;
    Ok(hex_bytes(blake3::hash(&bytes).as_bytes()))
}

/// Compute canonical facts digest (64-char lowercase BLAKE3 hex) binding compact
/// node/ref keys, graph/legacy/ngram facts, package/relationship context, and
/// planner/schema generation.
pub fn compute_facts_digest(plan: &ImportPlan, doc: &PlannedDoc) -> Result<String, StoreError> {
    let compact = doc
        .compiler
        .as_ref()
        .ok_or_else(|| StoreError::InvalidInput("PlannedDoc has no compact CompilerDoc".into()))?;
    let context = build_facts_context(plan, doc);
    facts_digest_hex_for(&doc.artifact, compact, &context, u64::MAX)
}

pub fn expected_artifact_rel_path(blob: &BlobId, facts_digest_hex: &str) -> String {
    let prefix = facts_digest_hex.get(..2).unwrap_or("");
    format!(
        "artifacts/{prefix}/{facts_digest_hex}-{}.cza",
        blob.hex()
    )
}

impl CompilerStore {
    pub fn open(data_dir: impl Into<PathBuf>) -> Result<Self, StoreError> {
        Self::with_options(data_dir, StoreOptions::default())
    }

    pub fn with_options(
        data_dir: impl Into<PathBuf>,
        options: StoreOptions,
    ) -> Result<Self, StoreError> {
        if options.max_uncompressed_artifact_bytes == 0
            || options.max_compressed_artifact_bytes == 0
            || options.max_manifest_bytes == 0
            || options.max_repo_bytes == 0
        {
            return Err(StoreError::InvalidInput(
                "store byte limits must be non-zero".to_string(),
            ));
        }
        let root = data_dir.into();
        fs::create_dir_all(root.join("manifests"))?;
        fs::create_dir_all(root.join("artifacts"))?;
        Ok(Self {
            inner: std::sync::Arc::new(StoreInner { root, options }),
        })
    }

    pub fn data_dir(&self) -> &Path {
        &self.inner.root
    }

    pub fn options(&self) -> &StoreOptions {
        &self.inner.options
    }

    fn manifest_path(&self, repo: &str) -> PathBuf {
        let key = hex_bytes(blake3::hash(repo.as_bytes()).as_bytes());
        self.inner
            .root
            .join("manifests")
            .join(format!("{key}.manifest"))
    }

    /// Public path to the repo manifest file (useful for snapshot/audit tests).
    pub fn manifest_path_for_repo(&self, repo: &str) -> Result<PathBuf, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        Ok(self.manifest_path(repo))
    }

    pub fn artifact_full_path(&self, entry: &ManifestEntry) -> PathBuf {
        self.inner.root.join(&entry.artifact_path)
    }

    fn load_manifest_opt(&self, repo: &str) -> Result<Option<ManifestFile>, StoreError> {
        let path = self.manifest_path(repo);
        let bytes = match read_optional_bounded(&path, self.inner.options.max_manifest_bytes) {
            Ok(b) => b,
            Err(StoreError::LimitExceeded { .. }) => {
                return Err(StoreError::CorruptManifest {
                    reason: format!("manifest exceeds max_manifest_bytes {}", self.inner.options.max_manifest_bytes),
                })
            }
            Err(e) => return Err(e),
        };
        let Some(bytes) = bytes else { return Ok(None) };
        let m: ManifestFile = decode_bounded(&bytes, self.inner.options.max_manifest_bytes)
            .map_err(|reason| StoreError::CorruptManifest { reason })?;
        if m.repo != repo {
            return Err(StoreError::CorruptManifest {
                reason: "manifest repo field does not match requested repo".to_string(),
            });
        }
        if m.format_version != MANIFEST_FORMAT_VERSION {
            return Err(StoreError::UnsupportedVersion {
                kind: "manifest",
                version: m.format_version as u64,
            });
        }
        Ok(Some(m))
    }

    fn write_manifest_atomic(&self, repo: &str, entries: BTreeMap<String, ManifestEntry>) -> Result<(), StoreError> {
        if entries.len() > self.inner.options.max_entries_per_repo {
            return Err(StoreError::LimitExceeded {
                what: "manifest entries per repo",
                limit: self.inner.options.max_entries_per_repo as u64,
                actual: entries.len() as u64,
            });
        }
        let file = ManifestFile {
            format_version: MANIFEST_FORMAT_VERSION,
            repo: repo.to_string(),
            entries,
        };
        let bytes = encode_bounded(&file, self.inner.options.max_manifest_bytes)?;
        atomic_write(&self.inner.root.join("manifests"), &self.manifest_path(repo), &bytes)
    }

    /// Upsert `plan`'s documents into `repo`'s manifest (other existing paths in
    /// the repo are preserved). All payloads are written atomically before the
    /// single atomic manifest rename, so any failure leaves prior manifest and
    /// prior lookup results untouched.
    pub fn publish_plan(&self, repo: &str, plan: &ImportPlan) -> Result<PublishReport, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let _guard = lock_publish();

        let mut entries = self.load_manifest_opt(repo)?.map(|m| m.entries).unwrap_or_default();
        let mut docs: Vec<&PlannedDoc> = plan.documents.iter().collect();
        docs.sort_by(|a, b| a.meta.path.cmp(&b.meta.path));

        let max_uncompressed = self.inner.options.max_uncompressed_artifact_bytes as u64;
        let mut report = PublishReport {
            repo: repo.to_string(),
            ..Default::default()
        };

        for doc in docs {
            if !is_canonical_rel_path(&doc.meta.path) {
                return Err(StoreError::InvalidPath(doc.meta.path.clone()));
            }
            if doc.meta.raw_len != doc.artifact.raw_len {
                return Err(StoreError::InvalidInput(format!(
                    "DocMeta.raw_len ({}) differs from ExtractedArtifact.raw_len ({}) for {}",
                    doc.meta.raw_len, doc.artifact.raw_len, doc.meta.path
                )));
            }
            let compact = doc
                .compiler
                .as_ref()
                .ok_or_else(|| StoreError::InvalidInput(format!("{} missing compact CompilerDoc", doc.meta.path)))?;
            if compact.node_keys.len() != doc.artifact.graph.nodes.len()
                || compact.ref_keys.len() != doc.artifact.graph.refs.len()
            {
                return Err(StoreError::InvalidInput(format!(
                    "{} compact CompilerDoc lengths do not match graph lengths",
                    doc.meta.path
                )));
            }

            let context = build_facts_context(plan, doc);
            let facts_hex = facts_digest_hex_for(&doc.artifact, compact, &context, max_uncompressed)?;
            let envelope = ArtifactEnvelope {
                schema_version: ARTIFACT_ENVELOPE_SCHEMA_VERSION,
                blob: doc.meta.blob,
                facts_digest: facts_hex.clone(),
                artifact: doc.artifact.clone(),
                compiler: compact.clone(),
                context,
            };
            let uncompressed = encode_bounded(&envelope, max_uncompressed)?;
            if uncompressed.len() as u64 > max_uncompressed {
                return Err(StoreError::LimitExceeded {
                    what: "uncompressed artifact envelope",
                    limit: max_uncompressed,
                    actual: uncompressed.len() as u64,
                });
            }
            let compressed = zstd::bulk::compress(&uncompressed, self.inner.options.zstd_level)?;
            if compressed.len() as u64 > self.inner.options.max_compressed_artifact_bytes {
                return Err(StoreError::LimitExceeded {
                    what: "compressed artifact payload",
                    limit: self.inner.options.max_compressed_artifact_bytes,
                    actual: compressed.len() as u64,
                });
            }

            let rel_path = expected_artifact_rel_path(&doc.meta.blob, &facts_hex);
            let abs_path = self.inner.root.join(&rel_path);
            let already_same = match read_optional_bounded(&abs_path, self.inner.options.max_compressed_artifact_bytes) {
                Ok(Some(existing)) => existing == compressed,
                _ => false,
            };
            if already_same {
                report.payloads_reused += 1;
            } else {
                let dir = abs_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| self.inner.root.join("artifacts"));
                atomic_write(&dir, &abs_path, &compressed)?;
                report.payloads_written += 1;
            }

            let entry = ManifestEntry {
                blob: doc.meta.blob,
                raw_len: doc.meta.raw_len,
                facts_digest: facts_hex,
                planner_generation: plan.planner_generation,
                schema_version: ARTIFACT_ENVELOPE_SCHEMA_VERSION,
                artifact_path: rel_path,
                compressed_size: compressed.len() as u64,
                uncompressed_size: uncompressed.len() as u64,
                payload_digest: hex_bytes(blake3::hash(&uncompressed).as_bytes()),
            };
            entries.insert(doc.meta.path.clone(), entry);
            report.upserted_paths.push(doc.meta.path.clone());
        }

        if entries.len() > self.inner.options.max_entries_per_repo {
            return Err(StoreError::LimitExceeded {
                what: "manifest entries per repo",
                limit: self.inner.options.max_entries_per_repo as u64,
                actual: entries.len() as u64,
            });
        }

        self.write_manifest_atomic(repo, entries)?;
        report.upserted_paths.sort();
        Ok(report)
    }

    fn load_and_verify_payload(
        &self,
        entry: &ManifestEntry,
        current_blob: BlobId,
    ) -> Result<VerifiedArtifact, StoreError> {
        let corrupt = |reason: String| StoreError::CorruptPayload { reason };

        if !is_lower_hex_len(&entry.facts_digest, 64) || !is_lower_hex_len(&entry.payload_digest, 64) {
            return Err(corrupt("manifest hex digest field malformed".to_string()));
        }
        let expected_rel = expected_artifact_rel_path(&entry.blob, &entry.facts_digest);
        if entry.artifact_path != expected_rel {
            return Err(corrupt(format!(
                "manifest artifact_path {:?} does not match content-addressed path {expected_rel:?}",
                entry.artifact_path
            )));
        }
        if entry.compressed_size > self.inner.options.max_compressed_artifact_bytes {
            return Err(corrupt(format!(
                "manifest compressed_size {} exceeds store limit {}",
                entry.compressed_size, self.inner.options.max_compressed_artifact_bytes
            )));
        }
        if entry.uncompressed_size > self.inner.options.max_uncompressed_artifact_bytes as u64 {
            return Err(corrupt(format!(
                "manifest uncompressed_size {} exceeds store limit {}",
                entry.uncompressed_size, self.inner.options.max_uncompressed_artifact_bytes
            )));
        }

        let full_path = self.inner.root.join(&entry.artifact_path);
        let compressed = match read_optional_bounded(&full_path, self.inner.options.max_compressed_artifact_bytes) {
            Ok(Some(b)) => b,
            Ok(None) => return Err(corrupt("artifact payload file missing".to_string())),
            Err(StoreError::LimitExceeded { .. }) => {
                return Err(corrupt("artifact payload file exceeds compressed size limit".to_string()))
            }
            Err(e) => return Err(e),
        };
        if compressed.len() as u64 != entry.compressed_size {
            return Err(corrupt(format!(
                "compressed size mismatch: manifest {} vs file {}",
                entry.compressed_size,
                compressed.len()
            )));
        }

        let uncompressed = zstd::bulk::decompress(&compressed, self.inner.options.max_uncompressed_artifact_bytes)
            .map_err(|e| corrupt(format!("zstd decompression failed: {e}")))?;
        if uncompressed.len() as u64 != entry.uncompressed_size {
            return Err(corrupt(format!(
                "uncompressed size mismatch: manifest {} vs decoded {}",
                entry.uncompressed_size,
                uncompressed.len()
            )));
        }
        let actual_payload_hash = hex_bytes(blake3::hash(&uncompressed).as_bytes());
        if actual_payload_hash != entry.payload_digest {
            return Err(corrupt("payload BLAKE3 digest does not match manifest".to_string()));
        }

        let env: ArtifactEnvelope = decode_bounded(&uncompressed, self.inner.options.max_uncompressed_artifact_bytes as u64)
            .map_err(corrupt)?;
        if env.schema_version != entry.schema_version {
            return Err(corrupt(format!(
                "envelope schema_version {} != manifest {}",
                env.schema_version, entry.schema_version
            )));
        }
        if env.blob != entry.blob || env.blob != current_blob {
            return Err(corrupt("payload blob does not match manifest/current blob".to_string()));
        }
        if env.facts_digest != entry.facts_digest {
            return Err(corrupt("payload embedded facts_digest != manifest facts_digest".to_string()));
        }
        if env.context.planner_generation != entry.planner_generation {
            return Err(corrupt("context planner_generation != manifest planner_generation".to_string()));
        }
        if env.artifact.raw_len != entry.raw_len {
            return Err(corrupt("artifact raw_len != manifest raw_len".to_string()));
        }
        if env.compiler.node_keys.len() != env.artifact.graph.nodes.len()
            || env.compiler.ref_keys.len() != env.artifact.graph.refs.len()
        {
            return Err(corrupt("compact CompilerDoc keys lengths do not match graph lengths".to_string()));
        }

        // Recompute facts_digest from decoded facts + context: catches tampered
        // payloads even when an attacker re-compressed and re-hashed envelope.
        let recomputed = facts_digest_hex_for(
            &env.artifact,
            &env.compiler,
            &env.context,
            self.inner.options.max_uncompressed_artifact_bytes as u64,
        )
        .map_err(|e| corrupt(format!("facts digest recomputation failed: {e}")))?;
        if recomputed != entry.facts_digest {
            return Err(corrupt("recomputed facts_digest does not match manifest".to_string()));
        }

        Ok(VerifiedArtifact {
            artifact: env.artifact,
            compiler: env.compiler,
            blob: env.blob,
            facts_digest: env.facts_digest,
            planner_generation: entry.planner_generation,
            schema_version: env.schema_version,
        })
    }

    fn lookup_status_inner(
        &self,
        repo: &str,
        path: &str,
        current_blob: BlobId,
        expected_generation: Option<u64>,
    ) -> Result<LookupStatus, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        if !is_canonical_rel_path(path) {
            return Ok(LookupStatus::Missing);
        }
        let manifest = match self.load_manifest_opt(repo) {
            Ok(Some(m)) => m,
            Ok(None) => return Ok(LookupStatus::Missing),
            Err(e) => {
                return Ok(LookupStatus::Corrupt {
                    is_manifest: true,
                    reason: e.to_string(),
                })
            }
        };
        let Some(entry) = manifest.entries.get(path) else {
            return Ok(LookupStatus::Missing);
        };
        if entry.schema_version != ARTIFACT_ENVELOPE_SCHEMA_VERSION {
            return Ok(LookupStatus::StaleGeneration {
                expected: ARTIFACT_ENVELOPE_SCHEMA_VERSION as u64,
                actual: entry.schema_version as u64,
            });
        }
        if entry.blob != current_blob {
            return Ok(LookupStatus::StaleSource {
                expected_blob: entry.blob,
                current_blob,
            });
        }
        if let Some(gen) = expected_generation {
            if entry.planner_generation != gen {
                return Ok(LookupStatus::StaleGeneration {
                    expected: gen,
                    actual: entry.planner_generation,
                });
            }
        }
        match self.load_and_verify_payload(entry, current_blob) {
            Ok(v) => Ok(LookupStatus::Hit(Box::new(v))),
            Err(e @ StoreError::Io(_)) => Err(e),
            Err(e) => Ok(LookupStatus::Corrupt {
                is_manifest: false,
                reason: e.to_string(),
            }),
        }
    }

    /// Verified lookup: returns `Ok(Some(VerifiedArtifact))` ONLY when a live
    /// manifest entry exists for `(repo, path)`, `entry.blob == current_blob`,
    /// schema versions match, and payload size/hash/self-consistent fact digest
    /// and 1:1 graph-key alignment all verify. Stale blob/missing paths return
    /// `Ok(None)`; corruption returns `Err(StoreError::CorruptPayload` or
    /// `CorruptManifest)`. `lookup_status` offers non-error reporting instead.
    pub fn lookup(
        &self,
        repo: &str,
        path: &str,
        current_blob: BlobId,
    ) -> Result<Option<VerifiedArtifact>, StoreError> {
        self.lookup_with_gen(repo, path, current_blob, None)
    }

    /// Like `lookup`, additionally requiring `entry.planner_generation ==
    /// planner_generation` (`Ok(None)` on generation mismatch).
    pub fn lookup_for_generation(
        &self,
        repo: &str,
        path: &str,
        current_blob: BlobId,
        planner_generation: u64,
    ) -> Result<Option<VerifiedArtifact>, StoreError> {
        self.lookup_with_gen(repo, path, current_blob, Some(planner_generation))
    }

    fn lookup_with_gen(
        &self,
        repo: &str,
        path: &str,
        current_blob: BlobId,
        expected_generation: Option<u64>,
    ) -> Result<Option<VerifiedArtifact>, StoreError> {
        match self.lookup_status_inner(repo, path, current_blob, expected_generation)? {
            LookupStatus::Hit(v) => Ok(Some(*v)),
            LookupStatus::Missing | LookupStatus::StaleSource { .. } | LookupStatus::StaleGeneration { .. } => {
                Ok(None)
            }
            LookupStatus::Corrupt { is_manifest: true, reason } => {
                Err(StoreError::CorruptManifest { reason })
            }
            LookupStatus::Corrupt { is_manifest: false, reason } => {
                Err(StoreError::CorruptPayload { reason })
            }
        }
    }

    /// Non-error reporting lookup distinguishing missing, stale source,
    /// stale generation, corruption, and verified hit.
    pub fn lookup_status(
        &self,
        repo: &str,
        path: &str,
        current_blob: BlobId,
    ) -> Result<LookupStatus, StoreError> {
        self.lookup_status_inner(repo, path, current_blob, None)
    }

    pub fn list_entries(&self, repo: &str) -> Result<Vec<RepoManifestItem>, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let manifest = self.load_manifest_opt(repo)?;
        Ok(match manifest {
            None => Vec::new(),
            Some(m) => m
                .entries
                .into_iter()
                .map(|(path, entry)| RepoManifestItem { path, entry })
                .collect(),
        })
    }

    /// Remove explicit `(repo, path)` entries (e.g. deleted files) via one
    /// atomic manifest swap. Returns count removed. Unreferenced payload files
    /// stay on disk for concurrent readers holding older manifests.
    pub fn invalidate(&self, repo: &str, paths: &[String]) -> Result<usize, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let _guard = lock_publish();
        let Some(mut manifest) = self.load_manifest_opt(repo)? else {
            return Ok(0);
        };
        let mut removed = 0usize;
        for p in paths {
            if manifest.entries.remove(p).is_some() {
                removed += 1;
            }
        }
        if removed > 0 {
            self.write_manifest_atomic(repo, manifest.entries)?;
        }
        Ok(removed)
    }

    /// Remove manifest entries for paths NOT in `existing_paths` (files deleted
    /// from repository) and return sorted removed paths for reporting.
    pub fn invalidate_missing(
        &self,
        repo: &str,
        existing_paths: &BTreeSet<String>,
    ) -> Result<Vec<String>, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let _guard = lock_publish();
        let Some(mut manifest) = self.load_manifest_opt(repo)? else {
            return Ok(Vec::new());
        };
        let removed: Vec<String> = manifest
            .entries
            .keys()
            .filter(|k| !existing_paths.contains(*k))
            .cloned()
            .collect();
        for k in &removed {
            manifest.entries.remove(k);
        }
        if !removed.is_empty() {
            self.write_manifest_atomic(repo, manifest.entries)?;
        }
        Ok(removed)
    }

    /// Compare manifest entries against current repository `(path -> blob)`
    /// map and optional expected planner generation. Removes deleted paths,
    /// changed-blob entries, and generation-mismatched entries in one atomic
    /// manifest update and reports all removed paths sorted per category.
    pub fn invalidate_stale(
        &self,
        repo: &str,
        current_blobs: &BTreeMap<String, BlobId>,
        expected_planner_generation: Option<u64>,
    ) -> Result<InvalidationReport, StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let _guard = lock_publish();
        let mut report = InvalidationReport::default();
        let Some(mut manifest) = self.load_manifest_opt(repo)? else {
            return Ok(report);
        };
        let mut to_remove = Vec::new();
        for (path, entry) in &manifest.entries {
            match current_blobs.get(path) {
                None => {
                    report.deleted.push(path.clone());
                    to_remove.push(path.clone());
                }
                Some(cur) if *cur != entry.blob => {
                    report.stale_blob.push(path.clone());
                    to_remove.push(path.clone());
                }
                _ => {
                    if let Some(g) = expected_planner_generation {
                        if entry.planner_generation != g {
                            report.stale_generation.push(path.clone());
                            to_remove.push(path.clone());
                        }
                    }
                }
            }
        }
        for k in &to_remove {
            manifest.entries.remove(k);
        }
        if !to_remove.is_empty() {
            self.write_manifest_atomic(repo, manifest.entries)?;
        }
        report.deleted.sort();
        report.stale_blob.sort();
        report.stale_generation.sort();
        Ok(report)
    }

    /// Reset a repo manifest to an empty valid manifest atomically (recovery
    /// from a corrupt manifest file). Payload files are left untouched.
    pub fn reset_repo_manifest(&self, repo: &str) -> Result<(), StoreError> {
        validate_repo(repo, self.inner.options.max_repo_bytes)?;
        let _guard = lock_publish();
        self.write_manifest_atomic(repo, BTreeMap::new())
    }
}

fn read_optional_bounded(path: &Path, max_bytes: u64) -> Result<Option<Vec<u8>>, StoreError> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(StoreError::Io(e)),
    };
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(StoreError::LimitExceeded {
            what: "file read",
            limit: max_bytes,
            actual: buf.len() as u64,
        });
    }
    Ok(Some(buf))
}

fn atomic_write(dir: &Path, final_path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    fs::create_dir_all(dir)?;
    let mut last_err: Option<std::io::Error> = None;
    for _ in 0..64 {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".tmp-{}-{n}.part", std::process::id()));
        let file_res = OpenOptions::new().write(true).create_new(true).open(&tmp);
        let mut file = match file_res {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(e);
                continue;
            }
            Err(e) => return Err(StoreError::Io(e)),
        };
        let write_res = file.write_all(bytes).and_then(|_| file.sync_all());
        drop(file);
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(StoreError::Io(e));
        }
        match fs::rename(&tmp, final_path) {
            Ok(()) => {
                #[cfg(unix)]
                if let Ok(d) = File::open(dir) {
                    let _ = d.sync_all();
                }
                return Ok(());
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(StoreError::Io(e));
            }
        }
    }
    Err(StoreError::Io(last_err.unwrap_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::AlreadyExists, "exhausted temp name attempts")
    })))
}
