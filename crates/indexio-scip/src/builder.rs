use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::diagnostic::{codes, DiagnosticSeverity, DiagnosticsCollector};
use crate::limits::{truncate_str, ReadOptions};
use crate::model::{
    FileRecord, IndexFormat, IndexMetadata, IndexStats, LoadOutput, Moniker, NormalizedIndex,
    OccurrenceRecord, PackageInfo, ProjectInfo, RepositoryInfo, ScipSymbol, SignatureReference,
    SymbolKind, SymbolLocation, SymbolRecord, SymbolRelationship, ToolInfo,
};
use crate::symbol::descriptor_qualified_name;

fn fallback_display_name(raw_symbol: &str) -> String {
    if let Some(local) = raw_symbol.strip_prefix("local ") {
        return format!("local {local}");
    }
    raw_symbol
        .split(['/', '#', '.', ':', '(', '[']).rfind(|s| !s.is_empty())
        .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '$' && c != '+' && c != '-').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| raw_symbol.to_string())
}

pub(crate) fn candidate_better<T: Ord>(
    cur: &Option<(u8, T)>,
    rank: u8,
    val: &T,
) -> bool {
    match cur {
        None => true,
        Some((cr, cv)) => rank > *cr || (rank == *cr && val < cv),
    }
}

pub(crate) fn better_display_candidate(
    cur: &Option<(u8, String)>,
    rank: u8,
    val: &str,
) -> bool {
    !val.is_empty() && candidate_better(cur, rank, &val.to_string())
}

#[derive(Default)]
pub(crate) struct SymbolInput {
    pub key: String,
    pub raw_symbol: String,
    pub display_name: Option<String>,
    pub display_rank: u8,
    pub derived_name: Option<String>,
    pub kind: SymbolKind,
    pub kind_rank: u8,
    pub raw_kind: Option<String>,
    pub qualified_name: Option<String>,
    pub qualified_rank: u8,
    pub scip_symbol: Option<ScipSymbol>,
    pub package_key: Option<String>,
    pub monikers: Vec<Moniker>,
    pub enclosing_key: Option<String>,
    pub enclosing_rank: u8,
    pub documentation: Vec<String>,
    pub doc_rank: u8,
    pub signature: Option<String>,
    pub signature_language: Option<String>,
    pub signature_rank: u8,
    pub signature_references: Vec<SignatureReference>,
    pub detail: Option<String>,
    pub deprecated: bool,
    pub relationships: Vec<SymbolRelationship>,
}

struct SymbolAccum {
    format: IndexFormat,
    raw_symbol: String,
    scip_symbol: Option<ScipSymbol>,
    display_name: Option<(u8, String)>,
    derived_name: Option<String>,
    kind: Option<(u8, SymbolKind, Option<String>)>,
    qualified_name: Option<(u8, String)>,
    package_keys: BTreeSet<String>,
    monikers: BTreeSet<Moniker>,
    enclosing: Option<(u8, String)>,
    documentation: Option<(u8, usize, Vec<String>)>,
    signature: Option<(u8, usize, String, Option<String>)>,
    signature_references: BTreeSet<SignatureReference>,
    detail: Option<String>,
    deprecated: bool,
    relationships: BTreeSet<SymbolRelationship>,
    relationships_limit_reported: bool,
    monikers_limit_reported: bool,
    definitions: BTreeSet<SymbolLocation>,
    declarations: BTreeSet<SymbolLocation>,
}

pub(crate) struct FileInput {
    pub path: String,
    pub uri: Option<String>,
    pub language: String,
    pub position_encoding: crate::model::PositionEncoding,
    pub text: Option<String>,
    pub blob_id: Option<String>,
    pub line_count: Option<u32>,
    pub byte_len: Option<u64>,
    pub skipped_syntax_only: u64,
}

struct FileAccum {
    record: FileRecord,
    occurrences: Vec<OccurrenceRecord>,
}

pub(crate) struct IndexBuilder {
    pub options: ReadOptions,
    pub format: IndexFormat,
    pub metadata: IndexMetadata,
    pub diag: DiagnosticsCollector,
    packages: BTreeMap<String, PackageInfo>,
    repositories: BTreeSet<RepositoryInfo>,
    projects: BTreeSet<ProjectInfo>,
    symbols: BTreeMap<String, SymbolAccum>,
    files: BTreeMap<String, FileAccum>,
    total_occurrences: usize,
    pub truncated: bool,
    pub documents_seen_hint: Option<u64>,
    enriched_symbols: HashSet<String>,
}

impl IndexBuilder {
    pub fn new(format: IndexFormat, options: ReadOptions) -> Self {
        let max_diag = options.limits.max_diagnostics;
        let metadata = IndexMetadata {
            format: Some(format),
            ..Default::default()
        };
        Self {
            options,
            format,
            metadata,
            diag: DiagnosticsCollector::new(max_diag),
            packages: BTreeMap::new(),
            repositories: BTreeSet::new(),
            projects: BTreeSet::new(),
            symbols: BTreeMap::new(),
            files: BTreeMap::new(),
            total_occurrences: 0,
            truncated: false,
            documents_seen_hint: None,
            enriched_symbols: HashSet::new(),
        }
    }

    pub fn set_tool(&mut self, tool: ToolInfo) {
        if self.metadata.tool.is_none() || tool.name < self.metadata.tool.as_ref().unwrap().name {
            self.metadata.tool = Some(tool);
        }
    }

    pub fn add_repository(&mut self, repo: RepositoryInfo) {
        if !repo.url.is_empty() {
            self.repositories.insert(repo);
        }
    }

    pub fn add_project(&mut self, project: ProjectInfo) {
        self.projects.insert(project);
    }

    pub fn string_cap(&mut self, s: &str, context: &str) -> String {
        let (t, truncated) = truncate_str(s, self.options.limits.max_string_bytes);
        if truncated {
            self.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_STRING_TRUNCATED,
                format!("{} string truncated from {} to {} bytes", context, s.len(), t.len()),
                None,
                None,
            );
        }
        t.to_string()
    }

    pub fn add_package(
        &mut self,
        manager: &str,
        name: &str,
        version: &str,
        uri: Option<String>,
        repository: Option<RepositoryInfo>,
    ) -> String {
        let manager = self.string_cap(manager, "package manager");
        let name = self.string_cap(name, "package name");
        let version = self.string_cap(version, "package version");
        if let Some(repo) = &repository {
            self.add_repository(repo.clone());
        }
        let key = PackageInfo::compute_key(&manager, &name, &version, repository.as_ref());
        self.packages
            .entry(key.clone())
            .and_modify(|p| {
                if p.uri.is_none() && uri.is_some() {
                    p.uri = uri.clone();
                }
                if p.repository.is_none() && repository.is_some() {
                    p.repository = repository.clone();
                }
            })
            .or_insert(PackageInfo {
                key: key.clone(),
                manager,
                name,
                version,
                uri,
                repository,
            });
        key
    }

    pub fn enrich_symbol_once(&mut self, input: SymbolInput) {
        if self.enriched_symbols.insert(input.key.clone()) {
            self.add_symbol(input);
        }
    }

    pub fn add_symbol(&mut self, input: SymbolInput) {
        let max_mono = self.options.limits.max_monikers_per_symbol;
        let max_rel = self.options.limits.max_relationships_per_symbol;
        let max_doc_items = self.options.limits.max_documentation_items;
        let max_doc_bytes = self.options.limits.max_documentation_bytes_per_symbol;

        let auto_pkg = input.scip_symbol.as_ref().and_then(|s| {
            s.package.as_ref().map(|p| {
                self.add_package(&p.manager, &p.name, &p.version, None, None)
            })
        });
        let auto_pkg_ref = auto_pkg;

        let acc = self
            .symbols
            .entry(input.key.clone())
            .or_insert_with(|| SymbolAccum {
                format: self.format,
                raw_symbol: input.raw_symbol.clone(),
                scip_symbol: None,
                display_name: None,
                derived_name: None,
                kind: None,
                qualified_name: None,
                package_keys: BTreeSet::new(),
                monikers: BTreeSet::new(),
                enclosing: None,
                documentation: None,
                signature: None,
                signature_references: BTreeSet::new(),
                detail: None,
                deprecated: false,
                relationships: BTreeSet::new(),
                relationships_limit_reported: false,
                monikers_limit_reported: false,
                definitions: BTreeSet::new(),
                declarations: BTreeSet::new(),
            });

        if acc.raw_symbol.is_empty() && !input.raw_symbol.is_empty() {
            acc.raw_symbol = input.raw_symbol.clone();
        }
        if acc.scip_symbol.is_none() && input.scip_symbol.is_some() {
            acc.scip_symbol = input.scip_symbol;
        }
        if let Some(name) = &input.display_name {
            if better_display_candidate(&acc.display_name, input.display_rank, name) {
                acc.display_name = Some((input.display_rank, name.clone()));
            }
        }
        if acc.derived_name.is_none() && input.derived_name.is_some() {
            acc.derived_name = input.derived_name;
        }
        let kind_cand = (input.kind_rank, input.kind, input.raw_kind);
        let kind_better = match &acc.kind {
            None => true,
            Some((cr, ck, _)) => {
                input.kind_rank > *cr || (input.kind_rank == *cr && input.kind < *ck)
            }
        };
        if kind_better {
            acc.kind = Some(kind_cand);
        }
        if better_display_candidate(&acc.qualified_name, input.qualified_rank, input.qualified_name.as_deref().unwrap_or("")) {
            if let Some(q) = input.qualified_name {
                acc.qualified_name = Some((input.qualified_rank, q));
            }
        }
        if let Some(pk) = input.package_key.or(auto_pkg_ref) {
            acc.package_keys.insert(pk);
        }
        if better_display_candidate(
            &acc.enclosing,
            input.enclosing_rank,
            input.enclosing_key.as_deref().unwrap_or(""),
        ) {
            if let Some(ek) = input.enclosing_key {
                acc.enclosing = Some((input.enclosing_rank, ek));
            }
        }

        for m in input.monikers {
            if acc.monikers.len() >= max_mono && !acc.monikers.contains(&m) {
                if !acc.monikers_limit_reported {
                    acc.monikers_limit_reported = true;
                    self.diag.emit(
                        DiagnosticSeverity::Warning,
                        codes::LIMIT_COUNT,
                        format!("symbol moniker limit of {max_mono} reached"),
                        None,
                        Some(acc.raw_symbol.clone()),
                    );
                }
                continue;
            }
            acc.monikers.insert(m);
        }

        for r in input.relationships {
            if acc.relationships.len() >= max_rel && !acc.relationships.contains(&r) {
                if !acc.relationships_limit_reported {
                    acc.relationships_limit_reported = true;
                    self.diag.emit(
                        DiagnosticSeverity::Warning,
                        codes::LIMIT_COUNT,
                        format!("symbol relationship limit of {max_rel} reached"),
                        None,
                        Some(acc.raw_symbol.clone()),
                    );
                }
                self.truncated = true;
                continue;
            }
            acc.relationships.insert(r);
        }

        if !input.documentation.is_empty() {
            let mut docs = Vec::new();
            let mut bytes = 0usize;
            let mut limited = false;
            for d in &input.documentation {
                if d.is_empty() {
                    continue;
                }
                if docs.len() >= max_doc_items || bytes + d.len() > max_doc_bytes {
                    limited = true;
                    break;
                }
                bytes += d.len();
                docs.push(d.clone());
            }
            if limited {
                self.diag.emit(
                    DiagnosticSeverity::Warning,
                    codes::LIMIT_DOCUMENTATION_TRUNCATED,
                    format!("documentation truncated to {max_doc_items} items / {max_doc_bytes} bytes"),
                    None,
                    Some(acc.raw_symbol.clone()),
                );
            }
            if !docs.is_empty() {
                let joined_len: usize = docs.iter().map(|d| d.len()).sum();
                let better = match &acc.documentation {
                    None => true,
                    Some((cr, cb, cd)) => {
                        input.doc_rank > *cr
                            || (input.doc_rank == *cr && joined_len > *cb)
                            || (input.doc_rank == *cr
                                && joined_len == *cb
                                && docs.join("\n\n") < cd.join("\n\n"))
                    }
                };
                if better {
                    acc.documentation = Some((input.doc_rank, joined_len, docs));
                }
            }
        }

        if let Some(sig) = &input.signature {
            if !sig.is_empty() {
                let better = match &acc.signature {
                    None => true,
                    Some((cr, cb, cs, _)) => {
                        input.signature_rank > *cr
                            || (input.signature_rank == *cr && sig.len() > *cb)
                            || (input.signature_rank == *cr
                                && sig.len() == *cb
                                && sig.as_str() < cs.as_str())
                    }
                };
                if better {
                    acc.signature = Some((
                        input.signature_rank,
                        sig.len(),
                        sig.clone(),
                        input.signature_language,
                    ));
                }
            }
        }

        for sr in input.signature_references {
            acc.signature_references.insert(sr);
        }
        if let Some(detail) = input.detail.filter(|d| !d.is_empty()) {
            if acc.detail.as_ref().is_none_or(|cur| detail < *cur) {
                acc.detail = Some(detail);
            }
        }
        acc.deprecated |= input.deprecated;
    }

    pub fn ensure_symbol_stub(&mut self, key: &str, raw_symbol: &str, derived_name: Option<String>) {
        self.add_symbol(SymbolInput {
            key: key.to_string(),
            raw_symbol: raw_symbol.to_string(),
            derived_name,
            ..Default::default()
        });
    }

    pub fn add_definition_location(
        &mut self,
        key: &str,
        loc: SymbolLocation,
        declaration: bool,
    ) {
        self.ensure_symbol_stub(key, key, None);
        if let Some(acc) = self.symbols.get_mut(key) {
            let set = if declaration {
                &mut acc.declarations
            } else {
                &mut acc.definitions
            };
            if let Some(existing) = set
                .iter()
                .find(|l| l.path == loc.path && l.range == loc.range)
                .cloned()
            {
                if existing.full_range.is_none() && loc.full_range.is_some() {
                    set.remove(&existing);
                    set.insert(loc);
                }
            } else {
                set.insert(loc);
            }
        }
    }

    pub fn add_file_metadata(&mut self, input: FileInput) {
        let text_for_retention = if self.options.retain_source_text {
            input.text
        } else {
            None
        };
        self.files
            .entry(input.path.clone())
            .and_modify(|f| {
                if f.record.uri.is_none() && input.uri.is_some() {
                    f.record.uri = input.uri.clone();
                }
                if f.record.language.is_empty() && !input.language.is_empty() {
                    f.record.language = input.language.clone();
                }
                if f.record.text.is_none() && text_for_retention.is_some() {
                    f.record.text = text_for_retention.clone();
                }
                if f.record.blob_id.is_none() && input.blob_id.is_some() {
                    f.record.blob_id = input.blob_id.clone();
                }
                if f.record.line_count.is_none() && input.line_count.is_some() {
                    f.record.line_count = input.line_count;
                }
                if f.record.byte_len.is_none() && input.byte_len.is_some() {
                    f.record.byte_len = input.byte_len;
                }
                f.record.skipped_syntax_only_occurrences = f
                    .record
                    .skipped_syntax_only_occurrences
                    .saturating_add(input.skipped_syntax_only);
            })
            .or_insert_with(|| FileAccum {
                record: FileRecord {
                    path: input.path,
                    uri: input.uri,
                    language: input.language,
                    position_encoding: input.position_encoding,
                    line_count: input.line_count,
                    byte_len: input.byte_len,
                    blob_id: input.blob_id,
                    text: text_for_retention,
                    occurrences: Vec::new(),
                    skipped_syntax_only_occurrences: input.skipped_syntax_only,
                    truncated: false,
                },
                occurrences: Vec::new(),
            });
    }

    pub fn add_occurrence(&mut self, path: &str, occ: OccurrenceRecord) {
        let max_total = self.options.limits.max_total_occurrences;
        let max_per_doc = self.options.limits.max_occurrences_per_document;
        if self.total_occurrences >= max_total {
            self.truncated = true;
            self.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_COUNT,
                format!("total occurrence limit of {max_total} reached; further occurrences skipped"),
                Some(path.to_string()),
                None,
            );
            if let Some(f) = self.files.get_mut(path) {
                f.record.truncated = true;
            }
            return;
        }
        let file = self.files.entry(path.to_string()).or_insert_with(|| FileAccum {
            record: FileRecord {
                path: path.to_string(),
                uri: None,
                language: String::new(),
                position_encoding: crate::model::PositionEncoding::Unspecified,
                line_count: None,
                byte_len: None,
                blob_id: None,
                text: None,
                occurrences: Vec::new(),
                skipped_syntax_only_occurrences: 0,
                truncated: false,
            },
            occurrences: Vec::new(),
        });
        if file.occurrences.len() >= max_per_doc {
            file.record.truncated = true;
            self.truncated = true;
            self.diag.emit(
                DiagnosticSeverity::Warning,
                codes::LIMIT_COUNT,
                format!("per-document occurrence limit of {max_per_doc} reached"),
                Some(path.to_string()),
                None,
            );
            return;
        }
        file.occurrences.push(occ);
        self.total_occurrences += 1;
    }

    pub fn add_skipped_syntax_only(&mut self, path: &str, count: u64) {
        if count == 0 {
            return;
        }
        if let Some(f) = self.files.get_mut(path) {
            f.record.skipped_syntax_only_occurrences =
                f.record.skipped_syntax_only_occurrences.saturating_add(count);
        }
    }

    pub fn mark_file_truncated(&mut self, path: &str) {
        self.truncated = true;
        if let Some(f) = self.files.get_mut(path) {
            f.record.truncated = true;
        }
    }

    pub fn finish(mut self) -> LoadOutput {
        self.metadata.repositories = self.repositories.into_iter().collect();
        self.metadata.projects = self.projects.into_iter().collect();
        let packages: Vec<PackageInfo> = self.packages.into_values().collect();

        let mut symbols = Vec::with_capacity(self.symbols.len());
        for (key, acc) in self.symbols {
            let display_name = acc
                .display_name
                .map(|(_, s)| s)
                .or(acc.derived_name)
                .unwrap_or_else(|| fallback_display_name(&acc.raw_symbol));
            let qualified_name = acc
                .qualified_name
                .map(|(_, s)| s)
                .or_else(|| {
                    acc.scip_symbol
                        .as_ref()
                        .map(descriptor_qualified_name)
                        .filter(|q| !q.is_empty())
                })
                .unwrap_or_else(|| display_name.clone());
            let (kind, raw_kind) = match acc.kind {
                Some((_, k, raw)) => (k, raw),
                None => (SymbolKind::Unknown, None),
            };
            let documentation = acc
                .documentation
                .map(|(_, _, docs)| docs)
                .unwrap_or_default();
            let (signature, signature_language) = acc
                .signature
                .map(|(_, _, s, lang)| (Some(s), lang))
                .unwrap_or((None, None));
            let signature_references = acc.signature_references.into_iter().collect();
            let relationships: Vec<SymbolRelationship> =
                acc.relationships.into_iter().collect();
            let definitions: Vec<SymbolLocation> =
                acc.definitions.into_iter().collect();
            let declarations: Vec<SymbolLocation> =
                acc.declarations.into_iter().collect();
            let external = definitions.is_empty() && declarations.is_empty();
            symbols.push(SymbolRecord {
                key,
                raw_symbol: acc.raw_symbol,
                format: acc.format,
                display_name,
                qualified_name,
                kind,
                raw_kind,
                scip_symbol: acc.scip_symbol,
                package_key: acc.package_keys.into_iter().next(),
                monikers: acc.monikers.into_iter().collect(),
                enclosing_symbol: acc.enclosing.map(|(_, s)| s),
                documentation,
                signature,
                signature_language,
                signature_references,
                detail: acc.detail,
                deprecated: acc.deprecated,
                relationships,
                definitions,
                declarations,
                external,
            });
        }

        let documents_seen = self.documents_seen_hint.unwrap_or(self.files.len() as u64);
        let mut files = Vec::with_capacity(self.files.len());
        let mut total_occ = 0u64;
        for (_, mut f) in self.files {
            f.occurrences.sort_by(|a, b| {
                (
                    a.range.start_line,
                    a.range.start_col,
                    a.range.end_line,
                    a.range.end_col,
                    a.range.column_unit,
                    a.symbol_key.as_str(),
                    a.roles,
                )
                    .cmp(&(
                        b.range.start_line,
                        b.range.start_col,
                        b.range.end_line,
                        b.range.end_col,
                        b.range.column_unit,
                        b.symbol_key.as_str(),
                        b.roles,
                    ))
            });
            if self.options.deduplicate_occurrences {
                let before = f.occurrences.len();
                f.occurrences.dedup();
                let removed = before - f.occurrences.len();
                if removed > 0 {
                    self.diag.info(
                        codes::DUPLICATE_OCCURRENCE,
                        format!("collapsed {removed} exact duplicate occurrence(s) in this document"),
                        Some(f.record.path.clone()),
                        None,
                    );
                }
            }
            total_occ += f.occurrences.len() as u64;
            f.record.occurrences = f.occurrences;
            files.push(f.record);
        }

        let mut rels_total = 0u64;
        let mut all_monikers = BTreeSet::new();
        for s in &symbols {
            rels_total += s.relationships.len() as u64;
            for m in &s.monikers {
                all_monikers.insert(m.clone());
            }
        }

        let stats = IndexStats {
            documents_seen,
            documents_ingested: files.len() as u64,
            symbols_total: symbols.len(),
            packages_total: packages.len(),
            occurrences_total: total_occ,
            relationships_total: rels_total,
            monikers_total: all_monikers.len() as u64,
        };

        LoadOutput {
            index: NormalizedIndex {
                metadata: self.metadata,
                packages,
                symbols,
                files,
                stats,
                truncated: self.truncated,
            },
            diagnostics: self.diag.finish(),
        }
    }
}
