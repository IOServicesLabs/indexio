mod common;
mod config_files;
mod java;
mod proto;
mod python;
mod rust_lang;
mod sql;
mod ts_js;

pub(crate) use common::{clean_di_key, emit_grpc_path_literals};
pub(crate) use sql::extract_sql_literals;

use std::collections::BTreeSet;

use crate::model::{Language, ServiceFact};

pub(crate) fn extract_file(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    if content.is_empty() {
        return Vec::new();
    }
    let normalized = path.replace('\\', "/");
    let file_name = normalized.rsplit('/').next().unwrap_or(&normalized);
    let lower_name = file_name.to_ascii_lowercase();
    let ext = lower_name.rsplit_once('.').map(|(_, e)| e).unwrap_or("");

    let mut facts = if lower_name == ".env" || lower_name.starts_with(".env.") || ext == "env" {
        config_files::extract_dotenv(repo, path, content)
    } else {
        match ext {
            "yml" | "yaml" => config_files::extract_yaml(repo, path, content),
            "properties" => config_files::extract_properties(repo, path, content),
            "proto" => proto::extract_proto(repo, path, content),
            "sql" => sql::extract_sql_file(repo, path, content),
            "rs" => rust_lang::extract_rust(repo, path, content),
            "ts" | "tsx" | "mts" | "cts" => {
                ts_js::extract_ts_js(repo, path, content, Language::TypeScript)
            }
            "js" | "jsx" | "mjs" | "cjs" => {
                ts_js::extract_ts_js(repo, path, content, Language::JavaScript)
            }
            "py" | "pyi" => python::extract_python(repo, path, content),
            "java" => java::extract_java(repo, path, content),
            _ => Vec::new(),
        }
    };

    facts.sort_by_key(ServiceFact::sort_key);
    let mut seen = BTreeSet::new();
    facts.retain(|fact| {
        seen.insert(format!(
            "{}|{}|{}|{}",
            fact.meta().location.path,
            fact.meta().location.range.start_byte,
            fact.meta().location.range.end_byte,
            fact.identity_for_dedup()
        ))
    });
    facts.sort_by_key(ServiceFact::sort_key);
    facts
}
