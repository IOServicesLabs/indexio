use crate::extract::common::config_fact;
use crate::model::{ConfigDirection, Language, ServiceFact};
use crate::scan::ExtractContext;

pub(crate) fn extract_dotenv(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let ctx = ExtractContext::new(repo, path, content, content.to_string(), Language::Dotenv);
    let mut out = Vec::new();
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let leading = line.len() - trimmed.len();
        let entry = trimmed
            .strip_prefix("export ")
            .unwrap_or(trimmed)
            .trim_start();
        if let Some((key, value)) = entry.split_once('=') {
            let key = key.trim();
            if valid_env_key(key) {
                let start = offset + line.find(key).unwrap_or(leading);
                let end = start + key.len();
                if let Some(fact) = config_fact(
                    &ctx,
                    start,
                    end,
                    ConfigDirection::Producer,
                    key,
                    Some(key.to_string()),
                    Some(clean_value(value)),
                    "dotenv",
                    0.98,
                ) {
                    out.push(fact);
                }
            }
        }
        offset += line.len();
    }
    out
}

pub(crate) fn extract_properties(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let ctx = ExtractContext::new(
        repo,
        path,
        content,
        content.to_string(),
        Language::Properties,
    );
    let mut out = Vec::new();
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') && !trimmed.starts_with('!') {
            if let Some(sep) = trimmed.find(['=', ':']) {
                let key = trimmed[..sep].trim();
                if !key.is_empty() {
                    let start = offset + line.find(key).unwrap_or(0);
                    if let Some(fact) = config_fact(
                        &ctx,
                        start,
                        start + key.len(),
                        ConfigDirection::Producer,
                        key,
                        None,
                        Some(clean_value(&trimmed[sep + 1..])),
                        "java-properties",
                        0.96,
                    ) {
                        out.push(fact);
                    }
                }
            }
        }
        offset += line.len();
    }
    out
}

pub(crate) fn extract_yaml(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let ctx = ExtractContext::new(repo, path, content, content.to_string(), Language::Yaml);
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut out = Vec::new();
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        let indent = line.len() - line.trim_start_matches(' ').len();
        let raw_trimmed = line.trim();
        if raw_trimmed.is_empty() || raw_trimmed.starts_with('#') || raw_trimmed == "---" {
            offset += line.len();
            continue;
        }
        if raw_trimmed.starts_with("- ") {
            offset += line.len();
            continue;
        }
        let without_comment = strip_yaml_comment(line.trim_start_matches(' '));
        let Some(colon) = without_comment.find(':') else {
            offset += line.len();
            continue;
        };
        let key = without_comment[..colon]
            .trim()
            .trim_matches('"')
            .trim_matches('\'');
        if key.is_empty() || key.contains('{') || key.contains('[') || key.contains(' ') {
            offset += line.len();
            continue;
        }
        while stack.last().is_some_and(|(level, _)| *level >= indent) {
            stack.pop();
        }
        let rest = without_comment[colon + 1..].trim();
        if rest.is_empty() || rest == "|" || rest == ">" {
            if rest.is_empty() {
                stack.push((indent, key.to_string()));
            }
        } else {
            let prefix: Vec<&str> = stack.iter().map(|(_, k)| k.as_str()).collect();
            let full_key = if prefix.is_empty() {
                key.to_string()
            } else {
                format!("{}.{}", prefix.join("."), key)
            };
            let line_in_source = &line[indent..];
            let key_pos_in_trimmed = line_in_source.find(key).unwrap_or(0);
            let start = offset + indent + key_pos_in_trimmed;
            let env = (key.chars().any(|c| c.is_ascii_uppercase())
                && !key.contains('.')
                && !key.contains('-'))
            .then(|| key.to_string());
            if let Some(fact) = config_fact(
                &ctx,
                start,
                start + key.len(),
                ConfigDirection::Producer,
                &full_key,
                env,
                Some(clean_value(rest)),
                "yaml-config",
                0.93,
            ) {
                out.push(fact);
            }
        }
        offset += line.len();
    }
    out
}

fn strip_yaml_comment(line: &str) -> String {
    let mut single = false;
    let mut double = false;
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    for (idx, ch) in chars {
        if ch == '\'' && !double {
            single = !single;
        } else if ch == '"' && !single {
            double = !double;
        } else if ch == '#' && !single && !double {
            let preceded_space = idx == 0 || line[..idx].ends_with(char::is_whitespace);
            if preceded_space {
                return line[..idx].trim_end().to_string();
            }
        }
    }
    line.trim_end().to_string()
}

fn clean_value(value: &str) -> String {
    value
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_string()
}

fn valid_env_key(key: &str) -> bool {
    let mut chars = key.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}
