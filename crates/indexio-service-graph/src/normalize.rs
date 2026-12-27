pub fn normalize_route_method(method: &str) -> String {
    let trimmed = method
        .trim()
        .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '*');
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("any") || trimmed == "*" {
        "*".to_string()
    } else {
        trimmed.to_ascii_uppercase()
    }
}

pub(crate) fn split_url(raw: &str) -> (Option<String>, String) {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| c == '"' || c == '\'' || c == '`');
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let host = authority
            .rsplit('@')
            .next()
            .unwrap_or(authority)
            .to_ascii_lowercase();
        let path_and_query = &rest[authority_end..];
        let path_end = path_and_query
            .find(['?', '#'])
            .unwrap_or(path_and_query.len());
        let path = &path_and_query[..path_end];
        let path = if path.is_empty() { "/" } else { path };
        let _ = scheme;
        return (
            if host.is_empty() { None } else { Some(host) },
            path.to_string(),
        );
    }
    let path_end = trimmed.find(['?', '#']).unwrap_or(trimmed.len());
    (None, trimmed[..path_end].to_string())
}

pub fn normalize_route_path(raw: &str) -> String {
    let (_, path_only) = split_url(raw);
    let path_only = path_only.trim();
    if path_only.is_empty() {
        return "/".to_string();
    }
    let mut out = String::with_capacity(path_only.len() + 1);
    for segment in path_only.split('/') {
        if segment.is_empty() {
            continue;
        }
        out.push('/');
        out.push_str(&normalize_route_segment(segment));
    }
    if out.len() > 1 && out.ends_with('/') {
        out.pop();
    }
    if out.is_empty() {
        "/".to_string()
    } else {
        out
    }
}

fn normalize_route_segment(segment: &str) -> String {
    let s = segment.trim();
    if s.starts_with('<') && s.ends_with('>') {
        return "{}".to_string();
    }
    if s.starts_with('{') && s.ends_with('}') && !s.contains("}${") {
        return "{}".to_string();
    }
    if let Some(rest) = s.strip_prefix(':') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return "{}".to_string();
        }
    }
    let mut value = s.to_string();
    while let Some(start) = value.find("${") {
        if let Some(rel_end) = value[start + 2..].find('}') {
            let end = start + 2 + rel_end + 1;
            value.replace_range(start..end, "{}");
        } else {
            break;
        }
    }
    value
}

pub fn join_route_paths(prefix: &str, child: &str) -> String {
    let p = prefix.trim().trim_end_matches('/');
    let c = child.trim().trim_start_matches('/');
    if p.is_empty() {
        return normalize_route_path(c);
    }
    if c.is_empty() {
        return normalize_route_path(p);
    }
    normalize_route_path(&format!("{p}/{c}"))
}

pub(crate) fn route_segments(path: &str) -> Vec<&str> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        Vec::new()
    } else {
        trimmed.split('/').collect()
    }
}

pub fn route_paths_compatible(a: &str, b: &str) -> bool {
    let a = normalize_route_path(a);
    let b = normalize_route_path(b);
    let left = route_segments(&a);
    let right = route_segments(&b);
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(l, r)| *l == *r || *l == "{}" || *r == "{}")
}

pub fn normalize_service_name(service: &str) -> String {
    let trimmed = service
        .trim()
        .trim_matches('/')
        .trim_matches('"')
        .trim_matches('\'');
    trimmed
        .split('/')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

pub fn normalize_config_key(key: &str) -> String {
    key.trim()
        .trim_matches(|c: char| c == '"' || c == '\'' || c == '`')
        .to_ascii_lowercase()
}

pub fn config_env_key(key: &str) -> String {
    let mut out = String::new();
    let mut prev_lower = false;
    for ch in key.trim().chars() {
        if ch == '.' || ch == '-' || ch == ' ' {
            if !out.ends_with('_') && !out.is_empty() {
                out.push('_');
            }
            prev_lower = false;
        } else if ch.is_ascii_uppercase() {
            if prev_lower && !out.ends_with('_') {
                out.push('_');
            }
            out.push(ch);
            prev_lower = false;
        } else {
            out.push(ch.to_ascii_uppercase());
            prev_lower = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        }
    }
    out
}

pub fn normalize_table_name(table: &str) -> String {
    table
        .trim()
        .trim_end_matches(';')
        .split('.')
        .map(|part| {
            part.trim()
                .trim_matches('"')
                .trim_matches('`')
                .trim_matches('[')
                .trim_matches(']')
        })
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(".")
        .to_ascii_lowercase()
}

pub(crate) fn short_type_name(value: &str) -> String {
    let cleaned = value
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim_start_matches("dyn ")
        .trim();
    let without_generics = if let Some(start) = cleaned.find('<') {
        if cleaned.ends_with('>') && start > 0 {
            let outer = cleaned[..start]
                .rsplit(['.', ':'])
                .next()
                .unwrap_or(&cleaned[..start]);
            if matches!(outer, "Arc" | "Rc" | "Box" | "Option") {
                return short_type_name(&cleaned[start + 1..cleaned.len() - 1]);
            }
        }
        &cleaned[..start]
    } else {
        cleaned
    };
    without_generics
        .rsplit(['.', ':', '$'])
        .next()
        .unwrap_or(without_generics)
        .trim()
        .to_string()
}

pub(crate) fn snake_to_pascal(value: &str) -> String {
    value
        .split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect()
}
