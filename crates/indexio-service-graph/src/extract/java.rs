use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::extract::common::{config_fact, di_fact, http_route, rpc_fact};
use crate::extract::{emit_grpc_path_literals, extract_sql_literals};
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, Language, RpcDirection, RpcProtocol, ServiceFact,
};
use crate::normalize::{join_route_paths, short_type_name};
use crate::scan::{
    find_literals, literal_value, mask_comments, matching_delimiter, split_args, ExtractContext,
};

static CLASS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:class|interface)\s+([A-Za-z_]\w*)").unwrap());
static REQUEST_MAPPING_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"@RequestMapping\s*\(").unwrap());
static FEIGN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"@FeignClient\s*\(").unwrap());
static METHOD_MAPPING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"@(GetMapping|PostMapping|PutMapping|DeleteMapping|PatchMapping|RequestMapping)\s*\(",
    )
    .unwrap()
});
static REQUEST_METHOD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"RequestMethod\s*\.\s*([A-Z]+)").unwrap());
static NAMED_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?:\bvalue|\bpath)\s*=\s*(\{[^}]*\}|"[^"]*")"#).unwrap());
static REST_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(restTemplate|httpClient)\s*\.\s*(getForObject|getForEntity|postForObject|postForEntity|put|delete|exchange)\s*\(")
        .unwrap()
});
static WEBCLIENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.(get|post|put|delete|patch)\s*\(\s*\)\s*\.uri\s*\(").unwrap());
static VALUE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"@Value\s*\(\s*"([^"]+)"\s*\)"#).unwrap());
static GET_PROPERTY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:environment|env)\s*\.\s*getProperty\s*\(").unwrap());
static BEAN_METHOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@Bean(?:\s*\([^)]*\))?\s+(?:public\s+|protected\s+)?([A-Za-z_][\w.]*)\s+([A-Za-z_]\w*)\s*\(").unwrap()
});
static STEREOTYPE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@(Service|Component|Repository|Controller|RestController)\b").unwrap()
});
static AUTOWIRED_FIELD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@Autowired(?P<ann>(?:\s*@\w+(?:\([^)]*\))?)*)\s+(?:private|protected|public)\s+([A-Za-z_][\w.<>]*)\s+\w+")
        .unwrap()
});
static QUALIFIER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"@Qualifier\s*\(\s*"([^"]+)"\s*\)"#).unwrap());
static STUB_NEW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:([A-Za-z_]\w*)\s*=\s*)?(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)Grpc\s*\.\s*new\w*Stub\s*\(",
    )
    .unwrap()
});
static GRPC_IMPL_METHOD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bpublic\s+\w[\w<>]*\s+([a-z]\w*)\s*\(").unwrap());
static GRPC_SERVER_CLASS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bclass\s+([A-Za-z_]\w*)\s+extends\s+(?:[A-Za-z_]\w*\.)*(?:([A-Za-z_]\w*)Grpc\.)?([A-Za-z_]\w*ImplBase)").unwrap()
});

pub(crate) fn extract_java(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let masked = mask_comments(content, true, false);
    let ctx = ExtractContext::new(repo, path, content, masked, Language::Java);
    let mut out = Vec::new();
    extract_java_classes(&ctx, &mut out);
    extract_java_http_clients(&ctx, &mut out);
    extract_java_config(&ctx, &mut out);
    extract_java_rpc(&ctx, &mut out);
    extract_sql_literals(&ctx, true, &mut out);
    emit_grpc_path_literals(&ctx, &ctx.masked.clone(), &mut out);
    out
}

fn extract_java_classes(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in CLASS_RE.captures_iter(&ctx.masked) {
        let class_m = cap.get(0).unwrap();
        let class_name = cap[1].to_string();
        let Some(rel_brace) = ctx.masked[class_m.end()..].find('{') else {
            continue;
        };
        let open_brace = class_m.end() + rel_brace;
        let Some(close_end) = matching_delimiter(&ctx.masked, open_brace, b'{', b'}') else {
            continue;
        };
        if open_brace - class_m.end() > 1500 {
            continue;
        }
        let prefix_start = java_prefix_start(&ctx.masked, class_m.start());
        let header_ann = &ctx.source[prefix_start..class_m.start()];
        let header_masked = &ctx.masked[prefix_start..class_m.start()];

        let mut class_paths = REQUEST_MAPPING_RE
            .find_iter(header_masked)
            .last()
            .map(|m| {
                let open = prefix_start + m.end() - 1;
                matching_delimiter(&ctx.masked, open, b'(', b')')
                    .map(|end| mapping_paths(&ctx.source[open + 1..end - 1]))
                    .unwrap_or_else(|| vec![String::new()])
            })
            .unwrap_or_else(|| vec![String::new()]);
        if class_paths.is_empty() {
            class_paths.push(String::new());
        }

        let feign_call = FEIGN_RE.find(header_masked).map(|m| {
            let open = prefix_start + m.end() - 1;
            matching_delimiter(&ctx.masked, open, b'(', b')')
                .map(|end| &ctx.source[open + 1..end - 1])
                .unwrap_or("")
        });
        let is_feign = feign_call.is_some();
        let feign_base = feign_call.and_then(|text| {
            let re = Regex::new(r#"\burl\s*=\s*"([^"]+)""#).ok()?;
            re.captures(text)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
        });
        let base_paths: Vec<String> = class_paths;

        let body = &ctx.masked[open_brace + 1..close_end - 1];
        for mapping in METHOD_MAPPING_RE.captures_iter(body) {
            let whole = mapping.get(0).unwrap();
            let open = open_brace + 1 + whole.end() - 1;
            let Some(end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
                continue;
            };
            let args_text = &ctx.source[open + 1..end - 1];
            let paths = mapping_paths(args_text);
            let method = mapping_method(&mapping[1], args_text);
            let handler = following_java_method(&ctx.masked, end);
            let direction = if is_feign {
                HttpDirection::Client
            } else {
                HttpDirection::Server
            };
            let framework = if is_feign {
                "spring-openfeign"
            } else {
                "spring"
            };
            for class_base in &base_paths {
                for sub in &paths {
                    let full = join_route_paths(class_base, sub);
                    out.push(http_route(
                        ctx,
                        open + 1,
                        end - 1,
                        direction,
                        &method,
                        &full,
                        feign_base.as_deref(),
                        framework,
                        if is_feign { 0.88 } else { 0.9 },
                        handler.clone(),
                    ));
                }
            }
        }

        let is_stereotype = STEREOTYPE_RE.is_match(header_masked);
        if is_stereotype {
            let mut provider_keys = vec![class_name.clone()];
            let header_code = &ctx.masked[class_m.end()..open_brace];
            if !header_ann.contains("@Controller") && !header_ann.contains("@RestController") {
                if let Some(impl_idx) = header_code.find("implements") {
                    for iface in header_code[impl_idx + "implements".len()..].split(',') {
                        let key = short_type_name(iface);
                        if !key.is_empty() {
                            provider_keys.push(key);
                        }
                    }
                }
            }
            for key in provider_keys {
                if let Some(fact) = di_fact(
                    ctx,
                    prefix_start,
                    class_m.end(),
                    DiDirection::Provider,
                    &key,
                    Some(class_name.clone()),
                    None,
                    "spring",
                    0.88,
                ) {
                    out.push(fact);
                }
            }
        }

        for bean in BEAN_METHOD_RE.captures_iter(&ctx.masked[open_brace + 1..close_end - 1]) {
            let bm = bean.get(0).unwrap();
            let abs_s = open_brace + 1 + bm.start();
            let abs_e = open_brace + 1 + bm.end();
            if let Some(fact) = di_fact(
                ctx,
                abs_s,
                abs_e,
                DiDirection::Provider,
                &bean[1],
                Some(bean[2].to_string()),
                None,
                "spring",
                0.9,
            ) {
                out.push(fact);
            }
            emit_param_consumers(ctx, abs_e - 1, "spring", out);
        }

        for field in AUTOWIRED_FIELD_RE.captures_iter(&ctx.masked[open_brace + 1..close_end - 1]) {
            let fm = field.get(0).unwrap();
            let qualifier = QUALIFIER_RE
                .captures(&field["ann"])
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string());
            if let Some(fact) = di_fact(
                ctx,
                open_brace + 1 + fm.start(),
                open_brace + 1 + fm.end(),
                DiDirection::Consumer,
                &field[2],
                None,
                qualifier,
                "spring",
                0.9,
            ) {
                out.push(fact);
            }
        }

        let ctor_re = Regex::new(&format!(r"\b{}\s*\(", regex::escape(&class_name))).unwrap();
        for ctor in ctor_re.find_iter(body) {
            let before =
                &body[body[..ctor.start()].rfind('\n').map(|i| i + 1).unwrap_or(0)..ctor.start()];
            let preceded_autowired = body[..ctor.start()]
                .rfind("@Autowired")
                .is_some_and(|idx| ctor.start() - idx < 60);
            let unusual_context = before.contains("new ")
                || !(before.trim().is_empty()
                    || before.trim().ends_with("public")
                    || before.trim().ends_with("private")
                    || before.trim().ends_with("protected"));
            if unusual_context && !preceded_autowired {
                continue;
            }
            emit_param_consumers_with_qualifier(
                ctx,
                open_brace + 1 + ctor.end() - 1,
                "spring",
                preceded_autowired,
                out,
            );
        }
    }
}

fn emit_param_consumers(
    ctx: &ExtractContext<'_>,
    open: usize,
    framework: &str,
    out: &mut Vec<ServiceFact>,
) {
    emit_param_consumers_with_qualifier(ctx, open, framework, false, out)
}

fn emit_param_consumers_with_qualifier(
    ctx: &ExtractContext<'_>,
    open: usize,
    framework: &str,
    require_spring_style: bool,
    out: &mut Vec<ServiceFact>,
) {
    let Some(end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
        return;
    };
    for arg in split_args(&ctx.masked, open + 1, end - 1) {
        let text = ctx.source[arg.start..arg.end].trim();
        let qualifier = QUALIFIER_RE
            .captures(text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string());
        let cleaned = strip_java_annotations(text);
        let mut parts = cleaned.split_whitespace().collect::<Vec<_>>();
        if parts.len() < 2 {
            continue;
        }
        let _param_name = parts.pop();
        let ty = parts.join(" ");
        let ty = ty.trim_start_matches("final ").trim();
        if ty.contains('<') && !ty.ends_with('>') {
            continue;
        }
        if matches!(
            ty,
            "String" | "int" | "long" | "boolean" | "Integer" | "Long"
        ) {
            continue;
        }
        let _ = require_spring_style;
        if let Some(fact) = di_fact(
            ctx,
            arg.start,
            arg.end,
            DiDirection::Consumer,
            ty,
            None,
            qualifier,
            framework,
            0.8,
        ) {
            out.push(fact);
        }
    }
}

fn strip_java_annotations(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut segment_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            out.push_str(&text[segment_start..i]);
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'(' {
                i = matching_delimiter(text, i, b'(', b')').unwrap_or(i + 1);
            }
            segment_start = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&text[segment_start..]);
    out
}

fn extract_java_http_clients(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in REST_CALL_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        let method = match cap[2].as_ref() {
            "getForObject" | "getForEntity" => "GET".to_string(),
            "postForObject" | "postForEntity" => "POST".to_string(),
            "put" => "PUT".to_string(),
            "delete" => "DELETE".to_string(),
            "exchange" => REQUEST_METHOD_RE
                .captures(&ctx.masked[open + 1..close_end - 1])
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
                .or_else(|| {
                    Regex::new(r"HttpMethod\s*\.\s*([A-Z]+)")
                        .ok()?
                        .captures(&ctx.masked[open + 1..close_end - 1])
                        .and_then(|c| c.get(1))
                        .map(|m| m.as_str().to_string())
                })
                .unwrap_or_else(|| "*".to_string()),
            _ => "*".to_string(),
        };
        let url_arg = if &cap[2] == "exchange" {
            args.get(1).or(args.first())
        } else {
            args.first()
        };
        if let Some(arg) = url_arg {
            if let Some(raw) = literal_value(&ctx.source[arg.start..arg.end]) {
                if raw.starts_with('/') || raw.contains("://") {
                    out.push(http_route(
                        ctx,
                        arg.start,
                        arg.end,
                        HttpDirection::Client,
                        &method,
                        &raw,
                        None,
                        "spring-resttemplate",
                        0.9,
                        None,
                    ));
                }
            }
        }
    }
    for cap in WEBCLIENT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        if let Some(raw) = literal_value(&ctx.source[open + 1..close_end - 1]) {
            out.push(http_route(
                ctx,
                open + 1,
                close_end - 1,
                HttpDirection::Client,
                &cap[1],
                &raw,
                None,
                "spring-webclient",
                0.89,
                None,
            ));
        }
    }
}

fn extract_java_config(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in VALUE_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let raw_expr = &cap[1];
        let inner = raw_expr
            .strip_prefix("${")
            .and_then(|s| s.strip_suffix('}'))
            .unwrap_or(raw_expr);
        let key = inner.split(':').next().unwrap_or(inner).trim();
        let is_env = !key.contains('.')
            && key
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
        if let Some(fact) = config_fact(
            ctx,
            whole.start(),
            whole.end(),
            ConfigDirection::Consumer,
            key,
            is_env.then(|| key.to_string()),
            inner.split_once(':').map(|(_, d)| d.to_string()),
            "spring-value",
            0.93,
        ) {
            out.push(fact);
        }
    }
    for m in GET_PROPERTY_RE.find_iter(&ctx.masked) {
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        if let Some(first) = args.first() {
            if let Some(key) = literal_value(&ctx.source[first.start..first.end]) {
                let is_env = !key.contains('.')
                    && key
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
                if let Some(fact) = config_fact(
                    ctx,
                    first.start,
                    first.end,
                    ConfigDirection::Consumer,
                    &key,
                    is_env.then(|| key.clone()),
                    None,
                    "spring-environment",
                    0.9,
                ) {
                    out.push(fact);
                }
            }
        }
    }
}

fn extract_java_rpc(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let mut stubs: HashMap<String, String> = HashMap::new();
    for cap in STUB_NEW_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let service = cap[2].to_string();
        if let Some(var) = cap.get(1) {
            stubs.insert(var.as_str().to_string(), service.clone());
        }
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Client,
            RpcProtocol::Grpc,
            &service,
            None,
            "grpc-java",
            0.86,
        ) {
            out.push(fact);
        }
    }
    for (var, service) in stubs {
        let re = Regex::new(&format!(
            r"\b{}\s*\.\s*([a-z]\w*)\s*\(",
            regex::escape(&var)
        ))
        .unwrap();
        for cap in re.captures_iter(&ctx.masked) {
            let raw_method = &cap[1];
            if matches!(raw_method, "shutdown" | "awaitTermination") {
                continue;
            }
            let mut chars = raw_method.chars();
            let method = chars
                .next()
                .map(|c| c.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default();
            let whole = cap.get(0).unwrap();
            if let Some(fact) = rpc_fact(
                ctx,
                whole.start(),
                whole.end(),
                RpcDirection::Client,
                RpcProtocol::Grpc,
                &service,
                Some(method),
                "grpc-java",
                0.78,
            ) {
                out.push(fact);
            }
        }
    }
    for cap in GRPC_SERVER_CLASS_RE.captures_iter(&ctx.masked) {
        let class_m = cap.get(0).unwrap();
        let service = cap
            .get(2)
            .or_else(|| cap.get(3))
            .map(|m| m.as_str())
            .unwrap_or("");
        let service = service.strip_suffix("ImplBase").unwrap_or(service);
        let Some(rel_brace) = ctx.masked[class_m.end()..].find('{') else {
            continue;
        };
        let open = class_m.end() + rel_brace;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'{', b'}') else {
            continue;
        };
        if let Some(fact) = rpc_fact(
            ctx,
            class_m.start(),
            class_m.end(),
            RpcDirection::Server,
            RpcProtocol::Grpc,
            service,
            None,
            "grpc-java",
            0.9,
        ) {
            out.push(fact);
        }
        let body = &ctx.masked[open + 1..close_end - 1];
        for m in GRPC_IMPL_METHOD_RE.captures_iter(body) {
            let raw = &m[1];
            if raw == "equals" || raw == "hashCode" {
                continue;
            }
            let mut chars = raw.chars();
            let method = chars
                .next()
                .map(|c| c.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default();
            let mm = m.get(0).unwrap();
            if let Some(fact) = rpc_fact(
                ctx,
                open + 1 + mm.start(),
                open + 1 + mm.end(),
                RpcDirection::Server,
                RpcProtocol::Grpc,
                service,
                Some(method),
                "grpc-java",
                0.87,
            ) {
                out.push(fact);
            }
        }
    }
}

fn mapping_method(mapping_name: &str, args: &str) -> String {
    if mapping_name != "RequestMapping" {
        return mapping_name
            .trim_start_matches('@')
            .strip_suffix("Mapping")
            .unwrap_or(mapping_name)
            .to_ascii_uppercase();
    }
    REQUEST_METHOD_RE
        .captures(args)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "*".to_string())
}

fn mapping_paths(args: &str) -> Vec<String> {
    if let Some(cap) = NAMED_PATH_RE.captures(args) {
        let inner = cap.get(1).unwrap();
        let values: Vec<String> = find_literals(inner.as_str(), inner.as_str(), false)
            .into_iter()
            .map(|l| l.value)
            .collect();
        return if values.is_empty() {
            vec![String::new()]
        } else {
            values
        };
    }
    if args.contains('=') {
        return vec![String::new()];
    }
    let values: Vec<String> = find_literals(args, args, false)
        .into_iter()
        .map(|l| l.value)
        .collect();
    if values.is_empty() {
        vec![String::new()]
    } else {
        values
    }
}

fn following_java_method(masked: &str, after: usize) -> Option<String> {
    let end = crate::scan::floor_char_boundary(masked, (after + 400).min(masked.len()));
    let tail = &masked[after..end];
    let re =
        Regex::new(r"\b(?:public|protected|private)\s+[\w<>\[\]]+\s+([A-Za-z_]\w*)\s*\(").ok()?;
    re.captures(tail)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

fn java_prefix_start(masked: &str, class_start: usize) -> usize {
    let start = crate::scan::floor_char_boundary(masked, class_start.saturating_sub(1200));
    let window = &masked[start..class_start];
    if let Some(pos) = window.rfind('}') {
        start + pos + 1
    } else {
        start
    }
}
