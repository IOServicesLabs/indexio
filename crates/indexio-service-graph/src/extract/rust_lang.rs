use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::extract::common::{config_fact, di_fact, http_route, rpc_fact};
use crate::extract::{emit_grpc_path_literals, extract_sql_literals};
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, Language, RpcDirection, RpcProtocol, ServiceFact,
};
use crate::normalize::{join_route_paths, snake_to_pascal};
use crate::scan::{
    find_literals, literal_value, mask_rust_comments, matching_delimiter, split_args,
    ExtractContext,
};

static ROUTE_CALL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.route\s*\(").unwrap());
static METHOD_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(get|post|put|delete|patch|head|options|trace|any)\s*\(").unwrap()
});
static ATTR_VERB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"#\s*\[\s*(get|post|put|delete|patch|head|options)\s*\(([^)]*)\)\s*\]").unwrap()
});
static ATTR_ROUTE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"#\s*\[\s*route\s*\(([^)]*)\)\s*\]").unwrap());
static METHOD_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"method\s*=\s*["']([A-Za-z]+)["']"#).unwrap());
static AXUM_IDENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*").unwrap());
static NEST_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.nest\s*\(").unwrap());
static REQWEST_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\breqwest\s*::\s*(get|post|put|delete|patch|head)\s*\(").unwrap()
});
static METHOD_HTTP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*\.\s*(get|post|put|delete|patch|head|request)\s*\(").unwrap()
});
static CLIENT_VAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:let\s+(?:mut\s+)?)?([A-Za-z_]\w*)\s*(?::[^=;\n]+)?=\s*(?:reqwest\s*::\s*)?Client\s*::",
    )
    .unwrap()
});
static METHOD_ENUM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Method\s*::\s*([A-Z]+)").unwrap());
static RESOURCE_CALL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bweb\s*::\s*resource\s*\(").unwrap());
static SERVICE_CALL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.service\s*\(").unwrap());
static WEB_VERB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bweb\s*::\s*(get|post|put|delete|patch|head|options)\s*\(\s*\)\s*\.to\s*\(\s*([A-Za-z_:]\w*(?:::\w*)*)")
        .unwrap()
});
static ENV_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:std\s*::\s*)?env\s*::\s*(?:var|var_os)\s*\(").unwrap());
static CONFIG_GET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:config|cfg)\s*\.\s*get(?:_string|_int|_bool|_u64|_i64)?\s*\(").unwrap()
});
static IMPL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bimpl(?:\s*<[^>{}]*>)?\s+([A-Za-z_]\w*(?:::\w+)*)\s+for\s+([A-Za-z_]\w*)")
        .unwrap()
});
static EXTENSION_TYPE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r":\s*(?:axum\s*::\s*)?(?:extract\s*::\s*)?Extension\s*<\s*([A-Za-z_]\w*(?:::\w+)*)\s*>",
    )
    .unwrap()
});
static ARC_TRAIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r":\s*(?:std\s*::\s*sync\s*::\s*)?(?:Arc|Box)\s*<\s*dyn\s+([A-Za-z_]\w*(?:::\w+)*)\s*>",
    )
    .unwrap()
});
static TONIC_SERVER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b([A-Z]\w*)Server\s*::\s*new\s*\(").unwrap());
static TONIC_CLIENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:let\s+(?:mut\s+)?([A-Za-z_]\w*)\s*=\s*)?\b([A-Z]\w*)Client\s*::\s*(?:connect|new)\s*\(")
        .unwrap()
});

pub(crate) fn extract_rust(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let masked = mask_rust_comments(content);
    let ctx = ExtractContext::new(repo, path, content, masked, Language::Rust);
    let mut out = Vec::new();

    extract_rust_routes(&ctx, &mut out);
    extract_rust_http_clients(&ctx, &mut out);
    extract_rust_rpc(&ctx, &mut out);
    extract_rust_di(&ctx, &mut out);
    extract_rust_config(&ctx, &mut out);
    extract_sql_literals(&ctx, false, &mut out);
    emit_grpc_path_literals(&ctx, &ctx.masked.clone(), &mut out);
    out
}

fn extract_rust_routes(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for m in ROUTE_CALL_RE.find_iter(&ctx.masked) {
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        if args.len() < 2 {
            continue;
        }
        let path_arg = &ctx.source[args[0].start..args[0].end];
        let Some(raw_path) = literal_value(path_arg) else {
            continue;
        };
        let body = &ctx.masked[args[1].start..args[1].end];
        let mut found_method = false;
        for method_cap in METHOD_CALL_RE.captures_iter(body) {
            let method = if method_cap[1].eq_ignore_ascii_case("any") {
                "*"
            } else {
                &method_cap[1]
            };
            found_method = true;
            let method_open_rel = method_cap.get(0).unwrap().end() - 1;
            let handler = matching_delimiter(body, method_open_rel, b'(', b')').and_then(|end| {
                let inner =
                    &ctx.source[args[1].start + method_open_rel + 1..args[1].start + end - 1];
                AXUM_IDENT_RE.find(inner).map(|m| m.as_str().to_string())
            });
            let full_path = join_route_paths(&nest_prefix(&ctx.masked, m.start()), &raw_path);
            out.push(http_route(
                ctx,
                args[0].start,
                args[0].end,
                HttpDirection::Server,
                method,
                &full_path,
                None,
                "axum",
                0.91,
                handler,
            ));
        }
        if !found_method {
            out.push(http_route(
                ctx,
                args[0].start,
                args[0].end,
                HttpDirection::Server,
                "*",
                &join_route_paths(&nest_prefix(&ctx.masked, m.start()), &raw_path),
                None,
                "axum",
                0.72,
                AXUM_IDENT_RE.find(body).map(|m| m.as_str().to_string()),
            ));
        }
    }

    for cap in ATTR_VERB_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let args = &ctx.source[whole.start()..whole.end()];
        if let Some(raw_path) = first_string(args) {
            let framework = rust_attribute_framework(&ctx.masked, &raw_path);
            out.push(http_route(
                ctx,
                whole.start(),
                whole.end(),
                HttpDirection::Server,
                &cap[1],
                &raw_path,
                None,
                framework,
                0.92,
                following_fn_name(&ctx.masked, whole.end()),
            ));
        }
    }
    for cap in ATTR_ROUTE_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(raw_path) = first_string(&cap[1]) {
            let method = METHOD_NAME_RE
                .captures(&cap[1])
                .and_then(|m| m.get(1))
                .map(|m| m.as_str())
                .unwrap_or("*");
            let framework = rust_attribute_framework(&ctx.masked, &raw_path);
            out.push(http_route(
                ctx,
                whole.start(),
                whole.end(),
                HttpDirection::Server,
                method,
                &raw_path,
                None,
                framework,
                0.9,
                following_fn_name(&ctx.masked, whole.end()),
            ));
        }
    }

    for m in RESOURCE_CALL_RE.find_iter(&ctx.masked) {
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        if literal_value(&ctx.source[open + 1..close_end - 1]).is_none() {
            continue;
        }
        let raw_path = literal_value(&ctx.source[open + 1..close_end - 1]).unwrap();
        let enclosing = enclosing_call(&ctx.masked, m.start(), &SERVICE_CALL_RE);
        let mut specific = 0;
        if let Some((s, e)) = enclosing {
            for cap in WEB_VERB_RE.captures_iter(&ctx.masked[s..e]) {
                specific += 1;
                out.push(http_route(
                    ctx,
                    s + cap.get(0).unwrap().start(),
                    s + cap.get(0).unwrap().end(),
                    HttpDirection::Server,
                    &cap[1],
                    &raw_path,
                    None,
                    "actix-web",
                    0.86,
                    Some(cap[2].to_string()),
                ));
            }
        }
        if specific == 0 {
            out.push(http_route(
                ctx,
                open + 1,
                close_end - 1,
                HttpDirection::Server,
                "*",
                &raw_path,
                None,
                "actix-web",
                0.7,
                None,
            ));
        }
    }
}

fn nest_prefix(masked: &str, position: usize) -> String {
    let mut best: Option<(usize, String)> = None;
    for m in NEST_RE.find_iter(masked) {
        if m.start() >= position {
            break;
        }
        let open = m.end() - 1;
        if let Some(close_end) = matching_delimiter(masked, open, b'(', b')') {
            if close_end > position {
                let args = split_args(masked, open + 1, close_end - 1);
                let prefix = args
                    .first()
                    .and_then(|arg| literal_value(&masked[arg.start..arg.end]));
                if let Some(prefix) = prefix {
                    if best.as_ref().is_none_or(|(prev, _)| m.start() > *prev) {
                        best = Some((m.start(), prefix));
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p).unwrap_or_default()
}

fn enclosing_call(masked: &str, position: usize, re: &Regex) -> Option<(usize, usize)> {
    let mut best = None;
    for m in re.find_iter(masked) {
        if m.start() >= position {
            break;
        }
        let open = m.end() - 1;
        if let Some(close_end) = matching_delimiter(masked, open, b'(', b')') {
            if close_end > position && best.is_none_or(|(s, _)| m.start() > s) {
                best = Some((m.start(), close_end));
            }
        }
    }
    best
}

fn rust_attribute_framework(masked: &str, raw_path: &str) -> &'static str {
    if masked.contains("rocket::") || raw_path.contains('<') {
        "rocket"
    } else if masked.contains("actix_web") || masked.contains("actix-web") {
        "actix-web"
    } else {
        "http-attribute"
    }
}

fn extract_rust_http_clients(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in REQWEST_FN_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some((raw, s, e)) = first_arg_literal(&ctx.masked, whole.end() - 1, ctx.source) {
            out.push(http_route(
                ctx,
                s,
                e,
                HttpDirection::Client,
                &cap[1],
                &raw,
                None,
                "reqwest",
                0.92,
                None,
            ));
        }
    }

    let mut client_vars: Vec<String> = CLIENT_VAR_RE
        .captures_iter(&ctx.masked)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .collect();
    client_vars.extend(["client".to_string(), "http_client".to_string()]);
    for cap in METHOD_HTTP_RE.captures_iter(&ctx.masked) {
        let receiver = &cap[1];
        let receiver_lower = receiver.to_ascii_lowercase();
        if !(client_vars.iter().any(|v| v == receiver) || receiver_lower.contains("http_client")) {
            continue;
        }
        let whole = cap.get(0).unwrap();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        let (method, raw, s, e) = if &cap[2].to_ascii_lowercase() == "request" {
            let Some(first) = args.first() else { continue };
            let Some(last) = args.get(1) else { continue };
            let method = METHOD_ENUM_RE
                .captures(&ctx.masked[first.start..first.end])
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| "*".to_string());
            match literal_value(&ctx.source[last.start..last.end]) {
                Some(raw) => (method, raw, last.start, last.end),
                None => continue,
            }
        } else {
            let Some(first) = args.first() else { continue };
            match literal_value(&ctx.source[first.start..first.end]) {
                Some(raw) => (cap[2].to_ascii_uppercase(), raw, first.start, first.end),
                None => continue,
            }
        };
        out.push(http_route(
            ctx,
            s,
            e,
            HttpDirection::Client,
            &method,
            &raw,
            None,
            "reqwest",
            0.86,
            None,
        ));
    }
}

fn extract_rust_rpc(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in TONIC_SERVER_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Server,
            RpcProtocol::Grpc,
            &cap[1],
            None,
            "tonic",
            0.86,
        ) {
            out.push(fact);
        }
    }
    let mut client_vars: HashMap<String, String> = HashMap::new();
    for cap in TONIC_CLIENT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let service = cap.get(2).unwrap().as_str();
        if let Some(var) = cap.get(1) {
            client_vars.insert(var.as_str().to_string(), service.to_string());
        }
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Client,
            RpcProtocol::Grpc,
            service,
            None,
            "tonic",
            0.8,
        ) {
            out.push(fact);
        }
    }
    for (var, service) in client_vars {
        let re = Regex::new(&format!(
            r"\b{}\s*\.\s*([a-z][a-z0-9_]*)\s*\(",
            regex::escape(&var)
        ))
        .unwrap();
        for cap in re.captures_iter(&ctx.masked) {
            let method_raw = &cap[1];
            if matches!(method_raw, "connect" | "clone" | "inner") {
                continue;
            }
            let whole = cap.get(0).unwrap();
            if let Some(fact) = rpc_fact(
                ctx,
                whole.start(),
                whole.end(),
                RpcDirection::Client,
                RpcProtocol::Grpc,
                &service,
                Some(snake_to_pascal(method_raw)),
                "tonic",
                0.76,
            ) {
                out.push(fact);
            }
        }
    }
}

fn extract_rust_di(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in IMPL_RE.captures_iter(&ctx.masked) {
        let trait_name = cap.get(1).unwrap();
        if matches!(
            trait_name.as_str(),
            "From" | "Into" | "Display" | "Debug" | "Clone" | "Default" | "Drop" | "Serialize"
        ) {
            continue;
        }
        let whole = cap.get(0).unwrap();
        if let Some(fact) = di_fact(
            ctx,
            whole.start(),
            whole.end(),
            DiDirection::Provider,
            trait_name.as_str(),
            Some(cap[2].to_string()),
            None,
            "rust-impl",
            0.82,
        ) {
            out.push(fact);
        }
    }
    for cap in EXTENSION_TYPE_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = di_fact(
            ctx,
            whole.start(),
            whole.end(),
            DiDirection::Consumer,
            &cap[1],
            None,
            None,
            "axum",
            0.78,
        ) {
            out.push(fact);
        }
    }
    for cap in ARC_TRAIT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = di_fact(
            ctx,
            whole.start(),
            whole.end(),
            DiDirection::Consumer,
            &cap[1],
            None,
            None,
            "rust-di",
            0.72,
        ) {
            out.push(fact);
        }
    }
}

fn extract_rust_config(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for re in [&*ENV_RE, &*CONFIG_GET_RE] {
        for m in re.find_iter(&ctx.masked) {
            let open = m.end() - 1;
            if let Some((raw, s, e)) = first_arg_literal(&ctx.masked, open, ctx.source) {
                let is_env = re.as_str().contains("var");
                let env_key = is_env.then(|| raw.clone());
                if let Some(fact) = config_fact(
                    ctx,
                    s,
                    e,
                    ConfigDirection::Consumer,
                    &raw,
                    env_key,
                    None,
                    if is_env { "std-env" } else { "config-rs" },
                    0.9,
                ) {
                    out.push(fact);
                }
            }
        }
    }
}

fn first_arg_literal(masked: &str, open: usize, source: &str) -> Option<(String, usize, usize)> {
    let close_end = matching_delimiter(masked, open, b'(', b')')?;
    let args = split_args(masked, open + 1, close_end - 1);
    let first = args.first()?;
    let value = literal_value(&source[first.start..first.end])?;
    Some((value, first.start, first.end))
}

fn first_string(text: &str) -> Option<String> {
    find_literals(text, text, true)
        .into_iter()
        .next()
        .map(|l| l.value)
}

fn following_fn_name(masked: &str, after: usize) -> Option<String> {
    let end = crate::scan::floor_char_boundary(masked, (after + 300).min(masked.len()));
    let tail = &masked[after..end];
    let re = Regex::new(r"(?:async\s+)?fn\s+([A-Za-z_]\w*)").ok()?;
    re.captures(tail)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}
