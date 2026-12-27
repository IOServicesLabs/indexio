use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::extract::common::{config_fact, di_fact, http_route, rpc_fact};
use crate::extract::{emit_grpc_path_literals, extract_sql_literals};
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, Language, RpcDirection, RpcProtocol, ServiceFact,
};
use crate::scan::{
    find_literals, literal_value, mask_comments, matching_delimiter, split_args, ExtractContext,
};

static EXPRESS_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*\.\s*(get|post|put|delete|patch|del|options|head|all|use)\s*\(")
        .unwrap()
});
static ROUTER_VAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:express\s*\.\s*Router|Router|express)\s*\(",
    )
    .unwrap()
});
static ROUTE_CHAIN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.\s*route\s*\(").unwrap());
static CHAIN_METHOD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.\s*(get|post|put|delete|patch|options|head)\s*\(").unwrap());
static FETCH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bfetch\s*\(").unwrap());
static METHOD_PROP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)\bmethod\s*:\s*["'`]([A-Za-z]+)["'`]"#).unwrap());
static URL_PROP_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"\burl\s*:\s*["'`]"#).unwrap());
static AXIOS_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*\.\s*(get|post|put|delete|patch|head|request)\s*\(").unwrap()
});
static AXIOS_CREATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b([A-Za-z_]\w*)\s*=\s*axios\s*\.\s*create\s*\(").unwrap());
static BASE_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"baseURL\s*:\s*["'`]([^"'`]+)["'`]"#).unwrap());
static CLASS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bclass\s+([A-Za-z_]\w*)").unwrap());
static CONTROLLER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"@Controller\s*\(").unwrap());
static NEST_METHOD_DECORATOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@(Get|Post|Put|Delete|Patch|Options|Head|All)\s*\(([^)]*)\)").unwrap()
});
static CONSTRUCTOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bconstructor\s*\(").unwrap());
static INJECT_DECORATOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"@Inject\s*\(").unwrap());
static PROVIDE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\{\s*provide\s*:\s*([^,}]+)\s*,\s*use(?:Class|Value|Factory)\s*:\s*([^,}]+)")
        .unwrap()
});
static ENV_DOT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bprocess\s*\.\s*env\s*\.\s*([A-Za-z_]\w*)").unwrap());
static ENV_BRACKET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bprocess\s*\.\s*env\s*\[([^\]]+)\]").unwrap());
static ENV_DESTRUCTURE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{([^}]+)\}\s*=\s*process\s*\.\s*env\b").unwrap());
static CONFIG_GET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:config|configService)\s*\.\s*get\s*(?:<[^>]+>)?\s*\(").unwrap()
});
static GRPC_NEW_CLIENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*new\s+([A-Za-z_]\w*)Client\s*\(").unwrap()
});
static GRPC_SERVER_SERVICE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\baddService\s*\(\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\.\s*service\b").unwrap()
});

pub(crate) fn extract_ts_js(
    repo: &str,
    path: &str,
    content: &str,
    language: Language,
) -> Vec<ServiceFact> {
    let masked = mask_comments(content, true, false);
    let ctx = ExtractContext::new(repo, path, content, masked, language);
    let mut out = Vec::new();
    let mut axios_bases = HashMap::new();
    axios_bases.insert("axios".to_string(), None);

    for cap in AXIOS_CREATE_RE.captures_iter(&ctx.masked) {
        let var = cap.get(1).unwrap();
        let open = cap.get(0).unwrap().end() - 1;
        if let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') {
            let body = &ctx.source[open + 1..close_end - 1];
            let base = BASE_URL_RE
                .captures(body)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string());
            axios_bases.insert(var.as_str().to_string(), base);
        }
    }

    extract_express(&ctx, &mut out);
    extract_nest(&ctx, &mut out);
    extract_fetch(&ctx, &mut out);
    extract_axios(&ctx, &axios_bases, &mut out);
    extract_ts_config(&ctx, &mut out);
    extract_ts_rpc(&ctx, &mut out);
    extract_sql_literals(&ctx, false, &mut out);
    emit_grpc_path_literals(&ctx, &ctx.masked.clone(), &mut out);
    out
}

fn extract_express(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let mut receivers = vec!["app".to_string(), "router".to_string()];
    for cap in ROUTER_VAR_RE.captures_iter(&ctx.masked) {
        receivers.push(cap[1].to_string());
    }
    for cap in EXPRESS_CALL_RE.captures_iter(&ctx.masked) {
        let receiver = &cap[1];
        if !receivers.iter().any(|r| r == receiver) {
            continue;
        }
        if preceding_nonspace(&ctx.masked, cap.get(0).unwrap().start()) == Some(b'.') {
            continue;
        }
        let whole = cap.get(0).unwrap();
        let method_raw = cap[2].to_ascii_lowercase();
        let method = if method_raw == "del" {
            "DELETE".to_string()
        } else if method_raw == "all" || method_raw == "use" {
            "*".to_string()
        } else {
            method_raw.to_ascii_uppercase()
        };
        if let Some((raw, s, e, handler)) =
            first_route_arg(&ctx.masked, whole.end() - 1, ctx.source)
        {
            out.push(http_route(
                ctx,
                s,
                e,
                HttpDirection::Server,
                &method,
                &raw,
                None,
                "express",
                if method == "*" { 0.74 } else { 0.91 },
                handler,
            ));
        }
    }

    for m in ROUTE_CHAIN_RE.find_iter(&ctx.masked) {
        if preceding_nonspace(&ctx.masked, m.start()) == Some(b'.') {
            continue;
        }
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let Some(raw) = literal_value(&ctx.source[open + 1..close_end - 1]) else {
            continue;
        };
        let tail_end =
            crate::scan::floor_char_boundary(&ctx.masked, (close_end + 250).min(ctx.masked.len()));
        let tail = &ctx.masked[close_end..tail_end];
        for cap in CHAIN_METHOD_RE.captures_iter(tail) {
            let cm = cap.get(0).unwrap();
            if cm.end() + close_end > next_semicolon(&ctx.masked, close_end) {
                break;
            }
            out.push(http_route(
                ctx,
                open + 1,
                close_end - 1,
                HttpDirection::Server,
                &cap[1],
                &raw,
                None,
                "express",
                0.86,
                None,
            ));
        }
    }
}

fn extract_nest(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for provider in PROVIDE_RE.captures_iter(ctx.source) {
        if let Some(fact) = di_fact(
            ctx,
            provider.get(0).unwrap().start(),
            provider.get(0).unwrap().end(),
            DiDirection::Provider,
            &provider[1],
            Some(provider[2].trim().to_string()),
            None,
            "nestjs",
            0.88,
        ) {
            out.push(fact);
        }
    }
    for cap in CLASS_RE.captures_iter(&ctx.masked) {
        let class_match = cap.get(0).unwrap();
        let class_name = cap[1].to_string();
        let Some(open_brace) = ctx.masked[class_match.end()..]
            .find('{')
            .map(|i| class_match.end() + i)
        else {
            continue;
        };
        let Some(close_end) = matching_delimiter(&ctx.masked, open_brace, b'{', b'}') else {
            continue;
        };
        let class_start = class_prefix_start(&ctx.masked, class_match.start());
        let prefix_src = &ctx.source[class_start..class_match.start()];
        let controller_prefix = CONTROLLER_RE
            .find_iter(&ctx.masked[class_start..class_match.start()])
            .last()
            .and_then(|m| {
                let open = m.end() - 1 + class_start;
                matching_delimiter(&ctx.masked, open, b'(', b')')
                    .map(|end| &ctx.source[open + 1..end - 1])
            })
            .map(literal_value_or_empty)
            .unwrap_or_default();

        let is_controller = prefix_src.contains("@Controller");
        if is_controller {
            let body = &ctx.masked[open_brace + 1..close_end - 1];
            for method_cap in NEST_METHOD_DECORATOR_RE.captures_iter(body) {
                let dm = method_cap.get(0).unwrap();
                let child_path = literal_value(&method_cap[2]).unwrap_or_default();
                let path = join_route_paths(&controller_prefix, &child_path);
                let method = if method_cap[1].eq("All") {
                    "*"
                } else {
                    &method_cap[1]
                };
                out.push(http_route(
                    ctx,
                    open_brace + 1 + dm.start(),
                    open_brace + 1 + dm.end(),
                    HttpDirection::Server,
                    method,
                    &path,
                    None,
                    "nestjs",
                    0.93,
                    None,
                ));
            }
        }

        let class_decorators = &ctx.masked[class_start..class_match.start()];
        if class_decorators.contains("@Injectable") {
            if let Some(fact) = di_fact(
                ctx,
                class_start,
                class_match.end(),
                DiDirection::Provider,
                &class_name,
                Some(class_name.clone()),
                None,
                "nestjs",
                0.88,
            ) {
                out.push(fact);
            }
        }
        let body_masked = &ctx.masked[open_brace + 1..close_end - 1];
        for ctor in CONSTRUCTOR_RE.captures_iter(body_masked) {
            let open = open_brace + 1 + ctor.get(0).unwrap().end() - 1;
            let Some(end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
                continue;
            };
            for arg in split_args(&ctx.masked, open + 1, end - 1) {
                let arg_src = &ctx.source[arg.start..arg.end];
                let (key, qualifier) = if let Some(inject) = INJECT_DECORATOR_RE.captures(arg_src) {
                    let io = arg.start + inject.get(0).unwrap().end() - 1;
                    if let Some(ie) = matching_delimiter(&ctx.masked, io, b'(', b')') {
                        (&ctx.source[io + 1..ie - 1], None)
                    } else {
                        continue;
                    }
                } else if let Some((_, ty)) = arg_src.split_once(':') {
                    (ty.trim(), None)
                } else {
                    continue;
                };
                if let Some(fact) = di_fact(
                    ctx,
                    arg.start,
                    arg.end,
                    DiDirection::Consumer,
                    key,
                    None,
                    qualifier,
                    "nestjs",
                    0.86,
                ) {
                    out.push(fact);
                }
            }
        }
    }
}

fn extract_fetch(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for m in FETCH_RE.find_iter(&ctx.masked) {
        if preceding_nonspace(&ctx.masked, m.start()) == Some(b'.') {
            continue;
        }
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        let Some(first) = args.first() else { continue };
        let Some(raw) = literal_value(&ctx.source[first.start..first.end]) else {
            continue;
        };
        let method = args
            .get(1)
            .and_then(|arg| METHOD_PROP_RE.captures(&ctx.source[arg.start..arg.end]))
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| "GET".to_string());
        out.push(http_route(
            ctx,
            first.start,
            first.end,
            HttpDirection::Client,
            &method,
            &raw,
            None,
            "fetch",
            0.91,
            None,
        ));
    }
}

fn extract_axios(
    ctx: &ExtractContext<'_>,
    axios_bases: &HashMap<String, Option<String>>,
    out: &mut Vec<ServiceFact>,
) {
    for cap in AXIOS_CALL_RE.captures_iter(&ctx.masked) {
        let receiver = &cap[1];
        let Some(base_opt) = axios_bases.get(receiver) else {
            continue;
        };
        if preceding_nonspace(&ctx.masked, cap.get(0).unwrap().start()) == Some(b'.') {
            continue;
        }
        let whole = cap.get(0).unwrap();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let base_ref = base_opt.as_deref();
        if &cap[2].to_ascii_lowercase() == "request" {
            let body = &ctx.source[open + 1..close_end - 1];
            let Some(url_m) = URL_PROP_RE.find(body) else {
                continue;
            };
            let literal_region = &body[url_m.end() - 1..];
            let Some(lit) = find_literals(literal_region, literal_region, false)
                .into_iter()
                .next()
            else {
                continue;
            };
            let method = METHOD_PROP_RE
                .captures(body)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str())
                .unwrap_or("GET");
            out.push(http_route(
                ctx,
                open + 1,
                close_end - 1,
                HttpDirection::Client,
                method,
                &lit.value,
                base_ref,
                "axios",
                0.88,
                None,
            ));
        } else if let Some((raw, s, e, _)) = first_route_arg(&ctx.masked, open, ctx.source) {
            out.push(http_route(
                ctx,
                s,
                e,
                HttpDirection::Client,
                &cap[2],
                &raw,
                base_ref,
                "axios",
                0.91,
                None,
            ));
        }
    }
}

fn extract_ts_config(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for cap in ENV_DOT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = config_fact(
            ctx,
            whole.start(),
            whole.end(),
            ConfigDirection::Consumer,
            &cap[1],
            Some(cap[1].to_string()),
            None,
            "node-process-env",
            0.94,
        ) {
            out.push(fact);
        }
    }
    for cap in ENV_BRACKET_RE.captures_iter(&ctx.masked) {
        if let Some(key) =
            literal_value(&ctx.source[cap.get(1).unwrap().start()..cap.get(1).unwrap().end()])
        {
            if is_env_like(&key) {
                let m = cap.get(1).unwrap();
                if let Some(fact) = config_fact(
                    ctx,
                    m.start(),
                    m.end(),
                    ConfigDirection::Consumer,
                    &key,
                    Some(key.clone()),
                    None,
                    "node-process-env",
                    0.9,
                ) {
                    out.push(fact);
                }
            }
        }
    }
    for cap in ENV_DESTRUCTURE_RE.captures_iter(&ctx.masked) {
        let inner_start = cap.get(1).unwrap().start();
        for part in cap[1].split(',') {
            let key = part.trim().split(':').next().unwrap_or("").trim();
            if is_env_like(key) {
                if let Some(pos) = ctx.masked[inner_start..].find(key) {
                    let s = inner_start + pos;
                    if let Some(fact) = config_fact(
                        ctx,
                        s,
                        s + key.len(),
                        ConfigDirection::Consumer,
                        key,
                        Some(key.to_string()),
                        None,
                        "node-process-env",
                        0.87,
                    ) {
                        out.push(fact);
                    }
                }
            }
        }
    }
    for m in CONFIG_GET_RE.find_iter(&ctx.masked) {
        if let Some((raw, s, e)) = literal_arg(&ctx.masked, m.end() - 1, ctx.source) {
            let env = is_env_like(&raw).then(|| raw.clone());
            if let Some(fact) = config_fact(
                ctx,
                s,
                e,
                ConfigDirection::Consumer,
                &raw,
                env,
                None,
                "config-get",
                0.88,
            ) {
                out.push(fact);
            }
        }
    }
}

fn extract_ts_rpc(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let mut clients: HashMap<String, String> = HashMap::new();
    for cap in GRPC_NEW_CLIENT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let var = cap[1].to_string();
        let service = cap[2].to_string();
        clients.insert(var, service.clone());
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Client,
            RpcProtocol::Grpc,
            &service,
            None,
            "grpc-js",
            0.8,
        ) {
            out.push(fact);
        }
    }
    for (var, service) in clients {
        let re = Regex::new(&format!(
            r"\b{}\s*\.\s*([A-Za-z_]\w*)\s*\(",
            regex::escape(&var)
        ))
        .unwrap();
        for cap in re.captures_iter(&ctx.masked) {
            let raw_method = &cap[1];
            if matches!(raw_method, "close" | "connect" | "makeUnaryRequest" | "on") {
                continue;
            }
            let mut chars = raw_method.chars();
            let pascal = chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default();
            let whole = cap.get(0).unwrap();
            if let Some(fact) = rpc_fact(
                ctx,
                whole.start(),
                whole.end(),
                RpcDirection::Client,
                RpcProtocol::Grpc,
                &service,
                Some(pascal),
                "grpc-js",
                0.74,
            ) {
                out.push(fact);
            }
        }
    }
    for cap in GRPC_SERVER_SERVICE_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let service = cap[1].rsplit('.').next().unwrap_or(&cap[1]);
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Server,
            RpcProtocol::Grpc,
            service,
            None,
            "grpc-js",
            0.84,
        ) {
            out.push(fact);
        }
    }
}

fn first_route_arg(
    masked: &str,
    open: usize,
    source: &str,
) -> Option<(String, usize, usize, Option<String>)> {
    let close_end = matching_delimiter(masked, open, b'(', b')')?;
    let args = split_args(masked, open + 1, close_end - 1);
    let first = args.first()?;
    let raw = literal_value(&source[first.start..first.end])?;
    let handler = args.last().and_then(|last| {
        if last.start == first.start {
            return None;
        }
        let text = source[last.start..last.end].trim();
        if text
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '$')
        {
            Some(text.to_string())
        } else {
            None
        }
    });
    Some((raw, first.start, first.end, handler))
}

fn literal_arg(masked: &str, open: usize, source: &str) -> Option<(String, usize, usize)> {
    let close_end = matching_delimiter(masked, open, b'(', b')')?;
    let args = split_args(masked, open + 1, close_end - 1);
    let first = args.first()?;
    let raw = literal_value(&source[first.start..first.end])?;
    Some((raw, first.start, first.end))
}

fn literal_value_or_empty(text: &str) -> String {
    literal_value(text).unwrap_or_default()
}

fn join_route_paths(prefix: &str, child: &str) -> String {
    crate::normalize::join_route_paths(prefix, child)
}

fn class_prefix_start(masked: &str, class_start: usize) -> usize {
    let window_start = crate::scan::floor_char_boundary(masked, class_start.saturating_sub(800));
    let window = &masked[window_start..class_start];
    if let Some(pos) = window.rfind('}') {
        window_start + pos + 1
    } else {
        window_start
    }
}

fn preceding_nonspace(text: &str, before: usize) -> Option<u8> {
    text.as_bytes()[..before]
        .iter()
        .rev()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
}

fn next_semicolon(text: &str, from: usize) -> usize {
    text[from..]
        .find(';')
        .map(|i| from + i)
        .unwrap_or(text.len())
}

fn is_env_like(key: &str) -> bool {
    key.contains('_') && key.chars().any(|c| c.is_ascii_uppercase())
        || key
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}
