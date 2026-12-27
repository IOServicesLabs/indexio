use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::extract::common::{config_fact, di_fact, http_route, rpc_fact};
use crate::extract::{emit_grpc_path_literals, extract_sql_literals};
use crate::model::{
    ConfigDirection, DiDirection, HttpDirection, Language, RpcDirection, RpcProtocol, ServiceFact,
};
use crate::normalize::{config_env_key, join_route_paths};
use crate::scan::{
    find_literals, literal_value, mask_comments, matching_delimiter, split_args, ExtractContext,
};

static DECORATOR_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@([A-Za-z_]\w*)\s*\.\s*(route|get|post|put|delete|patch)\s*\(").unwrap()
});
static METHODS_KW_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bmethods\s*=\s*\[([^\]]*)\]").unwrap());
static ROUTER_INIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*=\s*(?:fastapi\s*\.\s*)?(APIRouter|Blueprint)\s*\(").unwrap()
});
static INCLUDE_ROUTER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\binclude_router\s*\(").unwrap());
static HTTP_CLIENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\b(requests|httpx|[A-Za-z_]\w*)\s*\.\s*(get|post|put|delete|patch|head|request)\s*\(",
    )
    .unwrap()
});
static SESSION_VAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*=\s*(?:requests|httpx)\s*\.\s*(?:Session|Client)\s*\(").unwrap()
});
static ENV_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:os\s*\.\s*)?environ\s*\.\s*get\s*\(|\bos\s*\.\s*getenv\s*\(").unwrap()
});
static ENV_INDEX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:os\s*\.\s*)?environ\s*\[([^\]]+)\]").unwrap());
static DEPENDS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bDepends\s*\(").unwrap());
static PROVIDER_FACTORY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bproviders\s*\.\s*(?:Factory|Singleton|Object)\s*\(\s*([A-Za-z_]\w*)").unwrap()
});
static BASE_SETTINGS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bclass\s+([A-Za-z_]\w*)\s*\(([^)]*BaseSettings[^)]*)\)\s*:").unwrap()
});
static GRPC_STUB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Za-z_]\w*)\s*=\s*(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)Stub\s*\(").unwrap()
});
static ADD_SERVICER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\badd_([A-Za-z_]\w*)Servicer_to_server\s*\(").unwrap());

pub(crate) fn extract_python(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let masked = mask_comments(content, false, true);
    let ctx = ExtractContext::new(repo, path, content, masked, Language::Python);
    let mut out = Vec::new();
    extract_python_routes(&ctx, &mut out);
    extract_python_http_clients(&ctx, &mut out);
    extract_python_config(&ctx, &mut out);
    extract_python_di(&ctx, &mut out);
    extract_python_rpc(&ctx, &mut out);
    extract_sql_literals(&ctx, true, &mut out);
    emit_grpc_path_literals(&ctx, &ctx.masked.clone(), &mut out);
    out
}

fn extract_python_routes(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let is_fastapi = ctx.source.contains("fastapi")
        || ctx.source.contains("FastAPI")
        || ctx.source.contains("APIRouter");
    let default_framework = if is_fastapi { "fastapi" } else { "flask" };
    let mut router_prefixes: HashMap<String, String> = HashMap::new();
    for cap in ROUTER_INIT_RE.captures_iter(&ctx.masked) {
        let var = cap[1].to_string();
        let open = cap.get(0).unwrap().end() - 1;
        if let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') {
            let args_text = &ctx.source[open + 1..close_end - 1];
            let prefix = keyword_string_arg(args_text, "prefix")
                .or_else(|| keyword_string_arg(args_text, "url_prefix"))
                .unwrap_or_default();
            router_prefixes.insert(var, prefix);
        }
    }
    for m in INCLUDE_ROUTER_RE.find_iter(&ctx.masked) {
        let open = m.end() - 1;
        if let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') {
            let args = split_args(&ctx.masked, open + 1, close_end - 1);
            if let Some(first) = args.first() {
                let var = ctx.source[first.start..first.end].trim().to_string();
                let prefix = keyword_string_arg(&ctx.source[open + 1..close_end - 1], "prefix")
                    .unwrap_or_default();
                let entry = router_prefixes.entry(var).or_default();
                *entry = join_route_paths(&prefix, entry);
            }
        }
    }

    for cap in DECORATOR_CALL_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let receiver = &cap[1];
        let decorator_method = cap[2].to_ascii_lowercase();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let call_src = &ctx.source[open + 1..close_end - 1];
        let Some(raw_path) = literal_arg_value(ctx, open, call_src) else {
            continue;
        };
        let prefix = router_prefixes.get(receiver).cloned().unwrap_or_default();
        let full_path = join_route_paths(&prefix, &raw_path);
        let methods: Vec<String> = if decorator_method == "route" {
            if let Some(methods_cap) = METHODS_KW_RE.captures(call_src) {
                let list_src = &call_src
                    [methods_cap.get(1).unwrap().start()..methods_cap.get(1).unwrap().end()];
                let values: Vec<String> = find_literals(list_src, list_src, true)
                    .into_iter()
                    .map(|l| l.value)
                    .collect();
                if values.is_empty() {
                    vec!["GET".to_string()]
                } else {
                    values
                }
            } else {
                vec!["GET".to_string()]
            }
        } else {
            vec![decorator_method.to_ascii_uppercase()]
        };
        let framework = default_framework;
        for method in methods {
            out.push(http_route(
                ctx,
                open + 1,
                close_end - 1,
                HttpDirection::Server,
                &method,
                &full_path,
                None,
                framework,
                0.91,
                following_def_name(&ctx.masked, close_end),
            ));
        }
    }
}

fn extract_python_http_clients(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let session_vars: HashSet<String> = SESSION_VAR_RE
        .captures_iter(&ctx.masked)
        .map(|c| c[1].to_string())
        .collect();
    for cap in HTTP_CLIENT_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let receiver = &cap[1];
        let framework = if receiver == "httpx" || session_vars.contains(receiver) {
            let is_httpx =
                receiver == "httpx" || ctx.source.contains(&format!("{receiver} = httpx.Client"));
            if is_httpx {
                "httpx"
            } else {
                "requests"
            }
        } else if receiver == "requests" {
            "requests"
        } else {
            continue;
        };
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let args = split_args(&ctx.masked, open + 1, close_end - 1);
        let verb = cap[2].to_ascii_lowercase();
        let (method, arg_idx) = if verb == "request" {
            if args.len() < 2 {
                continue;
            }
            let Some(m) = literal_value(&ctx.source[args[0].start..args[0].end]) else {
                continue;
            };
            (m, 1)
        } else {
            (verb.to_ascii_uppercase(), 0)
        };
        let Some(arg) = args.get(arg_idx) else {
            continue;
        };
        let Some(raw) = literal_value(&ctx.source[arg.start..arg.end]) else {
            continue;
        };
        out.push(http_route(
            ctx,
            arg.start,
            arg.end,
            HttpDirection::Client,
            &method,
            &raw,
            None,
            framework,
            0.91,
            None,
        ));
    }
}

fn extract_python_config(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    for m in ENV_CALL_RE.find_iter(&ctx.masked) {
        if let Some((raw, s, e)) = literal_arg(ctx, m.end() - 1) {
            let env_key = if raw.chars().any(|c| c.is_ascii_uppercase()) {
                Some(raw.clone())
            } else {
                Some(config_env_key(&raw))
            };
            if let Some(fact) = config_fact(
                ctx,
                s,
                e,
                ConfigDirection::Consumer,
                &raw,
                env_key,
                None,
                "os-env",
                0.93,
            ) {
                out.push(fact);
            }
        }
    }
    for cap in ENV_INDEX_RE.captures_iter(&ctx.masked) {
        let m = cap.get(1).unwrap();
        if let Some(key) = literal_value(&ctx.source[m.start()..m.end()]) {
            if let Some(fact) = config_fact(
                ctx,
                m.start(),
                m.end(),
                ConfigDirection::Consumer,
                &key,
                Some(config_env_key(&key)),
                None,
                "os-env",
                0.92,
            ) {
                out.push(fact);
            }
        }
    }

    for cap in BASE_SETTINGS_RE.captures_iter(&ctx.masked) {
        let header_end = cap.get(0).unwrap().end();
        let (body_start, body_end) = indented_block_range(ctx.source, header_end);
        let mut line_start = body_start;
        while line_start < body_end {
            let line_end = ctx.source[line_start..body_end]
                .find('\n')
                .map(|i| line_start + i + 1)
                .unwrap_or(body_end);
            let line = &ctx.source[line_start..line_end];
            let trimmed = line.trim();
            if !trimmed.starts_with('#') && trimmed.contains(':') {
                let field = trimmed.split(':').next().unwrap_or("").trim();
                if !field.starts_with('_') && field.chars().all(|c| c.is_alphanumeric() || c == '_')
                {
                    if let Some(rel) = line.find(field) {
                        let s = line_start + rel;
                        if let Some(fact) = config_fact(
                            ctx,
                            s,
                            s + field.len(),
                            ConfigDirection::Consumer,
                            field,
                            Some(config_env_key(field)),
                            None,
                            "pydantic-settings",
                            0.8,
                        ) {
                            out.push(fact);
                        }
                    }
                }
            }
            line_start = line_end;
        }
    }
}

fn extract_python_di(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let mut depends_targets = HashSet::new();
    for m in DEPENDS_RE.find_iter(&ctx.masked) {
        let open = m.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'(', b')') else {
            continue;
        };
        let inner = ctx.source[open + 1..close_end - 1].trim();
        let key = inner
            .split('(')
            .next()
            .unwrap_or("")
            .rsplit('.')
            .next()
            .unwrap_or("")
            .trim();
        if key.is_empty() || !key.chars().all(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        depends_targets.insert(key.to_string());
        if let Some(fact) = di_fact(
            ctx,
            open + 1,
            close_end - 1,
            DiDirection::Consumer,
            key,
            None,
            None,
            "fastapi",
            0.9,
        ) {
            out.push(fact);
        }
    }
    for target in depends_targets {
        let re = Regex::new(&format!(r"\bdef\s+({})\s*\(", regex::escape(&target))).unwrap();
        for cap in re.captures_iter(&ctx.masked) {
            let name = cap.get(1).unwrap();
            if let Some(fact) = di_fact(
                ctx,
                name.start(),
                name.end(),
                DiDirection::Provider,
                target.as_str(),
                Some(target.clone()),
                None,
                "fastapi",
                0.84,
            ) {
                out.push(fact);
            }
        }
    }
    for cap in PROVIDER_FACTORY_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = di_fact(
            ctx,
            whole.start(),
            whole.end(),
            DiDirection::Provider,
            &cap[1],
            Some(cap[1].to_string()),
            None,
            "dependency-injector",
            0.88,
        ) {
            out.push(fact);
        }
    }
}

fn extract_python_rpc(ctx: &ExtractContext<'_>, out: &mut Vec<ServiceFact>) {
    let mut stubs: HashMap<String, String> = HashMap::new();
    for cap in GRPC_STUB_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        let var = cap[1].to_string();
        let service = cap[2].to_string();
        stubs.insert(var, service.clone());
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Client,
            RpcProtocol::Grpc,
            &service,
            None,
            "grpc-python",
            0.84,
        ) {
            out.push(fact);
        }
    }
    for (var, service) in stubs {
        let re = Regex::new(&format!(
            r"\b{}\s*\.\s*([A-Z]\w*)\s*\(",
            regex::escape(&var)
        ))
        .unwrap();
        for cap in re.captures_iter(&ctx.masked) {
            let whole = cap.get(0).unwrap();
            if let Some(fact) = rpc_fact(
                ctx,
                whole.start(),
                whole.end(),
                RpcDirection::Client,
                RpcProtocol::Grpc,
                &service,
                Some(cap[1].to_string()),
                "grpc-python",
                0.84,
            ) {
                out.push(fact);
            }
        }
    }
    for cap in ADD_SERVICER_RE.captures_iter(&ctx.masked) {
        let whole = cap.get(0).unwrap();
        if let Some(fact) = rpc_fact(
            ctx,
            whole.start(),
            whole.end(),
            RpcDirection::Server,
            RpcProtocol::Grpc,
            &cap[1],
            None,
            "grpc-python",
            0.92,
        ) {
            out.push(fact);
        }
    }
}

fn literal_arg_value(ctx: &ExtractContext<'_>, open: usize, _call_src: &str) -> Option<String> {
    let close_end = matching_delimiter(&ctx.masked, open, b'(', b')')?;
    let args = split_args(&ctx.masked, open + 1, close_end - 1);
    literal_value(&ctx.source[args.first()?.start..args.first()?.end])
}

fn keyword_string_arg(text: &str, name: &str) -> Option<String> {
    let re = Regex::new(&format!(r"\b{}\s*=\s*", regex::escape(name))).ok()?;
    let m = re.find(text)?;
    literal_value(&text[m.end()..]).or_else(|| {
        let rest = text[m.end()..].trim_start();
        find_literals(rest, rest, true)
            .into_iter()
            .next()
            .map(|l| l.value)
    })
}

fn literal_arg(ctx: &ExtractContext<'_>, open: usize) -> Option<(String, usize, usize)> {
    let close_end = matching_delimiter(&ctx.masked, open, b'(', b')')?;
    let args = split_args(&ctx.masked, open + 1, close_end - 1);
    let first = args.first()?;
    let value = literal_value(&ctx.source[first.start..first.end])?;
    Some((value, first.start, first.end))
}

fn following_def_name(masked: &str, after: usize) -> Option<String> {
    let end = crate::scan::floor_char_boundary(masked, (after + 200).min(masked.len()));
    let tail = &masked[after..end];
    let re = Regex::new(r"\bdef\s+([A-Za-z_]\w*)").ok()?;
    re.captures(tail)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

fn indented_block_range(source: &str, header_end: usize) -> (usize, usize) {
    let start = source[header_end..]
        .find('\n')
        .map(|i| header_end + i + 1)
        .unwrap_or(source.len());
    let mut cursor = start;
    let mut end = start;
    while cursor < source.len() {
        let line_end = source[cursor..]
            .find('\n')
            .map(|i| cursor + i + 1)
            .unwrap_or(source.len());
        let line = &source[cursor..line_end];
        if line.trim().is_empty() || line.starts_with(' ') || line.starts_with('\t') {
            end = line_end;
            cursor = line_end;
        } else {
            break;
        }
    }
    (start, end)
}
