use crate::model::{
    ConfigDirection, ConfigFact, DiDirection, DiFact, HttpDirection, HttpRouteFact, RpcDirection,
    RpcFact, RpcProtocol, ServiceFact,
};
use crate::normalize::{
    config_env_key, join_route_paths, normalize_config_key, normalize_route_method,
    normalize_route_path, normalize_service_name, short_type_name,
};
use crate::scan::{literal_value, ExtractContext};

#[allow(clippy::too_many_arguments)]
pub(crate) fn http_route(
    ctx: &ExtractContext<'_>,
    start: usize,
    end: usize,
    direction: HttpDirection,
    method: &str,
    raw_path: &str,
    base_url: Option<&str>,
    framework: &str,
    confidence: f32,
    handler: Option<String>,
) -> ServiceFact {
    let (direct_host, path_part) = crate::normalize::split_url(raw_path);
    let (host, base, path) = if let Some(host) = direct_host {
        (Some(host), None, normalize_route_path(&path_part))
    } else if let Some(base_url) = base_url {
        let (base_host, base_path) = crate::normalize::split_url(base_url);
        (
            base_host,
            Some(base_url.to_string()),
            join_route_paths(&base_path, raw_path),
        )
    } else {
        (None, None, normalize_route_path(raw_path))
    };
    ServiceFact::HttpRoute(HttpRouteFact {
        meta: ctx.meta(start, end, framework, confidence),
        direction,
        method: normalize_route_method(method),
        path,
        raw_path: raw_path.to_string(),
        host,
        base_url: base,
        handler: handler.and_then(|h| {
            let cleaned = h
                .trim()
                .trim_end_matches(')')
                .split("::")
                .last()
                .unwrap_or(&h)
                .trim()
                .to_string();
            (!cleaned.is_empty()).then_some(cleaned)
        }),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rpc_fact(
    ctx: &ExtractContext<'_>,
    start: usize,
    end: usize,
    direction: RpcDirection,
    protocol: RpcProtocol,
    service: &str,
    method: Option<String>,
    framework: &str,
    confidence: f32,
) -> Option<ServiceFact> {
    let service = normalize_service_name(service);
    if service.is_empty() {
        return None;
    }
    let package = service.rsplit_once('.').map(|(pkg, _)| pkg.to_string());
    Some(ServiceFact::Rpc(RpcFact {
        meta: ctx.meta(start, end, framework, confidence),
        direction,
        protocol,
        service,
        method: method
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty()),
        package,
        request_type: None,
        response_type: None,
    }))
}

pub(crate) fn clean_di_key(raw: &str) -> String {
    if let Some(value) = literal_value(raw.trim()) {
        return value.trim().to_string();
    }
    short_type_name(raw)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn di_fact(
    ctx: &ExtractContext<'_>,
    start: usize,
    end: usize,
    direction: DiDirection,
    key: &str,
    implementation: Option<String>,
    qualifier: Option<String>,
    framework: &str,
    confidence: f32,
) -> Option<ServiceFact> {
    let key = clean_di_key(key);
    if key.is_empty()
        || matches!(
            key.as_str(),
            "str"
                | "String"
                | "int"
                | "i32"
                | "i64"
                | "u32"
                | "bool"
                | "any"
                | "Any"
                | "void"
                | "Self"
                | "self"
        )
    {
        return None;
    }
    Some(ServiceFact::DependencyInjection(DiFact {
        meta: ctx.meta(start, end, framework, confidence),
        direction,
        key,
        implementation,
        qualifier,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn config_fact(
    ctx: &ExtractContext<'_>,
    start: usize,
    end: usize,
    direction: ConfigDirection,
    key: &str,
    env_key: Option<String>,
    value: Option<String>,
    framework: &str,
    confidence: f32,
) -> Option<ServiceFact> {
    let key = normalize_config_key(key);
    if key.is_empty() {
        return None;
    }
    Some(ServiceFact::Config(ConfigFact {
        meta: ctx.meta(start, end, framework, confidence),
        direction,
        key,
        env_key: env_key.map(|e| config_env_key(&e)),
        value,
    }))
}

pub(crate) fn emit_grpc_path_literals(
    ctx: &ExtractContext<'_>,
    masked: &str,
    out: &mut Vec<ServiceFact>,
) {
    for lit in crate::scan::find_literals(ctx.source, masked, true) {
        let value = lit.value.trim();
        let trimmed = value.trim_start_matches('/');
        let Some((service, method)) = trimmed.rsplit_once('/') else {
            continue;
        };
        if !service.contains('.') || method.is_empty() || method.contains(' ') {
            continue;
        }
        if !service
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
            || !method
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        if let Some(mut fact) = rpc_fact(
            ctx,
            lit.start,
            lit.end,
            RpcDirection::Client,
            RpcProtocol::Grpc,
            service,
            Some(method.to_string()),
            "grpc",
            0.92,
        ) {
            if let ServiceFact::Rpc(rpc) = &mut fact {
                rpc.meta.confidence = 0.92;
            }
            out.push(fact);
        }
    }
}
