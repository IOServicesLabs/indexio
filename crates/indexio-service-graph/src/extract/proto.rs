use std::sync::LazyLock;

use regex::Regex;

use crate::extract::common::rpc_fact;
use crate::model::{Language, RpcDirection, RpcProtocol, ServiceFact};
use crate::scan::{mask_comments, matching_delimiter, ExtractContext};

static PACKAGE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bpackage\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*;").unwrap());
static SERVICE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bservice\s+([A-Za-z_]\w*)\s*\{").unwrap());
static METHOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\brpc\s+([A-Za-z_]\w*)\s*\(\s*(?:stream\s+)?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\)\s*returns\s*\(\s*(?:stream\s+)?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\)",
    )
    .unwrap()
});

pub(crate) fn extract_proto(repo: &str, path: &str, content: &str) -> Vec<ServiceFact> {
    let masked = mask_comments(content, true, false);
    let ctx = ExtractContext::new(repo, path, content, masked, Language::Protobuf);
    let package = PACKAGE_RE
        .captures(&ctx.masked)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str());
    let mut out = Vec::new();
    for service_cap in SERVICE_RE.captures_iter(&ctx.masked) {
        let whole = service_cap.get(0).unwrap();
        let name = service_cap.get(1).unwrap().as_str();
        let open = whole.end() - 1;
        let Some(close_end) = matching_delimiter(&ctx.masked, open, b'{', b'}') else {
            continue;
        };
        let body_start = open + 1;
        let body_end = close_end - 1;
        let body = &ctx.masked[body_start..body_end];
        let full_service = match package {
            Some(pkg) if !pkg.is_empty() => format!("{pkg}.{name}"),
            _ => name.to_string(),
        };
        for method_cap in METHOD_RE.captures_iter(body) {
            let m = method_cap.get(0).unwrap();
            let start = body_start + m.start();
            let end = body_start + m.end();
            if let Some(mut fact) = rpc_fact(
                &ctx,
                start,
                end,
                RpcDirection::Definition,
                RpcProtocol::Grpc,
                &full_service,
                Some(method_cap[1].to_string()),
                "protobuf",
                0.97,
            ) {
                if let ServiceFact::Rpc(rpc) = &mut fact {
                    rpc.request_type = Some(method_cap[2].to_string());
                    rpc.response_type = Some(method_cap[3].to_string());
                }
                out.push(fact);
            }
        }
    }
    out
}
