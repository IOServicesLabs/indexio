//! Transport-neutral routing decisions shared by all coding-client hook adapters.
//!
//! Adapters own wire formats and installation manifests. This module owns the
//! safety policy: transparent same-tool rewrites, indexed-search redirection,
//! and fail-open behavior for work Indexio cannot reproduce exactly.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShellKind {
    Bash,
    PowerShell,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Client {
    Claude,
    Kimi,
    Cursor,
    Codex,
    Antigravity,
    Gemini,
    Copilot,
    Devin,
    Windsurf,
}

/// A normalized PreToolUse request. `tool_input` is never discarded by an
/// adapter when producing `Rewrite`: client-specific fields must survive.
pub struct Request<'a> {
    pub client: Client,
    pub tool_name: &'a str,
    pub tool_input: &'a Value,
    pub cwd: &'a Path,
    pub session_id: Option<&'a str>,
}

/// Stable conversation/session identifier from common hook payload fields.
pub fn session_id(value: &Value) -> Option<&str> {
    const KEYS: &[&str] = &[
        "session_id",
        "sessionId",
        "conversation_id",
        "conversationId",
        "trajectory_id",
        "trajectoryId",
        "rootConversationId",
        "thread_id",
        "threadId",
    ];
    KEYS.iter().find_map(|key| {
        value
            .get(*key)
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
    })
}

pub enum Decision {
    Allow,
    Rewrite(Value),
    Deny(String),
}

impl Decision {
    #[cfg(test)]
    pub fn rewrite_command(command: String) -> Self {
        Self::Rewrite(serde_json::json!({ "command": command }))
    }
}

/// Freshness-sensitive native-search policy. Returning None always allows the
/// original tool; adapters never turn a native search into a different tool by
/// rewriting its arguments.
pub trait NativeSearchRouter {
    fn route(&mut self, request: &Request<'_>) -> Option<Decision>;
}

pub fn route<R: NativeSearchRouter>(
    router: &mut R,
    data_dir: &Path,
    exe: &Path,
    request: &Request<'_>,
) -> Decision {
    if std::env::var_os("INDEXIO_RAW").is_some() {
        return Decision::Allow;
    }
    if let Some(decision) = router.route(request) {
        return decision;
    }
    if let Some(decision) = route_native(data_dir, request) {
        return decision;
    }
    route_shell(data_dir, exe, request)
}

/// Route a native Read/Grep/Glob only when the index has an equivalent.
/// Every unsupported option, unindexed path, invalid regex, and repeated
/// denial falls through to the native tool.
pub fn route_native(data_dir: &Path, request: &Request<'_>) -> Option<Decision> {
    if std::env::var_os("INDEXIO_RAW").is_some() {
        return None;
    }
    let server_name = if request.client == Client::Claude {
        "indexio".to_string()
    } else {
        native_mcp_server_name(request.client, request.cwd)?
    };
    let decision = match request.tool_name {
        "Read" | "read" | "read_file" | "view_file" => {
            native_read(data_dir, request, &server_name)?
        }
        "Grep" | "grep" | "grep_search" => native_grep(data_dir, request, &server_name)?,
        "Glob" | "glob" => native_glob(data_dir, request, &server_name)?,
        _ => return None,
    };
    let session = match request.session_id.filter(|id| !id.is_empty()) {
        Some(id) => format!("native-{:?}-session-{id}", request.client),
        None => format!("native-{:?}-{}", request.client, request.cwd.display()),
    };
    let key = format!("{} {}", request.tool_name, request.tool_input);
    if repeated_native_denial(data_dir, &session, &key) {
        return None;
    }
    Some(decision)
}

/// Effective MCP server name for Indexio when this client has an enabled
/// registration: `indexio` standalone, `<plugin-name>_<key>` for an Antigravity
/// plugin server. None means native routing must fail open.
pub(crate) fn native_mcp_server_name(client: Client, cwd: &Path) -> Option<String> {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);
    let codex_home = std::env::var_os("CODEX_HOME").map(PathBuf::from);
    let copilot_home = std::env::var_os("COPILOT_HOME").map(PathBuf::from);
    native_mcp_server_name_in(
        client,
        cwd,
        home.as_deref(),
        codex_home.as_deref(),
        copilot_home.as_deref(),
    )
}

enum McpSource {
    File(PathBuf),
    AntigravityPlugin(PathBuf),
}

fn plugin_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .collect();
    dirs.sort();
    dirs
}

fn native_mcp_server_name_in(
    client: Client,
    cwd: &Path,
    home: Option<&Path>,
    codex_home: Option<&Path>,
    copilot_home: Option<&Path>,
) -> Option<String> {
    if client == Client::Claude {
        return Some("indexio".to_string());
    }
    let relative: &[&str] = match client {
        Client::Kimi => &[".kimi-code/mcp.json"],
        Client::Cursor => &[".cursor/mcp.json"],
        Client::Codex => &[".codex/config.toml"],
        Client::Antigravity => &[".agents/mcp_config.json"],
        Client::Gemini => &[".gemini/settings.json"],
        Client::Copilot => &[
            ".mcp.json",
            ".github/mcp.json",
            ".github/copilot/settings.json",
        ],
        Client::Devin => &[".devin/mcp_config.local.json", ".devin/mcp_config.json"],
        // Windsurf only documents a global MCP config, not .windsurf/mcp_config.json.
        Client::Windsurf => &[],
        Client::Claude => &[],
    };
    let mut sources = Vec::new();
    for ancestor in cwd.ancestors().take(16) {
        sources.extend(
            relative
                .iter()
                .map(|path| McpSource::File(ancestor.join(path))),
        );
        if client == Client::Antigravity {
            sources.extend(
                plugin_dirs(&ancestor.join(".agents/plugins"))
                    .into_iter()
                    .map(McpSource::AntigravityPlugin),
            );
            sources.extend(
                workspace_plugin_manifest_dirs(ancestor)
                    .into_iter()
                    .map(McpSource::AntigravityPlugin),
            );
        }
    }
    if client == Client::Devin {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            sources.push(McpSource::File(
                PathBuf::from(appdata).join("devin/mcp_config.json"),
            ));
        }
    }
    if client == Client::Codex {
        if let Some(codex_home) = codex_home {
            sources.push(McpSource::File(codex_home.join("config.toml")));
        }
    }
    if client == Client::Copilot {
        if let Some(copilot_home) = copilot_home {
            sources.push(McpSource::File(copilot_home.join("settings.json")));
            sources.push(McpSource::File(copilot_home.join("mcp-config.json")));
        }
    }
    let mut user_plugins: Option<serde_json::Map<String, Value>> = None;
    if let Some(home) = home {
        let global: &[&str] = match client {
            Client::Kimi => &[".kimi-code/mcp.json"],
            Client::Cursor => &[".cursor/mcp.json"],
            Client::Codex if codex_home.is_none() => &[".codex/config.toml"],
            Client::Codex => &[],
            Client::Antigravity => &[".gemini/config/mcp_config.json"],
            Client::Gemini => &[".gemini/settings.json"],
            Client::Copilot if copilot_home.is_none() => {
                &[".copilot/settings.json", ".copilot/mcp-config.json"]
            }
            Client::Copilot => &[],
            Client::Devin => &[".config/devin/mcp_config.json"],
            Client::Windsurf => &[".codeium/windsurf/mcp_config.json"],
            Client::Claude => &[],
        };
        sources.extend(global.iter().map(|path| McpSource::File(home.join(path))));
        if client == Client::Antigravity {
            user_plugins = antigravity_user_plugins(home);
            if let Some(plugins) = &user_plugins {
                let config_root = home.join(".gemini/config");
                let mut install_dirs: Vec<PathBuf> = plugins
                    .values()
                    .filter_map(|entry| entry.get("installDir")?.as_str())
                    .filter(|dir| !dir.is_empty())
                    .map(|dir| resolve_plugin_path(&config_root, dir))
                    .collect();
                install_dirs.sort();
                install_dirs.dedup();
                sources.extend(install_dirs.into_iter().map(McpSource::AntigravityPlugin));
            }
            sources.extend(
                plugin_dirs(&home.join(".gemini/config/plugins"))
                    .into_iter()
                    .map(McpSource::AntigravityPlugin),
            );
        }
    }
    let config_dir = home.map(|home| home.join(".gemini/config"));
    // Project/local entries come before user entries. A disabled or malformed
    // winning entry closes the gate instead of falling through to a later server.
    for source in sources {
        let state = match source {
            McpSource::File(path) => {
                file_indexio_server_state(&path).map(|enabled| (enabled, "indexio".to_string()))
            }
            McpSource::AntigravityPlugin(dir) => {
                plugin_indexio_server_state(&dir, user_plugins.as_ref(), config_dir.as_deref())
            }
        };
        if let Some((enabled, name)) = state {
            return enabled.then_some(name);
        }
    }
    None
}

fn antigravity_user_plugins(home: &Path) -> Option<serde_json::Map<String, Value>> {
    let text = std::fs::read_to_string(home.join(".gemini/config/config.json")).ok()?;
    serde_json::from_str::<Value>(&text)
        .ok()?
        .get("plugins")?
        .as_object()
        .cloned()
}

fn resolve_plugin_path(base: &Path, raw: &str) -> PathBuf {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        base.join(path)
    }
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Documented `.agents/plugins.json` discovery manifests name extra plugin
/// folders or container directories (`entries[].path`, with `exclude` lists).
fn workspace_plugin_manifest_dirs(ancestor: &Path) -> Vec<PathBuf> {
    let manifest_path = ancestor.join(".agents/plugins.json");
    let Ok(text) = std::fs::read_to_string(&manifest_path) else {
        return Vec::new();
    };
    let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    let global_excluded: Vec<&str> = manifest
        .get("exclude")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let excluded = |name: &str, entry_excluded: &[&str]| {
        global_excluded.contains(&name) || entry_excluded.contains(&name)
    };
    let mut out = Vec::new();
    let Some(entries) = manifest.get("entries").and_then(Value::as_array) else {
        return out;
    };
    for entry in entries {
        let Some(raw_path) = entry.get("path").and_then(Value::as_str) else {
            continue;
        };
        let entry_excluded: Vec<&str> = entry
            .get("exclude")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let include_only: Vec<&str> = entry
            .get("include_only")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let path = resolve_plugin_path(ancestor, raw_path);
        if is_plugin_dir(&path) {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if !excluded(name, &entry_excluded) {
                out.push(path);
            }
            continue;
        }
        for dir in plugin_dirs(&path) {
            let name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            if !excluded(&name, &entry_excluded)
                && (include_only.is_empty() || include_only.contains(&name.as_str()))
            {
                out.push(dir);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn is_plugin_dir(path: &Path) -> bool {
    path.join("mcp_config.json").is_file()
        || [
            ".antigravity-plugin/plugin.json",
            "plugin.json",
            ".gemini-plugin/plugin.json",
        ]
        .iter()
        .any(|rel| path.join(rel).is_file())
}

fn user_plugin_entry<'a>(
    dir: &Path,
    plugin_name: &str,
    folder_name: &str,
    config_dir: Option<&Path>,
    user_plugins: Option<&'a serde_json::Map<String, Value>>,
) -> Option<&'a Value> {
    let plugins = user_plugins?;
    for entry in plugins.values() {
        let Some(raw_dir) = entry.get("installDir").and_then(Value::as_str) else {
            continue;
        };
        if raw_dir.is_empty() {
            continue;
        }
        let base = config_dir.unwrap_or_else(|| Path::new("."));
        let install_dir = resolve_plugin_path(base, raw_dir);
        if paths_equal(&install_dir, dir) {
            return Some(entry);
        }
    }
    for key in [plugin_name, folder_name] {
        if let Some(entry) = plugins
            .get(key)
            .filter(|entry| entry.get("installDir").is_none_or(|v| v.is_null()))
        {
            return Some(entry);
        }
    }
    None
}

/// Option<(enabled, effective name)>: None only when this plugin defines no
/// `indexio` MCP server (or has no readable config to inspect).
fn plugin_indexio_server_state(
    dir: &Path,
    user_plugins: Option<&serde_json::Map<String, Value>>,
    config_dir: Option<&Path>,
) -> Option<(bool, String)> {
    let mcp_path = dir.join("mcp_config.json");
    if !mcp_path.exists() {
        return None;
    }
    let server = file_indexio_server_state(&mcp_path)?;
    let manifest_rel = [
        ".antigravity-plugin/plugin.json",
        "plugin.json",
        ".gemini-plugin/plugin.json",
    ];
    let mut manifest: Option<Value> = None;
    for rel in manifest_rel {
        match std::fs::read_to_string(dir.join(rel)) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(value @ Value::Object(_)) => {
                    manifest = Some(value);
                    break;
                }
                _ => return Some((false, String::new())),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return Some((false, String::new())),
        }
    }
    let folder_name = dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_string();
    let mut plugin_name = folder_name.clone();
    let mut plugin_enabled = true;
    if let Some(manifest) = &manifest {
        if let Some(name) = manifest.get("name") {
            match name.as_str().filter(|name| !name.is_empty()) {
                Some(name) => plugin_name = name.to_string(),
                None => plugin_enabled = false,
            }
        }
        if let Some(disabled) = manifest.get("disabled").filter(|v| !v.is_null()) {
            if disabled.as_bool() != Some(false) {
                plugin_enabled = false;
            }
        }
        if let Some(enabled) = manifest.get("enabled").filter(|v| !v.is_null()) {
            if enabled.as_bool() != Some(true) {
                plugin_enabled = false;
            }
        }
    }
    if let Some(entry) =
        user_plugin_entry(dir, &plugin_name, &folder_name, config_dir, user_plugins)
    {
        if let Some(enabled) = entry.get("enabled").filter(|v| !v.is_null()) {
            match enabled.as_bool() {
                Some(true) => plugin_enabled = true,
                _ => plugin_enabled = false,
            }
        }
        if let Some(review) = entry.get("disabledForReview").filter(|v| !v.is_null()) {
            if review.as_bool() != Some(false) {
                plugin_enabled = false;
            }
        }
    }
    if plugin_name.is_empty() {
        return Some((false, String::new()));
    }
    let effective = format!("{plugin_name}_indexio");
    Some((server && plugin_enabled, effective))
}

fn json_server_enabled(server: &Value) -> bool {
    let Some(map) = server.as_object() else {
        return false;
    };
    if map
        .get("enabled")
        .is_some_and(|v| v.as_bool() != Some(true))
    {
        return false;
    }
    if map
        .get("disabled")
        .is_some_and(|v| v.as_bool() != Some(false))
    {
        return false;
    }
    let non_empty_str = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty());
    if map.get("command").is_some_and(|v| !non_empty_str(v)) {
        return false;
    }
    for key in ["url", "serverUrl"] {
        if map.get(key).is_some_and(|v| !non_empty_str(v)) {
            return false;
        }
    }
    if map.get("args").is_some_and(|v| {
        !v.as_array()
            .is_some_and(|args| args.iter().all(Value::is_string))
    }) {
        return false;
    }
    let has_command = map.get("command").is_some_and(non_empty_str);
    let has_url = map.get("url").is_some_and(non_empty_str)
        || map.get("serverUrl").is_some_and(non_empty_str);
    has_command || has_url
}

/// None = this file does not define Indexio; Some(bool) = winning definition.
fn file_indexio_server_state(path: &Path) -> Option<bool> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => return Some(false),
    };
    if path.extension().is_some_and(|ext| ext == "toml") {
        return match toml::from_str::<toml::Value>(&text) {
            Ok(config) => match config.get("mcp_servers") {
                None => None,
                Some(servers) => {
                    let Some(table) = servers.as_table() else {
                        return Some(false);
                    };
                    table.get("indexio").map(|server| {
                        serde_json::to_value(server).is_ok_and(|value| json_server_enabled(&value))
                    })
                }
            },
            Err(_) => Some(false),
        };
    }
    fn find(value: &Value, server_map: bool) -> Option<bool> {
        match value {
            Value::Object(map) => {
                if server_map {
                    if let Some(server) = map.get("indexio") {
                        return Some(json_server_enabled(server));
                    }
                }
                for (key, value) in map {
                    let nested_server_map =
                        matches!(key.as_str(), "mcpServers" | "mcp_servers" | "servers");
                    if let Some(found) = find(value, nested_server_map) {
                        return Some(found);
                    }
                }
                None
            }
            Value::Array(items) => items.iter().find_map(|value| find(value, server_map)),
            _ => None,
        }
    }
    // Follow-up: Copilot JSONC files with comments/trailing commas have no
    // JSONC parser in current dependencies; unsupported JSON fails closed here.
    match serde_json::from_str::<Value>(&text) {
        Ok(value) => {
            // Copilot's project `.mcp.json` also documents a bare top-level
            // `{indexio: {...}}` map. Only `.mcp.json` files allow that root key,
            // never arbitrary nested maps or other settings files.
            let bare = path.file_name().is_some_and(|name| name == ".mcp.json")
                && value
                    .as_object()
                    .is_some_and(|map| map.contains_key("indexio"));
            if bare {
                return value.get("indexio").map(json_server_enabled);
            }
            find(&value, false)
        }
        Err(_) => Some(false),
    }
}

fn native_read(data_dir: &Path, request: &Request<'_>, server_name: &str) -> Option<Decision> {
    let input = request.tool_input.as_object()?;
    // Only explicit, bounded line ranges are exact. Whole-file and offset-only
    // reads retain their native semantics (the outline workflow is not equal).
    const ALLOWED: &[&str] = &[
        "file_path",
        "filePath",
        "absolute_path",
        "path",
        "Path",
        "filename",
        "offset",
        "limit",
        "line_count",
        "StartLine",
        "EndLine",
        "ByteOffset",
    ];
    if input.iter().any(|(key, value)| {
        !value.is_null()
            && !ALLOWED.contains(&key.as_str())
            && !(request.client == Client::Kimi && key == "max_chars")
    }) || input
        .get("ByteOffset")
        .and_then(Value::as_u64)
        .is_some_and(|offset| offset > 0)
    {
        return None;
    }
    let path_keys = [
        "file_path",
        "filePath",
        "absolute_path",
        "path",
        "Path",
        "filename",
    ];
    if path_keys
        .iter()
        .filter(|key| input.get(**key).is_some_and(|value| !value.is_null()))
        .count()
        != 1
        || path_keys.iter().any(|key| {
            input
                .get(*key)
                .is_some_and(|value| !value.is_null() && !value.is_string())
        })
    {
        return None;
    }
    for key in [
        "offset",
        "limit",
        "line_count",
        "StartLine",
        "EndLine",
        "ByteOffset",
        "max_chars",
    ] {
        if input
            .get(key)
            .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
        {
            return None;
        }
    }
    let path = path_keys
        .into_iter()
        .find_map(|key| input.get(key).and_then(Value::as_str))?;
    let abs = super::resolve(request.cwd, path);
    if !abs.is_file() || sensitive_path(&abs) || sensitive_pattern(path) {
        return None;
    }
    let non_null = |keys: &[&str]| {
        keys.iter()
            .filter_map(|key| input.get(*key).filter(|value| !value.is_null()))
            .collect::<Vec<_>>()
    };
    let starts = non_null(&["offset", "StartLine"]);
    if starts.windows(2).any(|pair| pair[0] != pair[1]) {
        return None;
    }
    let counts = non_null(&["limit", "line_count"]);
    if counts.windows(2).any(|pair| pair[0] != pair[1]) {
        return None;
    }
    let offset = input
        .get("offset")
        .filter(|value| !value.is_null())
        .or_else(|| input.get("StartLine").filter(|value| !value.is_null()))
        .and_then(Value::as_u64);
    let start = offset.unwrap_or(1).max(1);
    let explicit_limit = input
        .get("limit")
        .filter(|value| !value.is_null())
        .and_then(Value::as_u64)
        .or_else(|| {
            input
                .get("line_count")
                .filter(|value| !value.is_null())
                .and_then(Value::as_u64)
        });
    let end_line = input
        .get("EndLine")
        .filter(|value| !value.is_null())
        .and_then(Value::as_u64);
    let limit = match (end_line, explicit_limit) {
        (Some(end), explicit) => {
            if end < start {
                return None;
            }
            let span_limit = end - start + 1;
            if explicit.is_some_and(|limit| limit != span_limit) {
                return None;
            }
            span_limit
        }
        (None, Some(limit)) => limit,
        (None, None) => return None,
    };
    if limit <= super::SMALL_READ_LINES || limit > 400 {
        return None;
    }
    let end = start.checked_add(limit - 1)?;
    let repos = super::repos(data_dir);
    let (repo, asked) = super::locate(&repos, &abs)?;
    if !super::freshen_paths(data_dir, &repo, Some(&asked)) {
        return None;
    }
    let engine = indexio_query::Engine::open(data_dir).ok()?;
    let rel = super::indexed_rel(&engine, &repo, &asked, &abs)?;
    let (body, last) = engine.read_span(
        &repo,
        &rel,
        u32::try_from(start).ok()?,
        u32::try_from(end).ok()?,
    )?;
    if body.is_empty() || last < start as u32 {
        return None;
    }
    // Kimi Read's max_chars includes line-number prefixes and the status block;
    // its default is 100,000. Only route when even with prefix overhead the span
    // fits, so a restrictive budget never truncates the answer differently.
    if request.client == Client::Kimi {
        if let Some(max_chars) = input
            .get("max_chars")
            .filter(|v| !v.is_null())
            .and_then(Value::as_u64)
        {
            let budget_floor = (body.len() as u64)
                .saturating_add(16 * limit)
                .saturating_add(128);
            if max_chars < budget_floor {
                return None;
            }
        }
    }
    let args = json!({"repo":repo, "path":rel, "start":start, "end":end});
    Some(Decision::Deny(native_tool_reason(
        request.client,
        server_name,
        "read_span",
        &args,
        "Indexed exact line range available",
    )))
}

fn native_tool_reason(
    client: Client,
    server_name: &str,
    name: &str,
    args: &Value,
    prefix: &str,
) -> String {
    match client {
        Client::Antigravity => {
            let server = Value::String(server_name.to_string()).to_string();
            format!(
                "{prefix}: use call_mcp_tool with {{\"ServerName\":{server},\"ToolName\":\"{name}\",\"Arguments\":{args}}}. Native access remains available for unsupported, ignored, sensitive, unindexed, or failed Indexio lookups."
            )
        }
        Client::Gemini | Client::Cursor => format!(
            "{prefix}: use mcp_indexio_{name} with {args}. Native access remains available for unsupported, ignored, sensitive, unindexed, or failed Indexio lookups."
        ),
        Client::Copilot => format!(
            "{prefix}: use indexio-{name} with {args}. Native access remains available for unsupported, ignored, sensitive, unindexed, or failed Indexio lookups."
        ),
        _ => format!(
            "{prefix}: use mcp__indexio__{name} with {args}. Native access remains available for unsupported, ignored, sensitive, unindexed, or failed Indexio lookups."
        ),
    }
}

fn native_grep(data_dir: &Path, request: &Request<'_>, server_name: &str) -> Option<Decision> {
    let input = request.tool_input.as_object()?;
    // Anything beyond plain content matching is left to native Grep. A
    // whitelist prevents a new client option from being silently ignored.
    const ALLOWED: &[&str] = &[
        "pattern",
        "query",
        "path",
        "search_path",
        "output_mode",
        "outputMode",
        "-i",
        "case_insensitive",
        "ignore_case",
        "fixed_strings",
        "literal",
        "word_regexp",
        "word",
    ];
    if input.iter().any(|(key, value)| {
        !value.is_null()
            && (!ALLOWED.contains(&key.as_str())
                || (matches!(key.as_str(), "output_mode" | "outputMode")
                    && value.as_str() != Some("content")))
    }) {
        return None;
    }
    let explicit_content = input
        .get("output_mode")
        .or_else(|| input.get("outputMode"))
        .and_then(Value::as_str)
        == Some("content");
    let content_default = match request.client {
        Client::Gemini => true,
        Client::Copilot if matches!(request.tool_name, "grep" | "Grep") => true,
        Client::Antigravity if request.tool_name == "grep_search" => true,
        _ => false,
    } && input.get("output_mode").is_none()
        && input.get("outputMode").is_none();
    if !explicit_content && !content_default {
        return None;
    }
    if ["pattern", "query"]
        .iter()
        .filter(|key| input.get(**key).is_some_and(|value| !value.is_null()))
        .count()
        != 1
        || ["path", "search_path"]
            .iter()
            .filter(|key| input.get(**key).is_some_and(|value| !value.is_null()))
            .count()
            > 1
        || ["path", "search_path"].iter().any(|key| {
            input
                .get(*key)
                .is_some_and(|value| !value.is_null() && !value.is_string())
        })
    {
        return None;
    }
    for key in [
        "-i",
        "case_insensitive",
        "ignore_case",
        "fixed_strings",
        "literal",
        "word_regexp",
        "word",
    ] {
        if input
            .get(key)
            .is_some_and(|value| !value.is_null() && !value.is_boolean())
        {
            return None;
        }
    }
    for group in [
        &["-i", "case_insensitive", "ignore_case"][..],
        &["fixed_strings", "literal"][..],
        &["word_regexp", "word"][..],
    ] {
        let values: Vec<bool> = group
            .iter()
            .filter_map(|key| input.get(*key).filter(|value| !value.is_null()))
            .filter_map(Value::as_bool)
            .collect();
        if values.windows(2).any(|pair| pair[0] != pair[1]) {
            return None;
        }
    }
    let pattern = input
        .get("pattern")
        .or_else(|| input.get("query"))?
        .as_str()?;
    if pattern.is_empty() {
        return None;
    }
    let insensitive = input
        .get("-i")
        .or_else(|| input.get("case_insensitive"))
        .or_else(|| input.get("ignore_case"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let fixed = input
        .get("fixed_strings")
        .or_else(|| input.get("literal"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let word = input
        .get("word_regexp")
        .or_else(|| input.get("word"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let g = super::GrepArgs {
        pattern: pattern.to_string(),
        paths: Vec::new(),
        after: None,
        ere: true,
        fixed,
        icase: insensitive,
        word,
        whole_line: false,
        max: None,
        recursive: true,
    };
    let expression = super::grep_regex(&g);
    regex::Regex::new(&expression).ok()?;
    let target = input
        .get("path")
        .or_else(|| input.get("search_path"))
        .and_then(Value::as_str)
        .map(|path| super::resolve(request.cwd, path))
        .unwrap_or_else(|| request.cwd.to_path_buf());
    if sensitive_path(&target) || sensitive_pattern(pattern) {
        return None;
    }
    let mut ctx = super::Ctx::new(data_dir);
    let serve = super::serve_search(&mut ctx, &[target.clone()], &g, None)?;
    let [(name, args)] = serve.calls.as_slice() else {
        return None;
    };
    let mut args = args.clone();
    for (repo, rel) in &serve.fresh {
        if !super::freshen_paths(data_dir, repo, (!rel.is_empty()).then_some(rel.as_str())) {
            return None;
        }
    }
    let engine = indexio_query::Engine::open(data_dir).ok()?;
    if target.is_dir() && !directory_fully_indexed(&engine, &ctx.repos, &target) {
        return None;
    }
    // A native deny has no shell fallback. Preflight the exact freshly indexed
    // query and leave searches that would hit a result/line cap to native Grep.
    let pattern = args["pattern"].as_str()?;
    let query = crate::mcp::grep_query(pattern).ok()?;
    let result = engine.search_lines(&query, super::GREP_LIMIT as usize, 100);
    let rendered = crate::mcp_text::hits(&result.hits, true, result.truncated, "matches");
    if result.hits.is_empty() || result.truncated || super::grep_hit_a_cap(&rendered, &args) {
        return None;
    }
    if let Some(object) = args.as_object_mut() {
        object.remove("_exact");
    }
    Some(Decision::Deny(native_tool_reason(
        request.client,
        server_name,
        name,
        &args,
        "Indexed content search available",
    )))
}

fn directory_fully_indexed(
    engine: &indexio_query::Engine,
    repos: &[(String, PathBuf)],
    target: &Path,
) -> bool {
    let Some((repo, rel)) = super::locate(repos, target) else {
        return false;
    };
    let Some(root) = repos
        .iter()
        .find(|(name, _)| *name == repo)
        .map(|(_, root)| root)
    else {
        return false;
    };
    let output = std::process::Command::new("git")
        .args(["-c", "core.quotePath=false"])
        .arg("-C")
        .arg(root)
        .arg("--literal-pathspecs")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
        ])
        .arg(if rel.is_empty() { "." } else { &rel })
        .output();
    let Ok(output) = output else { return false };
    if !output.status.success() {
        return false;
    }
    let Ok(listing) = String::from_utf8(output.stdout) else {
        return false;
    };
    let mut paths = std::collections::HashSet::new();
    for path in listing.split('\0').filter(|path| !path.is_empty()) {
        if !root.join(path).is_file() {
            return false;
        }
        paths.insert(path.replace('\\', "/"));
    }
    if paths.is_empty() || paths.len() > 50_000 {
        return false;
    }
    let set = engine.shard_set();
    let visible = set.visible_at(&repo, &paths);
    if visible.len() != paths.len() {
        return false;
    }
    visible.into_iter().all(|(si, docid, _)| {
        let Ok(content) = set.content(si, docid) else {
            return false;
        };
        let first = content.split(|&b| b == b'\n').next().unwrap_or_default();
        let first = String::from_utf8_lossy(first.strip_suffix(b"\r").unwrap_or(first));
        !first.contains(indexio_ingest::NAME_ONLY_MARKER)
            && !first.contains(indexio_ingest::PDF_TEXT_MARKER)
    })
}

fn native_glob(data_dir: &Path, request: &Request<'_>, server_name: &str) -> Option<Decision> {
    let input = request.tool_input.as_object()?;
    if input
        .keys()
        .any(|key| !matches!(key.as_str(), "pattern" | "path" | "limit"))
    {
        return None;
    }
    let pattern = input.get("pattern")?.as_str()?;
    if pattern.is_empty()
        || !pattern.contains(['*', '?'])
        || pattern.contains(['{', '}', '[', ']'])
        || Path::new(pattern).is_absolute()
        || pattern.contains("://")
        || sensitive_pattern(pattern)
    {
        return None;
    }
    if input
        .get("path")
        .is_some_and(|value| !value.is_null() && !value.is_string())
        || input
            .get("limit")
            .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
    {
        return None;
    }
    let target = input
        .get("path")
        .and_then(Value::as_str)
        .map(|path| super::resolve(request.cwd, path))
        .unwrap_or_else(|| request.cwd.to_path_buf());
    if !target.is_dir() || sensitive_path(&target) {
        return None;
    }
    let repos = super::repos(data_dir);
    let (repo, rel) = super::locate(&repos, &target)?;
    let scoped = if rel.is_empty() {
        pattern.to_string()
    } else {
        format!("{rel}/{pattern}")
    };
    let mut args = json!({"pattern": scoped, "repo": repo});
    let limit = input.get("limit").and_then(Value::as_u64).unwrap_or(1000);
    if limit == 0 || limit > 1000 {
        return None;
    }
    args["limit"] = json!(limit);
    if !super::freshen_paths(data_dir, &repo, None) {
        return None;
    }
    let engine = indexio_query::Engine::open(data_dir).ok()?;
    let (files, truncated) =
        engine.list_paths(args["pattern"].as_str()?, Some(&repo), limit as usize);
    if files.is_empty() || truncated {
        return None;
    }
    let root = repos
        .iter()
        .find(|(name, _)| *name == repo)
        .map(|(_, root)| root)?;
    let scoped = args["pattern"].as_str()?;
    let case_sensitive = !cfg!(windows) && request.client != Client::Gemini;
    if !disk_glob_matches_index(root, &rel, scoped, &files, case_sensitive) {
        return None;
    }
    Some(Decision::Deny(native_tool_reason(
        request.client,
        server_name,
        "list_files",
        &args,
        "Indexed file lookup available",
    )))
}

fn disk_glob_matches_index(
    root: &Path,
    rel: &str,
    pattern: &str,
    files: &[(String, String)],
    case_sensitive: bool,
) -> bool {
    let Some(matcher) = native_glob_regex(pattern, case_sensitive) else {
        return false;
    };
    let indexed: std::collections::HashSet<String> = files
        .iter()
        .map(|(_, path)| {
            if case_sensitive {
                path.clone()
            } else {
                path.to_ascii_lowercase()
            }
        })
        .collect();
    fn visit(
        root: &Path,
        dir: &Path,
        matcher: &regex::Regex,
        indexed: &std::collections::HashSet<String>,
        case_sensitive: bool,
        entries: &mut usize,
        matches: &mut usize,
    ) -> bool {
        let Ok(list) = std::fs::read_dir(dir) else {
            return false;
        };
        for entry in list {
            let Ok(entry) = entry else { return false };
            *entries += 1;
            if *entries > 50_000 {
                return false;
            }
            let Ok(kind) = entry.file_type() else {
                return false;
            };
            if kind.is_symlink() {
                return false;
            }
            let path = entry.path();
            if kind.is_dir() {
                if !visit(
                    root,
                    &path,
                    matcher,
                    indexed,
                    case_sensitive,
                    entries,
                    matches,
                ) {
                    return false;
                }
            } else if kind.is_file() {
                let Ok(rel) = path.strip_prefix(root) else {
                    return false;
                };
                let rel = rel.to_string_lossy().replace('\\', "/");
                if matcher.is_match(&rel) {
                    *matches += 1;
                    let key = if case_sensitive {
                        rel.clone()
                    } else {
                        rel.to_ascii_lowercase()
                    };
                    if !indexed.contains(&key) {
                        return false;
                    }
                }
            }
        }
        true
    }
    let mut entries = 0;
    let mut matches = 0;
    visit(
        root,
        &root.join(rel),
        &matcher,
        &indexed,
        case_sensitive,
        &mut entries,
        &mut matches,
    ) && matches == files.len()
}

fn native_glob_regex(pattern: &str, case_sensitive: bool) -> Option<regex::Regex> {
    let mut expression = String::from(if case_sensitive { "^" } else { "(?i)^" });
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' => {
                if chars.peek() == Some(&'*') {
                    chars.next();
                    if chars.peek() == Some(&'/') {
                        chars.next();
                        expression.push_str("(?:.*/)?");
                    } else {
                        expression.push_str(".*");
                    }
                } else {
                    expression.push_str("[^/]*");
                }
            }
            '?' => expression.push_str("[^/]"),
            other => expression.push_str(&regex::escape(&other.to_string())),
        }
    }
    expression.push('$');
    regex::Regex::new(&expression).ok()
}

/// One retry escape per call signature, not one global "last call" slot.
/// A small per-session directory bounds state and interleaved A/B retries cannot
/// keep replacing each other's marker forever.
fn repeated_native_denial(data_dir: &Path, session: &str, key: &str) -> bool {
    let session = indexio_types::BlobId::from_content(session.as_bytes()).hex();
    let key = indexio_types::BlobId::from_content(key.as_bytes()).hex();
    let dir = data_dir.join("hook").join("native").join(session);
    let marker = dir.join(format!("{key}.denied"));
    if marker.exists() {
        let _ = std::fs::remove_file(marker);
        return true;
    }
    if std::fs::create_dir_all(&dir).is_err() {
        return false;
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    if entries.len() >= 64 {
        entries.sort_by_key(|path| std::fs::metadata(path).and_then(|m| m.modified()).ok());
        if let Some(oldest) = entries.first() {
            let _ = std::fs::remove_file(oldest);
        }
    }
    let _ = std::fs::write(marker, b"denied\n");
    false
}

pub(crate) fn sensitive_path(path: &Path) -> bool {
    path.components().any(|part| {
        let part = part.as_os_str().to_string_lossy().to_ascii_lowercase();
        matches!(
            part.as_str(),
            ".git" | ".ssh" | ".gnupg" | ".aws" | ".azure" | "node_modules" | "target"
        ) || part == ".env"
            || part.starts_with(".env.")
    })
}

pub(crate) fn sensitive_pattern(pattern: &str) -> bool {
    let lower = pattern.to_ascii_lowercase().replace('\\', "/");
    [
        ".env",
        "credential",
        "secret",
        "id_rsa",
        "id_ed25519",
        "private_key",
        "node_modules",
        "target/",
    ]
    .into_iter()
    .any(|needle| lower.contains(needle))
}

pub fn route_shell(data_dir: &Path, exe: &Path, request: &Request<'_>) -> Decision {
    let Some((field, kind)) = shell_tool(request.tool_name) else {
        return Decision::Allow;
    };
    let Some(command) = request.tool_input[field].as_str() else {
        return Decision::Allow;
    };
    let mut raw_cwd: Option<&str> = None;
    for key in ["Cwd", "working_directory", "workingDirectory", "cwd"] {
        let Some(value) = request.tool_input.get(key) else {
            continue;
        };
        let Some(path) = value.as_str().filter(|s| !s.is_empty()) else {
            return Decision::Allow;
        };
        if raw_cwd.is_some_and(|prev| prev != path) {
            return Decision::Allow;
        }
        raw_cwd = Some(path);
    }
    let cwd = raw_cwd
        .map(|path| super::resolve(request.cwd, path))
        .unwrap_or_else(|| request.cwd.to_path_buf());
    let rewritten = match kind {
        ShellKind::Bash => super::rewrite_bash(data_dir, &cwd, command, exe),
        ShellKind::PowerShell => super::ps::rewrite(data_dir, &cwd, command, exe),
    };
    match rewritten {
        Some(command) => Decision::Rewrite(serde_json::json!({ field: command })),
        None => Decision::Allow,
    }
}

fn shell_tool(name: &str) -> Option<(&'static str, ShellKind)> {
    match name {
        "Bash" | "bash" => Some(("command", ShellKind::Bash)),
        "PowerShell" | "powershell" => Some(("command", ShellKind::PowerShell)),
        "Shell" | "shell" | "run_command" | "run_shell_command" | "exec" => {
            // Cursor, Antigravity and Gemini use PowerShell on Windows. Their
            // generic shell names must never receive POSIX `||`/`{ ...; }`.
            let kind = if cfg!(windows) {
                ShellKind::PowerShell
            } else {
                ShellKind::Bash
            };
            Some(("command", kind))
        }
        _ => None,
    }
}

/// Antigravity spells its shell command `CommandLine`; normalization happens
/// once so the parser remains shared with every other shell client.
pub fn normalize_antigravity_shell(input: &Value) -> Value {
    let mut input = input.clone();
    if input.get("command").is_none() {
        if let Some(command) = input.get("CommandLine").and_then(Value::as_str) {
            input["command"] = Value::String(command.to_string());
        }
    }
    input
}

pub fn absolute_cwd(value: Option<&Value>) -> PathBuf {
    value
        .and_then(|v| match v {
            Value::String(s) => Some(PathBuf::from(s)),
            Value::Object(o) => o.get("path").and_then(Value::as_str).map(PathBuf::from),
            _ => None,
        })
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoNative;
    impl NativeSearchRouter for NoNative {
        fn route(&mut self, _: &Request<'_>) -> Option<Decision> {
            None
        }
    }

    #[test]
    fn unknown_tools_and_malformed_commands_allow() {
        for (name, input) in [
            ("Edit", serde_json::json!({"command":"cat a"})),
            ("Bash", serde_json::json!({})),
        ] {
            let cwd = Path::new(".");
            let req = Request {
                client: Client::Claude,
                tool_name: name,
                tool_input: &input,
                cwd,
                session_id: None,
            };
            assert!(matches!(
                route(&mut NoNative, Path::new("."), Path::new("indexio"), &req),
                Decision::Allow
            ));
        }
    }

    #[test]
    fn native_glob_case_mode_matches_the_client_semantics() {
        let sensitive = native_glob_regex("*.rs", true).unwrap();
        assert!(sensitive.is_match("foo.rs"));
        assert!(!sensitive.is_match("FOO.RS"));
        let insensitive = native_glob_regex("*.rs", false).unwrap();
        assert!(insensitive.is_match("FOO.RS"));
    }

    #[test]
    fn git_directory_completeness_preserves_unicode_and_literal_pathspecs() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("repo");
        let data = tmp.path().join("data");
        std::fs::create_dir_all(root.join("src[1]")).unwrap();
        std::fs::write(root.join("src[1]/ångström.rs"), "pub fn unicode() {}\n").unwrap();
        assert!(std::process::Command::new("git")
            .arg("init")
            .arg(&root)
            .output()
            .unwrap()
            .status
            .success());
        for (key, value) in [
            ("user.email", "indexio@example.invalid"),
            ("user.name", "Indexio Test"),
            ("commit.gpgsign", "false"),
        ] {
            assert!(std::process::Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(["config", key, value])
                .output()
                .unwrap()
                .status
                .success());
        }
        assert!(std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "."])
            .output()
            .unwrap()
            .status
            .success());
        assert!(std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["commit", "-m", "init"])
            .output()
            .unwrap()
            .status
            .success());
        let cas = indexio_ingest::Cas::open(&data.join("cas")).unwrap();
        indexio_ingest::index_dir(&root, "unicode", &data, &cas).unwrap();
        let engine = indexio_query::Engine::open(&data).unwrap();
        let repos = vec![("unicode".to_string(), root.clone())];
        assert!(directory_fully_indexed(
            &engine,
            &repos,
            &root.join("src[1]")
        ));
        std::fs::write(root.join("src[1]/新.rs"), "pub fn new_file() {}\n").unwrap();
        assert!(!directory_fully_indexed(
            &engine,
            &repos,
            &root.join("src[1]")
        ));
    }

    #[test]
    fn native_denial_uses_the_clients_mcp_call_spelling() {
        let args = json!({"repo":"r"});
        let ag = native_tool_reason(
            Client::Antigravity,
            "indexio_indexio",
            "code_grep",
            &args,
            "use",
        );
        assert!(ag.contains("call_mcp_tool") && ag.contains("\"ServerName\":\"indexio_indexio\""));
        assert!(
            native_tool_reason(Client::Gemini, "indexio", "code_grep", &args, "use")
                .contains("mcp_indexio_code_grep")
        );
        assert!(
            native_tool_reason(Client::Copilot, "indexio", "code_grep", &args, "use")
                .contains("use indexio-code_grep with")
        );
        assert!(
            native_tool_reason(Client::Kimi, "indexio", "code_grep", &args, "use")
                .contains("mcp__indexio__code_grep")
        );
        let cursor = native_tool_reason(Client::Cursor, "indexio", "code_grep", &args, "use");
        assert!(
            cursor.contains("use mcp_indexio_code_grep with"),
            "{cursor}"
        );
        assert!(!cursor.contains("mcp__indexio__"), "{cursor}");
    }

    #[test]
    fn mcp_registration_requires_a_server_map_not_hook_text() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("settings.json");
        std::fs::write(&path, r#"{"hooks":{"command":"indexio hook gemini"}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&path), None);
        std::fs::write(&path, r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&path), Some(true));
        std::fs::write(
            &path,
            r#"{"mcpServers":{"indexio":{"command":"indexio","enabled":false}}}"#,
        )
        .unwrap();
        assert_eq!(file_indexio_server_state(&path), Some(false));
        std::fs::write(&path, r#"{"servers":{"indexio":{"command":"indexio"}}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&path), Some(true));
        std::fs::write(
            &path,
            r#"{"mcpServers":{"other-indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        assert_eq!(file_indexio_server_state(&path), None);
        let project = tmp.path().join("project");
        let home = tmp.path().join("home");
        std::fs::create_dir_all(project.join(".kimi-code")).unwrap();
        std::fs::create_dir_all(home.join(".kimi-code")).unwrap();
        std::fs::write(
            home.join(".kimi-code/mcp.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        std::fs::write(
            project.join(".kimi-code/mcp.json"),
            r#"{"mcpServers":{"indexio":{"enabled":false}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Kimi, &project, Some(&home), None, None),
            None,
            "a project disable overrides any user server"
        );
    }

    #[test]
    fn session_ids_come_from_common_payload_fields() {
        assert_eq!(session_id(&json!({"session_id": "a"})), Some("a"));
        assert_eq!(session_id(&json!({"sessionId": "b"})), Some("b"));
        assert_eq!(session_id(&json!({"conversationId": "c"})), Some("c"));
        assert_eq!(session_id(&json!({"conversation_id": "d"})), Some("d"));
        assert_eq!(session_id(&json!({"trajectory_id": "e"})), Some("e"));
        assert_eq!(
            session_id(&json!({"session_id": "", "trajectory_id": "e"})),
            Some("e")
        );
        assert_eq!(session_id(&json!({"session_id": 7})), None);
    }

    #[test]
    fn mcp_discovery_honors_env_homes_plugins_and_windsurf_scope() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        let home = tmp.path().join("home");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        // Windsurf ignores project .windsurf/mcp_config.json, keeps global config.
        std::fs::create_dir_all(project.join(".windsurf")).unwrap();
        std::fs::write(
            project.join(".windsurf/mcp_config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Windsurf, &project, Some(&home), None, None),
            None
        );
        std::fs::create_dir_all(home.join(".codeium/windsurf")).unwrap();
        std::fs::write(
            home.join(".codeium/windsurf/mcp_config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Windsurf, &project, Some(&home), None, None)
                .as_deref(),
            Some("indexio")
        );

        // CODEX_HOME replaces ~/.codex/config.toml.
        let codex_home = tmp.path().join("codex-custom");
        std::fs::create_dir_all(&codex_home).unwrap();
        std::fs::write(
            codex_home.join("config.toml"),
            "[mcp_servers.indexio]\ncommand = \"indexio\"\n",
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(
                Client::Codex,
                &project,
                Some(&home),
                Some(&codex_home),
                None
            )
            .as_deref(),
            Some("indexio")
        );
        std::fs::create_dir_all(home.join(".codex")).unwrap();
        std::fs::write(
            home.join(".codex/config.toml"),
            "[mcp_servers.indexio]\ncommand = \"indexio\"\n",
        )
        .unwrap();
        std::fs::write(
            codex_home.join("config.toml"),
            "[mcp_servers.indexio]\ncommand = \"indexio\"\ndisabled = true\n",
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(
                Client::Codex,
                &project,
                Some(&home),
                Some(&codex_home),
                None
            ),
            None,
            "CODEX_HOME config must not fall through to ~/.codex"
        );

        // COPILOT_HOME replaces ~/.copilot MCP config paths.
        let copilot_home = tmp.path().join("copilot-custom");
        std::fs::create_dir_all(&copilot_home).unwrap();
        std::fs::write(
            copilot_home.join("mcp-config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(
                Client::Copilot,
                &project,
                Some(&home),
                None,
                Some(&copilot_home)
            )
            .as_deref(),
            Some("indexio")
        );

        // Antigravity plugin-only registration namespaces <plugin>_<key>.
        let plugin = project.join(".agents/plugins/indexio");
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::write(
            plugin.join("mcp_config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        std::fs::write(plugin.join("plugin.json"), r#"{"name":"indexio"}"#).unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("indexio_indexio")
        );

        std::fs::write(
            plugin.join("plugin.json"),
            r#"{"name":"indexio","disabled":true}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None,
            "disabled plugin manifest must not register its server"
        );
        std::fs::write(plugin.join("plugin.json"), r#"{"name":"custom-name"}"#).unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("custom-name_indexio"),
            "manifest name defaults over folder name when present"
        );

        std::fs::write(
            plugin.join("mcp_config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio","disabled":true}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None
        );

        // A global plugin works when no project config disables it, and a project
        // disable wins over it.
        std::fs::remove_dir_all(project.join(".agents")).unwrap();
        let global_plugin = home.join(".gemini/config/plugins/indexio");
        std::fs::create_dir_all(&global_plugin).unwrap();
        std::fs::write(
            global_plugin.join("mcp_config.json"),
            r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
        )
        .unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("indexio_indexio")
        );
        std::fs::create_dir_all(project.join(".agents")).unwrap();
        std::fs::write(project.join(".agents/mcp_config.json"), "{broken").unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None,
            "malformed project config stays fail-closed against global plugins"
        );
    }

    #[test]
    fn conflicting_range_and_grep_aliases_run_native() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("a.rs");
        std::fs::write(&file, "line\n".repeat(100)).unwrap();
        for input in [
            json!({"file_path": file, "offset": 5, "StartLine": 6, "limit": 80}),
            json!({"file_path": file, "offset": 5, "limit": 80, "line_count": 81}),
            json!({"file_path": file, "offset": 1, "limit": 80, "EndLine": 100}),
            json!({"file_path": file, "offset": 50, "EndLine": 10}),
        ] {
            let req = Request {
                client: Client::Claude,
                tool_name: "Read",
                tool_input: &input,
                cwd: tmp.path(),
                session_id: None,
            };
            assert!(
                route_native(tmp.path(), &req).is_none(),
                "conflict must run native: {input}"
            );
        }
        for input in [
            json!({"pattern": "line", "path": file, "output_mode": "content", "-i": true, "ignore_case": false}),
            json!({"pattern": "line", "path": file, "output_mode": "content", "fixed_strings": true, "literal": false}),
            json!({"pattern": "line", "path": file, "output_mode": "content", "word": true, "word_regexp": false}),
        ] {
            let req = Request {
                client: Client::Claude,
                tool_name: "Grep",
                tool_input: &input,
                cwd: tmp.path(),
                session_id: None,
            };
            assert!(
                route_native(tmp.path(), &req).is_none(),
                "conflict must run native: {input}"
            );
        }
    }

    #[test]
    fn native_denial_markers_stay_bounded_per_session() {
        let tmp = tempfile::tempdir().unwrap();
        for i in 0..80 {
            assert!(!repeated_native_denial(
                tmp.path(),
                "session-one",
                &format!("call-{i}")
            ));
        }
        let dir_hash = indexio_types::BlobId::from_content(b"session-one").hex();
        let dir = tmp.path().join("hook/native").join(dir_hash);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 64);
        assert!(!repeated_native_denial(tmp.path(), "session-two", "call-0"));
    }

    #[test]
    fn shell_cwd_rejects_conflicting_or_non_string_aliases() {
        for input in [
            json!({"command": "cat a", "Cwd": "/a", "working_directory": "/b"}),
            json!({"command": "cat a", "Cwd": 7}),
            json!({"command": "cat a", "Cwd": null}),
            json!({"command": "cat a", "Cwd": ""}),
            json!({"command": "cat a", "cwd": false}),
        ] {
            let req = Request {
                client: Client::Antigravity,
                tool_name: "run_command",
                tool_input: &input,
                cwd: Path::new("/top"),
                session_id: None,
            };
            assert!(matches!(
                route_shell(Path::new("/nonexistent"), Path::new("indexio"), &req),
                Decision::Allow
            ));
        }
    }

    #[test]
    fn server_entry_validation_is_strict_json_toml_and_bare_mcp() {
        let tmp = tempfile::tempdir().unwrap();
        let json_path = tmp.path().join("mcp.json");
        for bad in [
            json!(null),
            json!(42),
            json!("indexio"),
            json!({}),
            json!([]),
            json!({"command": ""}),
            json!({"command": "   "}),
            json!({"command": 42}),
            json!({"command": "indexio", "enabled": "yes"}),
            json!({"command": "indexio", "disabled": 1}),
            json!({"command": "indexio", "args": "--mcp"}),
            json!({"command": "indexio", "args": [1]}),
            json!({"url": ""}),
            json!({"serverUrl": false}),
        ] {
            std::fs::write(
                &json_path,
                serde_json::to_string(&json!({"mcpServers": {"indexio": bad}})).unwrap(),
            )
            .unwrap();
            assert_eq!(
                file_indexio_server_state(&json_path),
                Some(false),
                "bad entry must fail closed: {bad}"
            );
        }
        for good in [
            json!({"command": "indexio", "args": ["mcp"]}),
            json!({"command": "indexio"}),
            json!({"url": "https://example.com/mcp"}),
            json!({"serverUrl": "https://example.com/mcp", "enabled": true}),
        ] {
            std::fs::write(
                &json_path,
                serde_json::to_string(&json!({"mcpServers": {"indexio": good}})).unwrap(),
            )
            .unwrap();
            assert_eq!(file_indexio_server_state(&json_path), Some(true), "{good}");
        }

        let toml_path = tmp.path().join("config.toml");
        for bad_toml in [
            "[mcp_servers]\nindexio = \"nope\"\n",
            "[mcp_servers]\nindexio = {}\n",
            "[mcp_servers.indexio]\ncommand = \"\"\n",
            "[mcp_servers.indexio]\ncommand = 7\n",
            "[mcp_servers.indexio]\ncommand = \"indexio\"\nargs = \"mcp\"\n",
            "[mcp_servers.indexio]\ncommand = \"indexio\"\nargs = [1]\n",
            "[mcp_servers.indexio]\ncommand = \"indexio\"\nenabled = \"yes\"\n",
            "[mcp_servers.indexio]\ncommand = \"indexio\"\ndisabled = 1\n",
            "mcp_servers = 42\n",
        ] {
            std::fs::write(&toml_path, bad_toml).unwrap();
            assert_eq!(
                file_indexio_server_state(&toml_path),
                Some(false),
                "{bad_toml}"
            );
        }
        for good_toml in [
            "[mcp_servers.indexio]\ncommand = \"indexio\"\nargs = [\"mcp\"]\n",
            "[mcp_servers.indexio]\nserverUrl = \"https://example.com/mcp\"\n",
            "[mcp_servers.indexio]\nurl = \"https://example.com/mcp\"\n",
        ] {
            std::fs::write(&toml_path, good_toml).unwrap();
            assert_eq!(
                file_indexio_server_state(&toml_path),
                Some(true),
                "{good_toml}"
            );
        }

        let bare = tmp.path().join(".mcp.json");
        std::fs::write(&bare, r#"{"indexio":{"command":"indexio","args":["mcp"]}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&bare), Some(true));
        std::fs::write(&bare, r#"{"indexio":{"command":""}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&bare), Some(false));
        std::fs::write(&bare, r#"{"indexio":null}"#).unwrap();
        assert_eq!(file_indexio_server_state(&bare), Some(false));
        std::fs::write(&bare, r#"{"other":{"command":"indexio"}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&bare), None);

        // Non-.mcp.json files never treat the document root as a server map.
        let settings = tmp.path().join("settings.json");
        std::fs::write(&settings, r#"{"indexio":{"command":"indexio"}}"#).unwrap();
        assert_eq!(file_indexio_server_state(&settings), None);

        // A malformed winning project server blocks a valid home server.
        let project = tmp.path().join("project");
        let home = tmp.path().join("home");
        write_server_file(
            &project.join(".kimi-code/mcp.json"),
            json!({"mcpServers":{"indexio":{"command":""}}}),
        );
        write_server_file(
            &home.join(".kimi-code/mcp.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio"}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Kimi, &project, Some(&home), None, None),
            None
        );
    }

    fn write_server_file(path: &Path, value: Value) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value.to_string()).unwrap();
    }

    #[test]
    fn antigravity_user_config_plugins_and_manifest_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        let home = tmp.path().join("home");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        let external = tmp.path().join("external-install/indexio-ext");
        write_server_file(
            &external.join("mcp_config.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio"}}}),
        );
        std::fs::write(external.join("plugin.json"), r#"{"name":"ext-plugin"}"#).unwrap();
        let config_path = home.join(".gemini/config/config.json");
        write_server_file(
            &config_path,
            json!({"plugins": {"ext-plugin": {"installDir": external, "enabled": true}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("ext-plugin_indexio")
        );

        // User disable and review disable close the gate for installDir plugins.
        for entry in [
            json!({"installDir": external, "enabled": false}),
            json!({"installDir": external, "enabled": true, "disabledForReview": true}),
        ] {
            write_server_file(&config_path, json!({"plugins": {"ext-plugin": entry}}));
            assert_eq!(
                native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
                None,
                "entry must disable: {entry}"
            );
        }

        // enabled:true in config.json overrides manifest disabled:true, but
        // never overrides a disabled server inside mcp_config.json.
        std::fs::write(
            external.join("plugin.json"),
            r#"{"name":"ext-plugin","disabled":true}"#,
        )
        .unwrap();
        write_server_file(&config_path, json!({"plugins": {}}));
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None
        );
        write_server_file(
            &config_path,
            json!({"plugins": {"ext-plugin": {"installDir": external, "enabled": true}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("ext-plugin_indexio")
        );
        write_server_file(
            &external.join("mcp_config.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio","disabled":true}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None
        );
        write_server_file(
            &external.join("mcp_config.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio"}}}),
        );

        // Default ~/.gemini/config/plugins/<name> honors user enabled:false without installDir.
        let global_plugin = home.join(".gemini/config/plugins/indexio");
        write_server_file(
            &global_plugin.join("mcp_config.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio"}}}),
        );
        std::fs::write(global_plugin.join("plugin.json"), r#"{"name":"indexio"}"#).unwrap();
        std::fs::remove_file(&config_path).unwrap();
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("indexio_indexio")
        );
        write_server_file(
            &config_path,
            json!({"plugins": {"indexio": {"enabled": false}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None
        );

        // A project disable still beats an enabled user installDir plugin.
        write_server_file(
            &config_path,
            json!({"plugins": {"ext-plugin": {"installDir": external, "enabled": true}}}),
        );
        write_server_file(
            &project.join(".agents/mcp_config.json"),
            json!({"mcpServers":{"indexio":{"enabled":false}}}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None),
            None
        );
        std::fs::remove_file(project.join(".agents/mcp_config.json")).unwrap();

        // Documented workspace .agents/plugins.json discovery manifest entries.
        let extra_container = project.join("extra-plugins");
        let extra_plugin = extra_container.join("ws-plug");
        write_server_file(
            &extra_plugin.join("mcp_config.json"),
            json!({"mcpServers":{"indexio":{"command":"indexio"}}}),
        );
        std::fs::write(extra_plugin.join("plugin.json"), r#"{"name":"ws-plug"}"#).unwrap();
        write_server_file(
            &project.join(".agents/plugins.json"),
            json!({"entries": [{"path": "extra-plugins"}]}),
        );
        // Global ext-plugin sorts/evaluates before nothing project-local? Project
        // manifest candidates come before home candidates, so ws-plug wins.
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("ws-plug_indexio")
        );
        write_server_file(
            &project.join(".agents/plugins.json"),
            json!({"entries": [{"path": "extra-plugins"}], "exclude": ["ws-plug"]}),
        );
        assert_eq!(
            native_mcp_server_name_in(Client::Antigravity, &project, Some(&home), None, None)
                .as_deref(),
            Some("ext-plugin_indexio")
        );
    }

    #[test]
    fn antigravity_command_line_is_preserved_in_normalized_input() {
        let v = normalize_antigravity_shell(
            &serde_json::json!({"CommandLine":"rg foo", "timeout": 12}),
        );
        assert_eq!(v["command"], "rg foo");
        assert_eq!(v["CommandLine"], "rg foo");
        assert_eq!(v["timeout"], 12);
    }
}
