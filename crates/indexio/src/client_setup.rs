//! Setup for non-Claude clients (MCP registration plus hook installation) and
//! Antigravity native plugin packaging.
//!
//! `setup` / `setup_client` registers the local stdio server `indexio` with
//! `command` = absolute `exe` and `args` = `["mcp", "--data-dir", data_dir]`, and
//! delegates hook installation to `crate::hook::clients::install_with_data_dir`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

pub const SETUP_CLIENTS: &[&str] = &[
    "kimi",
    "cursor",
    "codex",
    "antigravity",
    "gemini",
    "copilot",
    "devin",
];

pub const ANTIGRAVITY_PLUGIN_SERVER_KEY: &str = "indexio";
pub const ANTIGRAVITY_PLUGIN_SERVER_NAME: &str = "indexio_indexio";

const ANTIGRAVITY_HOOK_MATCHER: &str = "run_command|read_file|view_file|grep_search";
const ANTIGRAVITY_HOOK_TIMEOUT_SECS: u64 = 10;
const KIMI_START_MARKER: &str = "# >>> indexio hooks >>>";
const KIMI_END_MARKER: &str = "# <<< indexio hooks <<<";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientSetupReport {
    pub client: String,
    /// Effective scope written (or previewed): `"user"` or `"project"`.
    pub scope: String,
    /// Scope argument as passed in (empty input resolves to `default_scope`).
    pub requested_scope: String,
    pub print_only: bool,
    pub config_root: PathBuf,
    pub mcp_config_path: PathBuf,
    pub hook_config_path: PathBuf,
    pub mcp_server_key: String,
    /// Standalone registrations use `"indexio"`; plugin-bundled servers are
    /// namespaced by Antigravity to `indexio_indexio`.
    pub effective_mcp_server_name: String,
    /// Whether `mcp_config_path` was actually modified (`false` for print-only
    /// and already-current registrations).
    pub mcp_changed: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginInstallReport {
    pub plugin_dir: PathBuf,
    pub plugin_json_path: PathBuf,
    pub mcp_config_path: PathBuf,
    pub hooks_path: PathBuf,
    pub rule_path: PathBuf,
    pub skill_path: PathBuf,
    pub server_key: String,
    pub effective_server_name: String,
    /// Relative paths (slash-separated) of the five plugin-owned files.
    pub owned_files: Vec<String>,
    /// Owned files actually rewritten on disk (empty for print-only/idempotent).
    pub written_files: Vec<PathBuf>,
    pub print_only: bool,
    pub validated: bool,
    pub notes: Vec<String>,
}

/// Default scope for `indexio setup <client>`: Devin defaults to `"project"`
/// (its user hooks/MCP contract differs from `.devin/`); other supported
/// clients default to `"user"`. Returns `None` for unsupported clients.
pub fn default_scope(client: &str) -> Option<&'static str> {
    if !SETUP_CLIENTS.contains(&client) {
        return None;
    }
    Some(if client == "devin" { "project" } else { "user" })
}

/// Convenience wrapper around `setup` with the module's primary client name.
pub fn setup_client(
    client: &str,
    cwd: &Path,
    config_root: Option<&Path>,
    data_dir: &Path,
    exe: &Path,
    scope: &str,
    print_only: bool,
) -> anyhow::Result<ClientSetupReport> {
    setup(client, cwd, config_root, data_dir, exe, scope, print_only)
}

/// Register `indexio mcp --data-dir <data_dir>` and install hooks for one client.
///
/// - `scope`: `"user"` (default when `""`), `"project"`, or `"local"` (mapped to
///   `"project"` where project scope exists). Kimi supports only `"user"`
///   (project/local hooks are undocumented); Devin requires `"project"`. Both
///   constraints are rejected before any file or directory is written.
/// - `config_root`: overrides the hook adapter config root passed to
///   `hook::clients::install_with_data_dir` (and the co-located MCP directory for every client
///   except Copilot project scope, whose documented MCP file is `.mcp.json` at
///   the workspace root; with an explicit root, Copilot project writes
///   `<config_root>/mcp.json` alongside `<config_root>/hooks/indexio.json`).
/// - User Codex root honors `CODEX_HOME`; Copilot user root honors `COPILOT_HOME`.
/// - `print_only` previews the hook through the adapter's own print-only mode and
///   never writes directories or files.
/// - Explicitly disabled or malformed existing Indexio entries are never
///   silently enabled: flags and malformed entries are left fail-closed with a
///   note. Unparseable or structurally invalid target files fail preflight before
///   either the hook or MCP files are modified.
pub fn setup(
    client: &str,
    cwd: &Path,
    config_root: Option<&Path>,
    data_dir: &Path,
    exe: &Path,
    scope: &str,
    print_only: bool,
) -> anyhow::Result<ClientSetupReport> {
    let plan = resolve_plan(client, cwd, config_root, data_dir, exe, scope, print_only)?;

    let mut notes = plan.notes.clone();
    notes.extend(preflight_hook_target(
        &plan.client,
        &plan.hook_path,
        &plan.exe,
        &plan.data_dir,
    )?);
    notes.extend(preflight_mcp_target(&plan)?);

    let hook_path = crate::hook::clients::install_with_data_dir(
        &plan.client,
        &plan.hook_root,
        &plan.exe,
        &plan.data_dir,
        print_only,
    )
    .with_context(|| {
        format!(
            "installing {} hooks in {}",
            plan.client,
            plan.hook_root.display()
        )
    })?;
    if hook_path != plan.hook_path {
        notes.push(format!(
            "hook installer reported {} (expected {})",
            hook_path.display(),
            plan.hook_path.display()
        ));
    }

    let mcp_changed = if print_only {
        notes.push("print-only: no files were written".to_string());
        false
    } else {
        merge_mcp_file(&plan)?
    };

    Ok(ClientSetupReport {
        client: plan.client,
        scope: plan.scope.to_string(),
        requested_scope: plan.requested_scope,
        print_only,
        config_root: plan.hook_root,
        mcp_config_path: plan.mcp_path,
        hook_config_path: hook_path,
        mcp_server_key: "indexio".to_string(),
        effective_mcp_server_name: "indexio".to_string(),
        mcp_changed,
        notes,
    })
}

struct Plan {
    client: String,
    requested_scope: String,
    scope: &'static str,
    hook_root: PathBuf,
    hook_path: PathBuf,
    mcp_path: PathBuf,
    exe: PathBuf,
    data_dir: PathBuf,
    notes: Vec<String>,
}

fn abs_from(cwd: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

fn project_subdir(client: &str) -> Option<&'static str> {
    match client {
        "cursor" => Some(".cursor"),
        "codex" => Some(".codex"),
        "antigravity" => Some(".agents"),
        "gemini" => Some(".gemini"),
        "copilot" => Some(".github"),
        "devin" => Some(".devin"),
        _ => None,
    }
}

fn resolve_plan(
    client: &str,
    cwd: &Path,
    config_root: Option<&Path>,
    data_dir: &Path,
    exe: &Path,
    scope: &str,
    _print_only: bool,
) -> anyhow::Result<Plan> {
    if !SETUP_CLIENTS.contains(&client) {
        bail!(
            "unsupported setup client '{client}' (supported: {})",
            SETUP_CLIENTS.join(", ")
        );
    }
    let requested_scope = scope.to_string();
    let raw_scope = if scope.is_empty() {
        default_scope(client).unwrap_or("user")
    } else {
        scope
    };
    if !matches!(raw_scope, "user" | "project" | "local") {
        bail!("scope must be user, project or local (got '{raw_scope}')");
    }

    let mut notes = Vec::new();
    if client == "kimi" && raw_scope != "user" {
        bail!(
            "Kimi setup supports only --scope user: Kimi project/local hooks are not documented, so project MCP-only setup is refused before any writes; use --scope user (default)"
        );
    }
    if client == "devin" && raw_scope == "user" {
        bail!(
            "Devin setup requires --scope project (the default for Devin): official user hooks live under the 'hooks' key of ~/.config/devin/config.json (%APPDATA%\\devin\\config.json on Windows) and user MCP in mcp_config.json, which the Devin hook adapter does not write; nothing was written"
        );
    }

    let normalized_scope: &'static str = match raw_scope {
        "user" => "user",
        "project" => "project",
        "local" => {
            notes.push(format!(
                "scope 'local' mapped to 'project' for {client} (no separate local layer is written)"
            ));
            "project"
        }
        _ => unreachable!("scope validated above"),
    };

    let hook_root = match config_root {
        Some(root) => root.to_path_buf(),
        None if normalized_scope == "user" => {
            crate::hook::clients::default_root(client, cwd).with_context(|| {
                format!(
                    "locating {client} user config root (HOME/USERPROFILE not set); pass an explicit config root"
                )
            })?
        }
        None => {
            let sub = project_subdir(client).expect("project-supported client has subdir");
            cwd.join(sub)
        }
    };

    let mcp_path = match client {
        "kimi" | "cursor" => hook_root.join("mcp.json"),
        "codex" => hook_root.join("config.toml"),
        "antigravity" => hook_root.join("mcp_config.json"),
        "gemini" => hook_root.join("settings.json"),
        "copilot" if normalized_scope == "user" => hook_root.join("mcp-config.json"),
        "copilot" => {
            if config_root.is_some() {
                notes.push(format!(
                    "explicit config root for Copilot project: MCP written to {} (default is .mcp.json at the workspace root)",
                    hook_root.join("mcp.json").display()
                ));
                hook_root.join("mcp.json")
            } else {
                cwd.join(".mcp.json")
            }
        }
        "devin" => hook_root.join("mcp_config.local.json"),
        _ => unreachable!("client validated above"),
    };

    let hook_path = crate::hook::clients::config_path(client, &hook_root)
        .with_context(|| format!("no hook config path for {client}"))?;

    match client {
        "kimi" => notes.push(
            "Kimi reads MCP servers from mcpServers in mcp.json; restart Kimi or use /mcp to verify the connection".to_string(),
        ),
        "cursor" => notes.push(
            "Cursor reloads hooks.json on save; restart the agent session or check Cursor MCP settings to verify the server".to_string(),
        ),
        "codex" => {
            notes.push(
                "Codex: restart Codex (new session), then run `/hooks` to review and trust the indexio hook. Trust is hash-based and is not modified by setup".to_string(),
            );
            if normalized_scope == "project" {
                notes.push(
                    "Codex project `.codex` layer must also be trusted for project hooks and project config to load".to_string(),
                );
            }
        }
        "antigravity" => {
            notes.push(
                "Antigravity loads MCP tools lazily by default (called via `call_mcp_tool` unless marked eager in `tools`); setup preserves existing `tools` settings".to_string(),
            );
            if normalized_scope == "project" {
                notes.push(
                    "Antigravity project `.agents` MCP servers and hooks are blocked in Restricted Mode until the workspace is trusted".to_string(),
                );
            }
        }
        "gemini" => notes.push(
            "Gemini CLI: verify with `/mcp`. Per-server `trust` and client-side `/mcp disable` state are left unchanged; new entries keep the default confirmation prompt (`trust` unset)".to_string(),
        ),
        "copilot" => {
            if normalized_scope == "project" {
                notes.push(
                    "Copilot CLI project MCP uses `.mcp.json` (local per-checkout) with absolute machine-local paths because project scope was requested; shared `.github/mcp.json` and `.vscode/mcp.json` are not written. Project MCP requires folder trust".to_string(),
                );
            } else {
                notes.push(
                    "Copilot CLI: use `/mcp` to verify the server. `type: local` stdio entry written under `mcpServers`; existing `tools` restrictions are preserved".to_string(),
                );
            }
        }
        "devin" => notes.push(
            "Devin: `.devin/mcp_config.local.json` is the gitignored local MCP file; check loaded hooks with `/hooks` in Devin CLI".to_string(),
        ),
        _ => {}
    }

    Ok(Plan {
        client: client.to_string(),
        requested_scope,
        scope: normalized_scope,
        hook_root,
        hook_path,
        mcp_path,
        exe: abs_from(cwd, exe),
        data_dir: abs_from(cwd, data_dir),
        notes,
    })
}

fn read_optional(path: &Path) -> anyhow::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow::anyhow!("{}: {e}", path.display())),
    }
}

fn read_json_strict(path: &Path, text: &str, copilot_mcp: bool) -> anyhow::Result<Value> {
    serde_json::from_str::<Value>(text).map_err(|e| {
        if copilot_mcp {
            anyhow::anyhow!(
                "{}: {e}. Copilot mcp-config.json is not valid strict JSON (it may contain JSONC comments or trailing commas); no JSONC parser is bundled and setup refuses to strip comments or overwrite it. File left unchanged",
                path.display()
            )
        } else {
            anyhow::anyhow!("{}: invalid JSON: {e}", path.display())
        }
    })
}

fn json_object_field<'a>(
    map: &'a Map<String, Value>,
    key: &str,
    path: &Path,
) -> anyhow::Result<Option<&'a Map<String, Value>>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Object(obj)) => Ok(Some(obj)),
        Some(_) => bail!(
            "{}: expected '{key}' to be a JSON object; refusing to overwrite malformed config",
            path.display()
        ),
    }
}

fn json_array_field<'a>(
    map: &'a Map<String, Value>,
    key: &str,
    path: &Path,
) -> anyhow::Result<Option<&'a Vec<Value>>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Array(items)) => Ok(Some(items)),
        Some(_) => bail!(
            "{}: expected '{key}' to be a JSON array; refusing to overwrite malformed config",
            path.display()
        ),
    }
}

fn check_json_version(map: &Map<String, Value>, path: &Path) -> anyhow::Result<()> {
    if let Some(version) = map.get("version") {
        if version != &json!(1) {
            bail!(
                "{}: unsupported hook config 'version' ({version}); expected 1 and refusing to overwrite",
                path.display()
            );
        }
    }
    Ok(())
}

fn preflight_hook_target(
    client: &str,
    path: &Path,
    exe: &Path,
    data_dir: &Path,
) -> anyhow::Result<Vec<String>> {
    let mut notes = Vec::new();
    let Some(text) = read_optional(path)? else {
        return Ok(notes);
    };
    if client == "kimi" {
        let value: toml::Value =
            toml::from_str(&text).with_context(|| format!("{}: invalid TOML", path.display()))?;
        let Some(table) = value.as_table() else {
            bail!("{}: expected a TOML table", path.display());
        };
        if table.get("hooks").is_some_and(|hooks| !hooks.is_array()) {
            bail!(
                "{}: existing 'hooks' key is not an array of tables ([[hooks]]); refusing to append indexio hooks over it",
                path.display()
            );
        }
        let mut open_marker: Option<usize> = None;
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed == KIMI_START_MARKER {
                open_marker = Some(idx);
            } else if trimmed == KIMI_END_MARKER && open_marker.is_some() {
                open_marker = None;
            }
        }
        if open_marker.is_some() {
            bail!(
                "{}: unterminated indexio hook block ({KIMI_START_MARKER} without {KIMI_END_MARKER}); close or remove the orphaned hook lines first",
                path.display()
            );
        }
        let simulated = crate::hook::clients::kimi::merge_block_with_data_dir(&text, exe, data_dir)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        toml::from_str::<toml::Value>(&simulated).with_context(|| {
            format!(
                "{}: merging the indexio hook block would produce invalid TOML; config left unchanged",
                path.display()
            )
        })?;
        return Ok(notes);
    }

    let value = read_json_strict(path, &text, false)?;
    let Some(root) = value.as_object() else {
        bail!(
            "{}: expected a top-level JSON object; refusing to overwrite malformed hook config",
            path.display()
        );
    };
    match client {
        "cursor" | "codex" | "copilot" => {
            if matches!(client, "cursor" | "copilot") {
                check_json_version(root, path)?;
            }
            if client == "copilot" && root.get("disableAllHooks") == Some(&Value::Bool(true)) {
                notes.push(
                    "Copilot hooks config has 'disableAllHooks': true; setup preserves it, so hooks stay disabled until you enable them".to_string(),
                );
            }
            if let Some(hooks) = json_object_field(root, "hooks", path)? {
                let event = if client == "codex" {
                    "PreToolUse"
                } else {
                    "preToolUse"
                };
                json_array_field(hooks, event, path)?;
            }
        }
        "gemini" => {
            if let Some(hooks) = json_object_field(root, "hooks", path)? {
                json_array_field(hooks, "BeforeTool", path)?;
            }
        }
        "antigravity" => {
            if let Some(entry) = json_object_field(root, "indexio", path)? {
                json_array_field(entry, "PreToolUse", path)?;
                if entry.get("enabled") == Some(&Value::Bool(false)) {
                    notes.push(
                        "Antigravity hooks.json group 'indexio' has 'enabled': false; setup preserves it, so the hook stays disabled until you enable the group".to_string(),
                    );
                }
            }
        }
        "devin" => {
            json_array_field(root, "PreToolUse", path)?;
        }
        "windsurf" => {
            if let Some(hooks) = json_object_field(root, "hooks", path)? {
                json_array_field(hooks, "pre_run_command", path)?;
                json_array_field(hooks, "pre_read_code", path)?;
            }
        }
        _ => {}
    }
    Ok(notes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryState {
    New,
    Active,
    Disabled,
    Malformed,
}

fn classify_json_entry(server: Option<&Value>) -> EntryState {
    let Some(server) = server else {
        return EntryState::New;
    };
    let Some(obj) = server.as_object() else {
        return EntryState::Malformed;
    };
    let flag_bad = |key: &str| obj.get(key).is_some_and(|value| !value.is_boolean());
    if flag_bad("enabled") || flag_bad("disabled") {
        return EntryState::Malformed;
    }
    if obj.get("enabled") == Some(&Value::Bool(false))
        || obj.get("disabled") == Some(&Value::Bool(true))
    {
        return EntryState::Disabled;
    }
    EntryState::Active
}

fn classify_toml_entry(server: Option<&toml::Value>) -> EntryState {
    let Some(server) = server else {
        return EntryState::New;
    };
    let Some(table) = server.as_table() else {
        return EntryState::Malformed;
    };
    let flag_bad = |key: &str| {
        table
            .get(key)
            .is_some_and(|value| value.as_bool().is_none())
    };
    if flag_bad("enabled") || flag_bad("disabled") {
        return EntryState::Malformed;
    }
    if table.get("enabled").and_then(toml::Value::as_bool) == Some(false)
        || table.get("disabled").and_then(toml::Value::as_bool) == Some(true)
    {
        return EntryState::Disabled;
    }
    EntryState::Active
}

fn preflight_mcp_target(plan: &Plan) -> anyhow::Result<Vec<String>> {
    let mut notes = Vec::new();
    let Some(text) = read_optional(&plan.mcp_path)? else {
        return Ok(notes);
    };

    if plan.client == "codex" {
        let value: toml::Value = toml::from_str(&text)
            .with_context(|| format!("{}: invalid TOML", plan.mcp_path.display()))?;
        let table = value.as_table().expect("TOML root is a table");
        if let Some(servers) = table.get("mcp_servers") {
            if !servers.is_table() {
                bail!(
                    "{}: 'mcp_servers' is not a TOML table; refusing to overwrite",
                    plan.mcp_path.display()
                );
            }
        }
        if let Some(hooks) = table.get("hooks") {
            if !hooks.is_table() {
                notes.push(
                    "config.toml has an unexpected non-table 'hooks' key (Codex inline [hooks]); setup did not modify it".to_string(),
                );
            } else {
                notes.push(
                    "config.toml also declares inline `[hooks]`: Codex loads both inline hooks and hooks.json and warns about duplicates; setup left inline hooks untouched".to_string(),
                );
            }
        }
        if let Some(features) = table.get("features").and_then(toml::Value::as_table) {
            if features.get("hooks").and_then(toml::Value::as_bool) == Some(false)
                || features.get("codex_hooks").and_then(toml::Value::as_bool) == Some(false)
            {
                notes.push(
                    "Codex hooks are disabled by `[features] hooks = false` in config.toml; setup did not change feature flags — enable hooks yourself for the PreToolUse hook to run".to_string(),
                );
            }
        }
        let state = classify_toml_entry(
            table
                .get("mcp_servers")
                .and_then(toml::Value::as_table)
                .and_then(|servers| servers.get("indexio")),
        );
        notes.extend(entry_state_notes(state, &plan.mcp_path, "TOML"));
        return Ok(notes);
    }

    let copilot_mcp = plan.client == "copilot"
        && plan
            .mcp_path
            .file_name()
            .is_some_and(|n| n == "mcp-config.json");
    let value = read_json_strict(&plan.mcp_path, &text, copilot_mcp)?;
    let Some(root) = value.as_object() else {
        bail!(
            "{}: expected a top-level JSON object; refusing to overwrite malformed MCP config",
            plan.mcp_path.display()
        );
    };
    let servers = json_object_field(root, "mcpServers", &plan.mcp_path)?;
    if plan.client == "copilot" && plan.scope == "project" && servers.is_none() && !root.is_empty()
    {
        bail!(
            "{}: project MCP file exists without a top-level 'mcpServers' object (it may use Copilot's bare top-level format); setup refuses to mix bare server keys with 'mcpServers' — migrate or edit it manually",
            plan.mcp_path.display()
        );
    }

    let state = classify_json_entry(servers.and_then(|map| map.get("indexio")));
    notes.extend(entry_state_notes(state, &plan.mcp_path, "JSON"));

    if plan.client == "gemini" {
        if let Some(mcp) = json_object_field(root, "mcp", &plan.mcp_path)? {
            let excluded = mcp
                .get("excluded")
                .and_then(Value::as_array)
                .is_some_and(|items| items.iter().any(|v| v == "indexio"));
            let not_allowed = mcp
                .get("allowed")
                .and_then(Value::as_array)
                .is_some_and(|items| !items.is_empty() && !items.iter().any(|v| v == "indexio"));
            if excluded || not_allowed {
                notes.push(
                    "settings.json `mcp.excluded`/`mcp.allowed` blocks Indexio; setup preserves global MCP allow/exclude rules and leaves Indexio blocked".to_string(),
                );
            }
        }
    }

    Ok(notes)
}

fn entry_state_notes(state: EntryState, path: &Path, format: &str) -> Vec<String> {
    let mut notes = Vec::new();
    match state {
        EntryState::Disabled => notes.push(format!(
            "existing Indexio MCP entry in {} is explicitly disabled ({format}); command/args were checked for repair only where the entry is an object, and its disabled flags were preserved (setup does NOT enable user-disabled servers; enable it in the client if desired)",
            path.display()
        )),
        EntryState::Malformed => notes.push(format!(
            "existing Indexio MCP entry in {0} is malformed (non-object or non-boolean enabled/disabled flag); left completely unchanged and fail-closed in {0}. Repair or remove it manually if you want Indexio active",
            path.display()
        )),
        EntryState::New | EntryState::Active => {}
    }
    notes
}

fn json_mcp_entry(plan: &Plan, existing: Option<&Map<String, Value>>) -> Value {
    let mut map = existing.cloned().unwrap_or_default();
    map.insert(
        "command".to_string(),
        json!(plan.exe.to_string_lossy().to_string()),
    );
    map.insert(
        "args".to_string(),
        json!([
            "mcp",
            "--data-dir",
            plan.data_dir.to_string_lossy().to_string()
        ]),
    );
    for key in ["url", "serverUrl", "httpUrl"] {
        map.remove(key);
    }
    if plan.client == "copilot" {
        map.insert("type".to_string(), json!("local"));
        if existing.is_none() {
            map.insert("tools".to_string(), json!(["*"]));
        }
    } else {
        map.remove("type");
    }
    Value::Object(map)
}

fn merge_json_mcp(root: &mut Value, plan: &Plan) -> bool {
    let root_map = root.as_object_mut().expect("preflighted JSON object root");
    let servers = root_map
        .entry("mcpServers".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("preflighted mcpServers object");
    let existing_value = servers.get("indexio");
    let state = classify_json_entry(existing_value);
    if state == EntryState::Malformed {
        return false;
    }
    let next = json_mcp_entry(plan, existing_value.and_then(Value::as_object));
    if existing_value == Some(&next) {
        return false;
    }
    servers.insert("indexio".to_string(), next);
    true
}

fn merge_toml_mcp(value: &mut toml::Value, plan: &Plan) -> bool {
    let root = value.as_table_mut().expect("TOML root table");
    let servers = root
        .entry("mcp_servers".to_string())
        .or_insert_with(|| toml::Value::Table(Default::default()))
        .as_table_mut()
        .expect("preflighted mcp_servers table");
    let state = classify_toml_entry(servers.get("indexio"));
    if state == EntryState::Malformed {
        return false;
    }
    let exe_str = plan.exe.to_string_lossy().to_string();
    let data_str = plan.data_dir.to_string_lossy().to_string();
    let args = vec![
        toml::Value::String("mcp".to_string()),
        toml::Value::String("--data-dir".to_string()),
        toml::Value::String(data_str),
    ];
    let desired = {
        let mut table = match servers.get("indexio").and_then(toml::Value::as_table) {
            Some(existing) => existing.clone(),
            None => toml::map::Map::new(),
        };
        table.insert("command".to_string(), toml::Value::String(exe_str));
        table.insert("args".to_string(), toml::Value::Array(args));
        table.remove("url");
        toml::Value::Table(table)
    };
    if servers.get("indexio") == Some(&desired) {
        return false;
    }
    servers.insert("indexio".to_string(), desired);
    true
}

fn write_if_changed(path: &Path, rendered: &str) -> anyhow::Result<bool> {
    match read_optional(path)? {
        Some(existing) if existing == rendered => Ok(false),
        _ => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            std::fs::write(path, rendered)
                .with_context(|| format!("writing {}", path.display()))?;
            Ok(true)
        }
    }
}

fn merge_mcp_file(plan: &Plan) -> anyhow::Result<bool> {
    let text = read_optional(&plan.mcp_path)?;
    if plan.client == "codex" {
        let mut value: toml::Value = match &text {
            Some(raw) => toml::from_str(raw)
                .with_context(|| format!("{}: invalid TOML", plan.mcp_path.display()))?,
            None => toml::Value::Table(Default::default()),
        };
        if !merge_toml_mcp(&mut value, plan) && text.is_some() {
            return Ok(false);
        }
        let mut rendered = toml::to_string_pretty(&value)?;
        if !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        return write_if_changed(&plan.mcp_path, &rendered);
    }

    let mut value: Value = match &text {
        Some(raw) => read_json_strict(&plan.mcp_path, raw, false)?,
        None => json!({}),
    };
    if !merge_json_mcp(&mut value, plan) && text.is_some() {
        return Ok(false);
    }
    let rendered = format!("{}\n", serde_json::to_string_pretty(&value)?);
    write_if_changed(&plan.mcp_path, &rendered)
}

pub fn antigravity_plugin_files(exe: &Path, data_dir: &Path) -> BTreeMap<String, String> {
    let command =
        crate::hook::clients::antigravity::hook_command_with_data_dir(exe, Some(data_dir));
    let mcp = mcp_config_value(&exe.to_string_lossy(), &data_dir.to_string_lossy());
    plugin_files(command, mcp)
}

/// Portable distribution template using `indexio` on PATH and the default data
/// directory (no `--data-dir` argument). Byte-identical files live under
/// `integrations/antigravity/`.
#[cfg(test)]
pub fn portable_antigravity_plugin_files() -> BTreeMap<String, String> {
    let mcp = mcp_config_value("indexio", "");
    plugin_files("indexio hook antigravity".to_string(), mcp)
}

fn mcp_config_value(command: &str, data_dir: &str) -> Value {
    let args = if data_dir.is_empty() {
        json!(["mcp"])
    } else {
        json!(["mcp", "--data-dir", data_dir])
    };
    // Lazy tool loading is Antigravity's default when `tools` is omitted; leaving
    // `tools` out keeps all Indexio tools lazy until the user marks one eager.
    json!({
        "mcpServers": {
            ANTIGRAVITY_PLUGIN_SERVER_KEY: {
                "command": command,
                "args": args,
            }
        }
    })
}

fn pretty_json_line(value: &Value) -> String {
    format!(
        "{}\n",
        serde_json::to_string_pretty(value).expect("JSON value serializes")
    )
}

fn plugin_files(hook_command_str: String, mcp: Value) -> BTreeMap<String, String> {
    let manifest = json!({
        "$schema": "https://antigravity.google/schemas/v1/plugin.json",
        "name": ANTIGRAVITY_PLUGIN_SERVER_KEY,
        "displayName": "Indexio Code Intelligence",
        "description": "Indexed code search, symbol navigation, call-graph traversal, and change impact analysis for local repositories, powered by the Indexio index.",
        "version": env!("CARGO_PKG_VERSION"),
    });
    let hooks = json!({
        "indexio": {
            "PreToolUse": [{
                "matcher": ANTIGRAVITY_HOOK_MATCHER,
                "hooks": [{
                    "type": "command",
                    "command": hook_command_str,
                    "timeout": ANTIGRAVITY_HOOK_TIMEOUT_SECS,
                }]
            }]
        }
    });

    let mut files = BTreeMap::new();
    files.insert("hooks.json".to_string(), pretty_json_line(&hooks));
    files.insert("mcp_config.json".to_string(), pretty_json_line(&mcp));
    files.insert("plugin.json".to_string(), pretty_json_line(&manifest));
    files.insert("rules/AGENTS.md".to_string(), plugin_rule());
    files.insert("skills/indexio/SKILL.md".to_string(), plugin_skill());
    files
}

fn plugin_rule() -> String {
    r#"# Indexio-first code lookup and impact analysis

Use the Indexio MCP server for code search, symbol navigation, call graphs, and
change impact before falling back to shell grep/find or reading whole files.
This plugin's server key is `indexio` and its effective Antigravity server name
is `indexio_indexio`. Tools are lazy-loaded by default: inspect the schema file
for a tool if needed, then invoke it via `call_mcp_tool` with ServerName
`indexio_indexio`, ToolName, and Arguments (or call `mcp_indexio_indexio_<tool>`
directly if a tool was configured eager). Standalone registrations use server
name `indexio`.

- Locate symbols with `find_symbol` or `resolve_symbol` before grepping.
- Read context with `context_for_symbol`, `file_outline`, or bounded `read_span`
  ranges rather than loading entire files.
- Trace relationships with `find_references`, `who_calls`, and `graph_traverse`.
- Assess edits with `impact_of_symbol` or `impact_of_diff`, and use
  `affected_tests` to pick tests to run.
- Use `code_search` or `code_grep` for literal text or pattern matches when the
  symbol graph is not the right tool. Keep queries scoped to the active repo.
- The PreToolUse hook rewrites supported shell/native lookups only when they
  match indexed equivalents; a pass-through means the native tool still runs.

ACP editor sessions (`agy acp`): Antigravity's ACP server loads hooks from
workspace `.agents/hooks.json` and global `~/.gemini/config/hooks.json` rather
than plugin-bundled `hooks.json`, and hook argument rewrites can differ under
ACP. When connected through an ACP editor, call the Indexio MCP tools directly
instead of relying on this plugin's hook interception.
"#
    .to_string()
}

fn plugin_skill() -> String {
    r#"---
name: indexio
description: >-
  Search and navigate indexed codebases with Indexio MCP tools: symbol lookup,
  reference and call-graph tracing, bounded code reading, and change impact and
  affected-test analysis. Use when exploring unfamiliar code, finding callers
  or definitions, planning a refactor, or checking blast radius before editing.
---

# Indexio code intelligence workflow

The plugin bundles an MCP server with key `indexio`, exposed as server
`indexio_indexio` (`indexio` when registered standalone). With Antigravity lazy
tool loading, call tools through `call_mcp_tool` using `ServerName`, `ToolName`,
and `Arguments`; eager tools can be called as `mcp_indexio_indexio_<tool>`.

## Workflow

1. **Orient in the workspace**
   - `index_stats` / `list_files`: confirm what is indexed and which repos exist.
   - `semantic_search` or `code_search`: find candidate symbols or concepts when
     you only have a natural-language description.
2. **Pin down the symbol**
   - `find_symbol` / `resolve_symbol`: resolve a name to concrete definitions
     (prefer exact qualified matches over similarly named symbols).
   - `context_for_symbol`: fetch the definition plus surrounding context in one
     call. Use `file_outline` and `read_span` for targeted structure and lines.
3. **Trace connections before changing code**
   - `find_references` / `who_calls`: enumerate callers and references.
   - `graph_traverse`: walk multi-hop call or dependency relationships for
     architecture questions.
   - `impact_of_symbol` / `impact_of_diff`: compute blast radius of a symbol or a
     pending diff. Use `impact_of_diff` early to check your current edits.
4. **Verify proportionally**
   - `affected_tests`: identify tests covering the changed symbols and run them.
   - If index results look stale after external edits, use `refresh_index` or
     re-sync the repo with the `indexio` CLI before trusting impact results.

## Tips

- Keep lookups symbol-first: resolve symbol -> context/references -> impact,
  rather than broad recursive greps across build or vendor directories.
- Always pass explicit paths/ranges to `read_span` and keep ranges bounded.
- Hook rewrites are an accelerator, not a guarantee: if a native Read/Grep or
  shell command is allowed unchanged, the hook found no exact indexed rewrite.
"#
    .to_string()
}

pub fn install_antigravity_plugin(
    dir: &Path,
    exe: &Path,
    data_dir: &Path,
    print_only: bool,
    validate: bool,
) -> anyhow::Result<PluginInstallReport> {
    let files = antigravity_plugin_files(exe, data_dir);
    write_plugin_bundle(dir, files, print_only, validate)
}

#[cfg(test)]
pub fn install_portable_antigravity_plugin(
    dir: &Path,
    print_only: bool,
    validate: bool,
) -> anyhow::Result<PluginInstallReport> {
    let files = portable_antigravity_plugin_files();
    write_plugin_bundle(dir, files, print_only, validate)
}

pub fn validate_antigravity_plugin(dir: &Path) -> anyhow::Result<()> {
    let output = Command::new("agy")
        .arg("plugin")
        .arg("validate")
        .arg("--strict")
        .arg(dir)
        .output()
        .context("running `agy plugin validate --strict` (is Antigravity CLI `agy` on PATH?)")?;
    if !output.status.success() {
        bail!(
            "`agy plugin validate --strict {}` failed ({status}):\n{}{}",
            dir.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            status = output.status,
        );
    }
    Ok(())
}

fn write_plugin_bundle(
    dir: &Path,
    files: BTreeMap<String, String>,
    print_only: bool,
    validate: bool,
) -> anyhow::Result<PluginInstallReport> {
    if dir.exists() && !dir.is_dir() {
        bail!("{} exists and is not a directory", dir.display());
    }
    // Preflight all target paths before writing anything so a directory in place
    // of an owned file cannot cause a half-written plugin.
    for rel in files.keys() {
        let target = dir.join(rel);
        if target.exists() && target.is_dir() {
            bail!(
                "{} exists and is a directory, expected a file",
                target.display()
            );
        }
        let mut current = target.parent();
        while let Some(parent) = current {
            if !parent.starts_with(dir) {
                break;
            }
            if parent.exists() && !parent.is_dir() {
                bail!("{} exists and is not a directory", parent.display());
            }
            if parent == dir {
                break;
            }
            current = parent.parent();
        }
    }

    let mut written_files = Vec::new();
    if !print_only {
        for (rel, content) in &files {
            let target = dir.join(rel);
            if read_optional(&target)?.as_deref() == Some(content.as_str()) {
                continue;
            }
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            std::fs::write(&target, content)
                .with_context(|| format!("writing {}", target.display()))?;
            written_files.push(target);
        }
    }

    let mut validated = false;
    let mut notes = vec![format!(
        "plugin MCP server key '{}' is namespaced by Antigravity to effective server '{}'; tools load lazily by default (call_mcp_tool unless marked eager)",
        ANTIGRAVITY_PLUGIN_SERVER_KEY, ANTIGRAVITY_PLUGIN_SERVER_NAME
    )];
    if print_only {
        notes.push(format!(
            "print-only: nothing written under {}; validation skipped because it reads files from disk",
            dir.display()
        ));
    } else {
        if validate {
            validate_antigravity_plugin(dir)?;
            validated = true;
            notes.push(format!(
                "`agy plugin validate --strict {}` passed",
                dir.display()
            ));
        }
        notes.push(format!(
            "installation command: `agy plugin install {}`; open a new Antigravity session after installation",
            dir.display()
        ));
    }

    Ok(PluginInstallReport {
        plugin_dir: dir.to_path_buf(),
        plugin_json_path: dir.join("plugin.json"),
        mcp_config_path: dir.join("mcp_config.json"),
        hooks_path: dir.join("hooks.json"),
        rule_path: dir.join("rules/AGENTS.md"),
        skill_path: dir.join("skills/indexio/SKILL.md"),
        server_key: ANTIGRAVITY_PLUGIN_SERVER_KEY.to_string(),
        effective_server_name: ANTIGRAVITY_PLUGIN_SERVER_NAME.to_string(),
        owned_files: files.keys().cloned().collect(),
        written_files,
        print_only,
        validated,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_paths(tmp: &Path) -> (PathBuf, PathBuf) {
        let exe = tmp.join("bin").join(if cfg!(windows) {
            "indexio.exe"
        } else {
            "indexio"
        });
        let data = tmp.join("indexio data");
        (exe, data)
    }

    fn setup_default(
        client: &str,
        cwd: &Path,
        config_root: Option<&Path>,
        scope: &str,
        print_only: bool,
    ) -> anyhow::Result<ClientSetupReport> {
        let (exe, data) = fixture_paths(cwd);
        setup(client, cwd, config_root, &data, &exe, scope, print_only)
    }

    fn read_json(path: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn assert_indexio_json_entry(entry: &Value, exe: &Path, data: &Path) {
        assert_eq!(entry["command"], exe.to_string_lossy().as_ref());
        assert_eq!(
            entry["args"],
            json!(["mcp", "--data-dir", data.to_string_lossy()])
        );
        assert!(entry.get("url").is_none());
        assert!(entry.get("serverUrl").is_none());
    }

    fn assert_file_tree_unchanged(dir: &Path, before: &BTreeMap<PathBuf, Vec<u8>>) {
        let mut now = BTreeMap::new();
        collect_files(dir, &mut now);
        assert_eq!(now, *before, "files under {} changed", dir.display());
    }

    fn collect_files(dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        if !dir.exists() {
            return;
        }
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_files(&path, out);
            } else {
                out.insert(path.clone(), std::fs::read(&path).unwrap());
            }
        }
    }

    #[test]
    fn default_scope_and_client_list() {
        assert_eq!(default_scope("devin"), Some("project"));
        for client in [
            "kimi",
            "cursor",
            "codex",
            "antigravity",
            "gemini",
            "copilot",
        ] {
            assert_eq!(default_scope(client), Some("user"));
        }
        assert_eq!(default_scope("claude"), None);
        assert_eq!(default_scope("unknown"), None);
    }

    #[test]
    fn user_registrations_merge_preserve_and_are_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("user-root");
        std::fs::create_dir_all(&root).unwrap();
        let (exe, data) = fixture_paths(tmp.path());

        // Seed every possible shared file name in separate subdirectories per client.
        // Devin user scope is unsupported and covered separately.
        for client in SETUP_CLIENTS.iter().filter(|c| **c != "devin") {
            let client_root = root.join(client);
            std::fs::create_dir_all(&client_root).unwrap();
            let seed: Box<dyn Fn(&Path)> = match *client {
                "kimi" => Box::new(|dir: &Path| {
                    std::fs::write(
                        dir.join("mcp.json"),
                        r#"{"mcpServers":{"keepme":{"command":"node","args":["keep.js"]},"indexio":{"command":"old","args":["bad"],"env":{"KEEP":"1"}}},"keepTop":true}"#,
                    )
                    .unwrap();
                    std::fs::write(dir.join("config.toml"), "model = \"k2\"\n").unwrap();
                }),
                "codex" => Box::new(|dir: &Path| {
                    std::fs::write(
                        dir.join("config.toml"),
                        "model = \"gpt\"\n\n[mcp_servers.keepme]\ncommand = \"node\"\nargs = [\"keep.js\"]\n\n[mcp_servers.indexio]\ncommand = \"old\"\nargs = [\"bad\"]\nstartup_timeout_sec = 30\n",
                    )
                    .unwrap();
                    std::fs::write(
                        dir.join("hooks.json"),
                        r#"{"hooks":{"PreToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":"./keep.sh"}]}]}}"#,
                    )
                    .unwrap();
                }),
                "gemini" => Box::new(|dir: &Path| {
                    std::fs::write(
                        dir.join("settings.json"),
                        r#"{"theme":"dark","mcpServers":{"keepme":{"httpUrl":"https://example.com/mcp"},"indexio":{"command":"old","args":[],"trust":true}}}"#,
                    )
                    .unwrap();
                }),
                "copilot" => Box::new(|dir: &Path| {
                    std::fs::write(
                        dir.join("mcp-config.json"),
                        r#"{"mcpServers":{"keepme":{"type":"local","command":"node"},"indexio":{"command":"old","args":[],"tools":["code_search"]}}}"#,
                    )
                    .unwrap();
                }),
                _ => Box::new(|dir: &Path| {
                    std::fs::write(
                        dir.join("mcp.json"),
                        r#"{"mcpServers":{"keepme":{"command":"node","args":["keep.js"]},"indexio":{"command":"old","args":[],"timeoutSeconds":60}},"keepTop":true}"#,
                    )
                    .unwrap();
                }),
            };
            // Antigravity uses mcp_config.json instead of mcp.json.
            if *client == "antigravity" {
                std::fs::write(
                    client_root.join("mcp_config.json"),
                    r#"{"mcpServers":{"keepme":{"command":"node"},"indexio":{"command":"old","args":[],"tools":{"code_search":{"eager":false}}}},"keepTop":true}"#,
                )
                .unwrap();
            } else {
                seed(&client_root);
            }

            let report = setup(
                *client,
                tmp.path(),
                Some(&client_root),
                &data,
                &exe,
                "user",
                false,
            )
            .unwrap();
            assert_eq!(report.scope, "user");
            assert_eq!(report.effective_mcp_server_name, "indexio");
            assert!(report.mcp_changed, "{client} first run should change MCP");
            assert_eq!(report.mcp_server_key, "indexio");
            assert!(report.hook_config_path.is_file(), "{client} hook file");
            assert!(!report.notes.is_empty());

            if *client == "codex" {
                let text = std::fs::read_to_string(&report.mcp_config_path).unwrap();
                let doc: toml::Value = toml::from_str(&text).unwrap();
                let entry = &doc["mcp_servers"]["indexio"];
                assert_eq!(entry["command"].as_str().unwrap(), exe.to_string_lossy());
                assert_eq!(entry["startup_timeout_sec"].as_integer(), Some(30));
                assert_eq!(
                    doc["mcp_servers"]["keepme"]["command"].as_str().unwrap(),
                    "node"
                );
                let hook_text = std::fs::read_to_string(&report.hook_config_path).unwrap();
                assert!(hook_text.contains("hook codex"));
            } else {
                let v = read_json(&report.mcp_config_path);
                assert_indexio_json_entry(&v["mcpServers"]["indexio"], &exe, &data);
                assert!(
                    v["mcpServers"].get("keepme").is_some(),
                    "{client} keepme preserved"
                );
                if *client == "gemini" {
                    assert_eq!(v["mcpServers"]["indexio"]["trust"], true);
                    assert_eq!(v["theme"], "dark");
                    assert!(v["hooks"]["BeforeTool"].is_array());
                } else if *client == "copilot" {
                    assert_eq!(v["mcpServers"]["indexio"]["type"], "local");
                    assert_eq!(v["mcpServers"]["indexio"]["tools"], json!(["code_search"]));
                }
                if *client == "antigravity" {
                    assert_eq!(
                        v["mcpServers"]["indexio"]["tools"]["code_search"]["eager"],
                        false
                    );
                }
            }

            let snapshot = std::fs::read_to_string(&report.mcp_config_path).unwrap();
            let second = setup(
                *client,
                tmp.path(),
                Some(&client_root),
                &data,
                &exe,
                "user",
                false,
            )
            .unwrap();
            assert!(
                !second.mcp_changed,
                "{client} second run must not rewrite MCP"
            );
            assert_eq!(
                std::fs::read_to_string(&report.mcp_config_path).unwrap(),
                snapshot
            );
        }
    }

    #[test]
    fn project_default_paths_and_local_mapping() {
        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().join("repo");
        std::fs::create_dir_all(&cwd).unwrap();
        let (exe, data) = fixture_paths(tmp.path());

        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "cursor",
                "project",
                ".cursor/mcp.json",
                ".cursor/hooks.json",
            ),
            (
                "codex",
                "project",
                ".codex/config.toml",
                ".codex/hooks.json",
            ),
            (
                "antigravity",
                "project",
                ".agents/mcp_config.json",
                ".agents/hooks.json",
            ),
            (
                "gemini",
                "project",
                ".gemini/settings.json",
                ".gemini/settings.json",
            ),
            (
                "copilot",
                "project",
                ".mcp.json",
                ".github/hooks/indexio.json",
            ),
            (
                "devin",
                "local",
                ".devin/mcp_config.local.json",
                ".devin/hooks.v1.json",
            ),
        ];
        for (client, scope, mcp_rel, hook_rel) in cases {
            let sub_cwd = cwd.join(client);
            std::fs::create_dir_all(&sub_cwd).unwrap();
            let report = setup(client, &sub_cwd, None, &data, &exe, scope, false).unwrap();
            assert_eq!(report.scope, "project");
            assert_eq!(report.mcp_config_path, sub_cwd.join(mcp_rel));
            assert_eq!(report.hook_config_path, sub_cwd.join(hook_rel));
            assert!(report.mcp_config_path.is_file(), "{client} mcp path");
            assert!(report.hook_config_path.is_file(), "{client} hook path");
            if *client == "copilot" {
                assert!(!sub_cwd.join(".github/mcp.json").exists());
                assert!(!sub_cwd.join(".vscode/mcp.json").exists());
            }
            if *client == "devin" {
                assert!(report.notes.iter().any(|n| n.contains("scope 'local'")));
            }
        }

        // Devin project local MCP merge and idempotence with an existing entry.
        let devin_cwd = cwd.join("devin-merge");
        let devin_dir = devin_cwd.join(".devin");
        std::fs::create_dir_all(&devin_dir).unwrap();
        std::fs::write(
            devin_dir.join("mcp_config.local.json"),
            r#"{"mcpServers":{"keepme":{"command":"node"},"indexio":{"command":"old","args":[],"disabledTools":["x"]}}}"#,
        )
        .unwrap();
        let first = setup("devin", &devin_cwd, None, &data, &exe, "project", false).unwrap();
        let v = read_json(&devin_dir.join("mcp_config.local.json"));
        assert_indexio_json_entry(&v["mcpServers"]["indexio"], &exe, &data);
        assert_eq!(v["mcpServers"]["indexio"]["disabledTools"], json!(["x"]));
        assert_eq!(v["mcpServers"]["keepme"]["command"], "node");
        let second = setup("devin", &devin_cwd, None, &data, &exe, "project", false).unwrap();
        assert!(!second.mcp_changed);
        assert!(first.mcp_changed);
        let devin_hooks = read_json(&devin_dir.join("hooks.v1.json"));
        assert!(devin_hooks["PreToolUse"].is_array());
    }

    #[test]
    fn unsupported_scopes_fail_without_partial_writes() {
        for client in ["kimi", "devin"] {
            for scope in if client == "kimi" {
                vec!["project", "local"]
            } else {
                vec!["user"]
            } {
                for print_only in [false, true] {
                    let tmp = tempfile::tempdir().unwrap();
                    let explicit_root = tmp.path().join("explicit-root");
                    let err = setup(
                        client,
                        tmp.path(),
                        Some(&explicit_root),
                        &tmp.path().join("data"),
                        &tmp.path().join("indexio.exe"),
                        scope,
                        print_only,
                    )
                    .unwrap_err();
                    assert!(err.to_string().contains(if client == "kimi" {
                        "user"
                    } else {
                        "project"
                    }));
                    assert!(!explicit_root.exists());
                    let before = BTreeMap::new();
                    assert_file_tree_unchanged(tmp.path(), &before);
                }
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        assert!(setup(
            "windsurf",
            tmp.path(),
            None,
            tmp.path(),
            tmp.path(),
            "user",
            false
        )
        .is_err());
        assert!(setup(
            "cursor",
            tmp.path(),
            None,
            tmp.path(),
            tmp.path(),
            "bogus",
            false
        )
        .is_err());
        assert!(!tmp.path().join(".cursor").exists());
    }

    #[test]
    fn print_only_never_writes_any_client() {
        for client in SETUP_CLIENTS {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            let seed_file = root.join(if *client == "kimi" {
                "mcp.json"
            } else if *client == "codex" {
                "config.toml"
            } else if *client == "antigravity" {
                "mcp_config.json"
            } else if *client == "gemini" {
                "settings.json"
            } else if *client == "copilot" {
                "mcp-config.json"
            } else if *client == "devin" {
                "mcp_config.local.json"
            } else {
                "mcp.json"
            });
            if *client == "codex" {
                std::fs::write(&seed_file, "model = \"gpt\"\n").unwrap();
            } else if *client == "devin" {
                std::fs::write(&seed_file, "{\"mcpServers\":{}}\n").unwrap();
            } else {
                std::fs::write(&seed_file, "{}").unwrap();
            }
            if *client == "kimi" {
                std::fs::write(root.join("config.toml"), "model = \"k2\"\n").unwrap();
            }
            let mut before_map = BTreeMap::new();
            collect_files(tmp.path(), &mut before_map);
            let scope = default_scope(client).unwrap();
            let report = setup_default(client, tmp.path(), Some(&root), scope, true).unwrap();
            assert!(report.print_only);
            assert!(!report.mcp_changed);
            assert!(report.notes.iter().any(|n| n.contains("print-only")));
            assert_file_tree_unchanged(tmp.path(), &before_map);
        }
    }

    #[test]
    fn invalid_configs_fail_preflight_without_partial_writes() {
        // Invalid MCP JSON leaves hook files untouched.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join(".cursor");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("mcp.json"), "{broken").unwrap();
            let err = setup_default("cursor", tmp.path(), None, "project", false).unwrap_err();
            assert!(err.to_string().contains("invalid JSON"));
            assert!(!root.join("hooks.json").exists());
            assert_eq!(
                std::fs::read_to_string(root.join("mcp.json")).unwrap(),
                "{broken"
            );
        }
        // Invalid hook JSON leaves MCP untouched even when MCP is in another file.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("mcp.json"), "{\"mcpServers\":{}}\n").unwrap();
            std::fs::write(root.join("hooks.json"), "[1,2]").unwrap();
            let err = setup_default("cursor", tmp.path(), Some(&root), "user", false).unwrap_err();
            assert!(err.to_string().contains("hooks.json"));
            assert_eq!(
                std::fs::read_to_string(root.join("mcp.json")).unwrap(),
                "{\"mcpServers\":{}}\n"
            );
        }
        // Gemini shares settings.json between hooks and MCP: bad hooks shape aborts cleanly.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            let original =
                r#"{"mcpServers":{"indexio":{"command":"old"}},"hooks":{"BeforeTool":"bad"}}"#;
            std::fs::write(root.join("settings.json"), original).unwrap();
            assert!(setup_default("gemini", tmp.path(), Some(&root), "user", false).is_err());
            assert_eq!(
                std::fs::read_to_string(root.join("settings.json")).unwrap(),
                original
            );
        }
        // Codex invalid TOML does not create hooks.json.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("config.toml"), "not = [valid").unwrap();
            assert!(setup_default("codex", tmp.path(), Some(&root), "user", false).is_err());
            assert!(!root.join("hooks.json").exists());
            assert_eq!(
                std::fs::read_to_string(root.join("config.toml")).unwrap(),
                "not = [valid"
            );
        }
        // Codex non-table mcp_servers is rejected.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("config.toml"), "mcp_servers = 5\n").unwrap();
            assert!(setup_default("codex", tmp.path(), Some(&root), "user", false).is_err());
            assert!(!root.join("hooks.json").exists());
        }
        // Kimi unterminated marker block and non-array hooks abort before MCP write.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("config.toml"),
                "# >>> indexio hooks >>>\n[[hooks]]\nevent = \"PreToolUse\"\n",
            )
            .unwrap();
            assert!(setup_default("kimi", tmp.path(), Some(&root), "user", false).is_err());
            assert!(!root.join("mcp.json").exists());

            std::fs::write(root.join("config.toml"), "[hooks]\nevent = \"x\"\n").unwrap();
            assert!(setup_default("kimi", tmp.path(), Some(&root), "user", false).is_err());
            assert!(!root.join("mcp.json").exists());
        }
        // Cursor unknown version or malformed hooks container is not overwritten.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            for bad in [
                r#"{"version":2,"hooks":{}}"#,
                r#"{"hooks":{"preToolUse":"nope"}}"#,
            ] {
                std::fs::write(root.join("hooks.json"), bad).unwrap();
                assert!(setup_default("cursor", tmp.path(), Some(&root), "user", false).is_err());
                assert_eq!(
                    std::fs::read_to_string(root.join("hooks.json")).unwrap(),
                    bad
                );
                assert!(!root.join("mcp.json").exists());
            }
        }
        // Copilot JSONC mcp-config.json errors without stripping comments or writing hooks.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join(".copilot");
            std::fs::create_dir_all(&root).unwrap();
            let jsonc = "{\n  // user comment\n  \"mcpServers\": {},\n}\n";
            std::fs::write(root.join("mcp-config.json"), jsonc).unwrap();
            let err = setup_default("copilot", tmp.path(), Some(&root), "user", false).unwrap_err();
            assert!(err.to_string().contains("JSONC"), "{err}");
            assert_eq!(
                std::fs::read_to_string(root.join("mcp-config.json")).unwrap(),
                jsonc
            );
            assert!(!root.join("hooks").exists());
        }
        // Copilot project bare-format collision refused without writes.
        {
            let tmp = tempfile::tempdir().unwrap();
            let original = r#"{"other-server":{"command":"node","args":["srv.js"]}}"#;
            std::fs::write(tmp.path().join(".mcp.json"), original).unwrap();
            assert!(setup_default("copilot", tmp.path(), None, "project", false).is_err());
            assert_eq!(
                std::fs::read_to_string(tmp.path().join(".mcp.json")).unwrap(),
                original
            );
            assert!(!tmp.path().join(".github").exists());
        }
    }

    #[test]
    fn disabled_and_malformed_entries_remain_fail_closed() {
        // JSON explicit disabled: command/args repaired, flags and env preserved, clear note.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("mcp_config.json"),
                r#"{"mcpServers":{"indexio":{"command":"old","args":[],"disabled":true,"env":{"K":"V"}}}}"#,
            )
            .unwrap();
            let report =
                setup_default("antigravity", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(report
                .notes
                .iter()
                .any(|n| n.contains("explicitly disabled")));
            let v = read_json(&root.join("mcp_config.json"));
            assert_eq!(v["mcpServers"]["indexio"]["disabled"], true);
            assert!(v["mcpServers"]["indexio"].get("enabled").is_none());
            assert_eq!(v["mcpServers"]["indexio"]["env"]["K"], "V");
            assert_indexio_json_entry(
                &v["mcpServers"]["indexio"],
                &fixture_paths(tmp.path()).0,
                &fixture_paths(tmp.path()).1,
            );

            // Second run leaves disabled state and bytes unchanged.
            let first_bytes = std::fs::read(root.join("mcp_config.json")).unwrap();
            setup_default("antigravity", tmp.path(), Some(&root), "user", false).unwrap();
            assert_eq!(
                std::fs::read(root.join("mcp_config.json")).unwrap(),
                first_bytes
            );
        }
        // Malformed flags and non-object entries left byte-identical.
        for bad_entry in [
            r#"{"command":"old","enabled":"yes"}"#,
            r#"{"command":"old","disabled":"false"}"#,
            r#"42"#,
            r#"null"#,
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            let original =
                format!(r#"{{"mcpServers":{{"indexio":{bad_entry},"keep":{{"command":"ok"}}}}}}"#);
            std::fs::write(root.join("mcp.json"), &original).unwrap();
            let report = setup_default("cursor", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(
                report.notes.iter().any(|n| n.contains("fail-closed")),
                "{:?}",
                report.notes
            );
            assert!(!report.mcp_changed);
            assert_eq!(
                std::fs::read_to_string(root.join("mcp.json")).unwrap(),
                original
            );
            // Hook itself is still installed, while MCP entry remains fail-closed.
            assert!(root.join("hooks.json").exists());
        }
        // Codex enabled = false stays false; non-boolean enabled stays untouched.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("config.toml"),
                "[mcp_servers.indexio]\ncommand = \"old\"\nargs = []\nenabled = false\n\n[features]\nhooks = false\n",
            )
            .unwrap();
            let report = setup_default("codex", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(report
                .notes
                .iter()
                .any(|n| n.contains("explicitly disabled")));
            assert!(report.notes.iter().any(|n| n.contains("hooks = false")));
            let text = std::fs::read_to_string(root.join("config.toml")).unwrap();
            let doc: toml::Value = toml::from_str(&text).unwrap();
            assert_eq!(
                doc["mcp_servers"]["indexio"]["enabled"].as_bool(),
                Some(false)
            );
            assert_eq!(doc["features"]["hooks"].as_bool(), Some(false));

            std::fs::write(
                root.join("config.toml"),
                "[mcp_servers.indexio]\ncommand = \"old\"\nenabled = \"nope\"\n",
            )
            .unwrap();
            let report = setup_default("codex", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(!report.mcp_changed);
            let doc: toml::Value =
                toml::from_str(&std::fs::read_to_string(root.join("config.toml")).unwrap())
                    .unwrap();
            assert_eq!(
                doc["mcp_servers"]["indexio"]["enabled"].as_str(),
                Some("nope")
            );
            assert_eq!(
                doc["mcp_servers"]["indexio"]["command"].as_str(),
                Some("old")
            );
        }
        // Antigravity disabled hook group and Gemini mcp.excluded stay disabled/excluded.
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("hooks.json"),
                r#"{"indexio":{"enabled":false},"other":{"PreToolUse":[{"hooks":[{"command":"keep"}]}]}}"#,
            )
            .unwrap();
            let report =
                setup_default("antigravity", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(report
                .notes
                .iter()
                .any(|n| n.contains("hook stays disabled")));
            let hooks = read_json(&root.join("hooks.json"));
            assert_eq!(hooks["indexio"]["enabled"], false);
            assert_eq!(
                hooks["other"]["PreToolUse"][0]["hooks"][0]["command"],
                "keep"
            );
        }
        {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("root");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("settings.json"),
                r#"{"mcp":{"excluded":["indexio"]},"mcpServers":{}}"#,
            )
            .unwrap();
            let report = setup_default("gemini", tmp.path(), Some(&root), "user", false).unwrap();
            assert!(report.notes.iter().any(|n| n.contains("mcp.excluded")));
            let v = read_json(&root.join("settings.json"));
            assert_eq!(v["mcp"]["excluded"], json!(["indexio"]));
        }
    }

    #[test]
    fn plugin_files_schema_layout_commands_and_template_sync() {
        let tmp = PathBuf::from("C:/abs-plugin-test");
        let exe = tmp.join("indexio.exe");
        let data = tmp.join("data");
        let files = antigravity_plugin_files(&exe, &data);
        let keys: Vec<&str> = files.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "hooks.json",
                "mcp_config.json",
                "plugin.json",
                "rules/AGENTS.md",
                "skills/indexio/SKILL.md"
            ]
        );

        for (path, content) in &files {
            assert!(!content.contains("${"), "{path} must not use variables");
            assert!(!content.contains("PLUGIN_ROOT"), "{path}");
        }

        let manifest: Value = serde_json::from_str(&files["plugin.json"]).unwrap();
        assert_eq!(
            manifest["$schema"],
            "https://antigravity.google/schemas/v1/plugin.json"
        );
        assert_eq!(manifest["name"], "indexio");
        let display = manifest["displayName"].as_str().unwrap();
        for restricted in ["Antigravity", "Gemini", "Claude", "Cursor"] {
            assert!(!display.starts_with(restricted));
        }
        assert!(!manifest["version"].as_str().unwrap().is_empty());
        assert!(manifest["description"].as_str().unwrap().len() >= 80);

        let mcp: Value = serde_json::from_str(&files["mcp_config.json"]).unwrap();
        assert_eq!(
            mcp["mcpServers"]["indexio"]["command"],
            exe.to_string_lossy().as_ref()
        );
        assert_eq!(
            mcp["mcpServers"]["indexio"]["args"],
            json!(["mcp", "--data-dir", data.to_string_lossy()])
        );
        assert!(mcp["mcpServers"]["indexio"].get("tools").is_none());

        let hooks: Value = serde_json::from_str(&files["hooks.json"]).unwrap();
        let group = &hooks["indexio"]["PreToolUse"][0];
        assert_eq!(group["matcher"], ANTIGRAVITY_HOOK_MATCHER);
        assert_eq!(group["hooks"][0]["timeout"], ANTIGRAVITY_HOOK_TIMEOUT_SECS);
        assert!(group["hooks"][0]["command"]
            .as_str()
            .unwrap()
            .contains("hook antigravity"));

        let skill = &files["skills/indexio/SKILL.md"];
        assert!(skill.starts_with("---\nname: indexio\n"));
        assert!(skill.contains("description:"));
        assert!(files["rules/AGENTS.md"].contains("indexio_indexio"));
        assert!(files["rules/AGENTS.md"].contains("ACP"));

        let portable = portable_antigravity_plugin_files();
        let portable_mcp: Value = serde_json::from_str(&portable["mcp_config.json"]).unwrap();
        assert_eq!(portable_mcp["mcpServers"]["indexio"]["command"], "indexio");
        assert_eq!(
            portable_mcp["mcpServers"]["indexio"]["args"],
            json!(["mcp"])
        );

        // Checked-in distribution template must match the generator byte-for-byte.
        let repo_template =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../integrations/antigravity");
        for (rel, content) in &portable {
            let disk = std::fs::read_to_string(repo_template.join(rel))
                .unwrap_or_else(|e| panic!("reading template {rel}: {e}"));
            assert_eq!(&disk, content, "template drift for {rel}");
        }
    }

    #[test]
    fn plugin_installer_preserves_unrelated_files_idempotent_and_print_only() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("bundle");
        std::fs::create_dir_all(dir.join("skills/other")).unwrap();
        std::fs::write(dir.join("README.md"), "custom readme").unwrap();
        std::fs::write(dir.join("skills/other/SKILL.md"), "other skill").unwrap();

        let (exe, data) = fixture_paths(tmp.path());
        let preview = install_antigravity_plugin(&dir, &exe, &data, true, true).unwrap();
        assert!(preview.print_only);
        assert!(!preview.validated);
        assert!(preview.written_files.is_empty());
        assert_eq!(preview.effective_server_name, "indexio_indexio");
        assert!(!dir.join("plugin.json").exists());
        assert_eq!(
            std::fs::read_to_string(dir.join("README.md")).unwrap(),
            "custom readme"
        );

        let first = install_antigravity_plugin(&dir, &exe, &data, false, false).unwrap();
        assert_eq!(first.written_files.len(), 5);
        assert_eq!(
            std::fs::read_to_string(dir.join("skills/other/SKILL.md")).unwrap(),
            "other skill"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("README.md")).unwrap(),
            "custom readme"
        );

        let second = install_antigravity_plugin(&dir, &exe, &data, false, false).unwrap();
        assert!(
            second.written_files.is_empty(),
            "second run must be a no-op"
        );

        // A directory occupying an owned file path fails before partial writes.
        let bad_dir = tmp.path().join("bad-bundle");
        std::fs::create_dir_all(bad_dir.join("skills/indexio/SKILL.md")).unwrap();
        let err = install_antigravity_plugin(&bad_dir, &exe, &data, false, false).unwrap_err();
        assert!(err.to_string().contains("directory"));
        assert!(!bad_dir.join("plugin.json").exists());
    }

    #[test]
    fn portable_template_validates_with_agy_when_available() {
        if Command::new("agy").arg("--version").output().is_err() {
            eprintln!("skipping agy validation: agy not on PATH");
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let report = install_portable_antigravity_plugin(tmp.path(), false, true).unwrap();
        assert!(report.validated);
    }

    fn collect_hook_commands(value: &Value, client: &str, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                for key in ["command", "bash", "powershell"] {
                    if let Some(s) = map.get(key).and_then(Value::as_str) {
                        if s.contains(&format!("hook {client}")) {
                            out.push(s.to_string());
                        }
                    }
                }
                for v in map.values() {
                    collect_hook_commands(v, client, out);
                }
            }
            Value::Array(items) => {
                for v in items {
                    collect_hook_commands(v, client, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn setup_propagates_explicit_data_dir_to_every_hook_in_plan() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("custom data & Bob's $dir");
        let exe = tmp.path().join("bin space & Bob's").join(if cfg!(windows) {
            "indexio.exe"
        } else {
            "indexio"
        });
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"binary").unwrap();
        let dd_fwd = data_dir.to_string_lossy().replace('\\', "/");

        for client in SETUP_CLIENTS {
            let root = tmp.path().join(format!("cfg-{client}"));
            let scope = default_scope(client).unwrap();
            let report = setup(
                client,
                tmp.path(),
                Some(&root),
                &data_dir,
                &exe,
                scope,
                false,
            )
            .unwrap();
            let text = std::fs::read_to_string(&report.hook_config_path).unwrap();
            let mut commands = Vec::new();
            if *client == "kimi" {
                let doc: toml::Value = toml::from_str(&text).unwrap();
                for h in doc["hooks"].as_array().unwrap() {
                    commands.push(h["command"].as_str().unwrap().to_string());
                }
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                collect_hook_commands(&v, client, &mut commands);
            }
            assert!(
                !commands.is_empty(),
                "{client} hook command missing in {text}"
            );
            for cmd in &commands {
                let norm = cmd
                    .replace("'\\''", "'")
                    .replace("''", "'")
                    .replace("\\$", "$");
                assert!(
                    norm.contains(&dd_fwd),
                    "{client} command missing data dir: {cmd}"
                );
                assert!(
                    cmd.contains("--data-dir"),
                    "{client} missing --data-dir: {cmd}"
                );
                assert!(
                    cmd.find("--data-dir").unwrap() < cmd.rfind(&format!("hook {client}")).unwrap(),
                    "{client} global flag must precede hook subcommand: {cmd}"
                );
            }
            if *client == "cursor" {
                let v: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(v["hooks"]["preToolUse"][0]["failClosed"], json!(false));
            }
        }
    }

    #[test]
    fn antigravity_local_plugin_hook_includes_data_dir_and_portable_default_stays() {
        let exe = PathBuf::from("C:/Tools & Space/indexio.exe");
        let data = PathBuf::from("C:/Data & Bob's $stash");
        let files = antigravity_plugin_files(&exe, &data);
        let hooks: Value = serde_json::from_str(&files["hooks.json"]).unwrap();
        let cmd = hooks["indexio"]["PreToolUse"][0]["hooks"][0]["command"]
            .as_str()
            .unwrap();
        assert_eq!(
            cmd,
            crate::hook::clients::antigravity::hook_command_with_data_dir(&exe, Some(&data))
        );
        assert!(cmd.contains("--data-dir") && cmd.ends_with(" hook antigravity"));

        let portable = portable_antigravity_plugin_files();
        let portable_hooks: Value = serde_json::from_str(&portable["hooks.json"]).unwrap();
        assert_eq!(
            portable_hooks["indexio"]["PreToolUse"][0]["hooks"][0]["command"],
            "indexio hook antigravity"
        );
    }
}
