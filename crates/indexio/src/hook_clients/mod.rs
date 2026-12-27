//! Thin wire-format adapters for coding clients. Every adapter delegates lookup
//! policy to `hook::router`; only JSON/TOML framing and installation differ.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::hook::router;

pub mod antigravity;
pub mod codex;
pub mod copilot;
pub mod cursor;
pub mod devin;
pub mod gemini;
pub mod kimi;
pub mod windsurf;

pub const CLIENTS: &[&str] = &[
    "kimi",
    "cursor",
    "codex",
    "antigravity",
    "gemini",
    "copilot",
    "devin",
    "windsurf",
];

pub fn run(which: &str, data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    match which {
        "kimi" => kimi::run(data_dir, exe),
        "cursor" => cursor::run(data_dir, exe),
        "codex" => codex::run(data_dir, exe),
        "antigravity" => antigravity::run(data_dir, exe),
        "gemini" => gemini::run(data_dir, exe),
        "copilot" => copilot::run(data_dir, exe),
        "devin" => devin::run(data_dir, exe),
        "windsurf" => windsurf::run(data_dir, exe),
        _ => anyhow::bail!("unknown hook client '{which}'"),
    }
}

pub fn install(
    which: &str,
    config_root: &Path,
    exe: &Path,
    print_only: bool,
) -> anyhow::Result<PathBuf> {
    match which {
        "kimi" => kimi::install(config_root, exe, print_only),
        "cursor" => cursor::install(config_root, exe, print_only),
        "codex" => codex::install(config_root, exe, print_only),
        "antigravity" => antigravity::install(config_root, exe, print_only),
        "gemini" => gemini::install(config_root, exe, print_only),
        "copilot" => copilot::install(config_root, exe, print_only),
        "devin" => devin::install(config_root, exe, print_only),
        "windsurf" => windsurf::install(config_root, exe, print_only),
        _ => anyhow::bail!("unknown hook client '{which}'"),
    }
}

fn home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

pub fn default_root(which: &str, cwd: &Path) -> Option<PathBuf> {
    let home = home();
    match which {
        "kimi" => home.map(|p| p.join(".kimi-code")),
        "claude" => std::env::var_os("CLAUDE_CONFIG_DIR")
            .map(PathBuf::from)
            .or_else(|| home.map(|p| p.join(".claude"))),
        "cursor" => home.map(|p| p.join(".cursor")),
        "codex" => std::env::var_os("CODEX_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|p| p.join(".codex"))),
        "antigravity" => home.map(|p| p.join(".gemini").join("config")),
        "gemini" => home.map(|p| p.join(".gemini")),
        "copilot" => std::env::var_os("COPILOT_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|p| p.join(".copilot"))),
        "devin" => Some(cwd.join(".devin")),
        "windsurf" => Some(cwd.join(".windsurf")),
        _ => None,
    }
}

pub fn config_path(which: &str, root: &Path) -> Option<PathBuf> {
    match which {
        "kimi" => Some(root.join("config.toml")),
        "claude" | "gemini" => Some(root.join("settings.json")),
        "cursor" | "codex" | "antigravity" | "windsurf" => Some(root.join("hooks.json")),
        "copilot" => Some(root.join("hooks").join("indexio.json")),
        "devin" => Some(root.join("hooks.v1.json")),
        _ => None,
    }
}

/// Static config and executable health. `runtime_verified` is always false:
/// client activation and trust remain client responsibilities (notably Codex
/// `/hooks` hash trust and Claude's external `claude mcp add` registration).
///
/// `mcp_registered` / `mcp_server_name` use the router's effective MCP lookup
/// for `std::env::current_dir()`. Non-Claude clients (including legacy
/// Windsurf) require MCP for `ready`: Windsurf cannot apply tool rewrites, so
/// its hook only acts when MCP-backed native Read redirection can deny to an
/// `indexio` MCP tool; real no-range Reads still run natively even when ready.
pub fn doctor(which: &str, root: &Path, exe: &Path, data_dir: &Path) -> Value {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let path = config_path(which, root);
    let mut notes = vec![
        "Static configuration and executable checks only; client runtime activation and hook execution were not verified"
            .to_string(),
    ];

    let mut config_exists = false;
    let mut config_valid = false;
    let mut rules_by_event: std::collections::BTreeMap<String, Vec<HookRule>> =
        std::collections::BTreeMap::new();

    if let Some(path) = &path {
        if let Ok(text) = std::fs::read_to_string(path) {
            config_exists = true;
            let (valid, rules) = parse_hook_config(which, &text);
            config_valid = valid;
            rules_by_event = rules;
        } else {
            notes.push(format!("hook config {} could not be read", path.display()));
        }
    }

    let (requirements, required_events) = requirements(which);
    let needles = own_needles(which);
    let mut missing_requirements = Vec::new();
    let mut missing_events = Vec::new();
    let mut core_lookup_present = true;
    let mut candidate_programs: Vec<String> = Vec::new();
    let mut explicit_data_dirs: Vec<String> = Vec::new();
    let default_dd = default_data_dir();
    let flagless_effective: PathBuf = std::env::var_os("INDEXIO_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(|v| PathBuf::from(expand_tilde_str(&v.to_string_lossy())))
        .unwrap_or_else(|| default_dd.clone());
    let mut effective_data_dirs: Vec<PathBuf> = Vec::new();

    for event in &required_events {
        let event_rules = rules_by_event.get(*event).map_or(&[][..], Vec::as_slice);
        let has_own = event_rules.iter().any(|rule| {
            rule.commands.iter().any(|cmd| {
                needles.iter().any(|needle| cmd.full.contains(needle))
                    && program_matches_exe(&cmd.program, exe)
            })
        });
        if !has_own {
            missing_events.push((*event).to_string());
        }
        for rule in event_rules {
            for cmd in &rule.commands {
                if needles.iter().any(|needle| cmd.full.contains(needle)) {
                    if !candidate_programs.contains(&cmd.program) {
                        candidate_programs.push(cmd.program.clone());
                    }
                    if program_matches_exe(&cmd.program, exe) {
                        if let Some(dd) = &cmd.data_dir {
                            let dd = expand_tilde_str(dd);
                            if !explicit_data_dirs.contains(&dd) {
                                explicit_data_dirs.push(dd);
                            }
                        }
                        let effective = cmd
                            .data_dir
                            .as_ref()
                            .map(|dd| PathBuf::from(expand_tilde_str(dd)))
                            .unwrap_or_else(|| flagless_effective.clone());
                        if !effective_data_dirs.contains(&effective) {
                            effective_data_dirs.push(effective);
                        }
                    }
                }
            }
        }
    }

    for req in &requirements {
        let event_rules = rules_by_event.get(req.event).map_or(&[][..], Vec::as_slice);
        let covered = event_rules.iter().any(|rule| {
            rule.commands.iter().any(|cmd| {
                cmd.full.contains(req.needle)
                    && program_matches_exe(&cmd.program, exe)
                    && req
                        .tool
                        .is_none_or(|tool| matcher_covers_tool(rule.matcher.as_deref(), tool))
            })
        });
        if !covered {
            let label = match req.tool {
                Some(tool) => format!("{}:{tool}", req.event),
                None => req.event.to_string(),
            };
            missing_requirements.push(label);
            if req.event == "PreToolUse" || which != "claude" {
                core_lookup_present = false;
            }
        }
    }

    let hook_command_present = missing_requirements.is_empty();
    let (missing_tools, missing_matchers) = summarize_missing_tools(&missing_requirements);

    let configured_program = candidate_programs
        .iter()
        .find(|program| program_matches_exe(program, exe))
        .or_else(|| candidate_programs.first())
        .cloned();
    let configured_executable_exists = !candidate_programs.is_empty()
        && candidate_programs
            .iter()
            .all(|program| resolve_program(program).is_some());

    let mut disabled_reasons: Vec<String> = Vec::new();
    if which == "copilot" {
        for settings_path in copilot_disable_check_paths(root, &cwd) {
            let disabled = std::fs::read_to_string(&settings_path)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .is_some_and(|v| v["disableAllHooks"] == true);
            if disabled {
                disabled_reasons.push(format!(
                    "disableAllHooks is true in {}",
                    settings_path.display()
                ));
            }
        }
    } else if which == "antigravity" {
        if config_path(which, root)
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .is_some_and(|v| v["indexio"]["enabled"] == false)
        {
            disabled_reasons.push(
                "indexio.enabled is false in Antigravity hooks.json (hook group disabled)"
                    .to_string(),
            );
        }
    } else if which == "codex" {
        for toml_path in codex_feature_config_paths(root, &cwd) {
            if let Ok(text) = std::fs::read_to_string(&toml_path) {
                if let Ok(value) = toml::from_str::<toml::Value>(&text) {
                    let features = value.get("features");
                    let flag_off = features.is_some_and(|f| {
                        f.get("hooks").and_then(toml::Value::as_bool) == Some(false)
                            || f.get("codex_hooks").and_then(toml::Value::as_bool) == Some(false)
                    });
                    if flag_off {
                        disabled_reasons.push(format!(
                            "[features] hooks = false in {} disables Codex hooks",
                            toml_path.display()
                        ));
                        break;
                    }
                }
            }
        }
    }
    let hooks_enabled = disabled_reasons.is_empty();
    let disabled_reason = if disabled_reasons.is_empty() {
        None
    } else {
        Some(disabled_reasons.join("; "))
    };
    if let Some(reason) = &disabled_reason {
        notes.push(format!("Hooks disabled: {reason}"));
    }

    let (trust_state, mcp_registered, mcp_server_name, mcp_required) = match router_client(which) {
        Some(router::Client::Claude) => {
            notes.push(
                    "Claude MCP registration is managed outside static hook settings (for example `claude mcp add`); not required or verified by hook doctor"
                        .to_string(),
                );
            let server = crate::hook::router::native_mcp_server_name(router::Client::Claude, &cwd);
            let trust = if hooks_enabled { "unknown" } else { "disabled" };
            if trust == "unknown" {
                notes.push(
                    "Claude workspace trust / permission state is client-side and was not verified"
                        .to_string(),
                );
            }
            (trust, Value::Null, json!(server), false)
        }
        Some(client_enum) => {
            let server = crate::hook::router::native_mcp_server_name(client_enum, &cwd);
            if server.is_none() {
                notes.push(if which == "windsurf" {
                        "Windsurf MCP server `indexio` is not enabled for this project/user; Windsurf cannot apply hook rewrites, so its hooks have no actionable effect without MCP".to_string()
                    } else {
                        format!("Indexio MCP server is not enabled in configuration visible to {which} from the current directory; native lookup routing fails open without it")
                    });
            } else if which == "windsurf" {
                notes.push(
                        "Legacy Windsurf hooks cannot rewrite calls; real no-range pre_read_code Reads run natively and only ranged/index-backed Read denials redirect to MCP tools".to_string(),
                    );
            }
            if which == "antigravity" {
                if let Some(name) = &server {
                    if name != "indexio" {
                        notes.push(format!(
                            "Indexio MCP is provided through Antigravity plugin server `{name}`"
                        ));
                    }
                }
                notes.push(
                        "Antigravity project `.agents` hooks and MCP servers require a trusted workspace (Restricted Mode blocks them); workspace trust was not verified".to_string(),
                    );
            }
            if which == "copilot" {
                notes.push(
                        "Copilot project MCP/hooks require folder trust, which is client-side and was not verified".to_string(),
                    );
            }
            let trust = if !hooks_enabled {
                "disabled"
            } else if which == "codex" {
                "unknown"
            } else {
                "not_required"
            };
            if which == "codex" && hooks_enabled {
                notes.push(
                        "Codex hook trust is hash-based and cannot be read statically; run `/hooks` in Codex to review and trust the hook, and trust the project `.codex` layer when using project scope"
                            .to_string(),
                    );
            }
            (trust, json!(server.is_some()), json!(server), true)
        }
        None => ("unknown", Value::Null, Value::Null, false),
    };

    let mcp_ok = !mcp_required || mcp_registered.as_bool() == Some(true);

    let repos = indexio_ingest::sources::registered_repo_names(data_dir).unwrap_or_default();
    let repo_list = super::repos(data_dir);
    let located = super::locate(&repo_list, &cwd);
    let project_registered = located.is_some();
    let project_repo = located.map(|(name, _)| name);
    if !project_registered {
        notes.push(format!(
            "current directory {} is not inside a registered indexio repository; registered_repos ({}) is a global count and may only contain unrelated repos (project repo coverage is not satisfied)",
            cwd.display(),
            repos.len()
        ));
    }

    let exe_exists = exe.is_file();
    if !configured_executable_exists && !candidate_programs.is_empty() {
        notes.push(format!(
            "configured hook executable ({}) does not exist on disk or resolve on PATH",
            candidate_programs.join(", ")
        ));
    }
    if !hook_command_present && config_exists && config_valid {
        notes.push(format!(
            "own hook commands with full required matcher/event coverage are missing: {}",
            missing_requirements.join(", ")
        ));
    }

    let hook_data_dir_explicit = !explicit_data_dirs.is_empty();
    let hook_data_dir_value = explicit_data_dirs.first().cloned();
    let hook_data_dir_matches = effective_data_dirs
        .iter()
        .all(|dd| data_dir_paths_equal(dd, data_dir));
    if !hook_data_dir_matches {
        if hook_data_dir_explicit {
            notes.push(format!(
                "hook commands resolve --data-dir {:?} which does not match doctor data_dir {} (effective hook data dirs: {}); hooks and MCP would use different data directories{}",
                explicit_data_dirs,
                data_dir.display(),
                effective_data_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                if which == "claude" {
                    " (informational for Claude; external setup is not gated on this)"
                } else {
                    " — reinstall hooks with the matching --data-dir"
                }
            ));
        } else {
            notes.push(format!(
                "hook commands have no --data-dir flag, so at runtime they use {} (INDEXIO_DATA_DIR or ~/.indexio), which differs from doctor data_dir {}; non-Claude hooks must pin --data-dir for a nondefault data dir — reinstall hooks with --data-dir",
                flagless_effective.display(),
                data_dir.display()
            ));
        }
    }
    let hook_data_dir_ok = which == "claude" || hook_data_dir_matches;

    let ready = config_exists
        && config_valid
        && hook_command_present
        && exe_exists
        && configured_executable_exists
        && project_registered
        && hooks_enabled
        && mcp_ok
        && hook_data_dir_ok;

    json!({
        "client": which,
        "config": path,
        "config_exists": config_exists,
        "config_valid": config_valid,
        "hook_command_present": hook_command_present,
        "core_hook_command_present": core_lookup_present,
        "required_events": required_events,
        "missing_events": missing_events,
        "missing_requirements": missing_requirements,
        "missing_tools": missing_tools,
        "missing_matchers": missing_matchers,
        "executable": exe,
        "executable_exists": exe_exists,
        "configured_executable": configured_program,
        "configured_executable_exists": configured_executable_exists,
        "hook_data_dir": hook_data_dir_value,
        "hook_data_dirs": explicit_data_dirs,
        "hook_data_dir_explicit": hook_data_dir_explicit,
        "hook_data_dir_matches": hook_data_dir_matches,
        "default_data_dir": default_dd,
        "hooks_enabled": hooks_enabled,
        "hooks_disabled_reason": disabled_reason,
        "trust_state": trust_state,
        "runtime_verified": false,
        "mcp_registered": mcp_registered,
        "mcp_server_name": mcp_server_name,
        "mcp_required": mcp_required,
        "activation_notes": notes,
        "data_dir": data_dir,
        "registered_repos": repos.len(),
        "project_registered": project_registered,
        "project_repo": project_repo,
        "ready": ready,
    })
}

struct CommandSpec {
    full: String,
    program: String,
    data_dir: Option<String>,
}

struct HookRule {
    matcher: Option<String>,
    commands: Vec<CommandSpec>,
}

struct Requirement {
    event: &'static str,
    tool: Option<&'static str>,
    needle: &'static str,
}

fn router_client(which: &str) -> Option<router::Client> {
    Some(match which {
        "claude" => router::Client::Claude,
        "kimi" => router::Client::Kimi,
        "cursor" => router::Client::Cursor,
        "codex" => router::Client::Codex,
        "antigravity" => router::Client::Antigravity,
        "gemini" => router::Client::Gemini,
        "copilot" => router::Client::Copilot,
        "devin" => router::Client::Devin,
        "windsurf" => router::Client::Windsurf,
        _ => return None,
    })
}

fn own_needles(which: &str) -> Vec<String> {
    if which == "claude" {
        [
            "hook bash",
            "hook powershell",
            "hook read",
            "hook native",
            "sessions --quiet",
            "hook session-start",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    } else {
        vec![format!("hook {which}")]
    }
}

fn requirements(which: &str) -> (Vec<Requirement>, Vec<&'static str>) {
    let mut reqs = Vec::new();
    let events: &[&'static str] = match which {
        "claude" => &["PreToolUse", "PreCompact", "SessionStart"],
        "kimi" | "codex" | "devin" => &["PreToolUse"],
        "cursor" | "copilot" => &["preToolUse"],
        "antigravity" => &["PreToolUse"],
        "gemini" => &["BeforeTool"],
        "windsurf" => &["pre_run_command", "pre_read_code"],
        _ => &[],
    };
    let (event, tools, needle): (&str, &[&str], &str) = match which {
        "kimi" => (
            "PreToolUse",
            &["Bash", "PowerShell", "Grep", "Glob", "Read"],
            "hook kimi",
        ),
        "cursor" => (
            "preToolUse",
            &["Shell", "PowerShell", "Bash", "Grep", "Read"],
            "hook cursor",
        ),
        "codex" => (
            "PreToolUse",
            &["Bash", "PowerShell", "Grep", "Glob", "Read"],
            "hook codex",
        ),
        "antigravity" => (
            "PreToolUse",
            &["run_command", "read_file", "view_file", "grep_search"],
            "hook antigravity",
        ),
        "gemini" => (
            "BeforeTool",
            &[
                "run_shell_command",
                "grep_search",
                "glob",
                "read_file",
                "read_many_files",
            ],
            "hook gemini",
        ),
        "copilot" => (
            "preToolUse",
            &["bash", "powershell", "grep", "glob"],
            "hook copilot",
        ),
        "devin" => (
            "PreToolUse",
            &["exec", "grep", "glob", "read"],
            "hook devin",
        ),
        _ => ("", &[], ""),
    };
    if which == "claude" {
        for (tool, needle) in [
            ("Bash", "hook bash"),
            ("PowerShell", "hook powershell"),
            ("Read", "hook read"),
            ("Grep", "hook native"),
            ("Glob", "hook native"),
        ] {
            reqs.push(Requirement {
                event: "PreToolUse",
                tool: Some(tool),
                needle,
            });
        }
        reqs.push(Requirement {
            event: "PreCompact",
            tool: None,
            needle: "sessions --quiet",
        });
        reqs.push(Requirement {
            event: "SessionStart",
            tool: None,
            needle: "hook session-start",
        });
    } else if which == "windsurf" {
        for event in events {
            reqs.push(Requirement {
                event,
                tool: None,
                needle: "hook windsurf",
            });
        }
    } else if !event.is_empty() {
        for &tool in tools {
            reqs.push(Requirement {
                event,
                tool: Some(tool),
                needle,
            });
        }
    }
    (reqs, events.to_vec())
}

fn summarize_missing_tools(missing: &[String]) -> (Vec<String>, Vec<String>) {
    let mut tools = Vec::new();
    let mut matchers = Vec::new();
    for item in missing {
        if let Some((_event, tool)) = item.split_once(':') {
            if !tools.iter().any(|t| t == tool) {
                tools.push(tool.to_string());
            }
            matchers.push(item.clone());
        }
    }
    (tools, matchers)
}

fn event_pointer(which: &str, event: &str) -> Option<&'static str> {
    match (which, event) {
        ("claude", "PreToolUse") => Some("/hooks/PreToolUse"),
        ("claude", "PreCompact") => Some("/hooks/PreCompact"),
        ("claude", "SessionStart") => Some("/hooks/SessionStart"),
        ("cursor", "preToolUse") | ("copilot", "preToolUse") => Some("/hooks/preToolUse"),
        ("codex", "PreToolUse") => Some("/hooks/PreToolUse"),
        ("antigravity", "PreToolUse") => Some("/indexio/PreToolUse"),
        ("gemini", "BeforeTool") => Some("/hooks/BeforeTool"),
        ("devin", "PreToolUse") => Some("/PreToolUse"),
        ("windsurf", "pre_run_command") => Some("/hooks/pre_run_command"),
        ("windsurf", "pre_read_code") => Some("/hooks/pre_read_code"),
        _ => None,
    }
}

fn json_command_specs(value: &Value) -> Vec<CommandSpec> {
    let mut out = Vec::new();
    if let Some(map) = value.as_object() {
        for key in ["command", "bash", "powershell"] {
            if let Some(command) = map.get(key).and_then(Value::as_str) {
                if let Some(spec) = command_spec_from_str(command) {
                    out.push(spec);
                }
            }
        }
        if let Some(exec) = map.get("exec").and_then(Value::as_str) {
            let arg_list = map
                .get("args")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect::<Vec<_>>();
            out.push(CommandSpec {
                full: format!("{exec} {}", arg_list.join(" ")),
                program: exec.to_string(),
                data_dir: extract_data_dir_arg(&arg_list),
            });
        }
    }
    out
}

fn command_spec_from_str(command: &str) -> Option<CommandSpec> {
    let words = split_command_words(command);
    let program = if words.first().map(String::as_str) == Some("&") {
        words.get(1).cloned()
    } else {
        words.first().cloned()
    }?;
    let data_dir = extract_data_dir_arg(&words);
    Some(CommandSpec {
        full: command.to_string(),
        program,
        data_dir,
    })
}

fn parse_hook_config(
    which: &str,
    text: &str,
) -> (bool, std::collections::BTreeMap<String, Vec<HookRule>>) {
    let mut rules: std::collections::BTreeMap<String, Vec<HookRule>> =
        std::collections::BTreeMap::new();
    if which == "kimi" {
        let Ok(config) = toml::from_str::<toml::Value>(text) else {
            return (false, rules);
        };
        if !kimi_config_valid(&config) {
            return (false, rules);
        }
        if let Some(hooks) = config.get("hooks").and_then(toml::Value::as_array) {
            for hook in hooks {
                let Some(event) = hook.get("event").and_then(toml::Value::as_str) else {
                    continue;
                };
                let Some(command) = hook.get("command").and_then(toml::Value::as_str) else {
                    continue;
                };
                let Some(spec) = command_spec_from_str(command) else {
                    continue;
                };
                rules.entry(event.to_string()).or_default().push(HookRule {
                    matcher: hook
                        .get("matcher")
                        .and_then(toml::Value::as_str)
                        .map(str::to_string),
                    commands: vec![spec],
                });
            }
        }
        return (true, rules);
    }

    let Ok(config) = serde_json::from_str::<Value>(text) else {
        return (false, rules);
    };
    if !config.is_object() {
        return (false, rules);
    }
    if matches!(which, "cursor" | "copilot") && config["version"] != json!(1) {
        return (false, rules);
    }
    for key in ["hooks", "indexio"] {
        if let Some(value) = config.get(key) {
            if !value.is_object() {
                return (false, rules);
            }
        }
    }
    let (_, event_names) = requirements(which);
    for event in event_names {
        let Some(pointer) = event_pointer(which, event) else {
            continue;
        };
        if let Some(node) = config.pointer(pointer) {
            if !node.is_array() {
                return (false, rules);
            }
        }
        let Some(items) = config.pointer(pointer).and_then(Value::as_array) else {
            continue;
        };
        for item in items {
            if let Some(handlers) = item.get("hooks").and_then(Value::as_array) {
                let matcher = item
                    .get("matcher")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                for handler in handlers {
                    let commands = json_command_specs(handler);
                    if !commands.is_empty() {
                        rules.entry(event.to_string()).or_default().push(HookRule {
                            matcher: matcher.clone(),
                            commands,
                        });
                    }
                }
            } else {
                let commands = json_command_specs(item);
                if !commands.is_empty() {
                    rules.entry(event.to_string()).or_default().push(HookRule {
                        matcher: item
                            .get("matcher")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        commands,
                    });
                }
            }
        }
    }
    (true, rules)
}

/// Kimi's `[[hooks]]` parser accepts only `event`, `matcher`, `command` and
/// `timeout` (integer 1..=600) and rejects extra fields outright.
fn kimi_config_valid(config: &toml::Value) -> bool {
    let Some(table) = config.as_table() else {
        return false;
    };
    let Some(hooks_value) = table.get("hooks") else {
        return true;
    };
    let Some(hooks) = hooks_value.as_array() else {
        return false;
    };
    hooks.iter().all(|hook| {
        let Some(entry) = hook.as_table() else {
            return false;
        };
        if entry
            .keys()
            .any(|key| !matches!(key.as_str(), "event" | "matcher" | "command" | "timeout"))
        {
            return false;
        }
        if entry
            .get("event")
            .and_then(toml::Value::as_str)
            .is_none_or(str::is_empty)
        {
            return false;
        }
        if entry.get("command").and_then(toml::Value::as_str).is_none() {
            return false;
        }
        if entry.get("matcher").is_some_and(|m| m.as_str().is_none()) {
            return false;
        }
        if let Some(timeout) = entry.get("timeout") {
            if !timeout.as_integer().is_some_and(|t| (1..=600).contains(&t)) {
                return false;
            }
        }
        true
    })
}

fn codex_feature_config_paths(root: &Path, cwd: &Path) -> Vec<PathBuf> {
    let mut paths = vec![root.join("config.toml")];
    if let Some(user_root) = default_root("codex", cwd) {
        let user_config = user_root.join("config.toml");
        if user_config != paths[0] {
            paths.push(user_config);
        }
    }
    paths
}

fn matcher_covers_tool(matcher: Option<&str>, tool: &str) -> bool {
    let Some(m) = matcher.map(str::trim).filter(|m| !m.is_empty()) else {
        return true;
    };
    if m == "*" || m == ".*" {
        return true;
    }
    regex::Regex::new(&format!("^(?:{m})$"))
        .map(|re| re.is_match(tool))
        .unwrap_or(false)
}

/// Extract the invoked executable token from a PowerShell, POSIX or cmd-style
/// hook command string without executing anything. Handles a leading `&` call
/// operator, double quotes, single quotes (PowerShell `''` and POSIX `'\''`),
/// and unquoted paths.
fn parse_command_program(command: &str) -> Option<String> {
    command_spec_from_str(command).map(|spec| spec.program)
}

/// Tokenize a hook command into shell-like words for PowerShell, POSIX sh and
/// cmd-style quoting without executing anything. Supports a leading `&` call
/// operator, `'...'` (including PowerShell `''` and POSIX `'\''` escapes) and
/// `"..."` (including `\"`). Stops at an unquoted `;` or `|`.
fn split_command_words(command: &str) -> Vec<String> {
    const POSIX_QUOTE: char = '\u{1}';
    let pre = command.trim().replace("'\\''", &POSIX_QUOTE.to_string());
    let mut s = pre.as_str();
    if let Some(rest) = s.strip_prefix('&') {
        if rest.starts_with(|c: char| c.is_whitespace() || c == '\'' || c == '"') {
            s = rest.trim_start();
        } else {
            s = rest;
        }
    }
    let chars: Vec<char> = s.chars().collect();
    let mut words = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() || matches!(chars[i], ';' | '|' | '#') {
            break;
        }
        let mut word = String::new();
        while i < chars.len() {
            match chars[i] {
                c if c.is_whitespace() => break,
                ';' | '|' => {
                    i = chars.len();
                    break;
                }
                '\'' => {
                    i += 1;
                    while i < chars.len() {
                        if chars[i] == '\'' {
                            if chars.get(i + 1) == Some(&'\'') {
                                word.push('\'');
                                i += 2;
                                continue;
                            }
                            i += 1;
                            break;
                        }
                        word.push(chars[i]);
                        i += 1;
                    }
                }
                '"' => {
                    i += 1;
                    while i < chars.len() {
                        if chars[i] == '\\' {
                            if let Some(&next) = chars.get(i + 1) {
                                if matches!(next, '"' | '\\' | '$' | '`') {
                                    word.push(next);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                        if chars[i] == '"' {
                            i += 1;
                            break;
                        }
                        word.push(chars[i]);
                        i += 1;
                    }
                }
                '\\' => {
                    if let Some(&next) = chars.get(i + 1) {
                        if next.is_whitespace() || matches!(next, '\'' | '"' | '\\') {
                            word.push(next);
                            i += 2;
                        } else {
                            word.push('\\');
                            i += 1;
                        }
                    } else {
                        word.push('\\');
                        i += 1;
                    }
                }
                c => {
                    word.push(c);
                    i += 1;
                }
            }
            if i >= chars.len() || chars[i].is_whitespace() || matches!(chars[i], ';' | '|') {
                break;
            }
        }
        let cleaned = word.replace(POSIX_QUOTE, "'");
        if !cleaned.is_empty() {
            words.push(cleaned);
        }
    }
    words
}

fn extract_data_dir_arg(words: &[String]) -> Option<String> {
    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        if word == "--data-dir" {
            if let Some(val) = iter.next() {
                return Some(val.clone());
            }
            return None;
        }
        if let Some(rest) = word.strip_prefix("--data-dir=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn default_data_dir() -> PathBuf {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(std::env::var_os)
        .find(|h| !h.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".indexio")
}

fn expand_tilde_str(s: &str) -> String {
    let expanded = if s == "~" {
        home().map(|h| h.to_string_lossy().into_owned())
    } else if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        home().map(|h| h.join(rest).to_string_lossy().into_owned())
    } else {
        None
    };
    expanded.unwrap_or_else(|| s.to_string())
}

fn data_dir_paths_equal(a: &Path, b: &Path) -> bool {
    let canonical_a = std::fs::canonicalize(a).ok();
    let canonical_b = std::fs::canonicalize(b).ok();
    if let (Some(ca), Some(cb)) = (&canonical_a, &canonical_b) {
        if normalize_path_string(ca) == normalize_path_string(cb) {
            return true;
        }
    }
    normalize_path_string(&clean_path(a)) == normalize_path_string(&clean_path(b))
}

fn clean_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn copilot_disable_check_paths(root: &Path, cwd: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(hook_file) = config_path("copilot", root) {
        paths.push(hook_file);
    }
    if let Some(user_root) = default_root("copilot", cwd) {
        paths.push(user_root.join("settings.json"));
    }
    for ancestor in cwd.ancestors().take(16) {
        paths.push(ancestor.join(".github/copilot/settings.json"));
        paths.push(ancestor.join(".github/copilot/settings.local.json"));
    }
    let mut deduped: Vec<PathBuf> = Vec::new();
    for p in paths {
        if !deduped.contains(&p) {
            deduped.push(p);
        }
    }
    deduped
}

fn normalize_path_string(p: &Path) -> String {
    let raw = p.to_string_lossy();
    let s = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!("//{unc}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw.into_owned()
    };
    let s = s.replace('\\', "/");
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

fn program_matches_exe(program: &str, exe: &Path) -> bool {
    let normalized_program = program.replace('\\', "/");
    let is_path = normalized_program.contains('/')
        || normalized_program.contains(':')
        || program.starts_with('.');
    if !is_path {
        return resolve_program(program).is_some_and(|resolved| {
            normalize_path_string(&resolved) == normalize_path_string(exe)
                || std::fs::canonicalize(&resolved)
                    .ok()
                    .zip(std::fs::canonicalize(exe).ok())
                    .is_some_and(|(a, b)| a == b)
        });
    }
    let p = Path::new(program);
    if normalize_path_string(p) == normalize_path_string(exe) {
        return true;
    }
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(p), std::fs::canonicalize(exe)) {
        return a == b || normalize_path_string(&a) == normalize_path_string(&b);
    }
    false
}

fn resolve_program(program: &str) -> Option<PathBuf> {
    let is_path = program.contains('/')
        || program.contains('\\')
        || program.contains(':')
        || program.starts_with('.');
    if is_path {
        let p = PathBuf::from(program);
        return p.is_file().then_some(p);
    }
    let path_var = std::env::var_os("PATH")?;
    let mut names = vec![PathBuf::from(program)];
    let has_ext = Path::new(program).extension().is_some();
    if cfg!(windows) && !has_ext {
        let exts = std::env::var_os("PATHEXT")
            .map(|v| v.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".COM;.EXE;.BAT;.CMD".to_string());
        for ext in exts.split(';').filter(|e| !e.is_empty()) {
            names.push(PathBuf::from(format!("{program}{ext}")));
        }
    }
    for dir in std::env::split_paths(&path_var) {
        for name in &names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_adapter_has_a_default_and_config_path() {
        let cwd = Path::new("C:/work/repo");
        for client in CLIENTS {
            let root = default_root(client, cwd).expect(client);
            assert!(config_path(client, &root).is_some(), "{client}");
        }
    }

    #[test]
    fn doctor_distinguishes_missing_and_invalid_configs() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = doctor(
            "cursor",
            tmp.path(),
            Path::new("missing-indexio"),
            tmp.path(),
        );
        assert_eq!(missing["config_exists"], false);
        assert_eq!(missing["ready"], false);
    }

    #[test]
    fn doctor_rejects_bad_schema_and_a_stale_binary_path() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("indexio.exe");
        std::fs::write(&exe, b"binary").unwrap();
        let path = tmp.path().join("hooks.json");
        std::fs::write(
            &path,
            serde_json::to_string(&json!({
                "version": 2,
                "hooks": {"preToolUse": [{"command": format!("{} hook cursor", exe.display())}]}
            }))
            .unwrap(),
        )
        .unwrap();
        let report = doctor("cursor", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], false);

        std::fs::write(
            &path,
            serde_json::to_string(&json!({
                "version": 1,
                "hooks": {"preToolUse": [{"command": "/old/deleted/indexio hook cursor"}]}
            }))
            .unwrap(),
        )
        .unwrap();
        let report = doctor("cursor", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], false);

        std::fs::write(tmp.path().join("config.toml"), "# [[hooks]]\nnot = [valid").unwrap();
        let report = doctor("kimi", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], false);
    }

    #[test]
    fn doctor_scopes_commands_to_the_tool_event_and_unescapes_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("Bob's Tools/indexio.exe");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"binary").unwrap();
        let forward = exe.to_string_lossy().replace('\\', "/");
        let quoted = forward.replace('\'', "''");
        let path = tmp.path().join("hooks.json");
        std::fs::write(
            &path,
            serde_json::to_string(&json!({
                "version": 1,
                "hooks": {
                    "preToolUse": [{"command": "./unrelated.sh"}],
                    "SessionStart": [{"command": format!("{forward} hook cursor")}]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let report = doctor("cursor", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], false);

        std::fs::write(
            &path,
            serde_json::to_string(&json!({
                "version": 1,
                "hooks": {"preToolUse": [{"command": format!("& '{quoted}' hook cursor")}]}
            }))
            .unwrap(),
        )
        .unwrap();
        let report = doctor("cursor", tmp.path(), &exe, tmp.path());
        assert_eq!(report["hook_command_present"], true);

        std::fs::write(tmp.path().join("config.toml"), format!(
            "[[hooks]]\nevent = \"PreToolUse\"\ncommand = \"./other\"\n\n[[hooks]]\nevent = \"SessionStart\"\ncommand = \"{forward} hook kimi\"\n"
        )).unwrap();
        let report = doctor("kimi", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], false);
    }

    #[test]
    fn command_program_parsing_handles_shell_quoting() {
        assert_eq!(
            parse_command_program("& 'C:/Bob''s Tools/indexio.exe' hook cursor").as_deref(),
            Some("C:/Bob's Tools/indexio.exe")
        );
        assert_eq!(
            parse_command_program("'/home/bob'\\''s/indexio' hook kimi").as_deref(),
            Some("/home/bob's/indexio")
        );
        assert_eq!(
            parse_command_program("\"C:/Program Files/indexio.exe\" hook codex").as_deref(),
            Some("C:/Program Files/indexio.exe")
        );
        assert_eq!(
            parse_command_program("/usr/local/bin/indexio hook devin").as_deref(),
            Some("/usr/local/bin/indexio")
        );
        assert_eq!(
            parse_command_program("indexio hook windsurf").as_deref(),
            Some("indexio")
        );
    }

    #[test]
    fn command_data_dir_extraction_handles_quoting_forms() {
        for (cmd, want_program, want_dd) in [
            (
                "& 'C:/Bob''s/indexio.exe' --data-dir 'C:/My Data/dd' hook cursor",
                "C:/Bob's/indexio.exe",
                "C:/My Data/dd",
            ),
            (
                "\"C:/Program Files/indexio.exe\" --data-dir \"D:/Data Dir\" hook kimi",
                "C:/Program Files/indexio.exe",
                "D:/Data Dir",
            ),
            (
                "/usr/local/bin/indexio --data-dir '/tmp/data dir' hook codex",
                "/usr/local/bin/indexio",
                "/tmp/data dir",
            ),
            (
                "'/tmp/indexio' --data-dir=/tmp/eq hook devin",
                "/tmp/indexio",
                "/tmp/eq",
            ),
        ] {
            let spec = command_spec_from_str(cmd).unwrap();
            assert_eq!(spec.program, want_program, "{cmd}");
            assert_eq!(spec.data_dir.as_deref(), Some(want_dd), "{cmd}");
        }
        let flagless = command_spec_from_str("/usr/bin/indexio hook cursor").unwrap();
        assert_eq!(flagless.data_dir, None);

        let exec_spec = json_command_specs(&json!({
            "exec": "C:/Tools/indexio.exe",
            "args": ["--data-dir", "C:/DD With Space", "hook", "copilot"]
        }));
        assert_eq!(exec_spec.len(), 1);
        assert_eq!(exec_spec[0].data_dir.as_deref(), Some("C:/DD With Space"));
    }

    #[test]
    fn data_dir_paths_normalize_case_slashes_and_dot_segments() {
        if cfg!(windows) {
            assert!(data_dir_paths_equal(
                Path::new("C:\\Data Dir\\sub\\..\\"),
                Path::new("c:/data dir/.")
            ));
        }
        assert!(!data_dir_paths_equal(
            Path::new("C:/data-one"),
            Path::new("C:/data-two")
        ));
    }

    #[test]
    fn copilot_disable_paths_include_documented_settings_only() {
        let root = Path::new("C:/work/proj/.github");
        let cwd = Path::new("C:/work/proj/sub/dir");
        let paths = copilot_disable_check_paths(root, cwd);
        assert!(paths.contains(&root.join("hooks/indexio.json")));
        assert!(paths.contains(&cwd.join(".github/copilot/settings.json")));
        assert!(paths.contains(&cwd.join(".github/copilot/settings.local.json")));
        assert!(paths
            .iter()
            .any(|p| p == Path::new("C:/work/proj/.github/copilot/settings.json")));
        assert!(!paths.contains(&root.join("settings.json")));
        assert!(!paths
            .iter()
            .any(|p| p == Path::new("C:/work/proj/.github/settings.json")));
    }

    #[test]
    fn matcher_coverage_checks_every_required_tool() {
        assert!(matcher_covers_tool(None, "Bash"));
        assert!(matcher_covers_tool(Some("Bash|Grep"), "Grep"));
        assert!(!matcher_covers_tool(Some("Bash|Grep"), "Glob"));
        assert!(!matcher_covers_tool(Some("BashExtra"), "Bash"));
        assert!(!matcher_covers_tool(Some("[invalid"), "Bash"));
    }

    #[test]
    fn kimi_rejects_unknown_hook_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("indexio.exe");
        std::fs::write(&exe, b"binary").unwrap();
        let forward = exe.to_string_lossy().replace('\\', "/");
        std::fs::write(
            tmp.path().join("config.toml"),
            format!(
                "[[hooks]]\nevent = \"PreToolUse\"\nmatcher = \"Bash\"\ncommand = \"{forward} hook kimi\"\nenabled = true\n"
            ),
        )
        .unwrap();
        let report = doctor("kimi", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], false);
        assert_eq!(report["ready"], false);

        std::fs::write(
            tmp.path().join("config.toml"),
            format!(
                "[[hooks]]\nevent = \"PreToolUse\"\nmatcher = \"Bash|PowerShell|Grep|Glob|Read\"\ncommand = \"{forward} hook kimi\"\ntimeout = 10\n"
            ),
        )
        .unwrap();
        let report = doctor("kimi", tmp.path(), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], true);
    }

    #[test]
    fn windsurf_requires_both_hook_events() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("indexio.exe");
        std::fs::write(&exe, b"binary").unwrap();
        let forward = exe.to_string_lossy().replace('\\', "/");
        std::fs::write(
            tmp.path().join("hooks.json"),
            json!({"hooks": {"pre_run_command": [{"command": format!("{forward} hook windsurf")}]}})
                .to_string(),
        )
        .unwrap();
        let report = doctor("windsurf", tmp.path(), &exe, tmp.path());
        assert_eq!(report["hook_command_present"], false);
        assert_eq!(report["missing_events"], json!(["pre_read_code"]));
        assert_eq!(report["mcp_required"], true);
        assert_eq!(report["ready"], false);
    }

    #[test]
    fn disable_flags_set_hooks_enabled_false_and_ready_false() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("indexio.exe");
        std::fs::write(&exe, b"binary").unwrap();
        let forward = exe.to_string_lossy().replace('\\', "/");

        std::fs::create_dir_all(tmp.path().join("copilot/hooks")).unwrap();
        std::fs::write(
            tmp.path().join("copilot/hooks/indexio.json"),
            json!({
                "version": 1,
                "disableAllHooks": true,
                "hooks": {"preToolUse": [{"matcher": "bash|powershell|grep|glob", "bash": format!("{forward} hook copilot"), "powershell": format!("& '{forward}' hook copilot")}]}
            })
            .to_string(),
        )
        .unwrap();
        let report = doctor("copilot", &tmp.path().join("copilot"), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], true);
        assert_eq!(report["hooks_enabled"], false);
        assert_eq!(report["trust_state"], "disabled");
        assert_eq!(report["runtime_verified"], false);
        assert_eq!(report["ready"], false);

        std::fs::write(
            tmp.path().join("hooks.json"),
            json!({
                "indexio": {
                    "enabled": false,
                    "PreToolUse": [{"matcher": "run_command|read_file|view_file|grep_search", "hooks": [{"command": format!("{forward} hook antigravity")}]}]
                }
            })
            .to_string(),
        )
        .unwrap();
        let report = doctor("antigravity", tmp.path(), &exe, tmp.path());
        assert_eq!(report["hooks_enabled"], false);
        assert_eq!(report["trust_state"], "disabled");
        assert_eq!(report["ready"], false);

        std::fs::create_dir_all(tmp.path().join("codex")).unwrap();
        std::fs::write(
            tmp.path().join("codex/hooks.json"),
            json!({"hooks": {"PreToolUse": [{"matcher": "Bash|PowerShell|Grep|Glob|Read", "hooks": [{"command": format!("{forward} hook codex")}]}]}}).to_string(),
        )
        .unwrap();
        std::fs::write(
            tmp.path().join("codex/config.toml"),
            "[features]\nhooks = false\n",
        )
        .unwrap();
        let report = doctor("codex", &tmp.path().join("codex"), &exe, tmp.path());
        assert_eq!(report["config_valid"], true);
        assert_eq!(report["hook_command_present"], true);
        assert_eq!(report["hooks_enabled"], false);
        assert_eq!(report["trust_state"], "disabled");
        assert_eq!(report["ready"], false);
    }

    #[test]
    fn configured_missing_executable_is_reported_even_if_current_exe_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let current = tmp.path().join("current-indexio.exe");
        std::fs::write(&current, b"binary").unwrap();
        let missing = tmp.path().join("missing-dir/indexio.exe");
        std::fs::write(
            tmp.path().join("hooks.json"),
            json!({"version": 1, "hooks": {"preToolUse": [{"matcher": "Shell|PowerShell|Bash|Grep|Read", "command": format!("\"{}\" hook cursor", missing.to_string_lossy().replace('\\', "/"))}]}}).to_string(),
        )
        .unwrap();
        let report = doctor("cursor", tmp.path(), &current, tmp.path());
        assert_eq!(report["executable_exists"], true);
        assert_eq!(report["configured_executable_exists"], false);
        assert_eq!(report["hook_command_present"], false);
        assert_eq!(report["ready"], false);
    }

    #[test]
    fn claude_distinguishes_core_lookup_from_session_hooks_and_narrow_matchers() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("indexio.exe");
        std::fs::write(&exe, b"binary").unwrap();
        let forward = exe.to_string_lossy().replace('\\', "/");
        std::fs::write(
            tmp.path().join("settings.json"),
            json!({"hooks": {
                "PreToolUse": [
                    {"matcher": "Bash", "hooks": [{"command": format!("{forward} hook bash")}]},
                    {"matcher": "Read", "hooks": [{"command": format!("{forward} hook read")}]},
                    {"matcher": "Grep|Glob", "hooks": [{"command": format!("{forward} hook native")}]}
                ]
            }}).to_string(),
        )
        .unwrap();
        let report = doctor("claude", tmp.path(), &exe, tmp.path());
        assert_eq!(report["hook_command_present"], false);
        assert_eq!(report["core_hook_command_present"], false);
        assert_eq!(report["mcp_required"], false);
        assert_eq!(report["mcp_registered"], Value::Null);

        std::fs::write(
            tmp.path().join("settings.json"),
            json!({"hooks": {
                "PreToolUse": [
                    {"matcher": "Bash", "hooks": [{"command": format!("{forward} hook bash")}]},
                    {"matcher": "PowerShell", "hooks": [{"command": format!("{forward} hook powershell")}]},
                    {"matcher": "Read", "hooks": [{"command": format!("{forward} hook read")}]},
                    {"matcher": "Grep|Glob", "hooks": [{"command": format!("{forward} hook native")}]}
                ],
                "SessionStart": [{"hooks": [{"command": format!("{forward} hook session-start")}]}]
            }}).to_string(),
        )
        .unwrap();
        let report = doctor("claude", tmp.path(), &exe, tmp.path());
        assert_eq!(report["core_hook_command_present"], true);
        assert_eq!(report["hook_command_present"], false);
        assert_eq!(report["missing_requirements"], json!(["PreCompact"]));

        std::fs::write(
            tmp.path().join("settings.json"),
            json!({"hooks": {
                "PreToolUse": [
                    {"matcher": "Bash|PowerShell", "hooks": [{"command": format!("{forward} hook bash")}]},
                    {"matcher": "PowerShell", "hooks": [{"command": format!("{forward} hook powershell")}]},
                    {"matcher": "Read", "hooks": [{"command": format!("{forward} hook read")}]},
                    {"matcher": "Grep", "hooks": [{"command": format!("{forward} hook native")}]}
                ],
                "PreCompact": [{"hooks": [{"command": format!("{forward} sessions --quiet")}]}],
                "SessionStart": [{"hooks": [{"command": format!("{forward} hook session-start")}]}]
            }}).to_string(),
        )
        .unwrap();
        let report = doctor("claude", tmp.path(), &exe, tmp.path());
        assert_eq!(report["hook_command_present"], false);
        assert_eq!(report["missing_tools"], json!(["Glob"]));
    }
}
