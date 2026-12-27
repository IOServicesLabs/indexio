//! Legacy Windsurf Cascade hook adapter (`<exe> hook windsurf`).
//!
//! Official Windsurf hooks (`.windsurf/hooks.json`, events `pre_run_command` and
//! `pre_read_code`) document blocking only: exit code 2 with stderr shown to the
//! agent, exit code 0 to continue. They do not document a response field for
//! rewriting a command's arguments, so `Decision::Rewrite` exits 0 with no
//! output rather than pretending a rewrite took effect.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root, hook_command,
    is_indexio_hook_command, within_budget,
};

const EVENTS: [&str; 2] = ["pre_run_command", "pre_read_code"];

struct NoNative;

impl NativeSearchRouter for NoNative {
    fn route(&mut self, _request: &Request<'_>) -> Option<Decision> {
        None
    }
}

fn concise_reason(reason: &str) -> String {
    let collapsed = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    let text = if collapsed.is_empty() {
        "blocked by indexio".to_string()
    } else {
        collapsed
    };
    if text.chars().count() > 300 {
        format!("{}...", text.chars().take(297).collect::<String>())
    } else {
        text
    }
}

/// Pure mapping from a routing decision to `(exit_code, stderr_message)`.
/// Only `Deny` blocks (exit 2); `Allow` and unrepresentable `Rewrite` exit 0.
fn decision_exit(decision: &Decision) -> (i32, Option<String>) {
    match decision {
        Decision::Allow | Decision::Rewrite(_) => (0, None),
        Decision::Deny(reason) => (2, Some(concise_reason(reason))),
    }
}

fn normalize_request(value: &Value) -> Option<(String, Value, PathBuf)> {
    let obj = value.as_object()?;
    let raw_name = obj
        .get("tool_name")
        .and_then(Value::as_str)
        .or_else(|| obj.get("toolName").and_then(Value::as_str))
        .or_else(|| obj.get("agent_action_name").and_then(Value::as_str))?;

    let mut input: Map<String, Value> = [
        "tool_input",
        "toolInput",
        "tool_args",
        "toolArgs",
        "tool_info",
    ]
    .into_iter()
    .find_map(|key| obj.get(key).and_then(Value::as_object).cloned())
    .unwrap_or_default();

    if input.get("command").and_then(Value::as_str).is_none() {
        if let Some(command) = input
            .get("command_line")
            .and_then(Value::as_str)
            .or_else(|| input.get("cmd").and_then(Value::as_str))
            .or_else(|| obj.get("command").and_then(Value::as_str))
        {
            input.insert("command".to_string(), Value::String(command.to_string()));
        }
    }

    // `cwd` is transport metadata, not a Read/Shell argument.
    input.remove("cwd");

    let tool_name = match raw_name {
        "pre_run_command" | "run_terminal_command" | "terminal_command" => "run_command",
        "pre_read_code" => "Read",
        other => other,
    }
    .to_string();

    let cwd = obj
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            obj.get("tool_info")
                .and_then(|t| t.get("cwd"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| router::absolute_cwd(None));

    Some((tool_name, Value::Object(input), cwd))
}

fn decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Decision {
    let Some((tool_name, tool_input, cwd)) = normalize_request(value) else {
        return Decision::Allow;
    };
    let session_id = router::session_id(value).map(str::to_string);
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        within_budget(move || {
            let mut native = NoNative;
            let request = Request {
                client: router::Client::Windsurf,
                tool_name: &tool_name,
                tool_input: &tool_input,
                cwd: &cwd,
                session_id: session_id.as_deref(),
            };
            router::route(&mut native, &data_dir, &exe, &request)
        })
    }))
    .ok()
    .flatten()
    .unwrap_or(Decision::Allow)
}

fn evaluate(data_dir: &Path, exe: &Path, raw: &str) -> (i32, Option<String>) {
    let decision = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        serde_json::from_str::<Value>(raw)
            .ok()
            .map(|value| decide_value(data_dir, exe, &value))
    }))
    .ok()
    .flatten()
    .unwrap_or(Decision::Allow);
    decision_exit(&decision)
}

/// Entry point for `indexio hook windsurf`. Malformed input exits 0 silently;
/// `Deny` prints a concise reason on stderr and exits with code 2.
pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    if std::io::stdin().read_to_string(&mut input).is_err() {
        return Ok(());
    }
    let (code, stderr_message) = evaluate(data_dir, exe, &input);
    if code == 0 {
        return Ok(());
    }
    if let Some(message) = stderr_message {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{message}");
        let _ = stderr.flush();
    }
    std::process::exit(code);
}

fn is_our_entry(value: &Value) -> bool {
    value
        .get("command")
        .and_then(Value::as_str)
        .is_some_and(|cmd| is_indexio_hook_command(cmd, "windsurf"))
}

fn update_config(config: &mut Value, exe: &Path, data_dir: Option<&Path>) {
    if !config.is_object() {
        *config = json!({});
    }
    let Some(root) = config.as_object_mut() else {
        return;
    };
    let hooks = root.entry("hooks").or_insert_with(|| json!({}));
    if !hooks.is_object() {
        *hooks = json!({});
    }
    let Some(hooks_map) = hooks.as_object_mut() else {
        return;
    };
    let command = match data_dir {
        Some(dd) => crate::hook::sh_hook_command(exe, Some(dd), "windsurf"),
        None => hook_command(exe, "hook windsurf"),
    };
    for event in EVENTS {
        let list = hooks_map.entry(event).or_insert_with(|| json!([]));
        if !list.is_array() {
            *list = json!([]);
        }
        if let Some(items) = list.as_array_mut() {
            items.retain(|item| !is_our_entry(item));
            items.push(json!({
                "command": command.clone(),
                "show_output": false,
            }));
        }
    }
}

/// Install (or repair) `<exe> hook windsurf` for `pre_run_command` and
/// `pre_read_code` in `<config_root>/hooks.json` (`config_root` is `.windsurf`).
/// Other hook events and non-indexio entries are preserved.
pub fn install(config_root: &Path, exe: &Path, print_only: bool) -> anyhow::Result<PathBuf> {
    install_inner(config_root, exe, None, print_only)
}

pub fn install_with_data_dir(
    config_root: &Path,
    exe: &Path,
    data_dir: &Path,
    print_only: bool,
) -> anyhow::Result<PathBuf> {
    install_inner(config_root, exe, Some(data_dir), print_only)
}

fn install_inner(
    config_root: &Path,
    exe: &Path,
    data_dir: Option<&Path>,
    print_only: bool,
) -> anyhow::Result<PathBuf> {
    let path = config_root.join("hooks.json");
    let existing_text = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
    };
    let mut config: Value = match &existing_text {
        Some(text) => {
            serde_json::from_str(text).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?
        }
        None => json!({}),
    };
    let root_ref = check_json_object_root(&config, &path)?;
    check_json_object_field(root_ref, "hooks", &path)?;
    if let Some(hooks) = root_ref.get("hooks").and_then(Value::as_object) {
        for event in EVENTS {
            check_json_array_field(hooks, event, &path)?;
        }
    }
    update_config(&mut config, exe, data_dir);
    let rendered = format!("{}\n", serde_json::to_string_pretty(&config)?);

    if print_only {
        println!("{rendered}");
        return Ok(path);
    }
    if existing_text.as_deref() == Some(rendered.as_str()) {
        println!(
            "{}: indexio Windsurf hook already installed",
            path.display()
        );
        return Ok(path);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, rendered)?;
    println!("wrote {}", path.display());
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_to_exit_maps_only_deny_to_exit_two() {
        assert_eq!(decision_exit(&Decision::Allow), (0, None));
        assert_eq!(
            decision_exit(&Decision::Rewrite(
                json!({ "command": "indexio tool code_grep x" })
            )),
            (0, None),
            "Windsurf has no documented rewrite response; must not pretend one occurred"
        );
        let (code, msg) = decision_exit(&Decision::Deny("use indexio\ninstead of rg".into()));
        assert_eq!(code, 2);
        assert_eq!(msg.as_deref(), Some("use indexio instead of rg"));

        let (empty_code, empty_msg) = decision_exit(&Decision::Deny("  ".into()));
        assert_eq!(empty_code, 2);
        assert_eq!(empty_msg.as_deref(), Some("blocked by indexio"));
    }

    #[test]
    fn windsurf_aliases_normalize_tool_input_and_cwd() {
        let official = json!({
            "agent_action_name": "pre_run_command",
            "tool_info": { "command_line": "rg foo", "cwd": "/work/repo" }
        });
        let (name, input, cwd) = normalize_request(&official).unwrap();
        assert_eq!(name, "run_command");
        assert_eq!(input["command"], "rg foo");
        assert_eq!(input["command_line"], "rg foo");
        assert_eq!(cwd, PathBuf::from("/work/repo"));

        let (read_name, read_input, _) = normalize_request(&json!({
            "agent_action_name": "pre_read_code",
            "tool_info": { "file_path": "/work/repo/src/lib.rs" }
        }))
        .unwrap();
        assert_eq!(read_name, "Read");
        assert_eq!(read_input["file_path"], "/work/repo/src/lib.rs");

        let (direct_name, direct_input, _) = normalize_request(&json!({
            "tool_name": "pre_run_command",
            "tool_input": { "command": "cargo test", "keep": 1 },
            "cwd": "/direct"
        }))
        .unwrap();
        assert_eq!(direct_name, "run_command");
        assert_eq!(direct_input["command"], "cargo test");
        assert_eq!(direct_input["keep"], 1);
    }

    #[test]
    fn malformed_input_exits_zero_and_rewrite_evaluates_to_zero() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = Path::new("/usr/bin/indexio");
        for bad in [
            "",
            "{bad",
            "null",
            "[]",
            "{}",
            r#"{"agent_action_name": 9}"#,
            r#"{"tool_name": "run_command"}"#,
        ] {
            assert_eq!(evaluate(tmp.path(), exe, bad), (0, None), "input: {bad}");
        }
        assert_eq!(
            evaluate(
                tmp.path(),
                exe,
                r#"{"agent_action_name":"pre_run_command","tool_info":{"command_line":"cargo test"}}"#
            ),
            (0, None)
        );
    }

    #[test]
    fn installer_preserves_hooks_and_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".windsurf");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let seed = json!({
            "hooks": {
                "pre_run_command": [
                    { "command": "./my-check.sh", "show_output": true },
                    { "command": "/old/indexio hook windsurf", "show_output": true }
                ],
                "pre_write_code": [
                    { "command": "./format.sh" }
                ]
            },
            "other": 123
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("C:/Program Files/indexio.exe");
        let returned = install(&root, exe1, false).unwrap();
        assert_eq!(returned, path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["other"], 123);
        assert_eq!(v["hooks"]["pre_write_code"][0]["command"], "./format.sh");
        let pre_cmd = v["hooks"]["pre_run_command"].as_array().unwrap();
        assert_eq!(pre_cmd.len(), 2);
        assert_eq!(pre_cmd[0]["command"], "./my-check.sh");
        assert_eq!(pre_cmd[1]["command"], hook_command(exe1, "hook windsurf"));
        let pre_read = v["hooks"]["pre_read_code"].as_array().unwrap();
        assert_eq!(pre_read.len(), 1);
        assert_eq!(pre_read[0]["command"], hook_command(exe1, "hook windsurf"));

        let exe2 = Path::new("/opt/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v2["hooks"]["pre_run_command"].as_array().unwrap().len(), 2);
        assert_eq!(
            v2["hooks"]["pre_run_command"][1]["command"],
            hook_command(exe2, "hook windsurf")
        );
        assert_eq!(v2["hooks"]["pre_read_code"].as_array().unwrap().len(), 1);

        let fresh = tmp.path().join("fresh-windsurf");
        let preview = install(&fresh, exe1, true).unwrap();
        assert_eq!(preview, fresh.join("hooks.json"));
        assert!(!preview.exists());
        assert!(!fresh.exists());

        std::fs::write(&path, "not json").unwrap();
        assert!(install(&root, exe1, false).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not json");
    }

    #[test]
    fn installer_keeps_suffix_lookalikes_and_repairs_moved_binary() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".windsurf");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let keep = [
            "./my-check.sh",
            "./run-hook windsurf",
            "other-tool hook windsurf",
            "echo hook windsurf",
            "indexio hook windsurf extra",
            "# indexio hook windsurf",
        ];
        let seed = json!({
            "hooks": {
                "pre_run_command": keep.iter()
                    .map(|c| json!({"command": c, "show_output": false}))
                    .chain(vec![
                        json!({"command": "/old/indexio hook windsurf", "show_output": true}),
                        json!({"command": "old-indexio hook windsurf"}),
                        json!({"command": "& 'C:/old/indexio.exe' hook windsurf"}),
                    ])
                    .collect::<Vec<_>>(),
                "pre_read_code": [{ "command": "./read-check.sh" }],
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("C:/Program Files/indexio.exe");
        install(&root, exe1, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let run = v["hooks"]["pre_run_command"].as_array().unwrap();
        assert_eq!(run.len(), keep.len() + 1);
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(run[i]["command"], json!(expected));
        }
        assert_eq!(
            run[keep.len()]["command"],
            json!(hook_command(exe1, "hook windsurf"))
        );
        let read = v["hooks"]["pre_read_code"].as_array().unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[0]["command"], "./read-check.sh");

        let exe2 = Path::new("/opt/moved/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let run2 = v2["hooks"]["pre_run_command"].as_array().unwrap();
        assert_eq!(run2.len(), keep.len() + 1);
        assert_eq!(
            run2[keep.len()]["command"],
            json!(hook_command(exe2, "hook windsurf"))
        );
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(run2[i]["command"], json!(expected));
        }
        assert_eq!(
            v2["hooks"]["pre_read_code"][1]["command"],
            json!(hook_command(exe2, "hook windsurf"))
        );

        let special = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        assert_eq!(
            hook_command(special, "hook windsurf"),
            r#""C:/Tools & Bob's \$dir/indexio.exe" hook windsurf"#
        );
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("windsurf-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "hooks": {
                "pre_run_command": [
                    { "command": "./my-check.sh" },
                    { "command": "./run-hook windsurf" },
                    { "command": "/old/indexio hook windsurf" }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let run = v["hooks"]["pre_run_command"].as_array().unwrap();
        assert_eq!(run.len(), 3);
        assert_eq!(run[0]["command"], "./my-check.sh");
        assert_eq!(run[1]["command"], "./run-hook windsurf");
        let want = crate::hook::sh_hook_command(exe, Some(&dd), "windsurf");
        assert_eq!(run[2]["command"], json!(want));
        assert_eq!(v["hooks"]["pre_read_code"][0]["command"], json!(want));

        for bad in [
            "[]",
            r#"{"hooks": []}"#,
            r#"{"hooks": {"pre_run_command": "bad"}}"#,
            r#"{"hooks": {"pre_read_code": {}}}"#,
        ] {
            std::fs::write(&path, bad).unwrap();
            assert!(install(&root, exe, false).is_err(), "{bad}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bad);
            assert!(
                install_with_data_dir(&root, exe, &dd, false).is_err(),
                "{bad}"
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bad);
        }
    }
}
