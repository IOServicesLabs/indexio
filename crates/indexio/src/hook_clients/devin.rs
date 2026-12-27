//! Devin CLI `PreToolUse` hook adapter (`<exe> hook devin`).
//!
//! Reads `tool_name`/`tool_input` from stdin. Rewrites use
//! `hookSpecificOutput.updatedInput` merged over the complete original input;
//! denies use Devin's documented top-level `decision: "block"` + `reason`.
//! Allow and malformed paths emit `{}` without changing permissions.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_root, is_indexio_hook_command,
    powershell_hook_command_with_data_dir, sh_hook_command, within_budget,
};

const MATCHER: &str = "exec|grep|glob|read";
const TIMEOUT_SECS: u64 = 10;

struct NoNative;

impl NativeSearchRouter for NoNative {
    fn route(&mut self, _request: &Request<'_>) -> Option<Decision> {
        None
    }
}

fn merged_input(original: &Value, patch: &Value) -> Value {
    match patch.as_object() {
        Some(fields) => {
            let mut base: Map<String, Value> = original.as_object().cloned().unwrap_or_default();
            for (key, value) in fields {
                base.insert(key.clone(), value.clone());
            }
            Value::Object(base)
        }
        None => patch.clone(),
    }
}

fn decision_output(decision: Decision, original_input: &Value) -> Value {
    match decision {
        Decision::Allow => json!({}),
        Decision::Rewrite(patch) => json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "updatedInput": merged_input(original_input, &patch),
            }
        }),
        Decision::Deny(reason) => {
            let reason = if reason.trim().is_empty() {
                "blocked by indexio".to_string()
            } else {
                reason
            };
            json!({ "decision": "block", "reason": reason })
        }
    }
}

fn try_decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Option<Value> {
    let obj = value.as_object()?;
    let tool_name = obj.get("tool_name").and_then(Value::as_str)?.to_string();
    if tool_name.is_empty() {
        return None;
    }
    let tool_input = obj.get("tool_input")?.clone();
    if !tool_input.is_object() {
        return None;
    }
    let original_input = tool_input.clone();
    let cwd = obj
        .get("cwd")
        .filter(|c| c.as_str() != Some(""))
        .map(|c| router::absolute_cwd(Some(c)))
        .or_else(|| std::env::var_os("DEVIN_PROJECT_DIR").map(PathBuf::from))
        .unwrap_or_else(|| router::absolute_cwd(None));
    let session_id = router::session_id(value).map(str::to_string);
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();

    let decision = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        within_budget(move || {
            let mut native = NoNative;
            let request = Request {
                client: router::Client::Devin,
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
    .unwrap_or(Decision::Allow);

    Some(decision_output(decision, &original_input))
}

fn answer(data_dir: &Path, exe: &Path, input: &str) -> Value {
    let fallback = || decision_output(Decision::Allow, &json!({}));
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        serde_json::from_str::<Value>(input)
            .ok()
            .and_then(|v| try_decide_value(data_dir, exe, &v))
    }))
    .ok()
    .flatten()
    .unwrap_or_else(fallback)
}

/// Entry point for `indexio hook devin`: JSON on stdin, decision JSON on stdout.
/// Fails open (exit 0 with an `allow` decision) on malformed input or errors.
pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    let output = if std::io::stdin().read_to_string(&mut input).is_err() {
        decision_output(Decision::Allow, &json!({}))
    } else {
        answer(data_dir, exe, &input)
    };
    let mut stdout = std::io::stdout().lock();
    if let Ok(text) = serde_json::to_string(&output) {
        let _ = stdout.write_all(text.as_bytes());
        let _ = stdout.write_all(b"\n");
        let _ = stdout.flush();
    }
    Ok(())
}

fn is_our_command(value: &Value) -> bool {
    value
        .get("command")
        .and_then(Value::as_str)
        .is_some_and(|cmd| is_indexio_hook_command(cmd, "devin"))
}

fn devin_hook_command(exe: &Path, data_dir: Option<&Path>) -> String {
    devin_hook_command_for(exe, data_dir, cfg!(windows))
}

fn devin_hook_command_for(exe: &Path, data_dir: Option<&Path>, windows: bool) -> String {
    if windows {
        powershell_hook_command_with_data_dir(exe, data_dir, "devin")
    } else {
        sh_hook_command(exe, data_dir, "devin")
    }
}

fn update_config(config: &mut Value, exe: &Path, data_dir: Option<&Path>) {
    if !config.is_object() {
        *config = json!({});
    }
    let Some(root) = config.as_object_mut() else {
        return;
    };
    let pre = root.entry("PreToolUse").or_insert_with(|| json!([]));
    if !pre.is_array() {
        *pre = json!([]);
    }
    let Some(groups) = pre.as_array_mut() else {
        return;
    };

    let mut kept = Vec::with_capacity(groups.len());
    for mut group in std::mem::take(groups) {
        let had_ours = group
            .get("hooks")
            .and_then(Value::as_array)
            .is_some_and(|list| list.iter().any(is_our_command));
        if had_ours {
            if let Some(list) = group.get_mut("hooks").and_then(Value::as_array_mut) {
                list.retain(|h| !is_our_command(h));
            }
            let now_empty = group
                .get("hooks")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty);
            if now_empty {
                continue;
            }
        }
        kept.push(group);
    }
    kept.push(json!({
        "matcher": MATCHER,
        "hooks": [{
            "type": "command",
            "command": devin_hook_command(exe, data_dir),
            "timeout": TIMEOUT_SECS,
        }]
    }));
    *groups = kept;
}

/// Install (or repair) `<exe> hook devin` in `<config_root>/hooks.v1.json`
/// (`config_root` is `.devin`). In `hooks.v1.json` the hooks map is the file
/// root, so other events and handlers are preserved without a wrapper key.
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
    let path = config_root.join("hooks.v1.json");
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
    check_json_array_field(root_ref, "PreToolUse", &path)?;
    update_config(&mut config, exe, data_dir);
    let rendered = format!("{}\n", serde_json::to_string_pretty(&config)?);

    if print_only {
        println!("{rendered}");
        return Ok(path);
    }
    if existing_text.as_deref() == Some(rendered.as_str()) {
        println!("{}: indexio Devin hook already installed", path.display());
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
    fn rewrite_merges_updated_input_with_full_original() {
        let original = json!({
            "command": "rg -n foo src",
            "shell_id": "main",
            "timeout_ms": 12000,
            "metadata": { "keep": true, "tags": ["a", "b"] }
        });
        let out = decision_output(
            Decision::Rewrite(json!({ "command": "indexio tool code_grep foo" })),
            &original,
        );
        let hso = &out["hookSpecificOutput"];
        assert_eq!(hso["hookEventName"], "PreToolUse");
        assert_eq!(hso["updatedInput"]["command"], "indexio tool code_grep foo");
        assert_eq!(hso["updatedInput"]["shell_id"], "main");
        assert_eq!(hso["updatedInput"]["timeout_ms"], 12000);
        assert_eq!(hso["updatedInput"]["metadata"], original["metadata"]);
    }

    #[test]
    fn deny_blocks_and_allow_preserves_normal_permissions() {
        let deny = decision_output(Decision::Deny("dangerous command".into()), &json!({}));
        assert_eq!(deny["decision"], "block");
        assert_eq!(deny["reason"], "dangerous command");

        let allow = decision_output(Decision::Allow, &json!({}));
        assert_eq!(allow, json!({}));
    }

    #[test]
    fn malformed_input_fails_open() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = Path::new("/usr/bin/indexio");
        for bad in [
            "",
            "{broken",
            "null",
            "[]",
            "{}",
            r#"{"tool_name": 5, "tool_input": {}}"#,
            r#"{"tool_name": "exec"}"#,
            r#"{"tool_name": "exec", "tool_input": "cmd"}"#,
            r#"{"tool_name": "", "tool_input": {}}"#,
        ] {
            let out = answer(tmp.path(), exe, bad);
            assert_eq!(out, json!({}), "input: {bad}");
        }
        let benign = answer(
            tmp.path(),
            exe,
            r#"{"tool_name": "exec", "tool_input": {"command": "cargo build"}, "cwd": "/nonexistent"}"#,
        );
        assert_eq!(benign, json!({}));
    }

    #[test]
    fn installer_preserves_hooks_and_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".devin");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.v1.json");
        let seed = json!({
            "PreToolUse": [{
                "matcher": "exec",
                "hooks": [
                    { "type": "command", "command": "./policy.sh" },
                    { "type": "command", "command": "/old/indexio hook devin" }
                ]
            }],
            "PostToolUse": [{
                "matcher": "exec",
                "hooks": [{ "type": "command", "command": "./audit.sh" }]
            }]
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("/usr/local/bin/indexio");
        let returned = install(&root, exe1, false).unwrap();
        assert_eq!(returned, path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        let v: Value = serde_json::from_str(&first).unwrap();
        assert!(
            v.get("hooks").is_none(),
            "hooks.v1.json uses root-level event keys"
        );
        assert_eq!(v["PostToolUse"][0]["hooks"][0]["command"], "./audit.sh");
        let pre = v["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(pre[0]["hooks"][0]["command"], "./policy.sh");
        assert_eq!(pre[1]["matcher"], MATCHER);
        assert_eq!(
            pre[1]["hooks"][0]["command"],
            devin_hook_command(exe1, None)
        );
        assert_eq!(pre[1]["hooks"][0]["type"], "command");

        let exe2 = Path::new("/opt/moved/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v2["PreToolUse"].as_array().unwrap().len(), 2);
        assert_eq!(
            v2["PreToolUse"][1]["hooks"][0]["command"],
            devin_hook_command(exe2, None)
        );

        let fresh = tmp.path().join("fresh-devin");
        let preview = install(&fresh, exe1, true).unwrap();
        assert_eq!(preview, fresh.join("hooks.v1.json"));
        assert!(!preview.exists());
        assert!(!fresh.exists());

        std::fs::write(&path, "bad json").unwrap();
        assert!(install(&root, exe1, false).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "bad json");
    }

    #[test]
    fn installer_keeps_ends_with_lookalikes_and_repairs_duplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".devin");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.v1.json");
        let keep = [
            "./policy.sh",
            "./run-hook devin",
            "other-tool hook devin",
            "echo hook devin",
            "indexio hook devin --flag",
            "# hook devin",
        ];
        let seed = json!({
            "PreToolUse": [
                {
                    "matcher": "exec",
                    "hooks": keep.iter().map(|c| json!({"type": "command", "command": c}))
                        .chain(vec![
                            json!({"type": "command", "command": "/old/indexio hook devin"}),
                            json!({"type": "command", "command": "old-indexio hook devin"}),
                            json!({"type": "command", "command": "& '/old/indexio.exe' hook devin"}),
                        ])
                        .collect::<Vec<_>>()
                },
                { "matcher": "Read", "hooks": [{ "type": "command", "command": "indexio hook devin" }] }
            ]
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("/usr/local/bin/indexio");
        install(&root, exe1, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2, "sibling group + one canonical group");
        let g0 = pre[0]["hooks"].as_array().unwrap();
        assert_eq!(g0.len(), keep.len());
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(g0[i]["command"], json!(expected));
        }
        assert_eq!(pre[1]["matcher"], MATCHER);
        assert_eq!(pre[1]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(
            pre[1]["hooks"][0]["command"],
            json!(devin_hook_command(exe1, None))
        );

        let exe2 = Path::new("/new/location/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["PreToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), 2);
        assert_eq!(
            pre2[1]["hooks"][0]["command"],
            json!(devin_hook_command(exe2, None))
        );
        assert_eq!(pre2[0]["hooks"].as_array().unwrap().len(), keep.len());
    }

    #[test]
    fn devin_command_quoting_handles_host_shells() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        assert_eq!(
            devin_hook_command_for(exe, None, true),
            r#"& 'C:/Tools & Bob''s $dir/indexio.exe' hook devin"#
        );
        assert_eq!(
            devin_hook_command_for(exe, None, false),
            r#""C:/Tools & Bob's \$dir/indexio.exe" hook devin"#
        );
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("devin-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.v1.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "PreToolUse": [{
                "matcher": "exec",
                "hooks": [
                    { "type": "command", "command": "./policy.sh" },
                    { "type": "command", "command": "./run-hook devin" },
                    { "type": "command", "command": "old-indexio hook devin" }
                ]
            }]
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["hooks"].as_array().unwrap().len(), 2);
        assert_eq!(
            pre[1]["hooks"][0]["command"],
            json!(devin_hook_command(exe, Some(&dd)))
        );
        let cmd = pre[1]["hooks"][0]["command"].as_str().unwrap();
        assert!(is_indexio_hook_command(cmd, "devin"));
        assert!(cmd.contains("--data-dir"));

        for bad in ["[]", r#"{"PreToolUse": {}}"#, r#"{"PreToolUse": 7}"#] {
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
