//! Cursor `preToolUse` hook adapter (`<exe> hook cursor`).
//!
//! Wire format (<https://cursor.com/docs/hooks>): Cursor spawns the command
//! with a JSON object on stdin (`tool_name`, `tool_input`, `cwd`, …) and reads
//! JSON from stdout (`permission`, `updated_input`, `user_message`,
//! `agent_message`). The hook is registered under `hooks.preToolUse` in
//! `<config_root>/hooks.json` with `"version": 1`, where `config_root` is a
//! project's `.cursor` directory or `~/.cursor` for user hooks.
//!
//! Cursor's `preToolUse` permission hooks can treat empty stdout as a block, so
//! Allow, malformed input, stdin failure, and budget/panic fallbacks all print
//! `{}` (no `permission` decision) and exit 0. Rewrite and Deny keep their
//! documented schemas, and `updated_input` always carries every field of the
//! original `tool_input` plus the rewritten fields.
//!
//! Command string shells: per Cursor's docs, on Windows the desktop app runs
//! hook commands through PowerShell, where a quoted executable path needs the
//! invocation operator `&` (`& 'C:/Program Files/indexio.exe' hook cursor`).
//! POSIX shells reject that leading `&` as a background operator and use plain
//! shell quoting instead. Because Cursor runs hooks with the host's shell and
//! user-level `hooks.json` is host-local, `install` generates the command for
//! the host OS (`cfg!(windows)`). A project `.cursor/hooks.json` checked into
//! git and shared across Windows and macOS/Linux machines cannot carry one
//! string that is native syntax in both shells without a shell-agnostic
//! wrapper script.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root,
    is_indexio_hook_command, powershell_hook_command_with_data_dir, sh_hook_command, within_budget,
};

const MATCHER: &str = "Shell|PowerShell|Bash|Grep|Read";
const TIMEOUT_SECS: u64 = 10;

struct NoNativeSearch;

impl NativeSearchRouter for NoNativeSearch {
    fn route(&mut self, _: &Request<'_>) -> Option<Decision> {
        None
    }
}

fn merged_input(original: &Value, patch: &Value) -> Value {
    match patch {
        Value::Object(fields) => {
            let mut base: Map<String, Value> = original.as_object().cloned().unwrap_or_default();
            for (k, v) in fields {
                base.insert(k.clone(), v.clone());
            }
            Value::Object(base)
        }
        other => other.clone(),
    }
}

fn format_decision(decision: Decision, original_input: &Value) -> Option<Value> {
    match decision {
        Decision::Allow => None,
        Decision::Rewrite(patch) => Some(json!({
            "permission": "allow",
            "updated_input": merged_input(original_input, &patch),
        })),
        Decision::Deny(reason) => Some(json!({
            "permission": "deny",
            "user_message": reason,
            "agent_message": reason,
        })),
    }
}

fn decide(input: &str, data_dir: &Path, exe: &Path) -> Value {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decide_inner(input, data_dir, exe)
    }))
    .ok()
    .flatten()
    .unwrap_or_else(|| json!({}))
}

fn decide_inner(input: &str, data_dir: &Path, exe: &Path) -> Option<Value> {
    let v: Value = serde_json::from_str(input).ok()?;
    let obj = v.as_object()?;
    let tool_name = obj.get("tool_name")?.as_str()?.to_string();
    if tool_name.is_empty() {
        return None;
    }
    let tool_input = obj.get("tool_input")?.clone();
    if !tool_input.is_object() {
        return None;
    }
    let original_input = tool_input.clone();
    let session_id = router::session_id(&v).map(str::to_string);
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();
    within_budget(move || {
        let cwd = router::absolute_cwd(v.get("cwd"));
        let request = Request {
            client: router::Client::Cursor,
            tool_name: &tool_name,
            tool_input: &tool_input,
            cwd: &cwd,
            session_id: session_id.as_deref(),
        };
        let decision = router::route(&mut NoNativeSearch, &data_dir, &exe, &request);
        format_decision(decision, &original_input)
    })
    .flatten()
    .or(Some(json!({})))
}

/// Entry point for `indexio hook cursor`: hook JSON on stdin, decision JSON on
/// stdout, exit 0. Emits `{}` (not `permission: allow`) on Allow or malformed input.
pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    let out = if std::io::stdin().read_to_string(&mut input).is_ok() {
        decide(&input, data_dir, exe)
    } else {
        json!({})
    };
    let text = serde_json::to_string(&out).unwrap_or_else(|_| "{}".to_string());
    let mut so = std::io::stdout().lock();
    let _ = so.write_all(text.as_bytes());
    let _ = so.write_all(b"\n");
    let _ = so.flush();
    Ok(())
}

fn is_our_command(cmd: &str) -> bool {
    is_indexio_hook_command(cmd, "cursor")
}

fn cursor_hook_command(exe: &Path) -> String {
    cursor_hook_command_for(exe, cfg!(windows))
}

fn cursor_hook_command_for(exe: &Path, windows: bool) -> String {
    cursor_hook_command_with_data_dir_for(exe, None, windows)
}

fn cursor_hook_command_with_data_dir_for(
    exe: &Path,
    data_dir: Option<&Path>,
    windows: bool,
) -> String {
    if windows {
        powershell_hook_command_with_data_dir(exe, data_dir, "cursor")
    } else {
        sh_hook_command(exe, data_dir, "cursor")
    }
}

fn update_config(config: &mut Value, exe: &Path, data_dir: Option<&Path>) -> Vec<String> {
    let mut changes = Vec::new();
    if !config.is_object() {
        *config = json!({});
    }
    let root = config.as_object_mut().unwrap();
    if root.get("version") != Some(&json!(1)) {
        root.insert("version".to_string(), json!(1));
        changes.push("set version: 1".to_string());
    }
    let hooks = root.entry("hooks").or_insert_with(|| json!({}));
    if !hooks.is_object() {
        *hooks = json!({});
    }
    let pre = hooks
        .as_object_mut()
        .unwrap()
        .entry("preToolUse")
        .or_insert_with(|| json!([]));
    if !pre.is_array() {
        *pre = json!([]);
    }
    let list = pre.as_array_mut().unwrap();
    let want = match data_dir {
        Some(dd) => cursor_hook_command_with_data_dir_for(exe, Some(dd), cfg!(windows)),
        None => cursor_hook_command(exe),
    };
    let mut found = false;
    let mut i = 0;
    while i < list.len() {
        let ours = list[i]
            .get("command")
            .and_then(Value::as_str)
            .is_some_and(is_our_command);
        if !ours {
            i += 1;
            continue;
        }
        if found {
            list.remove(i);
            changes.push("preToolUse: removed duplicate indexio hook".to_string());
            continue;
        }
        found = true;
        if list[i]["command"] != json!(want) {
            let old = list[i]["command"].as_str().unwrap_or("").to_string();
            list[i]["command"] = json!(want);
            changes.push(format!("preToolUse: `{old}` -> `{want}`"));
        }
        if list[i].get("matcher") != Some(&json!(MATCHER)) {
            list[i]["matcher"] = json!(MATCHER);
            changes.push("preToolUse: repaired matcher to full tool set".to_string());
        }
        if list[i].get("timeout") != Some(&json!(TIMEOUT_SECS)) {
            list[i]["timeout"] = json!(TIMEOUT_SECS);
            changes.push("preToolUse: repaired timeout to 10s".to_string());
        }
        if list[i].get("failClosed") != Some(&json!(false)) {
            list[i]["failClosed"] = json!(false);
            changes.push("preToolUse: repaired failClosed to false".to_string());
        }
        i += 1;
    }
    if !found {
        list.push(json!({
            "command": want,
            "matcher": MATCHER,
            "timeout": TIMEOUT_SECS,
            "failClosed": false,
        }));
        changes.push(format!("preToolUse: added `{want}`"));
    }
    changes
}

/// Install (or repair) `<exe> hook cursor` in `<config_root>/hooks.json`,
/// preserving unrelated settings and hooks. Returns the `hooks.json` path.
/// Cursor watches `hooks.json` and reloads it on save. With `print_only` the
/// file is not written; the path it would write to is still returned.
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
    let mut config: Value = match std::fs::read_to_string(&path) {
        Ok(s) => {
            serde_json::from_str(&s).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
    };
    let root_ref = check_json_object_root(&config, &path)?;
    check_json_object_field(root_ref, "hooks", &path)?;
    if let Some(hooks) = root_ref.get("hooks").and_then(Value::as_object) {
        check_json_array_field(hooks, "preToolUse", &path)?;
    }
    let changes = update_config(&mut config, exe, data_dir);
    if changes.is_empty() {
        println!("{}: indexio Cursor hook already installed", path.display());
    } else {
        for c in &changes {
            println!("{c}");
        }
        if print_only {
            println!("(print-only: {} not written)", path.display());
        } else {
            std::fs::create_dir_all(config_root)?;
            std::fs::write(
                &path,
                format!("{}\n", serde_json::to_string_pretty(&config)?),
            )?;
            println!(
                "wrote {} (Cursor reloads hooks.json on save)",
                path.display()
            );
        }
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_preserves_entire_tool_input() {
        let original = json!({
            "command": "cat src/lib.rs",
            "working_directory": "/repo/sub",
            "timeout": 45,
            "metadata": { "nested": [1, true, "x"] },
        });
        let out = format_decision(
            Decision::Rewrite(json!({ "command": "indexio tool read_span xyz" })),
            &original,
        )
        .expect("rewrite output");
        assert_eq!(out["permission"], "allow");
        assert_eq!(
            out["updated_input"]["command"],
            "indexio tool read_span xyz"
        );
        assert_eq!(out["updated_input"]["working_directory"], "/repo/sub");
        assert_eq!(out["updated_input"]["timeout"], 45);
        assert_eq!(out["updated_input"]["metadata"], original["metadata"]);
    }

    #[test]
    fn allow_emits_empty_object_and_deny_maps_messages() {
        let tmp = tempfile::tempdir().unwrap();
        let input = json!({ "command": "ls" });
        assert_eq!(format_decision(Decision::Allow, &input), None);
        let payload = json!({"tool_name": "Bash", "tool_input": input});
        assert_eq!(
            decide(&payload.to_string(), tmp.path(), Path::new("indexio")),
            json!({})
        );
        let out = format_decision(Decision::Deny("use indexio".to_string()), &input).unwrap();
        assert_eq!(out["permission"], "deny");
        assert_eq!(out["user_message"], "use indexio");
        assert_eq!(out["agent_message"], "use indexio");
        assert!(out.get("updated_input").is_none());
    }

    #[test]
    fn malformed_input_allows_with_empty_object() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = Path::new("/usr/local/bin/indexio");
        for bad in [
            "",
            "not json",
            "null",
            "[]",
            "{}",
            r#"{"tool_name": 42, "tool_input": {}}"#,
            r#"{"tool_name": "Shell"}"#,
            r#"{"tool_name": "Shell", "tool_input": "ls"}"#,
            r#"{"tool_name": "", "tool_input": {"command": "cat a"}}"#,
        ] {
            assert_eq!(decide(bad, tmp.path(), exe), json!({}), "input: {bad}");
        }
        // well-formed but unrouted calls allow with `{}` (never permission: allow)
        let plain = json!({"tool_name": "Shell", "tool_input": {"command": "cargo build"}, "cwd": tmp.path()});
        assert_eq!(decide(&plain.to_string(), tmp.path(), exe), json!({}));
        let other_tool = json!({"tool_name": "Edit", "tool_input": {"path": "a.rs"}});
        assert_eq!(decide(&other_tool.to_string(), tmp.path(), exe), json!({}));
    }

    #[test]
    fn installer_preserves_existing_and_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".cursor");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let seed = json!({
            "version": 1,
            "custom_setting": true,
            "hooks": {
                "beforeShellExecution": [{ "command": "./check-net.sh" }],
                "preToolUse": [{ "command": "./other-hook.sh", "matcher": "Write" }],
            },
        });
        std::fs::write(
            &path,
            format!("{}\n", serde_json::to_string_pretty(&seed).unwrap()),
        )
        .unwrap();

        let exe1 = Path::new("/opt/indexio/bin/indexio");
        let p = install(&root, exe1, false).unwrap();
        assert_eq!(p, path);
        let first = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["version"], 1);
        assert_eq!(v["custom_setting"], true);
        assert_eq!(
            v["hooks"]["beforeShellExecution"][0]["command"],
            "./check-net.sh"
        );
        let pre = v["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["command"], "./other-hook.sh");
        let want1 = cursor_hook_command(exe1);
        assert_eq!(pre[1]["command"], want1);
        assert_eq!(pre[1]["matcher"], MATCHER);
        assert_eq!(pre[1]["timeout"], TIMEOUT_SECS);

        // second install is a no-op on disk
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        // a moved binary repairs the command in place without duplicating
        let exe2 = Path::new("/new/location/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), 2);
        assert_eq!(pre2[1]["command"], cursor_hook_command(exe2));
    }

    #[test]
    fn installer_repairs_narrow_matcher_and_timeout() {
        let exe = Path::new("/opt/indexio");
        let seed = json!({
            "version": 1,
            "hooks": {
                "preToolUse": [{
                    "command": cursor_hook_command(exe),
                    "matcher": "Shell",
                    "timeout": 60,
                }],
            },
        });
        let mut config = seed.clone();
        let changes = update_config(&mut config, exe, None);
        assert!(!changes.is_empty());
        let entry = &config["hooks"]["preToolUse"][0];
        assert_eq!(entry["matcher"], MATCHER);
        assert_eq!(entry["timeout"], TIMEOUT_SECS);

        // and with timeout omitted
        let mut no_timeout = json!({
            "version": 1,
            "hooks": { "preToolUse": [{ "command": cursor_hook_command(exe), "matcher": "Read" }] },
        });
        update_config(&mut no_timeout, exe, None);
        assert_eq!(no_timeout["hooks"]["preToolUse"][0]["matcher"], MATCHER);
        assert_eq!(
            no_timeout["hooks"]["preToolUse"][0]["timeout"],
            TIMEOUT_SECS
        );

        // a repaired config is then idempotent
        assert!(update_config(&mut config, exe, None).is_empty());
    }

    #[test]
    fn command_is_powershell_safe_on_windows_and_posix_elsewhere() {
        let spaced = Path::new(r"C:\Program Files\indexio.exe");
        assert_eq!(
            cursor_hook_command_for(spaced, true),
            "& 'C:/Program Files/indexio.exe' hook cursor"
        );
        let apostrophe = Path::new(r"C:\Users\Bob's Tools\indexio.exe");
        assert_eq!(
            cursor_hook_command_for(apostrophe, true),
            "& 'C:/Users/Bob''s Tools/indexio.exe' hook cursor"
        );
        let posix_spaced = Path::new("/opt/my tools/indexio");
        assert_eq!(
            cursor_hook_command_for(posix_spaced, false),
            "\"/opt/my tools/indexio\" hook cursor"
        );
    }

    #[test]
    fn installer_print_only_and_invalid_json_safety() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("not-created");
        let p = install(&root, Path::new("/usr/bin/indexio"), true).unwrap();
        assert_eq!(p, root.join("hooks.json"));
        assert!(!p.exists());

        std::fs::create_dir_all(&root).unwrap();
        let broken = "{ not valid json";
        std::fs::write(root.join("hooks.json"), broken).unwrap();
        assert!(install(&root, Path::new("/usr/bin/indexio"), false).is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("hooks.json")).unwrap(),
            broken
        );
    }

    #[test]
    fn installer_keeps_run_hook_and_non_indexio_suffix_matches() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".cursor");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let keep = [
            "./run-hook cursor",
            "./other-hook cursor",
            "other-binary hook cursor",
            "echo indexio hook cursor",
            "indexio hook cursor extra",
            "# indexio hook cursor",
        ];
        let seed = json!({
            "version": 1,
            "hooks": {
                "preToolUse": [
                    { "command": keep[0], "matcher": "Shell" },
                    { "command": keep[1] },
                    { "command": keep[2] },
                    { "command": keep[3] },
                    { "command": keep[4] },
                    { "command": keep[5] },
                    { "command": "/old/indexio hook cursor", "matcher": "Shell" },
                    { "command": "old-indexio hook cursor" },
                    { "command": "& 'C:/old/indexio.exe' hook cursor" }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("/opt/indexio");
        install(&root, exe1, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), keep.len() + 1);
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(pre[i]["command"], json!(expected));
        }
        assert_eq!(pre[keep.len()]["command"], json!(cursor_hook_command(exe1)));
        assert_eq!(pre[keep.len()]["matcher"], MATCHER);
        assert_eq!(pre[keep.len()]["timeout"], TIMEOUT_SECS);

        let exe2 = Path::new("/moved/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), keep.len() + 1);
        assert_eq!(
            pre2[keep.len()]["command"],
            json!(cursor_hook_command(exe2))
        );
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(pre2[i]["command"], json!(expected));
        }
    }

    #[test]
    fn posix_cursor_command_escapes_shell_metacharacters() {
        let exe = Path::new("/opt/a&b/Bob's $tools/indexio");
        assert_eq!(
            cursor_hook_command_for(exe, false),
            r#""/opt/a&b/Bob's \$tools/indexio" hook cursor"#
        );
        assert_eq!(
            cursor_hook_command_for(exe, true),
            r#"& '/opt/a&b/Bob''s $tools/indexio' hook cursor"#
        );
    }

    #[test]
    fn fail_closed_false_and_explicit_data_dir_are_repaired_idempotently() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cursor-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "version": 1,
            "hooks": {
                "preToolUse": [
                    { "command": "./sibling.sh", "matcher": "Shell" },
                    { "command": format!("\"{}\" hook cursor", exe.to_string_lossy().replace('\\', "/")), "matcher": MATCHER, "timeout": TIMEOUT_SECS, "failClosed": true },
                    { "command": "old-indexio hook cursor" }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["command"], "./sibling.sh");
        assert_eq!(pre[1]["failClosed"], json!(false));
        assert_eq!(
            pre[1]["command"],
            json!(cursor_hook_command_with_data_dir_for(
                exe,
                Some(&dd),
                cfg!(windows)
            ))
        );
        let cmd = pre[1]["command"].as_str().unwrap();
        assert!(is_indexio_hook_command(cmd, "cursor"));
        assert!(cmd.contains("--data-dir"));

        let legacy_exe = Path::new("/legacy/indexio");
        install(&root, legacy_exe, false).unwrap();
        let legacy_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            legacy_v["hooks"]["preToolUse"][1]["failClosed"],
            json!(false)
        );
        assert_eq!(
            legacy_v["hooks"]["preToolUse"][1]["command"],
            json!(cursor_hook_command(legacy_exe))
        );

        for bad in ["[]", r#"{"hooks": []}"#, r#"{"hooks": {"preToolUse": {}}}"#] {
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
