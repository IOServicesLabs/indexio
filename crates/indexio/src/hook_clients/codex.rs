//! Codex `PreToolUse` hook adapter (`<exe> hook codex`).
//!
//! Wire format (<https://developers.openai.com/codex/hooks>): Codex spawns the
//! command with JSON on stdin (`tool_name`, `tool_input`, `cwd`, …) and reads
//! `hookSpecificOutput` JSON on stdout. Allow prints nothing (exit 0 with no
//! output continues the call). Rewrite returns `permissionDecision: "allow"`
//! plus `updatedInput` merged over the complete original `tool_input`. Deny
//! returns `permissionDecision: "deny"` and `permissionDecisionReason`.
//!
//! Configuration lives in `<config_root>/hooks.json` (`config_root` is a
//! project's `.codex` directory or `~/.codex` for user hooks). This installer
//! deliberately does NOT touch `config.toml` or Codex's trust settings.
//!
//! Activating the hook after `install`:
//! - Restart Codex (or start a new session) so it reloads `hooks.json`. If
//!   `config.toml` in the same layer also declares `[hooks]`, Codex loads both
//!   and warns — prefer one format per layer.
//! - Non-managed hooks are skipped until reviewed and trusted. Run `/hooks` in
//!   the Codex CLI (or Settings > Hooks in the desktop app) to review and trust
//!   indexio's `PreToolUse` hook; trust is recorded against the hook's hash,
//!   so re-running install after changing the command requires trusting again.
//! - Project `.codex/hooks.json` also requires the project layer itself to be
//!   trusted in Codex. `CODEX_HOME/hooks.json` (user scope) loads regardless of
//!   project trust.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root,
    is_indexio_hook_command, powershell_hook_command_with_data_dir, sh_hook_command, within_budget,
};

const MATCHER: &str = "Bash|PowerShell|Grep|Glob|Read";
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
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "updatedInput": merged_input(original_input, &patch),
            }
        })),
        Decision::Deny(reason) => Some(json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        })),
    }
}

fn decide(input: &str, data_dir: &Path, exe: &Path) -> Option<Value> {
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
            client: router::Client::Codex,
            tool_name: &tool_name,
            tool_input: &tool_input,
            cwd: &cwd,
            session_id: session_id.as_deref(),
        };
        let decision = router::route(&mut NoNativeSearch, &data_dir, &exe, &request);
        format_decision(decision, &original_input)
    })
    .flatten()
}

/// Entry point for `indexio hook codex`: hook JSON on stdin, decision JSON on
/// stdout, exit 0. Prints nothing on Allow or malformed input.
pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    if let Some(out) = decide(&input, data_dir, exe) {
        let mut so = std::io::stdout().lock();
        so.write_all(serde_json::to_string(&out)?.as_bytes())?;
        so.write_all(b"\n")?;
        so.flush()?;
    }
    Ok(())
}

fn is_our_command(cmd: &str) -> bool {
    is_indexio_hook_command(cmd, "codex")
}

fn codex_hook_command(exe: &Path, data_dir: Option<&Path>) -> String {
    codex_hook_command_for(exe, data_dir, cfg!(windows))
}

fn codex_hook_command_for(exe: &Path, data_dir: Option<&Path>, windows: bool) -> String {
    if windows {
        powershell_hook_command_with_data_dir(exe, data_dir, "codex")
    } else {
        sh_hook_command(exe, data_dir, "codex")
    }
}

fn update_config(config: &mut Value, exe: &Path, data_dir: Option<&Path>) -> Vec<String> {
    let before = config.clone();
    if !config.is_object() {
        *config = json!({});
    }
    let root = config.as_object_mut().unwrap();
    let hooks = root.entry("hooks").or_insert_with(|| json!({}));
    if !hooks.is_object() {
        *hooks = json!({});
    }
    let pre = hooks
        .as_object_mut()
        .unwrap()
        .entry("PreToolUse")
        .or_insert_with(|| json!([]));
    if !pre.is_array() {
        *pre = json!([]);
    }
    let want = codex_hook_command(exe, data_dir);
    // A narrow or shared matcher group (e.g. matcher "Bash") would filter out
    // PowerShell/Grep/Read for our hook. Pull our handlers out of every group,
    // keep sibling hooks untouched, and place one dedicated full-matcher group
    // where the first ours-only group stood (or after the first mixed group).
    let mut groups = std::mem::take(pre.as_array_mut().unwrap());
    let mut insert_at: Option<usize> = None;
    let mut gi = 0;
    while gi < groups.len() {
        let mut had_ours = false;
        if let Some(list) = groups[gi].get_mut("hooks").and_then(Value::as_array_mut) {
            list.retain(|h| {
                let ours = h
                    .get("command")
                    .and_then(Value::as_str)
                    .is_some_and(is_our_command);
                had_ours |= ours;
                !ours
            });
        }
        if !had_ours {
            gi += 1;
            continue;
        }
        let now_empty = groups[gi]
            .get("hooks")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
        if now_empty {
            if insert_at.is_none() {
                insert_at = Some(gi);
            }
            groups.remove(gi);
            continue;
        }
        if insert_at.is_none() {
            insert_at = Some(gi + 1);
        }
        gi += 1;
    }
    let canonical = json!({
        "matcher": MATCHER,
        "hooks": [{ "type": "command", "command": want, "timeout": TIMEOUT_SECS }],
    });
    match insert_at {
        Some(pos) if pos <= groups.len() => groups.insert(pos, canonical),
        _ => groups.push(canonical),
    }
    pre.as_array_mut().unwrap().extend(groups);
    if *config == before {
        Vec::new()
    } else {
        vec![format!(
            "PreToolUse: synced dedicated `{MATCHER}` group (`{want}`, timeout {TIMEOUT_SECS})"
        )]
    }
}

/// Install (or repair) `<exe> hook codex` in `<config_root>/hooks.json`,
/// preserving unrelated settings, groups, and hooks. Returns the `hooks.json`
/// path. Never edits `config.toml` or trust state. See the module doc comment
/// for the restart and `/hooks` trust-review steps Codex requires afterwards.
/// With `print_only` the file is not written; the target path is still returned.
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
        check_json_array_field(hooks, "PreToolUse", &path)?;
    }
    let changes = update_config(&mut config, exe, data_dir);
    if changes.is_empty() {
        println!("{}: indexio Codex hook already installed", path.display());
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
            println!("wrote {}", path.display());
        }
    }
    println!(
        "Codex: restart Codex (new session) to load hooks.json, then run `/hooks` in the Codex CLI to review and trust this hook. config.toml and trust settings were not modified."
    );
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_preserves_entire_tool_input() {
        let original = json!({
            "command": "rg -n foo src",
            "cwd": "/repo",
            "timeout_ms": 5000,
            "extra": { "keep": [1, 2, 3], "flag": true },
        });
        let out = format_decision(
            Decision::Rewrite(json!({ "command": "indexio tool code_grep xyz" })),
            &original,
        )
        .expect("rewrite output");
        let hso = &out["hookSpecificOutput"];
        assert_eq!(hso["hookEventName"], "PreToolUse");
        assert_eq!(hso["permissionDecision"], "allow");
        assert_eq!(hso["updatedInput"]["command"], "indexio tool code_grep xyz");
        assert_eq!(hso["updatedInput"]["cwd"], "/repo");
        assert_eq!(hso["updatedInput"]["timeout_ms"], 5000);
        assert_eq!(hso["updatedInput"]["extra"], original["extra"]);
    }

    #[test]
    fn allow_emits_nothing_and_deny_maps_reason() {
        let input = json!({ "command": "ls" });
        assert!(format_decision(Decision::Allow, &input).is_none());
        let out = format_decision(Decision::Deny("blocked reason".to_string()), &input).unwrap();
        let hso = &out["hookSpecificOutput"];
        assert_eq!(hso["hookEventName"], "PreToolUse");
        assert_eq!(hso["permissionDecision"], "deny");
        assert_eq!(hso["permissionDecisionReason"], "blocked reason");
        assert!(hso.get("updatedInput").is_none());
    }

    #[test]
    fn malformed_input_allows() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = Path::new("/usr/local/bin/indexio");
        for bad in [
            "",
            "{bad",
            "42",
            "[]",
            "{}",
            r#"{"tool_name": null, "tool_input": {}}"#,
            r#"{"tool_name": "Bash"}"#,
            r#"{"tool_name": "Bash", "tool_input": null}"#,
            r#"{"tool_name": "Bash", "tool_input": []}"#,
        ] {
            assert!(
                decide(bad, tmp.path(), exe).is_none(),
                "should allow: {bad}"
            );
        }
        let plain = json!({"tool_name": "Bash", "tool_input": {"command": "cargo test"}, "cwd": tmp.path()});
        assert!(decide(&plain.to_string(), tmp.path(), exe).is_none());
    }

    #[test]
    fn installer_preserves_groups_config_toml_and_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".codex");
        std::fs::create_dir_all(&root).unwrap();
        let config_toml = root.join("config.toml");
        std::fs::write(&config_toml, "[features]\nhooks = true\n").unwrap();
        let path = root.join("hooks.json");
        let seed = json!({
            "description": "my hooks",
            "hooks": {
                "SessionStart": [{ "matcher": "startup", "hooks": [{ "type": "command", "command": "./sess.sh" }] }],
                "PreToolUse": [
                    {
                        "matcher": "Bash",
                        "hooks": [
                            { "type": "command", "command": "./policy.sh" },
                            { "type": "command", "command": "/old/indexio hook codex" },
                        ],
                    },
                    { "matcher": "Write", "hooks": [{ "type": "command", "command": "./write.sh" }] },
                ],
            },
        });
        std::fs::write(
            &path,
            format!("{}\n", serde_json::to_string_pretty(&seed).unwrap()),
        )
        .unwrap();

        let exe1 = Path::new("/opt/indexio");
        let p = install(&root, exe1, false).unwrap();
        assert_eq!(p, path);
        let first = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["description"], "my hooks");
        assert_eq!(
            v["hooks"]["SessionStart"][0]["hooks"][0]["command"],
            "./sess.sh"
        );
        let pre = v["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 3);
        // sibling hook stays in the user's original narrow group, indexio moves out
        assert_eq!(pre[0]["matcher"], "Bash");
        let handlers = pre[0]["hooks"].as_array().unwrap();
        assert_eq!(handlers.len(), 1);
        assert_eq!(handlers[0]["command"], "./policy.sh");
        // dedicated group with full matcher and timeout
        assert_eq!(pre[1]["matcher"], MATCHER);
        let ours = pre[1]["hooks"].as_array().unwrap();
        assert_eq!(ours.len(), 1);
        assert_eq!(ours[0]["command"], codex_hook_command(exe1, None));
        assert_eq!(ours[0]["type"], "command");
        assert_eq!(ours[0]["timeout"], TIMEOUT_SECS);
        assert_eq!(pre[2]["matcher"], "Write");
        assert_eq!(pre[2]["hooks"][0]["command"], "./write.sh");
        assert_eq!(
            std::fs::read_to_string(&config_toml).unwrap(),
            "[features]\nhooks = true\n"
        );

        // idempotent: second run leaves bytes unchanged and never duplicates
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        // moved binary repairs inside the dedicated group in place
        let exe2 = Path::new("/elsewhere/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), 3);
        assert_eq!(pre2[0]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(pre2[1]["matcher"], MATCHER);
        assert_eq!(pre2[1]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(
            pre2[1]["hooks"][0]["command"],
            codex_hook_command(exe2, None)
        );
        assert_eq!(pre2[1]["hooks"][0]["timeout"], TIMEOUT_SECS);
    }

    #[test]
    fn installer_consolidates_dedicated_groups_and_keeps_unrelated_empty_groups() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".codex");
        std::fs::create_dir_all(&root).unwrap();
        let exe = Path::new("/opt/indexio");
        let seed = json!({
            "hooks": {
                "PreToolUse": [
                    { "matcher": "Read", "hooks": [
                        { "type": "command", "command": "/old/indexio hook codex", "timeout": 60 },
                        { "type": "command", "command": "/older/indexio hook codex" },
                    ] },
                    { "matcher": "Write", "hooks": [] },
                    { "matcher": "Bash", "hooks": [
                        { "type": "command", "command": "indexio hook codex" },
                        { "type": "command", "command": "./other.sh" },
                    ] },
                ],
            },
        });
        std::fs::write(
            root.join("hooks.json"),
            serde_json::to_string_pretty(&seed).unwrap(),
        )
        .unwrap();
        install(&root, exe, false).unwrap();
        let first = std::fs::read_to_string(root.join("hooks.json")).unwrap();
        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 3);
        // ours-only group (index 0) was replaced by one canonical dedicated group
        assert_eq!(pre[0]["matcher"], MATCHER);
        assert_eq!(pre[0]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(pre[0]["hooks"][0]["timeout"], TIMEOUT_SECS);
        assert_eq!(pre[0]["hooks"][0]["command"], codex_hook_command(exe, None));
        // unrelated pre-existing empty group untouched
        assert_eq!(pre[1]["matcher"], "Write");
        assert_eq!(pre[1]["hooks"].as_array().unwrap().len(), 0);
        // mixed group's sibling preserved, indexio removed from it
        assert_eq!(pre[2]["matcher"], "Bash");
        assert_eq!(pre[2]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(pre[2]["hooks"][0]["command"], "./other.sh");

        install(&root, exe, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("hooks.json")).unwrap(),
            first
        );
    }

    #[test]
    fn installer_print_only_and_invalid_json_safety() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("fresh");
        let p = install(&root, Path::new("/usr/bin/indexio"), true).unwrap();
        assert_eq!(p, root.join("hooks.json"));
        assert!(!p.exists());

        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("hooks.json"), "broken{").unwrap();
        assert!(install(&root, Path::new("/usr/bin/indexio"), false).is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("hooks.json")).unwrap(),
            "broken{"
        );
    }

    #[test]
    fn installer_keeps_suffix_lookalikes_in_mixed_groups_and_dedupes_indexio() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".codex");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let keep = [
            "./policy.sh",
            "./run-hook codex",
            "./run-hook antigravity",
            "other-tool hook codex",
            "echo hook codex",
            "indexio hook codex extra",
            "# indexio hook codex",
        ];
        let seed = json!({
            "hooks": {
                "PreToolUse": [
                    {
                        "matcher": "Bash",
                        "hooks": keep.iter().map(|c| json!({"type": "command", "command": c}))
                            .chain(vec![
                                json!({"type": "command", "command": "/old/indexio hook codex"}),
                                json!({"type": "command", "command": "old-indexio hook codex"}),
                            ])
                            .collect::<Vec<_>>()
                    },
                    { "matcher": "Read", "hooks": [{ "type": "command", "command": "indexio hook codex" }] },
                    { "matcher": "Write", "hooks": [{ "type": "command", "command": "./write.sh" }] },
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("/opt/moved indexio/indexio");
        install(&root, exe1, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(
            pre.len(),
            3,
            "sibling group + canonical group + write group"
        );
        let group0 = pre[0]["hooks"].as_array().unwrap();
        assert_eq!(group0.len(), keep.len());
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(group0[i]["command"], json!(expected));
        }
        assert_eq!(pre[1]["matcher"], MATCHER);
        assert_eq!(pre[1]["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(
            pre[1]["hooks"][0]["command"],
            json!(codex_hook_command(exe1, None))
        );
        assert_eq!(pre[2]["matcher"], "Write");

        let exe2 = Path::new("C:/Moved/indexio.exe");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), 3);
        assert_eq!(
            pre2[1]["hooks"][0]["command"],
            json!(codex_hook_command(exe2, None))
        );
        assert_eq!(pre2[0]["hooks"].as_array().unwrap().len(), keep.len());
    }

    #[test]
    fn codex_command_quoting_handles_host_shells() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        assert_eq!(
            codex_hook_command_for(exe, None, true),
            r#"& 'C:/Tools & Bob''s $dir/indexio.exe' hook codex"#
        );
        assert_eq!(
            codex_hook_command_for(exe, None, false),
            r#""C:/Tools & Bob's \$dir/indexio.exe" hook codex"#
        );
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("codex-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "hooks": {
                "PreToolUse": [{
                    "matcher": "Bash",
                    "hooks": [
                        { "type": "command", "command": "./policy.sh" },
                        { "type": "command", "command": "./run-hook codex" },
                        { "type": "command", "command": "old-indexio hook codex" }
                    ]
                }]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["hooks"].as_array().unwrap().len(), 2);
        assert_eq!(pre[0]["hooks"][0]["command"], "./policy.sh");
        assert_eq!(pre[0]["hooks"][1]["command"], "./run-hook codex");
        assert_eq!(pre[1]["matcher"], MATCHER);
        assert_eq!(
            pre[1]["hooks"][0]["command"],
            json!(codex_hook_command(exe, Some(&dd)))
        );
        let cmd = pre[1]["hooks"][0]["command"].as_str().unwrap();
        assert!(is_indexio_hook_command(cmd, "codex"));
        assert!(
            cmd.contains("--data-dir")
                && cmd.find("--data-dir").unwrap() < cmd.rfind("hook codex").unwrap()
        );

        for bad in [
            "[]",
            r#"{"hooks": []}"#,
            r#"{"hooks": {"PreToolUse": "bad"}}"#,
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
