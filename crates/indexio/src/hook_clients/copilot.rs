//! GitHub Copilot `preToolUse` hook adapter (`<exe> hook copilot`).
//!
//! Both native camelCase input (`toolName`/`toolArgs`) and snake_case
//! compatibility input (`tool_name`/`tool_input`) answer with top-level
//! `permissionDecision`/`permissionDecisionReason`/`modifiedArgs`, as documented
//! in the Copilot `preToolUse` decision control reference. Allow, malformed
//! input, timeouts, and panics all emit `{}` so the normal permission flow runs
//! (never `permissionDecision: "allow"`, which would auto-approve).
//!
//! Command hooks fail closed on non-zero exit codes in Copilot, so `run` never
//! propagates an error and never exits non-zero. Installed hook entries use the
//! documented `bash` and `powershell` shell fields rather than `command`:
//! Windows runs hooks in PowerShell, where a quoted executable needs the `&`
//! call operator (and a bare `'path' hook copilot` is a parse error, exit 1).

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root,
    is_indexio_executable_token, is_indexio_hook_command, within_budget,
};

/// Copilot anchors native matchers as `^(?:PATTERN)$` against `toolName`.
/// Native camelCase names are lowercase (`bash`, `powershell`, `grep`, `glob`);
/// PascalCase names cover `PreToolUse` compatibility payloads. `view` is left
/// native: its argument shape is not mapped onto `Read` by the router.
const MATCHER: &str = "bash|powershell|grep|glob|Bash|PowerShell|Read|Grep|Glob";
const TIMEOUT_SECS: u64 = 10;
const REWRITE_REASON: &str = "indexio: answered from the index";

struct NoNative;

impl NativeSearchRouter for NoNative {
    fn route(&mut self, _request: &Request<'_>) -> Option<Decision> {
        None
    }
}

/// Copilot's TypeScript type for `toolArgs` is `unknown` and some surfaces send
/// a JSON-encoded string. Normalize to an argument object for routing and for
/// building an object-valued `modifiedArgs`; unparseable/non-object strings are
/// rejected so the caller emits `{}`.
fn parse_args(value: Option<&Value>) -> Option<Value> {
    match value {
        None | Some(Value::Null) => Some(json!({})),
        Some(v @ Value::Object(_)) => Some(v.clone()),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(v @ Value::Object(_)) => Some(v),
            _ => None,
        },
        Some(_) => None,
    }
}

fn extract_tool(obj: &Map<String, Value>) -> Option<(String, Value)> {
    if let Some(name) = obj
        .get("toolName")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let raw = obj.get("toolArgs").or_else(|| obj.get("tool_input"));
        return parse_args(raw).map(|args| (name.to_string(), args));
    }
    if let Some(name) = obj
        .get("tool_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let raw = obj.get("tool_input").or_else(|| obj.get("toolArgs"));
        return parse_args(raw).map(|args| (name.to_string(), args));
    }
    None
}

fn merged_args(original: &Value, patch: &Value) -> Value {
    match (original.as_object(), patch.as_object()) {
        (_, Some(fields)) => {
            let mut base = original.as_object().cloned().unwrap_or_default();
            for (key, value) in fields {
                base.insert(key.clone(), value.clone());
            }
            Value::Object(base)
        }
        (Some(_), None) => original.clone(),
        (None, None) => json!({}),
    }
}

fn decision_output(decision: Decision, original_args: &Value) -> Value {
    match decision {
        Decision::Allow => json!({}),
        Decision::Deny(reason) => {
            let reason = if reason.trim().is_empty() {
                "blocked by indexio".to_string()
            } else {
                reason
            };
            json!({
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            })
        }
        Decision::Rewrite(patch) => json!({
            "permissionDecision": "allow",
            "permissionDecisionReason": REWRITE_REASON,
            "modifiedArgs": merged_args(original_args, &patch),
        }),
    }
}

/// Copilot's native grep/glob take `paths` (string or array); the router models a
/// single optional `path`. Only a single string or one-element string array maps
/// unambiguously; every other shape is left untouched for the whitelist to pass
/// through natively.
fn route_input(tool_name: &str, args: &Value) -> Value {
    if !matches!(tool_name, "grep" | "Grep" | "glob" | "Glob") {
        return args.clone();
    }
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let Some(paths) = obj.get("paths").filter(|v| !v.is_null()) else {
        return args.clone();
    };
    let single = match paths {
        Value::String(s) => Some(s.clone()),
        Value::Array(items) if items.len() == 1 => items[0].as_str().map(str::to_string),
        _ => None,
    };
    let Some(single) = single else {
        return args.clone();
    };
    if obj
        .get("path")
        .is_some_and(|existing| !existing.is_null() && existing.as_str() != Some(&single))
    {
        return args.clone();
    }
    let mut out = obj.clone();
    out.remove("paths");
    out.insert("path".to_string(), Value::String(single));
    Value::Object(out)
}

fn try_decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Option<Value> {
    let obj = value.as_object()?;
    let (tool_name, args) = extract_tool(obj)?;
    let original_args = args.clone();
    let routed_args = route_input(&tool_name, &args);
    let cwd = router::absolute_cwd(obj.get("cwd"));
    let session_id = router::session_id(value).map(str::to_string);
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();

    let decision = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        within_budget(move || {
            let mut native = NoNative;
            let request = Request {
                client: router::Client::Copilot,
                tool_name: &tool_name,
                tool_input: &routed_args,
                cwd: &cwd,
                session_id: session_id.as_deref(),
            };
            router::route(&mut native, &data_dir, &exe, &request)
        })
    }))
    .ok()
    .flatten()
    .unwrap_or(Decision::Allow);

    Some(decision_output(decision, &original_args))
}

fn decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Value {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_decide_value(data_dir, exe, value)
    }))
    .ok()
    .flatten()
    .unwrap_or_else(|| json!({}))
}

fn answer(data_dir: &Path, exe: &Path, input: &str) -> Value {
    match serde_json::from_str::<Value>(input) {
        Ok(value) => decide_value(data_dir, exe, &value),
        Err(_) => json!({}),
    }
}

/// Entry point for `indexio hook copilot`. Always exits 0 and emits a single
/// valid JSON object on stdout; `{}` on allow/malformed/timeout/panic paths.
pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    let output = if std::io::stdin().read_to_string(&mut input).is_err() {
        json!({})
    } else {
        answer(data_dir, exe, &input)
    };
    let text = serde_json::to_string(&output).unwrap_or_else(|_| "{}".to_string());
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(text.as_bytes());
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
    Ok(())
}

fn sh_quote(path: &str) -> String {
    if !path.is_empty()
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&b))
    {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', r"'\''"))
    }
}

/// POSIX shell form for the documented `bash` field. Forward slashes work in
/// Git Bash/MSYS as well as Linux/macOS shells.
fn bash_command(exe: &Path) -> String {
    bash_command_with_data_dir(exe, None)
}

fn bash_command_with_data_dir(exe: &Path, data_dir: Option<&Path>) -> String {
    let path = exe.to_string_lossy().replace('\\', "/");
    let mut out = sh_quote(&path);
    if let Some(dd) = data_dir {
        out.push_str(&format!(
            " --data-dir {}",
            sh_quote(&dd.to_string_lossy().replace('\\', "/"))
        ));
    }
    out.push_str(" hook copilot");
    out
}

/// PowerShell form for the documented `powershell` field: `&` is required for
/// a quoted command path, and `'` inside a single-quoted literal doubles.
fn powershell_command(exe: &Path) -> String {
    powershell_command_with_data_dir(exe, None)
}

fn powershell_command_with_data_dir(exe: &Path, data_dir: Option<&Path>) -> String {
    let path = exe.to_string_lossy().replace('\\', "/");
    let mut out = format!("& '{}'", path.replace('\'', "''"));
    if let Some(dd) = data_dir {
        let d = dd.to_string_lossy().replace('\\', "/").replace('\'', "''");
        out.push_str(&format!(" --data-dir '{d}'"));
    }
    out.push_str(" hook copilot");
    out
}

fn is_our_entry(value: &Value) -> bool {
    for key in ["command", "bash", "powershell"] {
        if value
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|cmd| is_indexio_hook_command(cmd, "copilot"))
        {
            return true;
        }
    }
    if let (Some(exec), Some(args)) = (
        value.get("exec").and_then(Value::as_str),
        value.get("args").and_then(Value::as_array),
    ) {
        let n = args.len();
        if n >= 2
            && is_indexio_executable_token(exec)
            && args[n - 2].as_str() == Some("hook")
            && args[n - 1].as_str() == Some("copilot")
        {
            return true;
        }
    }
    false
}

fn update_config(
    config: &mut Value,
    exe: &Path,
    data_dir: Option<&Path>,
    path: &Path,
) -> anyhow::Result<()> {
    let root_ref = check_json_object_root(config, path)?;
    check_json_object_field(root_ref, "hooks", path)?;
    if let Some(hooks) = root_ref.get("hooks").and_then(Value::as_object) {
        check_json_array_field(hooks, "preToolUse", path)?;
    }
    let root = config.as_object_mut().expect("validated object root");
    root.insert("version".to_string(), json!(1));
    let hooks = root.entry("hooks").or_insert_with(|| json!({}));
    let hooks_map = hooks.as_object_mut().expect("validated hooks object");
    let pre = hooks_map.entry("preToolUse").or_insert_with(|| json!([]));
    let list = pre.as_array_mut().expect("validated preToolUse array");
    list.retain(|item| !is_our_entry(item));
    // Never combine `exec` with shell fields, and omit `command` so its
    // fallback copy cannot override our explicit per-shell commands.
    let (bash, powershell) = match data_dir {
        Some(dd) => (
            bash_command_with_data_dir(exe, Some(dd)),
            powershell_command_with_data_dir(exe, Some(dd)),
        ),
        None => (bash_command(exe), powershell_command(exe)),
    };
    list.push(json!({
        "type": "command",
        "matcher": MATCHER,
        "bash": bash,
        "powershell": powershell,
        "timeoutSec": TIMEOUT_SECS,
    }));
    Ok(())
}

/// Install (or repair) `<exe> hook copilot` in `<config_root>/hooks/indexio.json`,
/// where `config_root` is `.github` (project) or `~/.copilot` (user). Existing
/// hooks in the file are preserved. Returns the written (or previewed) path.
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
    let path = config_root.join("hooks").join("indexio.json");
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
    update_config(&mut config, exe, data_dir, &path)?;
    let rendered = format!("{}\n", serde_json::to_string_pretty(&config)?);

    if print_only {
        println!("{rendered}");
        return Ok(path);
    }
    if existing_text.as_deref() == Some(rendered.as_str()) {
        println!("{}: indexio Copilot hook already installed", path.display());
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
    fn fixture_uses_lowercase_native_tool_and_matches_anchored_matcher() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/hooks/copilot.json")).unwrap();
        let tool_name = fixture["toolName"].as_str().unwrap();
        assert_eq!(tool_name, "bash");
        assert!(fixture["toolArgs"].is_object());

        let anchored = regex::Regex::new(&format!("^(?:{MATCHER})$")).unwrap();
        for matched in [
            "bash",
            "powershell",
            "grep",
            "glob",
            "Bash",
            "PowerShell",
            "Grep",
            "Glob",
            "Read",
            tool_name,
        ] {
            assert!(anchored.is_match(matched), "matcher must match {matched}");
        }
        for skipped in ["view", "ReadFile", "bashExtra", "mybash"] {
            assert!(
                !anchored.is_match(skipped),
                "anchored matcher must skip {skipped}"
            );
        }
    }

    #[test]
    fn grep_glob_paths_normalize_single_paths_only() {
        for paths in [json!("src"), json!(["src"])] {
            let out = route_input("grep", &json!({"pattern": "foo", "paths": paths}));
            assert_eq!(out, json!({"pattern": "foo", "path": "src"}));
        }
        let glob = route_input("Glob", &json!({"pattern": "**/*.rs", "paths": ["src"]}));
        assert_eq!(glob, json!({"pattern": "**/*.rs", "path": "src"}));
        for original in [
            json!({"pattern": "foo", "paths": ["a", "b"]}),
            json!({"pattern": "foo", "paths": []}),
            json!({"pattern": "foo", "paths": [7]}),
            json!({"pattern": "foo", "paths": 42}),
            json!({"pattern": "foo", "path": "other", "paths": "src"}),
        ] {
            assert_eq!(route_input("grep", &original), original);
        }
    }

    #[test]
    fn rewrite_emits_top_level_modified_args_preserving_full_args_both_modes() {
        let original = json!({
            "command": "rg foo src",
            "timeout": 5000,
            "description": "search foo",
            "extra": { "nested": [1, 2, 3] }
        });
        let out = decision_output(
            Decision::Rewrite(json!({ "command": "indexio tool code_grep foo" })),
            &original,
        );
        assert_eq!(out["permissionDecision"], "allow");
        assert_eq!(out["modifiedArgs"]["command"], "indexio tool code_grep foo");
        assert_eq!(out["modifiedArgs"]["timeout"], 5000);
        assert_eq!(out["modifiedArgs"]["description"], "search foo");
        assert_eq!(out["modifiedArgs"]["extra"], original["extra"]);
        assert!(out.get("hookSpecificOutput").is_none());
        assert!(out.get("updatedInput").is_none());

        // Snake_case compatibility extraction takes the exact same output path.
        let compat_input = json!({ "tool_name": "bash", "tool_input": original });
        let (name, parsed_args) = extract_tool(compat_input.as_object().unwrap()).unwrap();
        assert_eq!(name, "bash");
        let compat_out = decision_output(
            Decision::Rewrite(json!({ "command": "rewritten" })),
            &parsed_args,
        );
        assert_eq!(compat_out["modifiedArgs"]["description"], "search foo");
        assert_eq!(compat_out["modifiedArgs"]["timeout"], 5000);
        assert!(compat_out.get("hookSpecificOutput").is_none());
    }

    #[test]
    fn allow_and_all_malformed_paths_emit_empty_object() {
        assert_eq!(
            decision_output(Decision::Allow, &json!({ "a": 1 })),
            json!({})
        );

        let tmp = tempfile::tempdir().unwrap();
        let exe = Path::new("/usr/bin/indexio");
        for bad in [
            "",
            "{not json",
            "null",
            "42",
            "[]",
            r#"{}"#,
            r#"{"toolName": 7, "toolArgs": {}}"#,
            r#"{"toolName": "", "toolArgs": {}}"#,
            r#"{"toolName": "bash", "toolArgs": null}"#,
            r#"{"toolName": "bash", "toolArgs": "oops"}"#,
            r#"{"toolName": "bash", "toolArgs": "42"}"#,
            r#"{"toolName": "bash", "toolArgs": "[1,2]"}"#,
            r#"{"toolName": "bash", "toolArgs": 123}"#,
            r#"{"tool_name": null, "tool_input": {}}"#,
            r#"{"tool_name": "bash", "tool_input": [1]}"#,
            r#"{"tool_name": "bash", "tool_input": "{broken"}"#,
        ] {
            assert_eq!(
                answer(tmp.path(), exe, bad),
                json!({}),
                "expected empty object for {bad:?}"
            );
        }
        // Non-decision Allow decision from the router (e.g. timeout fallback).
        assert_eq!(
            decide_value(
                tmp.path(),
                exe,
                &json!({"toolName": "bash", "toolArgs": {"command": "cargo test"}})
            ),
            json!({})
        );
    }

    #[test]
    fn stringified_tool_args_parse_and_keep_all_fields_on_rewrite() {
        let encoded = json!({
            "toolName": "bash",
            "toolArgs": r#"{"command":"rg foo","description":"keep me","timeout":42,"meta":{"a":[1,2]}}"#,
            "cwd": "/repo"
        });
        let (_, parsed) = extract_tool(encoded.as_object().unwrap()).unwrap();
        assert!(parsed.is_object());
        let merged = merged_args(&parsed, &json!({ "command": "rewritten" }));
        assert_eq!(merged["command"], "rewritten");
        assert_eq!(merged["description"], "keep me");
        assert_eq!(merged["timeout"], 42);
        assert_eq!(merged["meta"], json!({ "a": [1, 2] }));

        let compat = json!({
            "tool_name": "Bash",
            "tool_input": r#"{"command":"cat a.rs","timeout":7}"#
        });
        let (name, parsed_compat) = extract_tool(compat.as_object().unwrap()).unwrap();
        assert_eq!(name, "Bash");
        assert_eq!(parsed_compat["timeout"], 7);
    }

    #[test]
    fn deny_uses_top_level_deny_and_required_reason() {
        let deny = decision_output(Decision::Deny("blocked by policy".into()), &json!({}));
        assert_eq!(
            deny,
            json!({
                "permissionDecision": "deny",
                "permissionDecisionReason": "blocked by policy"
            })
        );
        let empty_reason = decision_output(Decision::Deny("  ".into()), &json!({}));
        assert_eq!(empty_reason["permissionDecision"], "deny");
        assert_eq!(
            empty_reason["permissionDecisionReason"],
            "blocked by indexio"
        );
    }

    #[test]
    fn command_forms_handle_spaced_and_apostrophe_paths() {
        let plain = Path::new("/usr/local/bin/indexio");
        assert_eq!(bash_command(plain), "/usr/local/bin/indexio hook copilot");
        assert_eq!(
            powershell_command(plain),
            "& '/usr/local/bin/indexio' hook copilot"
        );

        let spaced = Path::new("C:/Program Files/indexio.exe");
        assert_eq!(
            bash_command(spaced),
            "'C:/Program Files/indexio.exe' hook copilot"
        );
        assert_eq!(
            powershell_command(spaced),
            "& 'C:/Program Files/indexio.exe' hook copilot"
        );

        let apostrophe = Path::new("C:/Bob's Tools/indexio.exe");
        assert_eq!(
            bash_command(apostrophe),
            r"'C:/Bob'\''s Tools/indexio.exe' hook copilot"
        );
        assert_eq!(
            powershell_command(apostrophe),
            "& 'C:/Bob''s Tools/indexio.exe' hook copilot"
        );

        let backslash_win = Path::new(r"C:\Program Files\indexio.exe");
        assert_eq!(
            powershell_command(backslash_win),
            "& 'C:/Program Files/indexio.exe' hook copilot"
        );
    }

    #[test]
    fn installer_is_idempotent_preserves_hooks_and_avoids_shell_fallback_bugs() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".github");
        let hooks_dir = root.join("hooks");
        std::fs::create_dir_all(&hooks_dir).unwrap();
        let path = hooks_dir.join("indexio.json");
        let seed = json!({
            "version": 1,
            "custom": "keep-me",
            "hooks": {
                "sessionStart": [{ "type": "command", "command": "./start.sh" }],
                "preToolUse": [
                    { "type": "command", "matcher": "Edit", "command": "./guard.sh" },
                    { "type": "command", "matcher": "bash", "command": "/old/indexio hook copilot" },
                    { "type": "command", "exec": "/old/indexio", "args": ["hook", "copilot"] }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("C:/Program Files/indexio.exe");
        let returned = install(&root, exe1, false).unwrap();
        assert_eq!(returned, path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["version"], 1);
        assert_eq!(v["custom"], "keep-me");
        assert_eq!(v["hooks"]["sessionStart"][0]["command"], "./start.sh");
        let pre = v["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0]["command"], "./guard.sh");
        let entry = &pre[1];
        assert_eq!(entry["type"], "command");
        assert_eq!(entry["matcher"], MATCHER);
        assert_eq!(entry["timeoutSec"], TIMEOUT_SECS);
        assert_eq!(entry["bash"], "'C:/Program Files/indexio.exe' hook copilot");
        assert_eq!(
            entry["powershell"],
            "& 'C:/Program Files/indexio.exe' hook copilot"
        );
        assert!(entry.get("command").is_none());
        assert!(entry.get("exec").is_none());
        // `hook_clients::doctor` checks the serialized file for `hook copilot`.
        assert!(serde_json::to_string(entry)
            .unwrap()
            .contains("hook copilot"));

        let exe2 = Path::new("/opt/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), 2);
        assert_eq!(pre2[1]["bash"], "/opt/indexio hook copilot");
        assert_eq!(pre2[1]["powershell"], "& '/opt/indexio' hook copilot");

        let fresh_root = tmp.path().join("fresh-github");
        let preview = install(&fresh_root, exe1, true).unwrap();
        assert_eq!(preview, fresh_root.join("hooks").join("indexio.json"));
        assert!(!preview.exists());
        assert!(!fresh_root.join("hooks").exists());

        std::fs::write(&path, "broken{").unwrap();
        assert!(install(&root, exe1, false).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "broken{");
    }

    #[test]
    fn installer_keeps_lookalike_commands_and_non_indexio_exec_args() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".github");
        let path = root.join("hooks").join("indexio.json");
        let keep = json!([
            { "type": "command", "command": "./guard.sh" },
            { "type": "command", "command": "./run-hook copilot" },
            { "type": "command", "command": "./my-hook copilot" },
            { "type": "command", "command": "other-tool hook copilot" },
            { "type": "command", "command": "echo hook copilot" },
            { "type": "command", "command": "# hook copilot indexio" },
            { "type": "command", "command": "indexio hook copilot && ./notify.sh" },
            { "type": "command", "exec": "./run-hook", "args": ["hook", "copilot"] },
            { "type": "command", "exec": "/opt/other", "args": ["hook", "copilot"] },
            { "type": "command", "exec": "/old/indexio", "args": ["hook", "copilot", "--extra"] },
        ]);
        let ours_dupes = json!([
            { "type": "command", "command": "old-indexio hook copilot" },
            { "type": "command", "bash": "'/old/indexio' hook copilot" },
            { "type": "command", "powershell": "& 'C:/old/indexio.exe' hook copilot" },
            { "type": "command", "exec": "/old/indexio", "args": ["hook", "copilot"] },
            { "type": "command", "exec": "/old/indexio", "args": ["--data-dir", "/x", "hook", "copilot"] },
        ]);
        let mut entries = keep.as_array().unwrap().clone();
        entries.extend(ours_dupes.as_array().unwrap().clone());
        let seed = json!({ "version": 1, "hooks": { "preToolUse": entries } });
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();

        let exe1 = Path::new("C:/New Home/indexio.exe");
        install(&root, exe1, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe1, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let pre = v["hooks"]["preToolUse"].as_array().unwrap();
        let keep_len = keep.as_array().unwrap().len();
        assert_eq!(pre.len(), keep_len + 1);
        for (i, item) in keep.as_array().unwrap().iter().enumerate() {
            assert_eq!(&pre[i], item, "survivor {i} must be untouched");
        }
        let canonical = &pre[keep_len];
        assert_eq!(canonical["bash"], bash_command(exe1));
        assert_eq!(canonical["powershell"], powershell_command(exe1));
        assert_eq!(canonical["matcher"], MATCHER);
        assert!(canonical.get("exec").is_none());

        let exe2 = Path::new("/moved/indexio");
        install(&root, exe2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let pre2 = v2["hooks"]["preToolUse"].as_array().unwrap();
        assert_eq!(pre2.len(), keep_len + 1);
        assert_eq!(pre2[keep_len]["bash"], bash_command(exe2));
        assert_eq!(pre2[keep_len]["powershell"], powershell_command(exe2));
        for (i, item) in keep.as_array().unwrap().iter().enumerate() {
            assert_eq!(&pre2[i], item);
        }
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("copilot-dd");
        let path = root.join("hooks").join("indexio.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "version": 1,
            "hooks": {
                "preToolUse": [
                    { "type": "command", "command": "./guard.sh" },
                    { "type": "command", "command": "./run-hook copilot" },
                    { "type": "command", "command": "old-indexio hook copilot" }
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
        assert_eq!(pre.len(), 3);
        assert_eq!(pre[0]["command"], "./guard.sh");
        assert_eq!(pre[1]["command"], "./run-hook copilot");
        let entry = &pre[2];
        assert_eq!(entry["bash"], bash_command_with_data_dir(exe, Some(&dd)));
        assert_eq!(
            entry["powershell"],
            powershell_command_with_data_dir(exe, Some(&dd))
        );
        assert!(entry.get("command").is_none());
        for key in ["bash", "powershell"] {
            let cmd = entry[key].as_str().unwrap();
            assert!(is_indexio_hook_command(cmd, "copilot"), "{cmd}");
            assert!(cmd.find("--data-dir").unwrap() < cmd.rfind("hook copilot").unwrap());
        }

        for bad in ["[]", r#"{"hooks": []}"#, r#"{"hooks": {"preToolUse": 5}}"#] {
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
