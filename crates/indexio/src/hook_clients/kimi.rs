//! Kimi Code CLI hook adapter: `indexio hook kimi` and `config.toml` installation.
//! Wire format and hook config fields:
//! https://www.kimi.com/code/docs/en/kimi-code-cli/customization/hooks.html

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{self, Decision, NativeSearchRouter, Request};
use crate::hook::{cmd_hook_command_with_data_dir, hook_command, sh_hook_command, within_budget};

const START_MARKER: &str = "# >>> indexio hooks >>>";
const END_MARKER: &str = "# <<< indexio hooks <<<";

struct NoNative;

impl NativeSearchRouter for NoNative {
    fn route(&mut self, _: &Request<'_>) -> Option<Decision> {
        None
    }
}

pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut raw = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut raw).is_err() {
        return Ok(());
    }
    if let Some(response) = response_for_payload(data_dir, exe, &raw) {
        println!("{response}");
    }
    Ok(())
}

/// Kimi Read uses `path`, `line_offset` (0 or 1 = first line, negative = tail),
/// `n_lines`, `column_offset`, and `max_chars`. Convert only exact forward line
/// ranges into the router's `offset`/`limit`; anything unsupported or ambiguous
/// stays unnormalized so the core whitelist runs it natively.
fn route_input(tool_name: &str, tool_input: &Value) -> Value {
    if !matches!(tool_name, "Read" | "read") {
        return tool_input.clone();
    }
    let Some(obj) = tool_input.as_object() else {
        return tool_input.clone();
    };
    let non_null = |keys: &[&str]| {
        keys.iter()
            .filter_map(|key| obj.get(*key).filter(|value| !value.is_null()))
            .collect::<Vec<_>>()
    };
    let starts = non_null(&["line_offset", "offset", "StartLine"]);
    let mut line_offset: Option<i64> = None;
    for value in starts {
        let Some(n) = value.as_i64() else {
            return tool_input.clone();
        };
        if line_offset.is_some_and(|prev| prev != n) {
            return tool_input.clone();
        }
        line_offset = Some(n);
    }
    if line_offset.is_some_and(|n| n < 0) {
        return tool_input.clone();
    }
    if let Some(column) = obj.get("column_offset").filter(|v| !v.is_null()) {
        if column.as_u64() != Some(0) {
            return tool_input.clone();
        }
    }
    if let Some(max_chars) = obj.get("max_chars").filter(|v| !v.is_null()) {
        if max_chars.as_u64().is_none() {
            return tool_input.clone();
        }
    }
    let limits = non_null(&["n_lines", "limit", "line_count"]);
    let mut limit: Option<u64> = None;
    for value in limits {
        let Some(n) = value.as_u64() else {
            return tool_input.clone();
        };
        if limit.is_some_and(|prev| prev != n) {
            return tool_input.clone();
        }
        limit = Some(n);
    }
    let Some(limit) = limit else {
        return tool_input.clone();
    };

    let mut out = obj.clone();
    for key in [
        "line_offset",
        "offset",
        "StartLine",
        "n_lines",
        "line_count",
        "column_offset",
    ] {
        out.remove(key);
    }
    if let Some(n) = line_offset {
        out.insert("offset".to_string(), Value::from(n.max(1) as u64));
    }
    out.insert("limit".to_string(), Value::from(limit));
    Value::Object(out)
}

fn response_for_payload(data_dir: &Path, exe: &Path, raw: &str) -> Option<Value> {
    let payload: Value = serde_json::from_str(raw).ok()?;
    let tool_name = payload.get("tool_name")?.as_str()?.to_owned();
    let tool_input = payload
        .get("tool_input")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let cwd = router::absolute_cwd(payload.get("cwd"));
    let session_id = router::session_id(&payload).map(str::to_string);

    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();
    let input_for_route = route_input(&tool_name, &tool_input);
    let decision = within_budget(move || {
        let req = Request {
            client: router::Client::Kimi,
            tool_name: &tool_name,
            tool_input: &input_for_route,
            cwd: &cwd,
            session_id: session_id.as_deref(),
        };
        router::route(&mut NoNative, &data_dir, &exe, &req)
    })
    .unwrap_or(Decision::Allow);

    response_for_decision(&decision, &tool_input)
}

fn response_for_decision(decision: &Decision, tool_input: &Value) -> Option<Value> {
    let specific = match decision {
        Decision::Allow => return None,
        Decision::Rewrite(patch) => {
            let patch_obj = patch.as_object()?;
            let mut merged = match tool_input.as_object() {
                Some(obj) => obj.clone(),
                None => Map::new(),
            };
            for (k, v) in patch_obj {
                merged.insert(k.clone(), v.clone());
            }
            json!({
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "updatedInput": Value::Object(merged),
            })
        }
        Decision::Deny(reason) => {
            json!({
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            })
        }
    };
    Some(json!({ "hookSpecificOutput": specific }))
}

pub fn install(config_root: &Path, exe: &Path, print_only: bool) -> anyhow::Result<PathBuf> {
    let block = render_block(exe);
    install_block(config_root, &block, print_only)
}

pub fn install_with_data_dir(
    config_root: &Path,
    exe: &Path,
    data_dir: &Path,
    print_only: bool,
) -> anyhow::Result<PathBuf> {
    let block = render_block_with_data_dir(exe, data_dir);
    install_block(config_root, &block, print_only)
}

fn install_block(config_root: &Path, block: &str, print_only: bool) -> anyhow::Result<PathBuf> {
    let path = config_root.join("config.toml");
    let existing = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    if print_only {
        print!("{block}");
        return Ok(path);
    }
    let updated = merge_block(&existing, block)?;
    if updated != existing {
        std::fs::create_dir_all(config_root)?;
        std::fs::write(&path, updated)?;
    }
    Ok(path)
}

fn render_block(exe: &Path) -> String {
    render_block_command(&hook_command(exe, "hook kimi"))
}

pub(crate) fn render_block_with_data_dir(exe: &Path, data_dir: &Path) -> String {
    render_block_command(&kimi_hook_command(exe, Some(data_dir)))
}

pub(crate) fn merge_block_with_data_dir(
    existing: &str,
    exe: &Path,
    data_dir: &Path,
) -> anyhow::Result<String> {
    merge_block(existing, &render_block_with_data_dir(exe, data_dir))
}

fn render_block_command(command: &str) -> String {
    let command = toml_basic_string(command);
    format!(
        "{START_MARKER}\n[[hooks]]\nevent = \"PreToolUse\"\nmatcher = \"Bash|PowerShell|Grep|Glob|Read\"\ncommand = {command}\ntimeout = 10\n{END_MARKER}\n"
    )
}

pub(crate) fn kimi_hook_command(exe: &Path, data_dir: Option<&Path>) -> String {
    kimi_hook_command_for(exe, data_dir, cfg!(windows))
}

fn kimi_hook_command_for(exe: &Path, data_dir: Option<&Path>, windows: bool) -> String {
    if windows {
        cmd_hook_command_with_data_dir(exe, data_dir, "kimi")
    } else {
        sh_hook_command(exe, data_dir, "kimi")
    }
}

fn toml_basic_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn merge_block(existing: &str, block: &str) -> anyhow::Result<String> {
    let mut offset = 0usize;
    for line in existing.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']).trim() == START_MARKER {
            let start = offset;
            let mut inner_offset = offset + line.len();
            for end_line in existing[inner_offset..].split_inclusive('\n') {
                let line_end = inner_offset + end_line.len();
                if end_line.trim_end_matches(['\r', '\n']).trim() == END_MARKER {
                    let mut out = String::with_capacity(existing.len() + block.len());
                    out.push_str(&existing[..start]);
                    out.push_str(block);
                    out.push_str(&existing[line_end..]);
                    return Ok(out);
                }
                inner_offset = line_end;
            }
            anyhow::bail!(
                "config.toml has an unterminated indexio hook block ({START_MARKER} without {END_MARKER}); remove the orphaned hook lines or close the marker before reinstalling"
            );
        }
        offset += line.len();
    }

    let mut out = String::with_capacity(existing.len() + block.len() + 2);
    out.push_str(existing);
    if !existing.is_empty() {
        if !existing.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str(block);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_preserves_unrelated_tool_input_fields() {
        let original = json!({
            "command": "cat src/lib.rs",
            "timeout": 30,
            "description": "read lib",
            "extra": { "nested": [1, 2] }
        });
        let decision = Decision::rewrite_command("indexio tool outline src/lib.rs".to_string());
        let out = response_for_decision(&decision, &original).expect("rewrite output");
        let specific = &out["hookSpecificOutput"];
        assert_eq!(specific["hookEventName"], "PreToolUse");
        assert_eq!(specific["permissionDecision"], "allow");
        assert_eq!(
            specific["updatedInput"],
            json!({
                "command": "indexio tool outline src/lib.rs",
                "timeout": 30,
                "description": "read lib",
                "extra": { "nested": [1, 2] }
            })
        );
    }

    #[test]
    fn read_route_input_maps_only_exact_forward_ranges() {
        let zero = route_input(
            "Read",
            &json!({"path": "src/lib.rs", "line_offset": 0, "n_lines": 80}),
        );
        assert_eq!(
            zero,
            json!({"path": "src/lib.rs", "offset": 1, "limit": 80})
        );
        let pos = route_input(
            "Read",
            &json!({"path": "src/lib.rs", "line_offset": 12, "n_lines": 61, "column_offset": 0, "max_chars": 100000}),
        );
        assert_eq!(pos["offset"], 12);
        assert_eq!(pos["limit"], 61);
        assert_eq!(pos["max_chars"], 100000);
        assert!(pos.get("line_offset").is_none() && pos.get("n_lines").is_none());

        assert_eq!(
            route_input(
                "Read",
                &json!({"path": "a.rs", "line_offset": 1, "n_lines": 20})
            )["limit"],
            20
        );

        for original in [
            json!({"path": "a.rs", "line_offset": -20, "n_lines": 80}),
            json!({"path": "a.rs", "line_offset": 0, "n_lines": 80, "column_offset": 3}),
            json!({"path": "a.rs", "line_offset": 5, "offset": 9, "n_lines": 80}),
            json!({"path": "a.rs", "line_offset": 1, "n_lines": 80, "max_chars": "lots"}),
        ] {
            assert_eq!(route_input("Read", &original), original, "{original}");
        }
        assert_eq!(
            route_input("Bash", &json!({"line_offset": 1})),
            json!({"line_offset": 1})
        );
    }

    #[test]
    fn deny_maps_reason_and_allow_and_bad_rewrite_emit_nothing() {
        let deny = Decision::Deny("use the index instead".to_string());
        let out = response_for_decision(&deny, &json!({"command": "rm -rf x"})).unwrap();
        assert_eq!(out["hookSpecificOutput"]["permissionDecision"], "deny");
        assert_eq!(
            out["hookSpecificOutput"]["permissionDecisionReason"],
            "use the index instead"
        );
        assert!(out["hookSpecificOutput"].get("updatedInput").is_none());

        assert!(response_for_decision(&Decision::Allow, &json!({})).is_none());
        let bad = Decision::Rewrite(json!("not an object"));
        assert!(response_for_decision(&bad, &json!({"command": "x"})).is_none());
    }

    #[test]
    fn malformed_and_non_shell_input_is_allow() {
        let tmp = tempfile::tempdir().unwrap();
        for raw in [
            "",
            "not json",
            "{",
            "null",
            "[1,2]",
            "{}",
            r#"{"tool_name": 42}"#,
            r#"{"tool_name": "Read", "tool_input": {"file_path": "Cargo.toml"}}"#,
            r#"{"tool_name": "Bash", "tool_input": {}}"#,
        ] {
            assert!(
                response_for_payload(tmp.path(), Path::new("indexio"), raw).is_none(),
                "payload: {raw}"
            );
        }
    }

    #[test]
    fn install_is_idempotent_and_preserves_unrelated_toml() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("config.toml");
        let prefix = "default_model = \"kimi-k2\"\n\n[provider.openai]\nbase_url = \"https://api.example.com/v1\"\napi_key_env = \"KEY\"\n";
        std::fs::write(&config, prefix).unwrap();

        let path = install(
            tmp.path(),
            Path::new(r"C:\Program Files\indexio\indexio.exe"),
            false,
        )
        .unwrap();
        assert_eq!(path, config);
        let once = std::fs::read_to_string(&config).unwrap();
        assert!(once.starts_with(prefix));
        assert!(once.contains(
            "[[hooks]]\nevent = \"PreToolUse\"\nmatcher = \"Bash|PowerShell|Grep|Glob|Read\"\n"
        ));
        assert!(once.contains(
            "command = \"\\\"C:/Program Files/indexio/indexio.exe\\\" hook kimi\"\ntimeout = 10\n"
        ));

        install(
            tmp.path(),
            Path::new(r"C:\Program Files\indexio\indexio.exe"),
            false,
        )
        .unwrap();
        let twice = std::fs::read_to_string(&config).unwrap();
        assert_eq!(once, twice);

        install(tmp.path(), Path::new("/usr/local/bin/indexio"), false).unwrap();
        let moved = std::fs::read_to_string(&config).unwrap();
        assert_eq!(moved.matches(START_MARKER).count(), 1);
        assert_eq!(moved.matches(END_MARKER).count(), 1);
        assert!(moved.starts_with(prefix));
        assert!(moved.contains("command = \"/usr/local/bin/indexio hook kimi\""));
    }

    #[test]
    fn orphaned_start_marker_fails_without_writes_or_losing_unrelated_toml() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("config.toml");
        let orphaned = format!(
            "default_model = \"kimi-k2\"\n\n{START_MARKER}\n[[hooks]]\nevent = \"PreToolUse\"\ncommand = \"old-indexio hook kimi\"\n\n[provider.openai]\nbase_url = \"https://api.example.com/v1\"\n"
        );
        std::fs::write(&config, &orphaned).unwrap();

        let err = merge_block(&orphaned, &render_block(Path::new("indexio"))).unwrap_err();
        assert!(
            err.to_string().contains("unterminated indexio hook block"),
            "{err}"
        );

        let err = install(tmp.path(), Path::new("/usr/bin/indexio"), false).unwrap_err();
        assert!(err.to_string().contains(START_MARKER), "{err}");
        assert_eq!(std::fs::read_to_string(&config).unwrap(), orphaned);

        let closed = orphaned.replacen(
            "\n\n[provider.openai]",
            &format!("\n{END_MARKER}\n\n[provider.openai]"),
            1,
        );
        std::fs::write(&config, &closed).unwrap();
        install(tmp.path(), Path::new("/usr/bin/indexio"), false).unwrap();
        let updated = std::fs::read_to_string(&config).unwrap();
        assert_eq!(updated.matches(START_MARKER).count(), 1);
        assert_eq!(updated.matches(END_MARKER).count(), 1);
        assert!(!updated.contains("old-indexio hook kimi"));
        assert!(updated.contains("[provider.openai]"));
    }

    #[test]
    fn print_only_does_not_write() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("nested");
        let path = install(&root, Path::new("/usr/bin/indexio"), true).unwrap();
        assert_eq!(path, root.join("config.toml"));
        assert!(!path.exists());
        assert!(!root.exists());
    }

    #[test]
    fn render_block_quotes_special_paths_safely_in_toml_and_sh() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        let block = render_block(exe);
        let parsed: toml::Value = toml::from_str(&block).unwrap();
        let cmd = parsed["hooks"][0]["command"].as_str().unwrap();
        assert_eq!(cmd, r#""C:/Tools & Bob's \$dir/indexio.exe" hook kimi"#);
        assert_eq!(hook_command(exe, "hook kimi"), cmd);
    }

    #[test]
    fn install_with_data_dir_uses_cmd_on_windows_and_posix_elsewhere() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        let dd = Path::new(r"C:\Data & Bob's $stash\dir");
        let win = kimi_hook_command_for(exe, Some(dd), true);
        assert_eq!(
            win,
            r#""C:/Tools & Bob's $dir/indexio.exe" --data-dir "C:/Data & Bob's $stash/dir" hook kimi"#
        );
        assert!(!win.contains(r"\$"));
        let posix = kimi_hook_command_for(exe, Some(dd), false);
        assert_eq!(
            posix,
            r#""C:/Tools & Bob's \$dir/indexio.exe" --data-dir "C:/Data & Bob's \$stash/dir" hook kimi"#
        );

        let tmp = tempfile::tempdir().unwrap();
        install_with_data_dir(tmp.path(), exe, dd, false).unwrap();
        let text = std::fs::read_to_string(tmp.path().join("config.toml")).unwrap();
        let doc: toml::Value = toml::from_str(&text).unwrap();
        let cmd = doc["hooks"][0]["command"].as_str().unwrap();
        assert_eq!(cmd, kimi_hook_command(exe, Some(dd)));
        assert!(crate::hook::is_indexio_hook_command(cmd, "kimi"));
        install_with_data_dir(tmp.path(), exe, dd, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("config.toml")).unwrap(),
            text
        );
    }
}
