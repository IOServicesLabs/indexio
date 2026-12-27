use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_indexio")
}

fn invoke(exe: &str, data: &Path, root: &Path, hook: &str, input: &str) -> Output {
    invoke_env(exe, data, root, hook, input, &[])
}

fn invoke_env(
    exe: &str,
    data: &Path,
    root: &Path,
    hook: &str,
    input: &str,
    envs: &[(String, String)],
) -> Output {
    let mut command = Command::new(exe);
    command
        .arg("--data-dir")
        .arg(data)
        .args(["hook", hook])
        .current_dir(root)
        .env("INDEXIO_HOOK_BUDGET_MS", "5000")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in envs {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("spawn hook");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().expect("wait for hook")
}

fn fixture(root: &Path) -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let root = root.to_path_buf();
    std::fs::create_dir_all(root.join("src")).unwrap();
    let mut code = String::from("pub fn alpha() {\n");
    for line in 1..=88 {
        if line == 10 {
            code.push_str("    // Needle1\n");
        } else {
            code.push_str(&format!("    let value_{line} = {line};\n"));
        }
    }
    code.push_str("}\n");
    std::fs::write(root.join("src/code.rs"), code).unwrap();
    let output = Command::new(binary())
        .arg("--data-dir")
        .arg(&data)
        .arg("index")
        .arg(&root)
        .args(["--name", "fixture"])
        .output()
        .expect("index fixture");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    (tmp, data)
}

#[test]
fn golden_wire_formats_rewrite_shell_calls_without_losing_fields() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let cwd = root.to_string_lossy().replace('\\', "\\\\");
    let cases = [
        (
            "kimi",
            include_str!("fixtures/hooks/kimi.json"),
            "/hookSpecificOutput/updatedInput/command",
            "/hookSpecificOutput/updatedInput/description",
        ),
        (
            "cursor",
            include_str!("fixtures/hooks/cursor.json"),
            "/updated_input/command",
            "/updated_input/description",
        ),
        (
            "codex",
            include_str!("fixtures/hooks/codex.json"),
            "/hookSpecificOutput/updatedInput/command",
            "/hookSpecificOutput/updatedInput/description",
        ),
        (
            "antigravity",
            include_str!("fixtures/hooks/antigravity.json"),
            "/overwrite/CommandLine",
            "/overwrite/toolSummary",
        ),
        (
            "gemini",
            include_str!("fixtures/hooks/gemini.json"),
            "/hookSpecificOutput/tool_input/command",
            "/hookSpecificOutput/tool_input/description",
        ),
        (
            "copilot",
            include_str!("fixtures/hooks/copilot.json"),
            "/modifiedArgs/command",
            "/modifiedArgs/description",
        ),
        (
            "devin",
            include_str!("fixtures/hooks/devin.json"),
            "/hookSpecificOutput/updatedInput/command",
            "/hookSpecificOutput/updatedInput/description",
        ),
    ];
    for (client, fixture, command_pointer, preserved_pointer) in cases {
        let input = fixture.replace("$CWD", &cwd);
        let output = invoke(binary(), &data, &root, client, &input);
        assert!(
            output.status.success(),
            "{client}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
            panic!("{client}: {e}: {}", String::from_utf8_lossy(&output.stdout))
        });
        let command = value
            .pointer(command_pointer)
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{client}: missing {command_pointer}: {value}"));
        let generic_windows_shell =
            cfg!(windows) && matches!(client, "cursor" | "antigravity" | "gemini" | "devin");
        let fallback_preserved = if generic_windows_shell {
            command.contains("$LASTEXITCODE")
                && command.contains("cat src/code.rs")
                && !command.contains("||")
        } else {
            command.contains("|| cat src/code.rs")
        };
        assert!(
            command.contains(" tool ") && fallback_preserved,
            "{client}: {command}"
        );
        if client == "antigravity" && cfg!(windows) {
            let executed = Command::new("powershell")
                .args(["-NoProfile", "-Command", command])
                .current_dir(&root)
                .output()
                .expect("execute PowerShell rewrite");
            assert!(
                executed.status.success(),
                "{}: {}",
                String::from_utf8_lossy(&executed.stdout),
                String::from_utf8_lossy(&executed.stderr)
            );
            assert!(String::from_utf8_lossy(&executed.stdout).contains("pub fn alpha"));
        }
        assert_eq!(
            value.pointer(preserved_pointer).and_then(Value::as_str),
            Some("read lib"),
            "{client}: {value}"
        );
    }

    // Legacy Windsurf cannot represent a rewrite and therefore runs as typed.
    let input = include_str!("fixtures/hooks/windsurf.json").replace("$CWD", &cwd);
    let output = invoke(binary(), &data, &root, "windsurf", &input);
    assert!(output.status.success());
    assert!(output.stdout.is_empty() && output.stderr.is_empty());

    // Real pre_read_code tool_info only has file_path. Even with Indexio MCP
    // globally configured, explicit-range policy lets it run natively.
    let home = tmp.path().join("home");
    std::fs::create_dir_all(home.join(".codeium/windsurf")).unwrap();
    std::fs::write(
        home.join(".codeium/windsurf/mcp_config.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    )
    .unwrap();
    let file = root
        .join("src/code.rs")
        .to_string_lossy()
        .replace('\\', "\\\\");
    let input = include_str!("fixtures/hooks/windsurf-read.json")
        .replace("$CWD", &cwd)
        .replace("$FILE", &file);
    let home_env = [
        (
            "USERPROFILE".to_string(),
            home.to_string_lossy().into_owned(),
        ),
        ("HOME".to_string(), home.to_string_lossy().into_owned()),
    ];
    let output = invoke_env(binary(), &data, &root, "windsurf", &input, &home_env);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
}

fn mcp_env(home: &Path) -> Vec<(String, String)> {
    vec![
        (
            "USERPROFILE".to_string(),
            home.to_string_lossy().into_owned(),
        ),
        ("HOME".to_string(), home.to_string_lossy().into_owned()),
    ]
}

fn write_mcp(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
}

fn decision_of(output: &Output) -> Option<Value> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    if output.stdout.is_empty() {
        return None;
    }
    Some(serde_json::from_slice(&output.stdout).unwrap())
}

fn assert_denies(output: &Output) -> Value {
    let value = decision_of(output).unwrap_or_else(|| panic!("expected denial, got allow"));
    assert!(
        value.to_string().contains("deny") || value["decision"] == "deny",
        "expected deny payload: {value}"
    );
    value
}

#[test]
fn kimi_read_real_payloads_route_exact_ranges_and_run_unsupported_natively() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".kimi-code/mcp.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let envs = mcp_env(&home);

    for (session, line_offset, start, end) in [
        ("kimi-zero", 0, 1, 80),
        ("kimi-one", 1, 1, 80),
        ("kimi-later", 12, 12, 72),
    ] {
        let payload = json!({
            "tool_name": "Read",
            "tool_input": {"path": "src/code.rs", "line_offset": line_offset, "n_lines": end - start + 1},
            "cwd": root,
            "session_id": session,
        })
        .to_string();
        let first = assert_denies(&invoke_env(binary(), &data, &root, "kimi", &payload, &envs));
        let reason = first["hookSpecificOutput"]["permissionDecisionReason"]
            .as_str()
            .unwrap();
        assert!(
            reason.contains("mcp__indexio__read_span")
                && reason.contains(&format!("\"start\":{start}"))
                && reason.contains(&format!("\"end\":{end}")),
            "{reason}"
        );
        let retry = invoke_env(binary(), &data, &root, "kimi", &payload, &envs);
        assert!(retry.stdout.is_empty(), "identical retry must run native");
    }

    // Non-restrictive max_chars still routes when the span fits.
    let roomy = json!({
        "tool_name": "Read",
        "tool_input": {"path": "src/code.rs", "line_offset": 1, "n_lines": 80, "max_chars": 100000},
        "cwd": root, "session_id": "kimi-roomy"
    })
    .to_string();
    assert_denies(&invoke_env(binary(), &data, &root, "kimi", &roomy, &envs));

    for input in [
        json!({"path": "src/code.rs", "line_offset": -30, "n_lines": 80}),
        json!({"path": "src/code.rs", "line_offset": 1, "n_lines": 80, "column_offset": 4}),
        json!({"path": "src/code.rs", "line_offset": 1, "n_lines": 80, "max_chars": 120}),
        json!({"path": "src/code.rs", "line_offset": 1, "n_lines": 40}),
        json!({"path": "src/code.rs", "line_offset": 1, "n_lines": 401}),
        json!({"path": "src/code.rs", "line_offset": 1, "n_lines": 80, "offset": 5}),
        json!({"path": "src/code.rs", "line_offset": 2, "n_lines": 80, "limit": 90}),
        json!({"path": "src/code.rs", "line_offset": 1}),
    ] {
        let payload = json!({
            "tool_name": "Read",
            "tool_input": input,
            "cwd": root,
            "session_id": format!("kimi-native-{}", input),
        })
        .to_string();
        let out = invoke_env(binary(), &data, &root, "kimi", &payload, &envs);
        assert!(out.stdout.is_empty(), "expected native Read for {input}");
    }
}

#[test]
fn interleaved_sessions_and_claude_raw_and_retry_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".kimi-code/mcp.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let envs = mcp_env(&home);
    let call = |session: &str| {
        json!({
            "tool_name": "Read",
            "tool_input": {"path": "src/code.rs", "line_offset": 1, "n_lines": 80},
            "cwd": root, "session_id": session,
        })
        .to_string()
    };
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "kimi",
        &call("A"),
        &envs,
    ));
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "kimi",
        &call("B"),
        &envs,
    ));
    assert!(
        invoke_env(binary(), &data, &root, "kimi", &call("A"), &envs)
            .stdout
            .is_empty(),
        "A2 must allow after A1 and B1"
    );
    assert!(
        invoke_env(binary(), &data, &root, "kimi", &call("B"), &envs)
            .stdout
            .is_empty(),
        "B2 must allow"
    );

    // Claude's direct `hook native` path keys retries by session_id too and
    // honors INDEXIO_RAW even though it calls route_native directly.
    let grep = |session: &str| {
        json!({
            "tool_name": "Grep",
            "tool_input": {"pattern":"Needle1", "path":"src/code.rs", "output_mode":"content"},
            "cwd": root, "session_id": session,
        })
        .to_string()
    };
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "native",
        &grep("cs-A"),
        &envs,
    ));
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "native",
        &grep("cs-B"),
        &envs,
    ));
    assert!(
        invoke_env(binary(), &data, &root, "native", &grep("cs-A"), &envs)
            .stdout
            .is_empty()
    );
    assert!(
        invoke_env(binary(), &data, &root, "native", &grep("cs-B"), &envs)
            .stdout
            .is_empty()
    );

    let raw_env = [
        mcp_env(&home),
        vec![("INDEXIO_RAW".to_string(), "1".to_string())],
    ]
    .concat();
    let raw = invoke_env(
        binary(),
        &data,
        &root,
        "native",
        &grep("raw-session"),
        &raw_env,
    );
    assert!(raw.status.success() && raw.stdout.is_empty());
}

#[test]
fn antigravity_canonical_legacy_and_plugin_only_registration() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".agents/plugins/indexio/mcp_config.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    write_mcp(
        &root.join(".agents/plugins/indexio/plugin.json"),
        r#"{"name":"indexio"}"#,
    );
    let envs = mcp_env(&home);
    let file = root.join("src/code.rs");

    let call = |name: &str, args: Value, conv: &str| {
        json!({
            "toolCall": {"id": "tc", "name": name, "args": args},
            "cwd": root, "conversationId": conv,
        })
        .to_string()
    };

    // Canonical read_file with plugin-only MCP: effective server indexio_indexio.
    let out = assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "antigravity",
        &call(
            "read_file",
            json!({"Path": file, "StartLine": 2, "EndLine": 81}),
            "ag-1",
        ),
        &envs,
    ));
    let reason = out["reason"].as_str().unwrap();
    assert!(
        reason.contains("call_mcp_tool")
            && reason.contains("\"ServerName\":\"indexio_indexio\"")
            && reason.contains("\"start\":2")
            && reason.contains("\"end\":81"),
        "{reason}"
    );

    // Legacy view_file AbsolutePath with explicit range.
    let out = assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "antigravity",
        &call(
            "view_file",
            json!({"AbsolutePath": file, "StartLine": 3, "EndLine": 82}),
            "ag-2",
        ),
        &envs,
    ));
    assert!(out["reason"].as_str().unwrap().contains("read_span"));

    // Legacy view_file whole file or IsSkillFile runs native.
    for args in [
        json!({"AbsolutePath": file}),
        json!({"AbsolutePath": file, "StartLine": 3, "EndLine": 82, "IsSkillFile": true}),
    ] {
        let out = invoke_env(
            binary(),
            &data,
            &root,
            "antigravity",
            &call("view_file", args, "ag-n"),
            &envs,
        );
        assert!(out.stdout.is_empty(), "view_file must run native: {out:?}");
    }

    // Legacy grep_search only has line-content semantics when MatchPerLine is
    // true; IsRegex false defaults to a literal search. output_mode is not needed.
    for args in [
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": true, "IsRegex": false, "CaseInsensitive": false}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": true}),
        json!({"SearchPath": "src/code.rs", "Query": "needle1", "MatchPerLine": true, "IsRegex": false, "CaseInsensitive": true}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle[0-9]+", "MatchPerLine": true, "IsRegex": true}),
    ] {
        let conv = format!("ag-g-{}", args);
        let out = assert_denies(&invoke_env(
            binary(),
            &data,
            &root,
            "antigravity",
            &call("grep_search", args, &conv),
            &envs,
        ));
        assert!(
            out["reason"].as_str().unwrap().contains("code_grep"),
            "{out}"
        );
    }

    for args in [
        // MatchPerLine false or omitted is file names only (`git grep -l`).
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": false}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1"}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": "true"}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": true, "Includes": ["*.rs"]}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": true, "IsSkillFile": true}),
        json!({"SearchPath": "src/code.rs", "Query": "Needle1", "MatchPerLine": true, "IsRegex": "yes"}),
    ] {
        let conv = format!("ag-g-native-{}", args);
        let out = invoke_env(
            binary(),
            &data,
            &root,
            "antigravity",
            &call("grep_search", args.clone(), &conv),
            &envs,
        );
        assert!(out.stdout.is_empty(), "grep_search must run native: {args}");
    }

    // Standalone project registration still names ServerName "indexio".
    write_mcp(
        &root.join(".agents/mcp_config.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let out = assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "antigravity",
        &call(
            "read_file",
            json!({"Path": file, "StartLine": 1, "EndLine": 80}),
            "ag-standalone",
        ),
        &envs,
    ));
    assert!(out["reason"]
        .as_str()
        .unwrap()
        .contains("\"ServerName\":\"indexio\""));
}

#[test]
fn copilot_real_grep_glob_paths_pascal_case_and_mcp_spelling() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".mcp.json"),
        r#"{"mcpServers":{"indexio":{"type":"local","command":"indexio"}}}"#,
    );
    let envs = mcp_env(&home);

    for (session, paths) in [
        ("cp-str", json!("src/code.rs")),
        ("cp-arr", json!(["src/code.rs"])),
    ] {
        let payload = json!({
            "toolName": "grep", "toolArgs": {"pattern": "Needle1", "paths": paths},
            "cwd": root, "sessionId": session,
        })
        .to_string();
        let out = assert_denies(&invoke_env(
            binary(),
            &data,
            &root,
            "copilot",
            &payload,
            &envs,
        ));
        let reason = out["permissionDecisionReason"].as_str().unwrap();
        assert!(reason.contains("use indexio-code_grep"), "{reason}");
        assert!(!reason.contains("mcp__indexio__"), "{reason}");
    }

    let glob = json!({
        "toolName": "glob", "toolArgs": {"pattern": "*.rs", "paths": ["src"]},
        "cwd": root, "sessionId": "cp-glob",
    })
    .to_string();
    let out = assert_denies(&invoke_env(binary(), &data, &root, "copilot", &glob, &envs));
    assert!(out["permissionDecisionReason"]
        .as_str()
        .unwrap()
        .contains("indexio-list_files"));

    // PascalCase compatibility keeps working.
    let compat = json!({
        "tool_name": "Grep", "tool_input": {"pattern": "Needle1", "paths": ["src/code.rs"]},
        "cwd": root, "sessionId": "cp-pascal",
    })
    .to_string();
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "copilot",
        &compat,
        &envs,
    ));

    for tool_args in [
        json!({"pattern": "Needle1", "paths": ["src/code.rs", "src/other.rs"]}),
        json!({"pattern": "Needle1", "paths": []}),
    ] {
        let payload = json!({
            "toolName": "grep", "toolArgs": tool_args, "cwd": root, "sessionId": "cp-multi",
        })
        .to_string();
        let out = invoke_env(binary(), &data, &root, "copilot", &payload, &envs);
        assert_eq!(
            serde_json::from_slice::<Value>(&out.stdout).unwrap(),
            json!({})
        );
    }
}

#[test]
fn codex_and_copilot_honor_env_config_homes_in_subprocess() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &home.join(".codex/config.toml"),
        "[mcp_servers.indexio]\ncommand = \"indexio\"\n",
    );
    write_mcp(
        &home.join(".copilot/settings.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );

    let codex_custom = tmp.path().join("codex-custom");
    write_mcp(
        &codex_custom.join("config.toml"),
        "[mcp_servers.indexio]\ncommand = \"indexio\"\n",
    );
    let mut envs = mcp_env(&home);
    envs.push((
        "CODEX_HOME".to_string(),
        codex_custom.to_string_lossy().into_owned(),
    ));
    let codex_payload = json!({
        "tool_name": "Grep",
        "tool_input": {"pattern": "Needle1", "path": "src/code.rs", "output_mode": "content"},
        "cwd": root, "session_id": "cx-1",
    })
    .to_string();
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "codex",
        &codex_payload,
        &envs,
    ));

    // Disabled CODEX_HOME entry closes the gate instead of falling back to ~/.codex.
    write_mcp(
        &codex_custom.join("config.toml"),
        "[mcp_servers.indexio]\ncommand = \"indexio\"\nenabled = false\n",
    );
    let codex_payload2 = json!({
        "tool_name": "Grep",
        "tool_input": {"pattern": "Needle1", "path": "src/code.rs", "output_mode": "content"},
        "cwd": root, "session_id": "cx-2",
    })
    .to_string();
    assert!(
        invoke_env(binary(), &data, &root, "codex", &codex_payload2, &envs)
            .stdout
            .is_empty()
    );

    let copilot_custom = tmp.path().join("copilot-custom");
    write_mcp(
        &copilot_custom.join("mcp-config.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let mut cp_envs = mcp_env(&home);
    cp_envs.push((
        "COPILOT_HOME".to_string(),
        copilot_custom.to_string_lossy().into_owned(),
    ));
    let cp_payload = json!({
        "toolName": "grep", "toolArgs": {"pattern": "Needle1", "paths": "src/code.rs"},
        "cwd": root, "sessionId": "cp-env-1",
    })
    .to_string();
    assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "copilot",
        &cp_payload,
        &cp_envs,
    ));
}

#[test]
fn copilot_project_mcp_json_enables_native_routing_without_vscode_config() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".mcp.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio","args":["mcp"]}}}"#,
    );
    let payload = json!({
        "toolName": "grep",
        "toolArgs": {"pattern": "Needle1", "paths": "src/code.rs"},
        "cwd": root,
        "sessionId": "cp-project-mcp",
    })
    .to_string();
    let output = invoke_env(binary(), &data, &root, "copilot", &payload, &mcp_env(&home));
    let value = assert_denies(&output);
    assert!(value["permissionDecisionReason"]
        .as_str()
        .unwrap()
        .contains("indexio-code_grep"));
}

#[test]
fn antigravity_run_command_uses_args_cwd_and_preserves_original_args() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let other_top = tmp.path().join("other-top");
    std::fs::create_dir_all(&other_top).unwrap();

    // Top-level hook cwd is outside the repo; per-call args.Cwd points at the
    // indexed repo and the relative command path resolves against it.
    let payload = json!({
        "toolCall": {
            "id": "cmd-1",
            "name": "run_command",
            "args": {
                "CommandLine": "cat src/code.rs",
                "Cwd": root,
                "WaitMsBeforeAsync": 5000,
                "toolSummary": "read from Cwd",
            }
        },
        "cwd": other_top,
        "conversationId": "ag-cwd-session",
    })
    .to_string();
    let output = invoke(binary(), &data, &root, "antigravity", &payload);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["decision"], "allow", "{value}");
    let command = value["overwrite"]["CommandLine"].as_str().unwrap();
    assert!(
        command.contains(" tool ") && command != "cat src/code.rs",
        "{command}"
    );
    assert_eq!(value["overwrite"]["Cwd"], json!(root.to_string_lossy()));
    assert_eq!(value["overwrite"]["WaitMsBeforeAsync"], 5000);
    assert_eq!(value["overwrite"]["toolSummary"], "read from Cwd");
    assert!(value["overwrite"].get("command").is_none());

    // Conflicting cwd aliases or non-string Cwd run the shell natively (no output).
    for args in [
        json!({"CommandLine": "cat src/code.rs", "Cwd": root, "working_directory": other_top}),
        json!({"CommandLine": "cat src/code.rs", "Cwd": 42}),
    ] {
        let bad = json!({
            "toolCall": {"id": "cmd-2", "name": "run_command", "args": args},
            "cwd": root,
            "conversationId": "ag-cwd-bad",
        })
        .to_string();
        let out = invoke(binary(), &data, &root, "antigravity", &bad);
        assert!(
            out.status.success() && out.stdout.is_empty(),
            "expected native shell: {out:?}"
        );
    }
}

#[test]
fn cursor_native_reason_and_empty_object_allow_outputs() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_mcp(
        &root.join(".cursor/mcp.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio","args":["mcp"]}}}"#,
    );
    let envs = mcp_env(&home);

    let grep = json!({
        "tool_name": "Grep",
        "tool_input": {"pattern": "Needle1", "path": "src/code.rs", "output_mode": "content"},
        "cwd": root, "conversation_id": "cursor-native-1",
    })
    .to_string();
    let first = assert_denies(&invoke_env(binary(), &data, &root, "cursor", &grep, &envs));
    assert_eq!(first["permission"], "deny");
    let msg = first["agent_message"].as_str().unwrap();
    assert!(msg.contains("mcp_indexio_code_grep"), "{msg}");
    assert!(!msg.contains("mcp__indexio__"), "{msg}");

    let retry = invoke_env(binary(), &data, &root, "cursor", &grep, &envs);
    assert!(retry.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&retry.stdout).unwrap(),
        json!({})
    );

    for raw in [
        "",
        "not json",
        "{}",
        r#"{"tool_name": 42, "tool_input": {}}"#,
        r#"{"tool_name": "Edit", "tool_input": {"path": "a.rs"}}"#,
        r#"{"tool_name": "Shell", "tool_input": {"command": "cargo test"}}"#,
    ] {
        let out = invoke_env(binary(), &data, &root, "cursor", raw, &envs);
        assert!(
            out.status.success(),
            "{raw}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let value: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "{raw}: invalid stdout {:?}: {e}",
                String::from_utf8_lossy(&out.stdout)
            )
        });
        assert_eq!(value, json!({}), "{raw}");
        assert!(value.get("permission").is_none());
    }
}

#[test]
fn copilot_bare_mcp_json_and_malformed_server_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let home = tmp.path().join("home");
    write_mcp(
        &home.join(".copilot/mcp-config.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let envs = mcp_env(&home);

    write_mcp(
        &root.join(".mcp.json"),
        r#"{"indexio":{"command":"indexio","args":["mcp"]}}"#,
    );
    let payload = json!({
        "toolName": "grep",
        "toolArgs": {"pattern": "Needle1", "paths": "src/code.rs"},
        "cwd": root, "sessionId": "cp-bare-1",
    })
    .to_string();
    let out = assert_denies(&invoke_env(
        binary(),
        &data,
        &root,
        "copilot",
        &payload,
        &envs,
    ));
    assert!(out["permissionDecisionReason"]
        .as_str()
        .unwrap()
        .contains("indexio-code_grep"));

    // Winning project entry is malformed: must fail closed rather than use home server.
    for bad in [
        json!({"indexio": {}}),
        json!({"indexio": null}),
        json!({"indexio": {"command": ""}}),
        json!({"indexio": {"command": "indexio", "args": "bad"}}),
    ] {
        write_mcp(&root.join(".mcp.json"), &bad.to_string());
        let p2 = json!({
            "toolName": "grep",
            "toolArgs": {"pattern": "Needle1", "paths": "src/code.rs"},
            "cwd": root, "sessionId": format!("cp-bad-{}", bad),
        })
        .to_string();
        let out = invoke_env(binary(), &data, &root, "copilot", &p2, &envs);
        assert_eq!(
            serde_json::from_slice::<Value>(&out.stdout).unwrap(),
            json!({}),
            "{bad}"
        );
    }
}

#[test]
fn claude_native_grep_denies_once_then_allows_an_identical_retry() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let input = json!({
        "tool_name": "Grep",
        "tool_input": {"pattern":"Needle1", "path":"src/code.rs", "output_mode":"content"},
        "cwd": root,
        "session_id": "native-fixture"
    })
    .to_string();
    let first = invoke(binary(), &data, &root, "native", &input);
    assert!(first.status.success());
    let value: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(value["hookSpecificOutput"]["permissionDecision"], "deny");
    assert!(value["hookSpecificOutput"]["permissionDecisionReason"]
        .as_str()
        .unwrap()
        .contains("code_grep"));
    let second = invoke(binary(), &data, &root, "native", &input);
    assert!(second.status.success());
    assert!(
        second.stdout.is_empty(),
        "identical retry must use native Grep"
    );
}

#[test]
fn doctor_reports_a_real_installed_adapter() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("repo");
    let (_fixture, data) = fixture(&root);
    let config = tmp.path().join("kimi");
    write_mcp(
        &root.join(".kimi-code/mcp.json"),
        r#"{"mcpServers":{"indexio":{"command":"indexio"}}}"#,
    );
    let install = Command::new(binary())
        .arg("--data-dir")
        .arg(&data)
        .args(["hook", "install", "--client", "kimi", "--config-dir"])
        .arg(&config)
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        install.status.success(),
        "{}",
        String::from_utf8_lossy(&install.stderr)
    );
    let doctor = Command::new(binary())
        .arg("--data-dir")
        .arg(&data)
        .args(["hook", "doctor", "--client", "kimi", "--config-dir"])
        .arg(&config)
        .arg("--json")
        .current_dir(&root)
        .env("USERPROFILE", tmp.path().join("home"))
        .env("HOME", tmp.path().join("home"))
        .output()
        .unwrap();
    assert!(
        doctor.status.success(),
        "{}",
        String::from_utf8_lossy(&doctor.stderr)
    );
    let reports: Value = serde_json::from_slice(&doctor.stdout).unwrap();
    assert_eq!(reports[0]["client"], "kimi");
    assert_eq!(reports[0]["config_valid"], true);
    assert_eq!(reports[0]["hook_command_present"], true);
    assert_eq!(reports[0]["registered_repos"], 1);
    assert_eq!(reports[0]["ready"], true);
}
