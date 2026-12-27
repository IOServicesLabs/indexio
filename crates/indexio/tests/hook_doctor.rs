use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_indexio")
}

struct Sandbox {
    _tmp: tempfile::TempDir,
    home: PathBuf,
    project: PathBuf,
    data: PathBuf,
}

impl Sandbox {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let project = tmp.path().join("project");
        let data = tmp.path().join("data");
        std::fs::create_dir_all(home.join("AppData/Roaming")).unwrap();
        std::fs::create_dir_all(project.join("src")).unwrap();
        std::fs::write(project.join("src/lib.rs"), "pub fn hello() -> u32 { 42 }\n").unwrap();
        Self {
            _tmp: tmp,
            home,
            project,
            data,
        }
    }

    fn run(&self, args: &[&str]) -> Output {
        self.run_in_env(&self.project, args, &[])
    }

    fn run_in(&self, cwd: &Path, args: &[&str]) -> Output {
        self.run_in_env(cwd, args, &[])
    }

    fn run_in_env(&self, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(binary());
        cmd.arg("--data-dir")
            .arg(&self.data)
            .args(args)
            .current_dir(cwd)
            .env("USERPROFILE", &self.home)
            .env("HOME", &self.home)
            .env("CODEX_HOME", self.home.join(".codex"))
            .env("COPILOT_HOME", self.home.join(".copilot"))
            .env("CLAUDE_CONFIG_DIR", self.home.join(".claude"))
            .env("APPDATA", self.home.join("AppData/Roaming"))
            .env_remove("INDEXIO_DATA_DIR");
        for (key, value) in extra_env {
            cmd.env(key, value);
        }
        cmd.output().expect("run indexio")
    }

    fn run_ok(&self, args: &[&str]) -> Output {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    fn index_project(&self) {
        self.index_repo(&self.project, "proj");
    }

    fn index_repo(&self, repo: &Path, name: &str) {
        self.index_into(&self.data, repo, name);
    }

    fn index_into(&self, data_dir: &Path, repo: &Path, name: &str) {
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::write(repo.join("src/a.rs"), "pub fn a() {}\n").unwrap();
        let out = Command::new(binary())
            .arg("--data-dir")
            .arg(data_dir)
            .arg("index")
            .arg(repo)
            .args(["--name", name])
            .current_dir(&self.project)
            .env("USERPROFILE", &self.home)
            .env("HOME", &self.home)
            .env_remove("INDEXIO_DATA_DIR")
            .output()
            .expect("index repo");
        assert!(
            out.status.success(),
            "index failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn doctor(&self, client: &str, root: &Path) -> Value {
        self.doctor_opts(client, root, &self.project, Some(&self.data), &[])
    }

    fn doctor_in(&self, client: &str, root: &Path, cwd: &Path) -> Value {
        self.doctor_opts(client, root, cwd, Some(&self.data), &[])
    }

    fn doctor_opts(
        &self,
        client: &str,
        root: &Path,
        cwd: &Path,
        data_dir: Option<&Path>,
        extra_env: &[(&str, &str)],
    ) -> Value {
        let mut cmd = Command::new(binary());
        if let Some(dd) = data_dir {
            cmd.arg("--data-dir").arg(dd);
        }
        cmd.args(["hook", "doctor", "--client", client, "--config-dir"])
            .arg(root)
            .arg("--json")
            .current_dir(cwd)
            .env("USERPROFILE", &self.home)
            .env("HOME", &self.home)
            .env("CODEX_HOME", self.home.join(".codex"))
            .env("COPILOT_HOME", self.home.join(".copilot"))
            .env("CLAUDE_CONFIG_DIR", self.home.join(".claude"))
            .env("APPDATA", self.home.join("AppData/Roaming"))
            .env_remove("INDEXIO_DATA_DIR");
        for (key, value) in extra_env {
            cmd.env(key, value);
        }
        let out = cmd.output().expect("run doctor");
        assert!(
            out.status.success(),
            "doctor failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let reports: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid doctor json ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        });
        reports
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["client"] == client)
            .unwrap_or_else(|| panic!("missing {client} report in {reports}"))
            .clone()
    }

    fn install(&self, client: &str, root: &Path) {
        let root_str = root.to_string_lossy().into_owned();
        self.run_ok(&[
            "hook",
            "install",
            "--client",
            client,
            "--config-dir",
            &root_str,
        ]);
    }

    fn pin_hook_data_dir(&self, client: &str, root: &Path) {
        self.pin_hook_data_dir_to(client, root, &self.data);
    }

    fn pin_hook_data_dir_to(&self, client: &str, root: &Path, data_dir: &Path) {
        let path = match client {
            "kimi" => root.join("config.toml"),
            "claude" | "gemini" => root.join("settings.json"),
            "copilot" => root.join("hooks/indexio.json"),
            "devin" => root.join("hooks.v1.json"),
            _ => root.join("hooks.json"),
        };
        if client == "kimi" {
            let text = std::fs::read_to_string(&path).unwrap();
            let mut value: toml::Value = toml::from_str(&text).unwrap();
            pin_toml_commands(&mut value, client, data_dir);
            std::fs::write(&path, toml::to_string(&value).unwrap()).unwrap();
            return;
        }
        let mut cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        pin_json_commands(&mut cfg, client, data_dir);
        std::fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    }
}

fn pin_json_commands(value: &mut Value, client: &str, data_dir: &Path) {
    match value {
        Value::String(s) => {
            let needle = format!("hook {client}");
            if s.contains(&needle) && !s.contains("--data-dir") {
                let dd = data_dir.to_string_lossy().replace('\\', "/");
                *s = s.replace(&needle, &format!("--data-dir \"{dd}\" {needle}"));
            }
        }
        Value::Array(items) => {
            for item in items {
                pin_json_commands(item, client, data_dir);
            }
        }
        Value::Object(map) => {
            for child in map.values_mut() {
                pin_json_commands(child, client, data_dir);
            }
        }
        _ => {}
    }
}

fn pin_toml_commands(value: &mut toml::Value, client: &str, data_dir: &Path) {
    match value {
        toml::Value::String(s) => {
            let needle = format!("hook {client}");
            if s.contains(&needle) && !s.contains("--data-dir") {
                let dd = data_dir.to_string_lossy().replace('\\', "/");
                *s = s.replace(&needle, &format!("--data-dir '{dd}' {needle}"));
            }
        }
        toml::Value::Array(items) => {
            for item in items {
                pin_toml_commands(item, client, data_dir);
            }
        }
        toml::Value::Table(map) => {
            for (_, child) in map.iter_mut() {
                pin_toml_commands(child, client, data_dir);
            }
        }
        _ => {}
    }
}

impl Sandbox {
    /// Write the project-local MCP file that `native_mcp_server_name` checks
    /// first for `client`, so results never depend on the host machine's real
    /// user configs higher in the ancestor chain. For Windsurf (global-only
    /// project lookup) write the isolated home's global MCP file.
    fn write_mcp(&self, client: &str, enabled: bool) {
        match client {
            "windsurf" => {
                let path = self.home.join(".codeium/windsurf/mcp_config.json");
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let server = if enabled {
                    json!({"command": "indexio", "args": ["mcp"]})
                } else {
                    json!({"command": "indexio", "enabled": false})
                };
                std::fs::write(path, json!({"mcpServers": {"indexio": server}}).to_string())
                    .unwrap();
            }
            "codex" => {
                let path = self.project.join(".codex/config.toml");
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let body = if enabled {
                    "[mcp_servers.indexio]\ncommand = \"indexio\"\nargs = [\"mcp\"]\n".to_string()
                } else {
                    "[mcp_servers.indexio]\ncommand = \"indexio\"\nenabled = false\n".to_string()
                };
                std::fs::write(path, body).unwrap();
            }
            _ => {
                let rel = match client {
                    "kimi" => ".kimi-code/mcp.json",
                    "cursor" => ".cursor/mcp.json",
                    "antigravity" => ".agents/mcp_config.json",
                    "gemini" => ".gemini/settings.json",
                    "copilot" => ".mcp.json",
                    "devin" => ".devin/mcp_config.local.json",
                    other => panic!("unsupported test client {other}"),
                };
                let path = self.project.join(rel);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let server = if enabled {
                    json!({"command": "indexio", "args": ["mcp"]})
                } else {
                    json!({"command": "indexio", "enabled": false})
                };
                std::fs::write(path, json!({"mcpServers": {"indexio": server}}).to_string())
                    .unwrap();
            }
        }
    }
}

#[test]
fn missing_mcp_blocks_ready_and_mcp_registration_enables_it() {
    let sb = Sandbox::new();
    let root = sb.project.join(".cursor");
    sb.install("cursor", &root);
    sb.pin_hook_data_dir("cursor", &root);
    sb.write_mcp("cursor", false);
    sb.index_project();

    let report = sb.doctor("cursor", &root);
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["hooks_enabled"], true);
    assert_eq!(report["project_registered"], true);
    assert_eq!(report["mcp_registered"], false);
    assert_eq!(report["mcp_server_name"], Value::Null);
    assert_eq!(report["mcp_required"], true);
    assert_eq!(report["runtime_verified"], false);
    assert_eq!(report["trust_state"], "not_required");
    assert_eq!(report["ready"], false);
    assert!(report["activation_notes"].as_array().unwrap().len() >= 2);

    sb.write_mcp("cursor", true);
    let report = sb.doctor("cursor", &root);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["mcp_server_name"], "indexio");
    assert_eq!(report["hook_data_dir_explicit"], true);
    assert_eq!(report["hook_data_dir_matches"], true);
    assert_eq!(report["ready"], true);
}

#[test]
fn windsurf_requires_both_events_and_mcp_for_ready() {
    let sb = Sandbox::new();
    let root = sb.project.join(".windsurf");
    sb.install("windsurf", &root);
    sb.pin_hook_data_dir("windsurf", &root);
    sb.index_project();

    // Both events present, no MCP configured: Windsurf cannot apply rewrites,
    // so the hook cannot act without MCP and is not ready.
    let report = sb.doctor("windsurf", &root);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["mcp_registered"], false);
    assert_eq!(report["mcp_required"], true);
    assert_eq!(report["ready"], false);

    sb.write_mcp("windsurf", true);
    let report = sb.doctor("windsurf", &root);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["mcp_server_name"], "indexio");
    assert_eq!(report["ready"], true);

    // Remove pre_read_code only.
    let path = root.join("hooks.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    cfg["hooks"]
        .as_object_mut()
        .unwrap()
        .remove("pre_read_code");
    std::fs::write(&path, cfg.to_string()).unwrap();

    let report = sb.doctor("windsurf", &root);
    assert_eq!(report["hook_command_present"], false);
    assert_eq!(report["missing_events"], json!(["pre_read_code"]));
    assert_eq!(report["ready"], false);
}

#[test]
fn narrowed_matcher_blocks_ready_even_with_own_command_and_mcp() {
    let sb = Sandbox::new();
    let root = sb.project.join(".cursor");
    sb.install("cursor", &root);
    sb.write_mcp("cursor", true);
    sb.index_project();

    let path = root.join("hooks.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    cfg["hooks"]["preToolUse"][0]["matcher"] = json!("Shell");
    std::fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();

    let report = sb.doctor("cursor", &root);
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], false);
    assert!(report["missing_tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t == "PowerShell"));
    assert_eq!(report["ready"], false);
}

#[test]
fn disable_flags_set_hooks_enabled_and_trust_disabled() {
    let sb = Sandbox::new();
    sb.index_project();

    // Copilot disableAllHooks.
    let copilot_root = sb.project.join(".github");
    sb.install("copilot", &copilot_root);
    sb.write_mcp("copilot", true);
    let hooks_file = copilot_root.join("hooks/indexio.json");
    let mut cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(&hooks_file).unwrap()).unwrap();
    cfg["disableAllHooks"] = json!(true);
    std::fs::write(&hooks_file, cfg.to_string()).unwrap();

    let report = sb.doctor("copilot", &copilot_root);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);

    // Antigravity indexio.enabled=false.
    let ag_root = sb.project.join(".agents");
    sb.install("antigravity", &ag_root);
    sb.write_mcp("antigravity", true);
    let ag_file = ag_root.join("hooks.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&ag_file).unwrap()).unwrap();
    cfg["indexio"]["enabled"] = json!(false);
    std::fs::write(&ag_file, cfg.to_string()).unwrap();

    let report = sb.doctor("antigravity", &ag_root);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);

    // Codex [features] hooks = false in config.toml.
    let codex_root = sb.project.join(".codex");
    sb.install("codex", &codex_root);
    sb.write_mcp("codex", true);
    let mut toml_text = std::fs::read_to_string(codex_root.join("config.toml")).unwrap();
    toml_text.push_str("\n[features]\nhooks = false\n");
    std::fs::write(codex_root.join("config.toml"), toml_text).unwrap();

    let report = sb.doctor("codex", &codex_root);
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);
}

#[test]
fn codex_enabled_hook_keeps_trust_unknown_and_runtime_unverified() {
    let sb = Sandbox::new();
    let root = sb.project.join(".codex");
    sb.install("codex", &root);
    sb.pin_hook_data_dir("codex", &root);
    sb.write_mcp("codex", true);
    sb.index_project();

    let report = sb.doctor("codex", &root);
    assert_eq!(report["hooks_enabled"], true);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["hook_data_dir_matches"], true);
    assert_eq!(report["trust_state"], "unknown");
    assert_eq!(report["runtime_verified"], false);
    assert_eq!(report["ready"], true);
}

#[test]
fn configured_missing_executable_is_checked_not_just_current_exe() {
    let sb = Sandbox::new();
    let root = sb.project.join(".cursor");
    sb.install("cursor", &root);
    sb.write_mcp("cursor", true);
    sb.index_project();

    let path = root.join("hooks.json");
    let missing = sb.project.join("deleted/indexio.exe");
    let missing_forward = missing.to_string_lossy().replace('\\', "/");
    std::fs::write(
        &path,
        json!({
            "version": 1,
            "hooks": {"preToolUse": [{"command": format!("& '{missing_forward}' hook cursor"), "matcher": "Shell|PowerShell|Bash|Grep|Read"}]}
        })
        .to_string(),
    )
    .unwrap();

    let report = sb.doctor("cursor", &root);
    assert_eq!(report["executable_exists"], true);
    assert_eq!(
        report["configured_executable"].as_str(),
        Some(missing_forward.as_str())
    );
    assert_eq!(report["configured_executable_exists"], false);
    assert_eq!(report["hook_command_present"], false);
    assert_eq!(report["ready"], false);
}

#[test]
fn unrelated_registered_repo_does_not_satisfy_project_coverage() {
    let sb = Sandbox::new();
    let root = sb.project.join(".cursor");
    sb.install("cursor", &root);
    sb.write_mcp("cursor", true);
    let other = sb._tmp.path().join("other-repo");
    sb.index_repo(&other, "other");

    let report = sb.doctor("cursor", &root);
    assert_eq!(report["registered_repos"], 1);
    assert_eq!(report["project_registered"], false);
    assert_eq!(report["project_repo"], Value::Null);
    assert_eq!(report["ready"], false);
    assert!(report["activation_notes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .any(|n| n.contains("global count") || n.contains("not verified")));
}

#[test]
fn client_setup_cli_produces_ready_non_claude_installations() {
    let cases: &[(&str, &str)] = &[
        ("kimi", "user"),
        ("cursor", "project"),
        ("codex", "project"),
        ("antigravity", "project"),
        ("gemini", "project"),
        ("copilot", "user"),
        ("devin", "project"),
    ];
    for &(client, scope) in cases {
        let sb = Sandbox::new();
        sb.index_project();
        let scope_args = ["setup", client, "--scope", scope];
        sb.run_ok(&scope_args);

        let root = match (client, scope) {
            ("kimi", "user") => sb.home.join(".kimi-code"),
            ("cursor", "project") => sb.project.join(".cursor"),
            ("codex", "project") => sb.project.join(".codex"),
            ("antigravity", "project") => sb.project.join(".agents"),
            ("gemini", "project") => sb.project.join(".gemini"),
            ("copilot", "user") => sb.home.join(".copilot"),
            ("devin", "project") => sb.project.join(".devin"),
            _ => unreachable!(),
        };
        let report = sb.doctor(client, &root);
        assert_eq!(report["config_valid"], true, "{client}: {report}");
        assert_eq!(report["hook_command_present"], true, "{client}: {report}");
        assert_eq!(
            report["configured_executable_exists"], true,
            "{client}: {report}"
        );
        assert_eq!(report["hooks_enabled"], true, "{client}: {report}");
        assert_eq!(report["mcp_registered"], true, "{client}: {report}");
        assert!(report["mcp_server_name"].is_string(), "{client}: {report}");
        assert_eq!(report["project_registered"], true, "{client}: {report}");
        assert_eq!(report["hook_data_dir_explicit"], true, "{client}: {report}");
        assert_eq!(report["hook_data_dir_matches"], true, "{client}: {report}");
        assert_eq!(report["runtime_verified"], false, "{client}: {report}");
        assert_ne!(report["trust_state"], "trusted", "{client}: {report}");
        assert_eq!(report["ready"], true, "{client}: {report}");
    }
}

#[test]
fn claude_full_install_is_ready_and_mcp_is_external() {
    let sb = Sandbox::new();
    sb.index_project();
    let claude_dir = sb.home.join(".claude");
    let dir_str = claude_dir.to_string_lossy().into_owned();
    sb.run_ok(&[
        "hook",
        "install",
        "--client",
        "claude",
        "--claude-dir",
        &dir_str,
    ]);

    let out = sb.run(&[
        "hook",
        "doctor",
        "--client",
        "claude",
        "--claude-dir",
        &dir_str,
        "--json",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reports: Value = serde_json::from_slice(&out.stdout).unwrap();
    let report = reports
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["client"] == "claude")
        .unwrap();

    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["core_hook_command_present"], true);
    assert_eq!(report["mcp_required"], false);
    assert_eq!(report["mcp_registered"], Value::Null);
    assert_eq!(report["trust_state"], "unknown");
    assert_eq!(report["runtime_verified"], false);
    assert_eq!(report["hook_data_dir_explicit"], false);
    assert_eq!(report["hook_data_dir_matches"], false);
    assert_eq!(report["ready"], true);

    // Remove PreCompact: session hook completeness fails while core lookup stays present.
    let path = claude_dir.join("settings.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    cfg["hooks"].as_object_mut().unwrap().remove("PreCompact");
    std::fs::write(&path, cfg.to_string()).unwrap();

    let out = sb.run(&[
        "hook",
        "doctor",
        "--client",
        "claude",
        "--claude-dir",
        &dir_str,
        "--json",
    ]);
    let reports: Value = serde_json::from_slice(&out.stdout).unwrap();
    let report = &reports.as_array().unwrap()[0];
    assert_eq!(report["core_hook_command_present"], true);
    assert_eq!(report["hook_command_present"], false);
    assert_eq!(report["ready"], false);
}

fn copilot_ready_sandbox() -> (Sandbox, PathBuf) {
    let sb = Sandbox::new();
    let root = sb.project.join(".github");
    sb.install("copilot", &root);
    sb.pin_hook_data_dir("copilot", &root);
    sb.write_mcp("copilot", true);
    sb.index_project();
    (sb, root)
}

#[test]
fn copilot_global_disable_all_hooks_in_copilot_home_disables_ready() {
    let (sb, root) = copilot_ready_sandbox();
    let baseline = sb.doctor("copilot", &root);
    assert_eq!(baseline["ready"], true, "{baseline}");

    let custom_home = sb._tmp.path().join("custom-copilot-home");
    std::fs::create_dir_all(&custom_home).unwrap();
    std::fs::write(
        custom_home.join("settings.json"),
        json!({"disableAllHooks": true}).to_string(),
    )
    .unwrap();
    let custom_str = custom_home.to_string_lossy().into_owned();
    let report = sb.doctor_opts(
        "copilot",
        &root,
        &sb.project,
        Some(&sb.data),
        &[("COPILOT_HOME", custom_str.as_str())],
    );
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);
    assert!(report["hooks_disabled_reason"]
        .as_str()
        .unwrap()
        .contains("settings.json"));

    std::fs::write(
        custom_home.join("settings.json"),
        json!({"disableAllHooks": false}).to_string(),
    )
    .unwrap();
    let report = sb.doctor_opts(
        "copilot",
        &root,
        &sb.project,
        Some(&sb.data),
        &[("COPILOT_HOME", custom_str.as_str())],
    );
    assert_eq!(report["hooks_enabled"], true);
    assert_eq!(report["ready"], true);
}

#[test]
fn copilot_project_disable_all_hooks_from_ancestor_cwd_only_documented_path() {
    let (sb, root) = copilot_ready_sandbox();
    let nested = sb.project.join("crates/nested");
    std::fs::create_dir_all(&nested).unwrap();

    // Wrong legacy location `.github/settings.json` must not be consulted.
    std::fs::write(
        sb.project.join(".github/settings.json"),
        json!({"disableAllHooks": true}).to_string(),
    )
    .unwrap();
    let baseline = sb.doctor_in("copilot", &root, &nested);
    assert_eq!(baseline["hooks_enabled"], true, "{baseline}");
    assert_eq!(baseline["ready"], true, "{baseline}");

    let settings_dir = sb.project.join(".github/copilot");
    std::fs::create_dir_all(&settings_dir).unwrap();
    std::fs::write(
        settings_dir.join("settings.json"),
        json!({"disableAllHooks": true}).to_string(),
    )
    .unwrap();
    let report = sb.doctor_in("copilot", &root, &nested);
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["project_registered"], true);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);
}

#[test]
fn copilot_local_disable_all_hooks_from_ancestor_cwd_disables_ready() {
    let (sb, root) = copilot_ready_sandbox();
    let nested = sb.project.join("src/inner");
    std::fs::create_dir_all(&nested).unwrap();

    let settings_dir = sb.project.join(".github/copilot");
    std::fs::create_dir_all(&settings_dir).unwrap();
    std::fs::write(
        settings_dir.join("settings.local.json"),
        json!({"disableAllHooks": true}).to_string(),
    )
    .unwrap();
    let report = sb.doctor_in("copilot", &root, &nested);
    assert_eq!(report["hooks_enabled"], false);
    assert_eq!(report["trust_state"], "disabled");
    assert_eq!(report["ready"], false);

    // Local file with false must not override anything else on.
    std::fs::write(
        settings_dir.join("settings.local.json"),
        json!({"disableAllHooks": false}).to_string(),
    )
    .unwrap();
    let report = sb.doctor_in("copilot", &root, &nested);
    assert_eq!(report["hooks_enabled"], true);
    assert_eq!(report["ready"], true);
}

fn write_cursor_command(root: &Path, command: &str) {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(
        root.join("hooks.json"),
        json!({
            "version": 1,
            "hooks": {"preToolUse": [{"command": command, "matcher": "Shell|PowerShell|Bash|Grep|Read"}]}
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn hook_data_dir_matching_mismatching_and_legacy_flagless_cases() {
    let sb = Sandbox::new();
    let root = sb.project.join(".cursor");
    sb.write_mcp("cursor", true);
    let custom_data = sb._tmp.path().join("data dir with spaces");
    sb.index_into(&custom_data, &sb.project, "proj");
    let exe_fwd = binary().replace('\\', "/");

    // 1. Explicit matching --data-dir (PowerShell single-quoted paths with spaces).
    write_cursor_command(
        &root,
        &format!(
            "& '{exe_fwd}' --data-dir '{}' hook cursor",
            custom_data.to_string_lossy().replace('\\', "/")
        ),
    );
    let report = sb.doctor_opts("cursor", &root, &sb.project, Some(&custom_data), &[]);
    assert_eq!(report["hook_command_present"], true, "{report}");
    assert_eq!(report["hook_data_dir_explicit"], true);
    assert_eq!(report["hook_data_dir_matches"], true, "{report}");
    assert!(report["hook_data_dir"]
        .as_str()
        .is_some_and(|s| s.contains("data dir with spaces")));
    assert_eq!(report["ready"], true, "{report}");

    // Also Windows backslash / case-insensitive path comparison on Windows.
    if cfg!(windows) {
        let backslash_upper = custom_data
            .to_string_lossy()
            .replace('/', "\\")
            .to_uppercase();
        write_cursor_command(
            &root,
            &format!("\"{exe_fwd}\" --data-dir \"{backslash_upper}\" hook cursor"),
        );
        let report = sb.doctor_opts("cursor", &root, &sb.project, Some(&custom_data), &[]);
        assert_eq!(report["hook_data_dir_matches"], true, "{report}");
        assert_eq!(report["ready"], true, "{report}");
    }

    // 2. Explicit mismatching --data-dir blocks ready even with everything else valid.
    let other_dd = sb._tmp.path().join("other-data");
    write_cursor_command(
        &root,
        &format!(
            "\"{exe_fwd}\" --data-dir \"{}\" hook cursor",
            other_dd.to_string_lossy().replace('\\', "/")
        ),
    );
    let report = sb.doctor_opts("cursor", &root, &sb.project, Some(&custom_data), &[]);
    assert_eq!(report["config_valid"], true);
    assert_eq!(report["hook_command_present"], true);
    assert_eq!(report["mcp_registered"], true);
    assert_eq!(report["project_registered"], true);
    assert_eq!(report["hooks_enabled"], true);
    assert_eq!(report["hook_data_dir_matches"], false);
    assert_eq!(report["ready"], false);
    assert!(report["activation_notes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .any(|n| n.contains("--data-dir")));

    // 3. Legacy flagless hook with nondefault doctor data_dir must not be ready.
    write_cursor_command(&root, &format!("\"{exe_fwd}\" hook cursor"));
    let report = sb.doctor_opts("cursor", &root, &sb.project, Some(&custom_data), &[]);
    assert_eq!(report["hook_data_dir"], Value::Null);
    assert_eq!(report["hook_data_dir_explicit"], false);
    assert_eq!(report["hook_data_dir_matches"], false);
    assert_eq!(report["ready"], false);
    assert!(report["activation_notes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .any(|n| n.contains("no --data-dir flag")));

    // 4. Flagless hook allowed when doctor data_dir is default ~/.indexio.
    let default_dd = sb.home.join(".indexio");
    sb.index_into(&default_dd, &sb.project, "proj");
    let report = sb.doctor_opts("cursor", &root, &sb.project, Some(&default_dd), &[]);
    assert_eq!(report["hook_data_dir_matches"], true, "{report}");
    assert_eq!(report["ready"], true, "{report}");

    // 5. Flagless hook allowed via INDEXIO_DATA_DIR env semantics when doctor
    // itself resolves data_dir from INDEXIO_DATA_DIR (no --data-dir CLI flag).
    let env_dd = sb._tmp.path().join("env data dir");
    sb.index_into(&env_dd, &sb.project, "proj");
    let env_str = env_dd.to_string_lossy().into_owned();
    let report = sb.doctor_opts(
        "cursor",
        &root,
        &sb.project,
        None,
        &[("INDEXIO_DATA_DIR", env_str.as_str())],
    );
    assert_eq!(
        Path::new(report["data_dir"].as_str().unwrap()),
        env_dd.as_path()
    );
    assert_eq!(report["hook_data_dir_matches"], true, "{report}");
    assert_eq!(report["ready"], true, "{report}");
}
