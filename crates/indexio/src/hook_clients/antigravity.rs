//! Antigravity `PreToolUse` hook adapter (`<exe> hook antigravity`).

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{
    absolute_cwd, normalize_antigravity_shell, route, session_id, Client, Decision,
    NativeSearchRouter, Request,
};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root,
    cmd_hook_command_with_data_dir, hook_command, is_indexio_hook_command, sh_hook_command,
    within_budget,
};

const HOOK_KEY: &str = "indexio";
const MATCHER: &str = "run_command|read_file|view_file|grep_search";

struct NoNative;

impl NativeSearchRouter for NoNative {
    fn route(&mut self, _request: &Request<'_>) -> Option<Decision> {
        None
    }
}

pub fn run(data_dir: &Path, exe: &Path) -> anyhow::Result<()> {
    let mut input = String::new();
    if std::io::stdin().read_to_string(&mut input).is_err() {
        return Ok(());
    }
    if let Some(output) = evaluate(data_dir, exe, &input) {
        println!("{output}");
    }
    Ok(())
}

fn evaluate(data_dir: &Path, exe: &Path, input: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(input).ok()?;
    decide_value(data_dir, exe, &value)
}

fn normalize_legacy_read(args: &Value) -> Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let Some(absolute) = obj.get("AbsolutePath").filter(|v| !v.is_null()) else {
        return args.clone();
    };
    if !absolute.is_string()
        || [
            "file_path",
            "filePath",
            "absolute_path",
            "path",
            "Path",
            "filename",
        ]
        .iter()
        .any(|key| obj.get(*key).is_some_and(|v| !v.is_null()))
    {
        return args.clone();
    }
    let mut out = obj.clone();
    out.remove("AbsolutePath");
    out.insert("Path".to_string(), absolute.clone());
    Value::Object(out)
}

fn normalize_legacy_grep(args: &Value) -> Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    // MatchPerLine true is `git grep -nI` (line content); false or omitted is
    // `git grep -l` (file names only), which native_grep cannot reproduce.
    if obj.get("MatchPerLine").and_then(Value::as_bool) != Some(true) {
        return args.clone();
    }
    let mut out = obj.clone();
    out.remove("MatchPerLine");
    if let Some(query) = obj.get("Query").filter(|v| !v.is_null()) {
        if !query.is_string() || obj.get("pattern").is_some_and(|v| !v.is_null()) {
            return args.clone();
        }
        out.remove("Query");
        out.insert("pattern".to_string(), query.clone());
    }
    if let Some(search_path) = obj.get("SearchPath").filter(|v| !v.is_null()) {
        if !search_path.is_string()
            || ["path", "search_path"]
                .iter()
                .any(|key| obj.get(*key).is_some_and(|v| !v.is_null()))
        {
            return args.clone();
        }
        out.remove("SearchPath");
        out.insert("path".to_string(), search_path.clone());
    }
    if let Some(is_regex) = obj.get("IsRegex").filter(|v| !v.is_null()) {
        let Some(is_regex) = is_regex.as_bool() else {
            return args.clone();
        };
        let fixed = !is_regex;
        for key in ["fixed_strings", "literal"] {
            if obj
                .get(key)
                .is_some_and(|v| !v.is_null() && v.as_bool() != Some(fixed))
            {
                return args.clone();
            }
        }
        out.remove("IsRegex");
        out.insert("fixed_strings".to_string(), Value::Bool(fixed));
    } else if !["fixed_strings", "literal"]
        .iter()
        .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()))
    {
        // Legacy grep_search defaults IsRegex to false (literal ripgrep search).
        out.insert("fixed_strings".to_string(), Value::Bool(true));
    }
    if let Some(case_insensitive) = obj.get("CaseInsensitive").filter(|v| !v.is_null()) {
        let Some(ci) = case_insensitive.as_bool() else {
            return args.clone();
        };
        for key in ["-i", "case_insensitive", "ignore_case"] {
            if obj
                .get(key)
                .is_some_and(|v| !v.is_null() && v.as_bool() != Some(ci))
            {
                return args.clone();
            }
        }
        out.remove("CaseInsensitive");
        out.insert("-i".to_string(), Value::Bool(ci));
    }
    Value::Object(out)
}

fn route_input(tool_name: &str, args: &Value) -> Value {
    let shell = normalize_antigravity_shell(args);
    match tool_name {
        "view_file" => normalize_legacy_read(&shell),
        "grep_search" => normalize_legacy_grep(&shell),
        _ => shell,
    }
}

fn decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Option<Value> {
    let tool_call = value.get("toolCall")?.as_object()?;
    let tool_name = tool_call.get("name")?.as_str()?;
    let empty_args = Value::Object(Map::new());
    let original_args = match tool_call.get("args") {
        None | Some(Value::Null) => &empty_args,
        Some(args @ Value::Object(_)) => args,
        Some(_) => return None,
    };
    let cwd = antigravity_cwd(value);
    let session_id = session_id(value).map(str::to_string);

    let normalized_args = route_input(tool_name, original_args);
    let tool_name = tool_name.to_string();
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();
    let decision = within_budget(move || {
        let mut native = NoNative;
        let request = Request {
            client: Client::Antigravity,
            tool_name: &tool_name,
            tool_input: &normalized_args,
            cwd: &cwd,
            session_id: session_id.as_deref(),
        };
        route(&mut native, &data_dir, &exe, &request)
    })?;
    decision_output(decision, original_args)
}

fn antigravity_cwd(value: &Value) -> PathBuf {
    let non_empty = |v: &Value| !v.is_null() && v.as_str() != Some("");
    let cwd = value.get("cwd").filter(|v| non_empty(v)).or_else(|| {
        value
            .get("toolCall")
            .and_then(|t| t.get("cwd"))
            .filter(|v| non_empty(v))
    });
    absolute_cwd(cwd)
}

fn decision_output(decision: Decision, original_args: &Value) -> Option<Value> {
    match decision {
        Decision::Allow => None,
        Decision::Deny(reason) => Some(json!({ "decision": "deny", "reason": reason })),
        Decision::Rewrite(changes) => {
            let changes = changes.as_object()?;
            let mut overwrite = original_args.as_object().cloned().unwrap_or_default();
            for (key, value) in changes {
                if key == "command" && !overwrite.contains_key("command") {
                    overwrite.insert("CommandLine".to_string(), value.clone());
                } else {
                    overwrite.insert(key.clone(), value.clone());
                }
            }
            Some(json!({ "decision": "allow", "overwrite": Value::Object(overwrite) }))
        }
    }
}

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
    let mut root: Value = match std::fs::read_to_string(&path) {
        Ok(text) => {
            serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
    };
    let root_ref = check_json_object_root(&root, &path)?;
    check_json_object_field(root_ref, HOOK_KEY, &path)?;
    if let Some(entry) = root_ref.get(HOOK_KEY).and_then(Value::as_object) {
        check_json_array_field(entry, "PreToolUse", &path)?;
    }

    let root_map = root.as_object_mut().expect("validated object root");
    remove_indexio_groups(root_map);

    let entry = root_map.entry(HOOK_KEY).or_insert_with(|| json!({}));
    if !entry.is_object() {
        *entry = json!({});
    }
    let entry_map = entry.as_object_mut().expect("entry reset to object");
    let groups = entry_map.entry("PreToolUse").or_insert_with(|| json!([]));
    if !groups.is_array() {
        *groups = json!([]);
    }
    let command = match data_dir {
        Some(dd) => hook_command_with_data_dir(exe, Some(dd)),
        None => antigravity_hook_command(exe),
    };
    groups
        .as_array_mut()
        .expect("groups reset to array")
        .push(json!({
            "matcher": MATCHER,
            "hooks": [{
                "type": "command",
                "command": command,
                "timeout": 10
            }]
        }));

    if print_only {
        println!("{}", serde_json::to_string_pretty(&root)?);
        return Ok(path);
    }
    std::fs::create_dir_all(config_root)?;
    std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&root)?))?;
    Ok(path)
}

fn remove_indexio_groups(root_map: &mut Map<String, Value>) {
    for entry in root_map.values_mut() {
        let Some(pre) = entry.get_mut("PreToolUse").and_then(Value::as_array_mut) else {
            continue;
        };
        pre.retain_mut(|group| {
            let Some(hooks) = group.get_mut("hooks").and_then(Value::as_array_mut) else {
                return true;
            };
            let had_indexio = hooks.iter().any(is_indexio_handler);
            hooks.retain(|h| !is_indexio_handler(h));
            !(had_indexio && hooks.is_empty())
        });
    }
}

fn is_indexio_handler(handler: &Value) -> bool {
    handler
        .get("command")
        .and_then(Value::as_str)
        .is_some_and(|cmd| is_indexio_hook_command(cmd, "antigravity"))
}

fn antigravity_hook_command(exe: &Path) -> String {
    antigravity_hook_command_for(exe, cfg!(windows))
}

fn antigravity_hook_command_for(exe: &Path, windows: bool) -> String {
    if windows {
        cmd_hook_command_with_data_dir(exe, None, "antigravity")
    } else {
        hook_command(exe, "hook antigravity")
    }
}

pub(crate) fn hook_command_with_data_dir(exe: &Path, data_dir: Option<&Path>) -> String {
    hook_command_with_data_dir_for(exe, data_dir, cfg!(windows))
}

fn hook_command_with_data_dir_for(exe: &Path, data_dir: Option<&Path>, windows: bool) -> String {
    if windows {
        cmd_hook_command_with_data_dir(exe, data_dir, "antigravity")
    } else {
        sh_hook_command(exe, data_dir, "antigravity")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_rewrite_maps_to_overwrite_and_preserves_args() {
        let args = json!({
            "CommandLine": "cat src/lib.rs",
            "WaitMsBeforeAsync": 5000,
            "toolSummary": "read lib"
        });
        let out = decision_output(
            Decision::Rewrite(json!({ "command": "indexio tool read_span" })),
            &args,
        )
        .expect("rewrite emits output");
        assert_eq!(out["decision"], "allow");
        assert_eq!(out["overwrite"]["CommandLine"], "indexio tool read_span");
        assert_eq!(out["overwrite"]["WaitMsBeforeAsync"], 5000);
        assert_eq!(out["overwrite"]["toolSummary"], "read lib");
        assert!(out["overwrite"].get("command").is_none());

        let explicit =
            decision_output(Decision::Rewrite(json!({ "CommandLine": "ls" })), &args).unwrap();
        assert_eq!(explicit["overwrite"]["CommandLine"], "ls");
    }

    #[test]
    fn legacy_native_tools_map_exact_fields_and_keep_unsupported_options() {
        let read = route_input(
            "view_file",
            &json!({"AbsolutePath": "src/lib.rs", "StartLine": 5, "EndLine": 90}),
        );
        assert_eq!(
            read,
            json!({"Path": "src/lib.rs", "StartLine": 5, "EndLine": 90})
        );

        let skill = route_input(
            "view_file",
            &json!({"AbsolutePath": "skill.md", "IsSkillFile": true}),
        );
        assert_eq!(skill["IsSkillFile"], true);
        assert!(
            skill.get("Path").is_some(),
            "IsSkillFile stays for the core whitelist to reject"
        );

        let grep = route_input(
            "grep_search",
            &json!({
                "SearchPath": "src", "Query": "a.b", "MatchPerLine": true, "IsRegex": false, "CaseInsensitive": true
            }),
        );
        assert_eq!(
            grep,
            json!({"pattern": "a.b", "path": "src", "fixed_strings": true, "-i": true})
        );

        let regex = route_input(
            "grep_search",
            &json!({"SearchPath": "src", "Query": "a.b", "MatchPerLine": true, "IsRegex": true}),
        );
        assert_eq!(regex["fixed_strings"], false);
        assert_eq!(regex.get("IsRegex"), None);
        assert_eq!(regex.get("MatchPerLine"), None);

        for line_only in [
            json!({"SearchPath": "src", "Query": "a"}),
            json!({"SearchPath": "src", "Query": "a", "MatchPerLine": false}),
            json!({"SearchPath": "src", "Query": "a", "MatchPerLine": "true"}),
        ] {
            assert_eq!(route_input("grep_search", &line_only), line_only);
        }

        for unsupported in [
            json!({"SearchPath": "src", "Query": "a", "MatchPerLine": true, "Includes": ["*.rs"]}),
            json!({"SearchPath": "src", "Query": "a", "MatchPerLine": true, "IsSkillFile": false}),
        ] {
            let routed = route_input("grep_search", &unsupported);
            for key in unsupported.as_object().unwrap().keys() {
                if matches!(key.as_str(), "SearchPath" | "Query" | "MatchPerLine") {
                    continue;
                }
                assert_eq!(
                    routed.get(key),
                    unsupported.get(key),
                    "unsupported {key} must survive"
                );
            }
        }
    }

    #[test]
    fn allow_prints_nothing_and_deny_uses_reason() {
        assert!(decision_output(Decision::Allow, &json!({})).is_none());
        let out = decision_output(Decision::Deny("blocked by policy".into()), &json!({})).unwrap();
        assert_eq!(
            out,
            json!({ "decision": "deny", "reason": "blocked by policy" })
        );
    }

    #[test]
    fn malformed_inputs_fail_open_and_cwd_sources_are_handled() {
        let dd = Path::new("/nonexistent-indexio-data");
        let exe = Path::new("indexio");
        assert!(evaluate(dd, exe, "not json").is_none());
        assert!(evaluate(dd, exe, "{}").is_none());
        assert!(evaluate(dd, exe, r#"{"toolCall":{"name":7}}"#).is_none());
        assert!(evaluate(
            dd,
            exe,
            r#"{"toolCall":{"name":"run_command","args":"bad"}}"#
        )
        .is_none());
        assert!(evaluate(
            dd,
            exe,
            r#"{"toolCall":{"name":"run_command","args":{"CommandLine":"cargo build"}}}"#
        )
        .is_none());

        let top = json!({ "cwd": "C:/top", "toolCall": { "cwd": { "path": "C:/nested" } } });
        assert_eq!(antigravity_cwd(&top), PathBuf::from("C:/top"));
        let nested = json!({ "cwd": "", "toolCall": { "cwd": { "path": "C:/nested" } } });
        assert_eq!(antigravity_cwd(&nested), PathBuf::from("C:/nested"));
    }

    #[test]
    fn installer_is_idempotent_and_preserves_other_hooks() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".agents");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let initial = json!({
            "user-linter": {
                "PreToolUse": [{
                    "matcher": "write_file",
                    "hooks": [{ "type": "command", "command": "./lint.sh" }]
                }],
                "Stop": [{ "type": "command", "command": "./done.sh" }]
            },
            "indexio": {
                "SessionStart": [{ "type": "command", "command": "./start.sh" }],
                "PreToolUse": [{
                    "matcher": "run_command",
                    "hooks": [{ "type": "command", "command": "old-indexio hook antigravity", "timeout": 99 }]
                }]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

        let exe = Path::new("C:/Program Files/indexio.exe");
        let returned = install(&root, exe, false).unwrap();
        assert_eq!(returned, path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe, false).unwrap();
        let second = std::fs::read_to_string(&path).unwrap();
        assert_eq!(first, second, "second install must be a no-op");

        let v: Value = serde_json::from_str(&second).unwrap();
        assert_eq!(v["user-linter"]["Stop"][0]["command"], "./done.sh");
        assert_eq!(v["user-linter"]["PreToolUse"].as_array().unwrap().len(), 1);
        assert_eq!(v["indexio"]["SessionStart"][0]["command"], "./start.sh");
        let pre = v["indexio"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre.len(), 1);
        assert_eq!(pre[0]["matcher"], MATCHER);
        assert_eq!(pre[0]["hooks"][0]["type"], "command");
        assert_eq!(
            pre[0]["hooks"][0]["command"],
            "\"C:/Program Files/indexio.exe\" hook antigravity"
        );
        assert_eq!(pre[0]["hooks"][0]["timeout"], 10);

        let print_root = tmp.path().join("print-only");
        let preview_path = install(&print_root, exe, true).unwrap();
        assert_eq!(preview_path, print_root.join("hooks.json"));
        assert!(!preview_path.exists());
    }

    #[test]
    fn installer_keeps_sibling_and_lookalike_hooks_and_repairs_only_indexio() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".agents");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let lookalikes = [
            "./sibling.sh",
            "./run-hook antigravity",
            "./my-hook antigravity",
            "other-tool hook antigravity",
            "echo 'indexio hook antigravity'",
            "indexio hook antigravity --extra",
            "# indexio hook antigravity",
        ];
        let initial = json!({
            "user-hooks": {
                "PreToolUse": [{
                    "matcher": "run_command",
                    "hooks": lookalikes.iter().map(|c| json!({"type": "command", "command": c})).collect::<Vec<_>>()
                }]
            },
            "indexio": {
                "PreToolUse": [
                    {
                        "matcher": "run_command",
                        "hooks": [
                            {"type": "command", "command": "old-indexio hook antigravity", "timeout": 99},
                            {"type": "command", "command": "& 'C:/old/indexio.exe' hook antigravity"}
                        ]
                    },
                    {
                        "matcher": "read_file",
                        "hooks": [
                            {"type": "command", "command": "./sibling-in-indexio.sh"},
                            {"type": "command", "command": "\"/old/indexio.exe\" hook antigravity"}
                        ]
                    }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

        let exe = Path::new("C:/Moved Tools/indexio.exe");
        install(&root, exe, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let user_hooks = &v["user-hooks"]["PreToolUse"][0]["hooks"];
        for (i, expected) in lookalikes.iter().enumerate() {
            assert_eq!(user_hooks[i]["command"], json!(expected));
        }
        assert_eq!(user_hooks.as_array().unwrap().len(), lookalikes.len());

        let idx_groups = v["indexio"]["PreToolUse"].as_array().unwrap();
        let surviving_sibling = idx_groups.iter().any(|g| {
            g["hooks"]
                .as_array()
                .is_some_and(|h| h.iter().any(|x| x["command"] == "./sibling-in-indexio.sh"))
        });
        assert!(surviving_sibling, "mixed group sibling must survive");

        let count_canonical = |val: &Value| -> usize {
            val["indexio"]["PreToolUse"]
                .as_array()
                .into_iter()
                .flatten()
                .chain(
                    val["user-hooks"]["PreToolUse"]
                        .as_array()
                        .into_iter()
                        .flatten(),
                )
                .filter_map(|g| g["hooks"].as_array())
                .flatten()
                .filter(|h| h["command"] == json!(antigravity_hook_command(exe)))
                .count()
        };
        assert_eq!(
            count_canonical(&v),
            1,
            "exactly one canonical indexio handler"
        );

        let exe2 = Path::new("/elsewhere/indexio");
        install(&root, exe2, false).unwrap();
        let moved_text = std::fs::read_to_string(&path).unwrap();
        install(&root, exe2, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), moved_text);
        let moved: Value = serde_json::from_str(&moved_text).unwrap();
        let all_cmds: Vec<&str> = ["user-hooks", "indexio"]
            .iter()
            .flat_map(|k| moved[k]["PreToolUse"].as_array().into_iter().flatten())
            .filter_map(|g| g["hooks"].as_array())
            .flatten()
            .filter_map(|h| h["command"].as_str())
            .collect();
        assert_eq!(
            all_cmds
                .iter()
                .filter(|c| **c == antigravity_hook_command(exe2))
                .count(),
            1
        );
        assert!(!all_cmds.iter().any(|c| *c == antigravity_hook_command(exe)));
        for expected in lookalikes {
            assert!(
                all_cmds.contains(&expected),
                "lookalike survived move: {expected}"
            );
        }
    }

    #[test]
    fn antigravity_command_quoting_handles_cmd_and_sh_special_characters() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        assert_eq!(
            antigravity_hook_command_for(exe, true),
            r#""C:/Tools & Bob's $dir/indexio.exe" hook antigravity"#
        );
        assert_eq!(
            antigravity_hook_command_for(exe, false),
            r#""C:/Tools & Bob's \$dir/indexio.exe" hook antigravity"#
        );
        assert_eq!(
            antigravity_hook_command_for(Path::new("/usr/bin/indexio"), false),
            "/usr/bin/indexio hook antigravity"
        );
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("antigravity-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("hooks.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        let seed = json!({
            "other": {
                "PreToolUse": [{"matcher": "read_file", "hooks": [{"type": "command", "command": "./run-hook antigravity"}]}]
            },
            "indexio": {
                "PreToolUse": [{"matcher": "run_command", "hooks": [{"type": "command", "command": "old-indexio hook antigravity"}]}]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&seed).unwrap()).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let idx_hooks = v["indexio"]["PreToolUse"].as_array().unwrap();
        assert_eq!(idx_hooks.len(), 1);
        let cmd = idx_hooks[0]["hooks"][0]["command"].as_str().unwrap();
        assert_eq!(cmd, hook_command_with_data_dir(exe, Some(&dd)));
        assert!(is_indexio_hook_command(cmd, "antigravity"));
        assert!(cmd.find("--data-dir").unwrap() < cmd.rfind("hook antigravity").unwrap());
        assert_eq!(
            v["other"]["PreToolUse"][0]["hooks"][0]["command"],
            "./run-hook antigravity"
        );

        let dd2 = tmp.path().join("new-data");
        install_with_data_dir(&root, exe, &dd2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let idx2 = v2["indexio"]["PreToolUse"].as_array().unwrap();
        assert_eq!(idx2.len(), 1);
        assert_eq!(
            idx2[0]["hooks"][0]["command"],
            json!(hook_command_with_data_dir(exe, Some(&dd2)))
        );

        for bad in [
            "[]",
            r#"{"indexio": []}"#,
            r#"{"indexio": {"PreToolUse": {}}}"#,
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
