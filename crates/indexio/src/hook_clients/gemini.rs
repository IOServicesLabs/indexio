//! Gemini CLI `BeforeTool` hook adapter (`<exe> hook gemini`).

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::hook::router::{absolute_cwd, route, Client, Decision, NativeSearchRouter, Request};
use crate::hook::{
    check_json_array_field, check_json_object_field, check_json_object_root,
    is_indexio_hook_command, powershell_hook_command_with_data_dir, sh_hook_command, within_budget,
};

const MATCHER: &str = "run_shell_command|grep_search|glob|read_file|read_many_files";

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
    let bytes = response_bytes(|| evaluate(data_dir, exe, &input));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut stdout = io::stdout().lock();
        write_ignoring_errors(&mut stdout, &bytes);
    }));
    Ok(())
}

fn response_bytes(f: impl FnOnce() -> Option<Value>) -> Vec<u8> {
    let evaluated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .ok()
        .flatten();
    std::panic::catch_unwind(|| {
        let Some(value) = evaluated else {
            return Vec::new();
        };
        let mut buf = serde_json::to_vec(&value).unwrap_or_default();
        if !buf.is_empty() {
            buf.push(b'\n');
        }
        buf
    })
    .unwrap_or_default()
}

fn write_ignoring_errors<W: Write>(writer: &mut W, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let _ = writer.write_all(bytes);
    let _ = writer.flush();
}

fn route_input(tool_name: &str, tool_input: &Value) -> Value {
    let mut routed = tool_input.clone();
    if tool_name == "read_file" {
        if let Some(obj) = routed.as_object_mut() {
            if let Some(offset) = obj.get("offset").and_then(Value::as_u64) {
                obj.insert("offset".to_string(), Value::from(offset.saturating_add(1)));
            }
        }
    }
    routed
}

fn evaluate(data_dir: &Path, exe: &Path, input: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(input).ok()?;
    decide_value(data_dir, exe, &value)
}

fn decide_value(data_dir: &Path, exe: &Path, value: &Value) -> Option<Value> {
    let tool_name = value
        .get("tool_name")
        .or_else(|| value.get("toolName"))?
        .as_str()?;
    let empty_input = Value::Object(Map::new());
    let tool_input = match value.get("tool_input").or_else(|| value.get("toolArgs")) {
        None | Some(Value::Null) => &empty_input,
        Some(input @ Value::Object(_)) => input,
        Some(_) => return None,
    };
    let cwd = absolute_cwd(value.get("cwd"));
    let session_id = crate::hook::router::session_id(value).map(str::to_string);

    let tool_name_owned = tool_name.to_string();
    let input_owned = route_input(tool_name, tool_input);
    let data_dir = data_dir.to_path_buf();
    let exe = exe.to_path_buf();
    let decision = within_budget(move || {
        let mut native = NoNative;
        let request = Request {
            client: Client::Gemini,
            tool_name: &tool_name_owned,
            tool_input: &input_owned,
            cwd: &cwd,
            session_id: session_id.as_deref(),
        };
        route(&mut native, &data_dir, &exe, &request)
    })?;
    decision_output(decision, tool_input)
}

fn decision_output(decision: Decision, original_input: &Value) -> Option<Value> {
    match decision {
        Decision::Allow => None,
        Decision::Deny(reason) => Some(json!({ "decision": "deny", "reason": reason })),
        Decision::Rewrite(changes) => {
            let changes = changes.as_object()?;
            let mut merged = original_input.as_object().cloned().unwrap_or_default();
            for (key, value) in changes {
                merged.insert(key.clone(), value.clone());
            }
            Some(json!({
                "decision": "allow",
                "hookSpecificOutput": { "tool_input": Value::Object(merged) }
            }))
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
    let path = config_root.join("settings.json");
    let mut settings: Value = match std::fs::read_to_string(&path) {
        Ok(text) => {
            serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(e) => return Err(anyhow::anyhow!("{}: {e}", path.display())),
    };
    let root_ref = check_json_object_root(&settings, &path)?;
    check_json_object_field(root_ref, "hooks", &path)?;
    if let Some(hooks) = root_ref.get("hooks").and_then(Value::as_object) {
        check_json_array_field(hooks, "BeforeTool", &path)?;
    }

    let root = settings.as_object_mut().expect("validated object root");
    let hooks = root.entry("hooks").or_insert_with(|| json!({}));
    if !hooks.is_object() {
        *hooks = json!({});
    }
    let hooks_map = hooks.as_object_mut().expect("hooks reset to object");
    let before = hooks_map.entry("BeforeTool").or_insert_with(|| json!([]));
    if !before.is_array() {
        *before = json!([]);
    }
    before
        .as_array_mut()
        .expect("BeforeTool reset to array")
        .retain_mut(|group| {
            let Some(list) = group.get_mut("hooks").and_then(Value::as_array_mut) else {
                return true;
            };
            let had_indexio = list.iter().any(is_indexio_handler);
            list.retain(|h| !is_indexio_handler(h));
            !(had_indexio && list.is_empty())
        });
    before.as_array_mut().unwrap().push(json!({
        "matcher": MATCHER,
        "hooks": [{
            "type": "command",
            "name": "indexio",
            "command": gemini_hook_command(exe, data_dir),
            "timeout": 10000
        }]
    }));

    if print_only {
        println!("{}", serde_json::to_string_pretty(&settings)?);
        return Ok(path);
    }
    std::fs::create_dir_all(config_root)?;
    std::fs::write(
        &path,
        format!("{}\n", serde_json::to_string_pretty(&settings)?),
    )?;
    Ok(path)
}

fn is_indexio_handler(handler: &Value) -> bool {
    handler
        .get("command")
        .and_then(Value::as_str)
        .is_some_and(|cmd| is_indexio_hook_command(cmd, "gemini"))
}

fn gemini_hook_command(exe: &Path, data_dir: Option<&Path>) -> String {
    gemini_hook_command_for(exe, data_dir, cfg!(windows))
}

fn gemini_hook_command_for(exe: &Path, data_dir: Option<&Path>, windows: bool) -> String {
    if windows {
        powershell_hook_command_with_data_dir(exe, data_dir, "gemini")
    } else {
        sh_hook_command(exe, data_dir, "gemini")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_merges_into_original_tool_input() {
        let original = json!({ "command": "cat a.rs", "timeout": 5000, "description": "read" });
        let out = decision_output(
            Decision::Rewrite(json!({ "command": "indexio tool read_span" })),
            &original,
        )
        .unwrap();
        assert_eq!(out["decision"], "allow");
        assert_eq!(
            out["hookSpecificOutput"]["tool_input"],
            json!({ "command": "indexio tool read_span", "timeout": 5000, "description": "read" })
        );
    }

    #[test]
    fn allow_and_deny_mapping() {
        assert!(decision_output(Decision::Allow, &json!({})).is_none());
        let out = decision_output(Decision::Deny("use index".into()), &json!({})).unwrap();
        assert_eq!(out, json!({ "decision": "deny", "reason": "use index" }));
    }

    #[test]
    fn malformed_inputs_fail_open_and_camel_case_aliases_are_accepted() {
        let dd = Path::new("/nonexistent-indexio-data");
        let exe = Path::new("indexio");
        assert!(evaluate(dd, exe, "{broken").is_none());
        assert!(evaluate(dd, exe, "{}").is_none());
        assert!(evaluate(dd, exe, r#"{"tool_name":42}"#).is_none());
        assert!(evaluate(
            dd,
            exe,
            r#"{"tool_name":"run_shell_command","tool_input":[]}"#
        )
        .is_none());
        assert!(evaluate(
            dd,
            exe,
            r#"{"toolName":"run_shell_command","toolArgs":{"command":"cargo build"}}"#
        )
        .is_none());
    }

    #[test]
    fn read_file_offset_is_zero_based_only_for_routing() {
        let original = json!({"file_path": "src/lib.rs", "offset": 0, "limit": 20});
        let routed = route_input("read_file", &original);
        assert_eq!(routed["offset"], 1);
        assert_eq!(routed["limit"], 20);
        assert_eq!(original["offset"], 0);

        let later = route_input("read_file", &json!({"offset": 41}));
        assert_eq!(later["offset"], 42);
        assert_eq!(
            route_input("read_file", &json!({"file_path": "a.rs"})),
            json!({"file_path": "a.rs"})
        );
        assert_eq!(
            route_input("read_file", &json!({"offset": "5"})),
            json!({"offset": "5"})
        );
        for other in ["run_shell_command", "read_many_files", "Read"] {
            assert_eq!(
                route_input(other, &json!({"offset": 0}))["offset"],
                0,
                "{other} must not be shifted"
            );
        }
    }

    #[test]
    fn response_bytes_never_panic_or_emit_non_json_on_failure() {
        assert!(response_bytes(|| panic!("router exploded")).is_empty());
        assert!(response_bytes(|| None).is_empty());

        let bytes = response_bytes(|| Some(json!({"decision": "deny", "reason": "indexed"})));
        assert_eq!(bytes.last(), Some(&b'\n'));
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed, json!({"decision": "deny", "reason": "indexed"}));

        struct BrokenPipeWriter;
        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
            }
        }
        write_ignoring_errors(&mut BrokenPipeWriter, &bytes);
        write_ignoring_errors(&mut BrokenPipeWriter, &[]);
    }

    #[test]
    fn installer_preserves_config_and_repairs_only_indexio_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".gemini");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("settings.json");
        let initial = json!({
            "model": { "name": "gemini-3" },
            "hooks": {
                "BeforeTool": [
                    {
                        "matcher": "read_file",
                        "hooks": [{ "type": "command", "name": "mine", "command": "./audit.sh", "timeout": 500 }]
                    },
                    {
                        "matcher": "run_shell_command",
                        "hooks": [
                            { "type": "command", "name": "indexio", "command": "old-indexio hook gemini", "timeout": 60000 },
                            { "type": "command", "command": "other-indexio hook gemini" }
                        ]
                    }
                ],
                "AfterTool": [{ "matcher": ".*", "hooks": [{ "type": "command", "command": "./after.sh" }] }]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

        let exe = Path::new("/opt/indexio");
        let returned = install(&root, exe, false).unwrap();
        assert_eq!(returned, path);
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe, false).unwrap();
        let second = std::fs::read_to_string(&path).unwrap();
        assert_eq!(first, second, "second install must be byte-identical");

        let v: Value = serde_json::from_str(&second).unwrap();
        assert_eq!(v["model"]["name"], "gemini-3");
        assert_eq!(
            v["hooks"]["AfterTool"][0]["hooks"][0]["command"],
            "./after.sh"
        );
        let before = v["hooks"]["BeforeTool"].as_array().unwrap();
        assert_eq!(before.len(), 2);
        assert_eq!(before[0]["hooks"][0]["command"], "./audit.sh");
        let ours = &before[1];
        let names: Vec<&str> = ours["matcher"].as_str().unwrap().split('|').collect();
        for expected in [
            "run_shell_command",
            "grep_search",
            "glob",
            "read_file",
            "read_many_files",
        ] {
            assert!(names.contains(&expected), "matcher missing {expected}");
        }
        assert_eq!(names.len(), 5);
        assert_eq!(ours["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(ours["hooks"][0]["type"], "command");
        assert_eq!(ours["hooks"][0]["command"], gemini_hook_command(exe, None));
        assert_eq!(ours["hooks"][0]["timeout"], 10000);

        let before_print = std::fs::read_to_string(&path).unwrap();
        install(&root, Path::new("/other/indexio"), true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before_print);
    }

    #[test]
    fn installer_does_not_remove_ambiguous_name_matches_or_lookalikes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".gemini");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("settings.json");
        let keep = [
            "./my-hook gemini",
            "./run-hook gemini",
            "./other-wrapper hook",
            "echo hook gemini",
            "indexio hook gemini --flag",
            "# indexio hook gemini",
        ];
        let initial = json!({
            "hooks": {
                "BeforeTool": [
                    {
                        "matcher": "run_shell_command",
                        "hooks": [
                            {"type": "command", "name": "mine", "command": keep[0]},
                            {"type": "command", "name": "mine2", "command": keep[1]},
                            {"type": "command", "name": "indexio", "command": keep[2]},
                            {"type": "command", "command": keep[3]},
                            {"type": "command", "command": keep[4]},
                            {"type": "command", "command": keep[5]},
                            {"type": "command", "name": "indexio", "command": "old-indexio hook gemini"},
                            {"type": "command", "command": "& 'C:/old/indexio.exe' hook gemini"}
                        ]
                    },
                    {
                        "matcher": "read_file",
                        "hooks": [{"type": "command", "command": "/old/indexio hook gemini"}]
                    }
                ]
            }
        });
        std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

        let exe = Path::new("C:/Moved Tools/indexio.exe");
        install(&root, exe, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install(&root, exe, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);

        let v: Value = serde_json::from_str(&first).unwrap();
        let before = v["hooks"]["BeforeTool"].as_array().unwrap();
        assert_eq!(before.len(), 2, "unrelated group 0 + canonical group");
        let kept_handlers = before[0]["hooks"].as_array().unwrap();
        assert_eq!(kept_handlers.len(), keep.len());
        for (i, expected) in keep.iter().enumerate() {
            assert_eq!(kept_handlers[i]["command"], json!(expected));
        }
        let canonical = &before[1];
        assert_eq!(canonical["matcher"], MATCHER);
        assert_eq!(canonical["hooks"].as_array().unwrap().len(), 1);
        assert_eq!(
            canonical["hooks"][0]["command"],
            json!(gemini_hook_command(exe, None))
        );
        assert_eq!(canonical["hooks"][0]["timeout"], 10000);

        let exe2 = Path::new("/new/place/indexio");
        install(&root, exe2, false).unwrap();
        let moved_text = std::fs::read_to_string(&path).unwrap();
        install(&root, exe2, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), moved_text);
        let moved: Value = serde_json::from_str(&moved_text).unwrap();
        let all: Vec<&str> = moved["hooks"]["BeforeTool"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|g| g["hooks"].as_array().unwrap())
            .filter_map(|h| h["command"].as_str())
            .collect();
        assert_eq!(
            all.iter()
                .filter(|c| **c == gemini_hook_command(exe2, None))
                .count(),
            1
        );
        assert!(!all.contains(&gemini_hook_command(exe, None).as_str()));
        for expected in keep {
            assert!(all.contains(&expected), "{expected} must survive move");
        }
    }

    #[test]
    fn gemini_command_quoting_handles_host_shells() {
        let exe = Path::new(r"C:\Tools & Bob's $dir\indexio.exe");
        assert_eq!(
            gemini_hook_command_for(exe, None, true),
            r#"& 'C:/Tools & Bob''s $dir/indexio.exe' hook gemini"#
        );
        assert_eq!(
            gemini_hook_command_for(exe, None, false),
            r#""C:/Tools & Bob's \$dir/indexio.exe" hook gemini"#
        );
    }

    #[test]
    fn install_with_data_dir_pins_global_flag_and_rejects_wrong_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("gemini-dd");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("settings.json");
        let dd = tmp.path().join("data & Bob's $stash");
        let exe = Path::new(r"C:\Moved Tools\indexio.exe");
        std::fs::write(&path, r#"{"hooks":{"BeforeTool":[{"matcher":"read_file","hooks":[{"type":"command","command":"./keep.sh"},{"type":"command","command":"/old/indexio hook gemini"}]}]}}"#).unwrap();

        install_with_data_dir(&root, exe, &dd, false).unwrap();
        let first = std::fs::read_to_string(&path).unwrap();
        install_with_data_dir(&root, exe, &dd, false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first, "idempotent");

        let v: Value = serde_json::from_str(&first).unwrap();
        let before = v["hooks"]["BeforeTool"].as_array().unwrap();
        assert_eq!(before.len(), 2);
        assert_eq!(before[0]["hooks"][0]["command"], "./keep.sh");
        let cmd = before[1]["hooks"][0]["command"].as_str().unwrap();
        assert_eq!(cmd, gemini_hook_command(exe, Some(&dd)));
        assert!(is_indexio_hook_command(cmd, "gemini"));
        assert!(cmd.find("--data-dir").unwrap() < cmd.rfind("hook gemini").unwrap());

        let dd2 = tmp.path().join("moved-data");
        install_with_data_dir(&root, exe, &dd2, false).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            v2["hooks"]["BeforeTool"][1]["hooks"][0]["command"],
            json!(gemini_hook_command(exe, Some(&dd2)))
        );
        assert_eq!(
            v2["hooks"]["BeforeTool"][0]["hooks"][0]["command"],
            "./keep.sh"
        );

        for bad in [
            "[]",
            r#"{"hooks": []}"#,
            r#"{"hooks": {"BeforeTool": "bad"}}"#,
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
