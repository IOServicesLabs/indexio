# Indexio-first code lookup and impact analysis

Use the Indexio MCP server for code search, symbol navigation, call graphs, and
change impact before falling back to shell grep/find or reading whole files.
This plugin's server key is `indexio` and its effective Antigravity server name
is `indexio_indexio`. Tools are lazy-loaded by default: inspect the schema file
for a tool if needed, then invoke it via `call_mcp_tool` with ServerName
`indexio_indexio`, ToolName, and Arguments (or call `mcp_indexio_indexio_<tool>`
directly if a tool was configured eager). Standalone registrations use server
name `indexio`.

- Locate symbols with `find_symbol` or `resolve_symbol` before grepping.
- Read context with `context_for_symbol`, `file_outline`, or bounded `read_span`
  ranges rather than loading entire files.
- Trace relationships with `find_references`, `who_calls`, and `graph_traverse`.
- Assess edits with `impact_of_symbol` or `impact_of_diff`, and use
  `affected_tests` to pick tests to run.
- Use `code_search` or `code_grep` for literal text or pattern matches when the
  symbol graph is not the right tool. Keep queries scoped to the active repo.
- The PreToolUse hook rewrites supported shell/native lookups only when they
  match indexed equivalents; a pass-through means the native tool still runs.

ACP editor sessions (`agy acp`): Antigravity's ACP server loads hooks from
workspace `.agents/hooks.json` and global `~/.gemini/config/hooks.json` rather
than plugin-bundled `hooks.json`, and hook argument rewrites can differ under
ACP. When connected through an ACP editor, call the Indexio MCP tools directly
instead of relying on this plugin's hook interception.
