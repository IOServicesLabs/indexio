---
name: indexio
description: >-
  Search and navigate indexed codebases with Indexio MCP tools: symbol lookup,
  reference and call-graph tracing, bounded code reading, and change impact and
  affected-test analysis. Use when exploring unfamiliar code, finding callers
  or definitions, planning a refactor, or checking blast radius before editing.
---

# Indexio code intelligence workflow

The plugin bundles an MCP server with key `indexio`, exposed as server
`indexio_indexio` (`indexio` when registered standalone). With Antigravity lazy
tool loading, call tools through `call_mcp_tool` using `ServerName`, `ToolName`,
and `Arguments`; eager tools can be called as `mcp_indexio_indexio_<tool>`.

## Workflow

1. **Orient in the workspace**
   - `index_stats` / `list_files`: confirm what is indexed and which repos exist.
   - `semantic_search` or `code_search`: find candidate symbols or concepts when
     you only have a natural-language description.
2. **Pin down the symbol**
   - `find_symbol` / `resolve_symbol`: resolve a name to concrete definitions
     (prefer exact qualified matches over similarly named symbols).
   - `context_for_symbol`: fetch the definition plus surrounding context in one
     call. Use `file_outline` and `read_span` for targeted structure and lines.
3. **Trace connections before changing code**
   - `find_references` / `who_calls`: enumerate callers and references.
   - `graph_traverse`: walk multi-hop call or dependency relationships for
     architecture questions.
   - `impact_of_symbol` / `impact_of_diff`: compute blast radius of a symbol or a
     pending diff. Use `impact_of_diff` early to check your current edits.
4. **Verify proportionally**
   - `affected_tests`: identify tests covering the changed symbols and run them.
   - If index results look stale after external edits, use `refresh_index` or
     re-sync the repo with the `indexio` CLI before trusting impact results.

## Tips

- Keep lookups symbol-first: resolve symbol -> context/references -> impact,
  rather than broad recursive greps across build or vendor directories.
- Always pass explicit paths/ranges to `read_span` and keep ranges bounded.
- Hook rewrites are an accelerator, not a guarantee: if a native Read/Grep or
  shell command is allowed unchanged, the hook found no exact indexed rewrite.
