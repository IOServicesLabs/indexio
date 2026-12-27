# Changelog

## 0.2.0

### Cross-client lookup hooks

- One shared routing engine now serves Claude Code, Kimi Code, Cursor, Codex,
  Google Antigravity, Gemini CLI, GitHub Copilot and current Devin/Windsurf, plus
  legacy Windsurf's deny-and-retry protocol. Each adapter preserves unrelated tool
  arguments and configuration, applies its own timeout units and wire schema, and
  fails open on malformed input or an over-budget route.
- Shell reads and searches keep transparent in-place rewrites with the typed
  command as fallback: Bash syntax for Bash tools and PowerShell 5.1-compatible
  syntax for generic Windows shell tools. Claude native Grep/Glob and the other
  clients' native Read/Grep/Glob equivalents require a typed Indexio MCP server
  registration and a freshly refreshed, complete preflight. Unsupported options,
  sensitive paths, empty or capped results and per-call identical retries use the
  native tool; native Read redirects only existing explicit 61–400-line ranges.
- `indexio setup kimi|cursor|codex|antigravity|gemini|copilot|devin` now registers
  the local MCP server and installs the matching hook with native JSON/TOML config
  merging, user/project scope rules, preflight validation, print-only support and
  idempotent repairs. Devin defaults to project scope; unsupported Kimi project
  hooks fail before any write. `indexio hook install --client CLIENT` and `--all`
  remain available for hook-only installation or repair.
- Antigravity gains a strictly validated native plugin bundle with manifest,
  namespaced MCP server, hooks, always-on rules and a graph/reference skill.
  `indexio setup antigravity --plugin` generates, validates and installs it through
  `agy`; plugin-aware native retry instructions use `indexio_indexio` while
  standalone configuration retains `indexio`.
- Native payload conformance now covers Kimi range reads, Antigravity canonical and
  legacy read/search aliases, Copilot `paths` and `indexio-<tool>` names, custom
  Codex/Copilot homes, and per-session interleaved retry markers. Real no-range
  Windsurf reads and all ambiguous/unsupported aliases continue natively.
- `indexio hook doctor --all [--json]` now checks complete event/matcher coverage,
  the configured executable, current-project registration, MCP visibility/effective
  server name, hook/MCP data-dir agreement and global/project disable flags. Trust
  and runtime verification stay explicit instead of producing false operational claims.
- Installer ownership matching now preserves lookalike user hooks and repairs only
  actual Indexio commands. Generated hook commands have shell-aware quoting for
  spaces, apostrophes, dollar signs, backticks and Windows `&` paths, with real
  `sh`, PowerShell and `cmd.exe` execution tests. Non-Claude hook commands carry the
  same absolute `--data-dir` as their MCP server, including paths with shell metacharacters.
- Final client conformance fixes cover Antigravity `MatchPerLine` content semantics and
  per-command `Cwd`, Cursor's `mcp_indexio_*` tool names and valid `{}` pass-through,
  Antigravity plugin `installDir`/user enablement, strict MCP transport validation,
  Copilot bare project MCP entries, and no-write errors for malformed hook containers.
- Added golden wire fixtures, subprocess tests for every adapter, Windows quoting
  and config-preservation tests, native redirection/cap/retry tests, and doctor
  coverage.

### Persistent code property graph and graph search

- Tree-sitter extraction now records per-file definition nodes, containment, typed
  references, qualifiers/receivers, import bindings and inheritance/implementation facts
  alongside the legacy symbol and call postings.
- New optional mmap shard sections store independently zstd-compressed graph documents and
  reverse reference/import postings. Delta indexing, tombstones, streaming compaction,
  worktree overlays and repository ACLs apply to graph data; older binaries continue to
  read the legacy sections.
- New MCP tools `resolve_symbol`, `find_references` and `graph_traverse` provide stable
  symbol IDs, source-reference handles, disambiguated incoming references and bounded typed
  traversal. `read_span` accepts a graph ID/reference, and exact graph targets can drive
  `impact_of_symbol` without merging same-named definitions.
- Same-file, import, module and receiver resolution is the precise default. Heuristic edges
  are labelled and opt-in. Ambiguous selectors return candidates instead of guessing.
- Extraction generation 2 and CAS layout v3 backfill graph facts on a full unscoped refresh.
  Mixed old/new indexes remain usable: graph-less files report legacy fallback/coverage
  rather than returning a false empty result.
- Exact compiler selectors: `resolve_symbol`, `find_references` and `context_for_symbol`
  accept `compiler` or `external_symbol`, and `graph_traverse` (`start`/`starts`),
  `impact_of_symbol` and `affected_tests` accept them in selector objects. Lookup reads
  `CompilerDoc` compact key postings with priority `id > compiler > ref > symbol` and
  optional `repo`/`path`/`line`/`kind` narrowing; compiler refs/edges carry
  `resolved_by: "compiler"` and confidence 1.0. Unknown, external-only or unimported keys
  return unresolved with empty results and `fallback_used: false` — no name-heuristic
  fallback. `read_span` still takes `id`/`ref`.
- MCP `code_search` gains opt-in `mode: "graph"` (`indexio-graph-retrieval`): lexical,
  chunk-BM25 and semantic seeds (`fusion: "rrf"` default or `"combmnz"`) plus bounded
  expansion over non-test callers, test callers, callees, imports and implementations.
  Options: `depth` (default 1; 0 = seed fusion only), `fanout` (default 8 per frontier
  symbol per channel), `graph_weight` (default 0.75) and `scope` (`start_repos` default,
  `current`, `all`). Heuristic/legacy edges are excluded (`include_heuristic: false`,
  `min_confidence` 0.80). Exact identifier resolutions pin the resolved symbol; ambiguous
  resolutions surface `ambiguous_candidates` and never become exact symbol seeds or
  expansion origins. Returns per-hit provenance, coverage and truncation metadata.
  `rerank: true` is rejected with `mode=graph`. CLI `search --mode` and HTTP `/search`
  remain lexical/semantic/hybrid (`indexio tool code_search` reaches MCP `mode=graph`).

### SCIP / LSIF compiler ingestion

- New crates `indexio-scip` (bounded streaming SCIP protobuf and line-by-line LSIF NDJSON
  readers, format auto-detection, moniker/package/relationship normalization, default
  256 MiB input cap and per-record/line budgets with diagnostics) and
  `indexio-compiler-ingest` (source-verifying planner, compact `CompilerDoc` keys,
  `CompilerStore` and shard import). The workspace now has 13 crates.
- New `indexio import-compiler` CLI with visible aliases `import-scip` and `import-lsif`
  (aliases take the same flags and still default `--format auto`). Flags: `--repo`
  (required, already registered), `--file` (required), `--format auto|scip|lsif`,
  `--store-root` (default `<data-dir>/compiler-store`), `--lock-wait-ms` (default 5000),
  `--force`, `--raw-compiler-slots` and `--json`.
- Exactness defaults: `StalePositionPolicy::DropUnverified` omits positions that do not
  verify on the chosen source text instead of token-reanchoring or guessing; compact
  `node_keys`/`ref_keys` get non-empty keys only for verified `CompilerExact` compiler
  identities (`CompactKeyPolicy` excludes token-reanchored and `LsifRangeSpan`
  span-fallback keys). Source preference is repository file on disk first, then embedded
  document text when the repo file is unavailable. Changed-source hash/token mismatches
  drop unverified positions and emit warning diagnostics; files with neither source
  are skipped.
- Import runs under one per-repo `RepoLock` and never modifies `RepoState` or git
  HEAD/worktree: (1) write one atomic delta shard (preserving superseded docs'
  `service_json` slots; only planned paths are rewritten), (2) tombstone superseded
  docs in their exact old shard files (`ShardSet` newest-wins also shadows them),
  (3) publish `CompilerStore` manifests (artifacts first, manifest temp+rename last).
  Identical live docs (`blob` + `CompilerDoc` + `FileGraph` + `has_graph`) are a shard
  no-op (`shard_path: null`, `docs_unchanged` counted) while store manifests are still
  upserted; `--force` disables that skip.
- Exit codes: `0` `committed` (`fully_committed: true`; recoverable record diagnostics
  can still report omitted facts/docs, so check `docs_written` and diagnostics);
  `1` `aborted_before_shard` (nothing durable changed); `2` partial durability
  (`shard_committed_tombstones_incomplete` or `shard_committed_store_not_published`),
  where the delta shard is already durable/queryable, the store manifest is not
  published, nothing is rolled back, and a `retry_hint` re-run converges state.
  Reports print as text or `--json`; output diagnostics are bounded to 50 entries with
  300-char messages plus `diagnostics_total` (stderr also gets an error/retry summary).
- `CompilerStore` layout: `manifests/<blake3(repo) hex>.manifest` (bounded raw bincode
  path-to-`ManifestEntry` map, atomic swap; repo names never in file names) and
  `artifacts/<facts_hex[0..2]>/<facts_hex>-<blob_hex>.cza` (zstd bincode
  `ArtifactEnvelope` holding `ExtractedArtifact`, compact `CompilerDoc` and hashed
  context). Blob, facts and payload digests are verified on lookup; old unreferenced
  payloads are retained for concurrent readers. Queries and normal sync/embed read shard
  sections, not `compiler-store` directly, and normal sync does not auto-import SCIP/LSIF.
- Limitations: paths omitted from a partial compiler index are left untouched (their
  manifest entries are never deleted by the import); an embedded-text fallback can
  import embedded bytes while `RepoState` commit/worktree fields stay at their prior
  values; external compiler keys only resolve or traverse to imported, ACL-visible
  targets; moniker-less LSIF span-only keys are not compact-posted by default.

### Agent tools and service graph: 19 MCP tools

- MCP now lists 19 tools (0.1.15 listed 13). Three new tools alongside the graph set:
  - `context_for_symbol` (`indexio-agent`): budgeted source/docs/signature/caller/
    callee/implementation/import/related-test bundle for one selector (`max_tokens`
    default 2000, `max_bytes` 32768, `max_source_lines` 120 and node/edge/candidate
    bounds); ambiguity returns candidates and no source or relations.
  - `affected_tests` (`indexio-agent`): ranked tests with runnable package-aware
    commands and witness chains for `targets`/`symbol_ids`, `diff` or `changed_files`
    (`repo` required with diff/changed_files); bounded traversal plus explicit
    `ambiguous_targets`, `unresolved_targets`, `input_issues`, `change_coverage`,
    `truncated`/`limits_hit` and package/content fallbacks (both default on).
  - `service_graph` (`indexio-service-graph`): `lookup_routes`, `lookup_rpc`,
    `lookup_di`, `lookup_config`, `lookup_sql`, `match_fact`, `match_targets` and
    `trace` over HTTP route/client, RPC/protobuf/gRPC, DI, config and SQL facts.
- Service facts are stored per file in `service_json` / `SERVICE_DOC` (shard section
  kind 24). Extraction is best-effort at ingest write time (`INDEXIO_SERVICE_GRAPH`
  default on; see switches below) and failures never fail source indexing. Readers
  serve stored slots regardless of the switch, `import-compiler` preserves superseded
  slots, and toggling the switch does not re-extract unchanged generation-2 files
  skipped by delta indexing.
- Fixed-width SQL/context/class/method search windows in Rust, Python, Java,
  TypeScript and SQL extraction now align to UTF-8 character boundaries. Non-ASCII
  source cannot panic a service-extraction worker, and regression coverage also
  validates emitted byte spans.
- Service graph precision and redaction: textual facts, cross-service matches and
  trace edges are labelled heuristic (`precision: "heuristic"`, `meta.heuristic: true`,
  with `confidence`/`evidence` on facts); `Precise` is never emitted by textual
  extraction. Ambiguous matches return ambiguous status and candidates without
  guessing. Trace `include_same_file` (default off) adds explicitly non-causal,
  heuristic `same_file_cooccurrence` edges. Config producer `value` fields are cleared
  before shard serialization and stripped again on load (`redact_config_values`
  default true); keys, `env_key` and source locations remain.
- `service_graph` is read-only, non-semantic and deferred on the live ACL/overlay view
  (HTTP `/mcp` included; `/mcp` does not list `refresh_index`). Lookups use bounded
  `limit`/`cursor` pages (default 50, default `QueryBounds` cap 200) with cursors bound
  to view generation and filters; `trace` budgets default to depth 4, 100 nodes, 200
  edges and 64 neighbors per node. Loading is bounded (default 500k visible files, 500k
  facts, 512 MiB doc bytes) and validates checksums/content IDs/lengths, reporting
  bounded `issues` plus load counters and `view` generation metadata. Six tools remain
  always-load (`read_span`, `code_grep`, `file_outline`, `code_search`, `recall`,
  `list_files`); the other 13 stay deferred.

### Bounded ingest, writer spill and MCP concurrency

- Ingest read/extract runs in streaming batches (target 8 MiB, at most 512 items) on
  cached dedicated rayon pools. Auto sizing picks power-of-two tiers `{2,4,8,16,32}`
  from logical CPUs, input bytes (~32 KiB per thread) and item count; worker stacks
  have a 4 MiB floor; at most 6 pools are cached. `INDEXIO_INGEST_THREADS` overrides
  with a positive integer clamped to 1..=256 and item count (0/unparseable ignored).
- `ShardWriter` buffers bounded payloads (default 32 MiB or 50,000 docs per batch),
  spills to atomic batch files in a scratch dir and merges at `finish` on dedicated
  scoped threads (default `min(4, CPUs)`) off the global rayon pool. Unfinalized writers
  clean up temp files and spill dirs on drop. `INDEXIO_SHARD_SPILL_BYTES` (>0 bytes)
  and `INDEXIO_SHARD_SPILL_THREADS` (>=1) override the defaults.
- Stdio MCP uses a fixed request worker pool with pipelining and a writer-preferring
  `RequestGate`: concurrent read calls are capped and `refresh_index` (notification or
  not) runs exclusively against reads, other refreshes and auto-refresh/reload inside
  read calls. `INDEXIO_MCP_WORKERS` sets both worker count and read cap (`1` = serial;
  default logical CPUs clamped to 2..=8; override clamped to 1..=64). JSON-RPC batches
  fan out on at most `min(batch_len, max_readers)` scoped helpers, one batch at a time
  under `batch_lock`, returning responses in input order — never one thread per
  request. This is separate from `INDEXIO_MCP_THREADS` (rayon/model pool sizing,
  default `min(16, CPUs)`, `0` uncapped).

### Environment switches and ANN/index planes

| Variable | Default | Effect |
|---|---|---|
| `INDEXIO_INGEST_THREADS` | unset (auto) | Ingest read/extract pool thread override, 1..=256 (also capped at item count). |
| `INDEXIO_SHARD_SPILL_BYTES` | 32 MiB | Writer buffered-payload spill budget in bytes (>0). |
| `INDEXIO_SHARD_SPILL_THREADS` | `min(4, CPUs)` | Scoped segment-build threads at writer `finish`. |
| `INDEXIO_SERVICE_GRAPH` | on | Write-time `SERVICE_DOC` extraction; `0`/`false`/`off`/`no` (case-insensitive) disable; readers still read stored slots. |
| `INDEXIO_CASEFOLD_INDEX` | off | Opt-in `1`/`true`/`on`/`yes` writes CASEFOLD_NGRAM sections 19/20 (`casefold_complete` META). Off or mixed incomplete shards fall back to the legacy case-variant search; final verified results match on/off. |
| `INDEXIO_GRAPH_CHUNKS` | off | Exact `1` chunks embed passes from stored `FileGraph` spans when usable instead of re-parsing with tree-sitter; docs without a usable span still use the legacy chunker. |
| `INDEXIO_MCP_WORKERS` | CPUs clamped to 2..=8 | Stdio MCP worker count and max concurrent read calls, clamped to 1..=64. |
| `INDEXIO_HNSW_THRESHOLD` | 1,000,000 | Per-segment row count (`n_rows >= threshold`) that writes a `.cihnsw` sidecar. |

- Vector HNSW: default v3 int8 segments at or above threshold write per-segment
  `CIHNSW2` `.cihnsw` sidecars using concurrent parallel insertion over mapped int8
  rows and query them with `ef = max(k*80, 800)` plus exact segment-score rescore (and
  prescan top-up when heavy tombstones yield fewer than `k` hits). Sidecars are bound
  to segment byte length/mtime and optional on open: missing, stale or corrupt
  sidecars fall back to the flat prescan. Repo-filtered and selective-predicate
  queries use exact repo-run or filtered binary prescan rather than quantized HNSW.
- ANN scale caveats remain: the flat binary prescan is an O(rows) Hamming scan per
  segment keeping `max(k*8, 256)` candidates per segment before exact rescore, so
  candidate pools and results depend on segment count and compaction layout, and
  unscoped cross-repo queries still scan every segment. HNSW is approximate and
  per-segment (not a global graph), trading graph build time/disk for scan avoidance.
  The IVF prescan stays removed for near-isotropic rindex vectors.

### Reliability

- MCP engine reloads (`reload_lock`) serialize the whole check-open/adopt-swap-publish
  sequence under one mutex; `shards_seen` is published only after a successful swap
  and a failed reload re-sets `reload_needed` so the next call retries instead of
  running on half-published state. Lock order stays watch/worktree-cache -> reload -> engine.
- Traversal and import budgets have defensive hard ceilings regardless of caller input:
  `graph_traverse` caps `depth` at 32, `max_nodes` at 10,000, `max_edges` at 50,000,
  `max_fanout` at 5,000, `limit` at 10,000 and starts at 1,000, with per-node import-posting
  expansion budgets bounded to 4,096..=50,000 postings. Agent context requests clamp
  `max_imports` to at most 2,000 (`max_tokens` 200k, `max_bytes` 2 MiB) and `affected_tests`
  clamps `max_importers_per_file` to at most 1,000 and `depth` to 1..=12.
- Decoded `FileGraph`/`DocData` caching is byte-bounded to 16 MiB per Engine
  (`GRAPH_DOC_CACHE_BYTES`, two-part weighted cache with bounded entries), so concurrent
  overlay views and repeated hub queries cannot grow graph caches without bound.
- HNSW sidecar saves write per-writer unique temp files (`pid` + nanos + atomic counter)
  and publish by atomic rename, cleaning up only that writer's own temp on error.
  Sidecars bind to and verify the segment byte-length/mtime stamp on open, and vector+BM25
  segment pairs write BM25 first with the vector rename as the commit point (half-written
  orphan pairs never become part of the plane), preventing wrong-segment pairings.
- Shard writer spill cleanup uses an exclusive `fs2` file lock (`try_lock_exclusive`)
  per spill directory: `cleanup_stale_spill_dirs` removes only abandoned dirs it can
  lock, never a live writer's locked dir. Only shard writers run spill reaping; index
  readers never reap spill directories.
- Warm `indexio embed --all` is a zero-vector no-op: unchanged chunks are embedding-CAS
  hits and existing vector rows are kept instead of re-embedded. Incremental changes
  embed only missing chunks; explicit full rebuilds and model-drift rebuilds still
  rebuild all vector rows without re-observing already-trained model text.

### Validation gate

- `bench/ab_improvements.py` is the integrated functional/performance A/B gate
  alongside `bench/ab_graph.py` and `cargo test --workspace`. It uses isolated temp
  source trees and data dirs (never `~/.indexio`) and supports offline fixture/oracle/
  mutation checks (`--self-test`, no binary needed), control-only baselines
  (`--baseline` / `--control-only`), `--quick` or `--full` (default) profiles and
  `--old`/`--new` (aliases `--control`/`--variant`; default Windows paths
  `.claude/improvement-ab/control/indexio.exe` and `target/release/indexio.exe`).
- Pass `--require-features` to gate `context_for_symbol`, `affected_tests`,
  `code_search` `mode=graph` and `service_graph` (plus their HTTP ACL checks) on
  variant B — control A is never penalized for lacking them. With `--baseline` the
  gate applies to the baseline binary itself. Without `--require-features`, missing
  features are recorded as `unsupported` non-fatally. Compiler CLI import and selector
  internals are covered by the Rust workspace/integration tests, not `--require-features`.
- Exit code is 0 iff executed correctness checks and oracle mutation tests pass (plus
  required feature checks). Performance ratios and cross-binary byte/latency deltas never
  gate; absent capability observations (no `.cihnsw` sidecar, no casefold plane) are recorded
  as unsupported/skipped rather than failed, while marker checks that run on a capable
  binary (casefold `=1` vs `=0` section markers) check plane correctness. JSON results default
  to gitignored `.claude/improvement-ab/baseline.json` or `ab_latest.json` (`--json-out`
  overrides).
- Current offline gate status (harness self-tests, distinct from the full A/B runs below):
  `bench/ab_improvements.py --self-test` passes 149/149 checks with 130/130 mutation
  oracles detected; `bench/ab_graph.py --self-test` passes 31/31. `tools/functest.sh` now
  asserts 19 listed tools including all 13 legacy tools (forcing `INDEXIO_MCP_FORMAT=json`
  for its legacy JSON checks) and its full run reports `ALL PASS`, including the warm
  `embed --all` zero-vector check. `bench/ab_graph.py` live runs still require a pristine
  pre-graph control (`check_control_tools` unchanged), while its `code_search` and
  `impact_of_diff` schema checks accept additive `mode=graph`/graph options and `maximum`
  safety ceilings and reject removal or constraint changes to existing fields.

### Measured performance (full A/B, working-tree build)

Full-profile release A/B measured on 2026-12-23 on Windows x86_64 (32 logical CPUs,
~32.5 GB RAM), comparing pre-integration control A (SHA-256 `4a5f55fe…`, `indexio 0.1.15`)
with integrated working-tree release build B (SHA-256 `14d2dcf1…`, also `indexio 0.1.15`).
That measured binary predated the 0.2.0 version bump; its feature code is included in this
release. Local result files:
`.claude/improvement-ab/final_release_ab_after_mixed_fix.json` and
`final_graph_ab_after_mixed_fix.json` (gitignored).

- Gates: `ab_improvements.py` (`--full --require-features`) passed **458/458** checks and
  detected **130/130** mutants; `ab_graph.py` passed **77/77** checks; serialized
  `cargo test --workspace -- --test-threads=1` passed, and the final mixed-shard delta passed
  **105** query tests with four explicit performance audits ignored. Legacy normalized parity
  checks and recall floors passed.
- Speed-ups (`median_A / median_B`): cold graph ID lookup 134.95 → 3.65 ms (**37.02x**), hub
  `find_references` `limit:1` 9,503.56 → 2.69 ms (**3,538.18x**), full 4,000 refs 9,899.10 →
  389.22 ms (**25.43x**), hub pages 9,440.00 → 5.55 ms (**1,699.98x**), pagination sweep
  (**12.54x**), repeated graph (**3.60x**), cold hub ingest (**1.73x**), MCP batch/pipeline/
  concurrent wave **3.56x / 4.93x / 4.39x**. Default embed (**0.99x**) and default semantic
  (**1.02x–1.03x**) are near parity with no HNSW graph built.
- Final real-fleet mixed-shard validation found and fixed a fallback that ignored valid partial
  `SYMBOL_ID` postings whenever any older shard lacked the section. Exact ID references now
  return verified non-empty partial hits immediately; empty or filter-rejected hits retain the
  full legacy/module fallback. On the installed 44,016-document view, the direct cold-reference
  probe improved from **186,539 ms** to **145 / 149 / 147 ms** across three fresh processes
  (median **147 ms**, **1,268.97x**) with the same three references; warm calls remained <1 ms.
  Fresh installed MCP processes measured **178,026.79 ms → 154.06 / 151.02 / 156.67 ms**
  (median **154.06 ms**, **1,155.57x**), also with identical references.
  Fixture coverage includes mixed old/new references, old-only IDs, ACL/overlay liveness, and
  filter-rejected partial hits. Results: `.claude/improvement-ab/mixed_shard_profile.json` and
  `installed_performance.json`.
- Context/test savings on the harness fixtures: `context_for_symbol` used **1 call vs 7**
  legacy calls and cut estimated text tokens by **89.44%** (~670 vs ~6,345; JSON format
  67.08%); `affected_tests` selected **4 of 30** fixture tests (**86.67% fewer tests**
  avoided 26 of 30, with package fallback off on that target probe).
- Trade-offs (not every workload is faster):
  - Small main graph-repos cold ingest **0.94x** (309.94 → 330.63 ms); `refresh_index`
    delta **30.97 → 37.93 ms** (**0.82x**).
  - Default lexical common term **0.90x** (38.80 → 43.28 ms); default warm/mixed/hot-cut/
    topic BM25-hybrid comparisons ranged **1.01x–1.17x**. Non-default warm-posting and mixed
    CombMNZ hybrid comparisons were **0.87x** and **0.88x**.
  - Forced small-scale ANN (`INDEXIO_HNSW_THRESHOLD=64` on tiny segments): embed
    **0.60x** (1,669.64 → 2,790.37 ms), `semantic_search` k10 **0.37x** (1.65 → 4.42 ms),
    `code_search` semantic **0.39x**; 32-topic top-1 accuracy and mean topic hit@10 fell
    1.000 → **0.9688** and minimum per-query topic fraction@10 fell 1.0 → **0.0** (above
    harness recall floors). Default HNSW threshold is 1M rows/segment and stayed inactive
    on small segments — **no verified 1M ANN performance/recall claim**.
  - Storage/ingest overhead: casefold opt-in (`=1` vs `0`) added **+371,520 B (+45.2%)**
    `.cidx` bytes on its fixture; default-on service slots (`=1` vs `=0` on B) added
    **+380,008 B (+65.6%)** on a 1,002-small-file micro corpus and **1.34x** ingest wall
    median there (small synthetic files magnify relative overhead).

Reproduce with local gitignored JSON outputs:

```bash
cargo build --release
cargo test --workspace -- --test-threads=1
python bench/ab_improvements.py --full --require-features \
  --old .claude/improvement-ab/control/indexio.exe \
  --new target/release/indexio.exe \
  --json-out .claude/improvement-ab/final_release_ab_after_mixed_fix.json
python bench/ab_graph.py \
  --old .claude/graph-ab/target-a/release/indexio.exe \
  --new target/release/indexio.exe \
  --json-out .claude/improvement-ab/final_graph_ab_after_mixed_fix.json
```

Substitute your own pre-integration control for `--old` (pre-graph 13-tool binary for
`ab_graph.py`) and the release binary to measure for `--new` on another machine; fixture
medians are hardware/corpus dependent.

## 0.1.15

TypeScript and React apps: type aliases are definitions, JSX elements are call
sites, and a symbol lookup no longer answers with a longer name when the exact
one exists. Measured on copies of three generated Next.js apps (132 TS/TSX
files) against grep:

| Case | 0.1.14 | 0.1.15 |
|---|---|---|
| `type X = …` aliases found by `symbol X` | 0 of 34 | 34 of 34 |
| JSX render sites (`<Board …/>`) found by `calls Board`, context providers aside | 0 of 62 | 62 of 62 |
| Render sites listed by `impact --file components/X.tsx` (depth 1) | 0 of 33 | 33 of 33 |
| Alias names answered only with longer names (`Status` → `StatusChart`) | 19 of 22 | 0 of 22 |

- `type X = …` and `export type X = …` in `.ts`/`.tsx`/`.js`/`.jsx` are
  indexed as definitions of kind `type`, so `find_symbol`, `file_outline` and
  `read_span` see them.
- A JSX element that renders a component is a call of that component:
  `<Board />` and `<AppShell>…</AppShell>` (one site, at the opening tag), and
  `<ui.Button>` as a call of `Button` (a member name matches by its last
  segment, as `a.b()` does). Lowercase intrinsic elements (`<div>`,
  `<motion.div>`), `<Ctx.Provider>`/`<Ctx.Consumer>` and an old-style `<Foo>x`
  type assertion in a `.ts` file are not. `who_calls`, `calls` and `impact`
  now list the files and functions that render a component.
- A function bound to a module-level `const` is its calls' caller:
  `const Board = () => …`, `export const Card = memo(function () {…})`. Their
  calls were filed under the top level before, so an impact walk stopped there.
  Functions bound with `let` or `var`, and an anonymous `export default
  function`, still file their calls under the top level.
- `Status` returned `StatusChart`: the lookup was already exact first, but
  `Status` was a type alias, not indexed, so no definition matched exactly and
  the substring fallback answered. With aliases indexed the exact definition
  answers alone. When the fallback does answer, `find_symbol` now says so on
  its first line (`no definition named exactly …`) and `indexio symbol` prints
  that note on stderr, so a longer name is not read as the definition.

### Upgrading an existing index

Indexes built before 0.1.15 hold no aliases or render sites for files that have
not changed since. No manual step is needed: the extraction cache keys TS/JS
entries by an extractor generation, and each repo records the generation it was
built with. The next `indexio sync`, `indexio reindex` or MCP auto-refresh of a
repo re-extracts its unchanged TS/JS files once, and only those (other
languages keep their cached results). The background sync of an MCP server
treats a repo built by an older version as due. Until a repo has had that pass,
its TS/JS symbols and calls are the 0.1.14 ones. The shard format is unchanged,
and an older binary still reads the index. Restart or upgrade every indexio MCP
server that shares the data dir: an older binary drops the recorded generation
each time it rewrites a repo's state, so until then 0.1.15 re-extracts that
repo's TS/JS files on its next sync.

### Memory

Memory. One MCP server runs per agent session, and ten of them on one data
dir held 8 to 9 GB between them, single servers 1 to 2 GB, with peaks near
10 GB. A server now starts in under 20 MB, stays in the low hundreds under
constant edits, and goes back to about 15 MB when it is idle. No change to the
on-disk formats; 0.1.14 servers can share the data dir with new ones.

Measured with one server on a copy of a live data dir (57 repos, 986k vector
rows), an edit every 2 seconds and tool calls throughout, for 12 minutes:

| | 0.1.14 | 0.1.15 |
|---|---|---|
| Fresh server, before any call | 250 MB | 6–19 MB |
| Peak during the run | 2,328 MB | 238 MB |
| End of the run | 1,400 MB | 220 MB |
| Heap actually in use at the end | 288 MB | 55 MB |
| Largest maintenance spike | ~2,000 MB, inside the server | 50 MB, in a short-lived child |
| Threads | 100 | 37 |
| Hybrid search, median | 440 ms | 166 ms |
| Lexical search, median | 227 ms | 90 ms |

Memory figures are private bytes of the process.

| Operation | 0.1.14 | 0.1.15 |
|---|---|---|
| Lexical merge of a real 8-shard window | 1,674 MB, 19.3 s | 81 MB, 10 s |
| Full vector merge, 137k rows | 1,692 MB, 7.8 s | 23 MB, 2.5 s |
| Full vector merge, 986k rows | not run (about 10 GB by extrapolation) | 82 MB, 20 s |
| Full re-embed, 137k rows | 2,378 MB | 814 MB |
| Model save | 500 MB | 2.6 MB |
| CLI `embed` with nothing to do | 545 MB | 80 MB |
| `index_stats`, peak | 436–445 MB | 58 MB |

- Vector row metadata (hash, repo, path, lines of every row) is read from the
  mapped segment instead of being parsed into the heap: 193 MB per server at
  986k rows, and as much again on every embed, which parsed a second copy.
  Servers and passes in one process share an open segment.
- Lexical shard merges stream from the mapped inputs into the new shard
  (output byte-identical to 0.1.14's) and the merge window takes the small
  shards first, so a few megabytes of deltas no longer rewrite the largest
  shard. Compaction starts above 10 shards and merges down to 8 (was 12 and
  6). A posting list found out of order is sorted instead of failing the merge.
- Vector and BM25 segments are written a row at a time: embeds, folds, full
  merges and rebuilds no longer hold every row of the plane. A rebuild needs
  about twice the segment size in free disk space while it runs.
- A compaction copies the int8 rows it carries. Until now it took each row
  through f32 and the quantizer again, which set the binary-code bit of every
  component stored as zero (about 6% of the code bits of a real segment) and
  so changed what the prescan of a semantic search picked after each
  compaction.
- The model's label cache is a fixed 4 MiB table (it grew without bound, up to
  several hundred MB), and a model save streams the snapshot instead of
  building it in memory. A server saves the model when it is dirty, 5 minutes
  have passed since the last save, and either 64 new texts were observed or
  the oldest unsaved one has waited an hour.
- Compaction, vector folds and the drift re-embed run in a short-lived child
  process (`indexio maintain`, below-normal priority, one at a time per data
  dir under `compact.lock`), so their memory goes back to the system when
  they finish instead of staying in the server's heap. Each pass writes a line
  to `<data dir>/maintain.log`.
- A server idle for 10 minutes drops its caches, parked engines and free heap,
  and no longer opens an engine for every shard another process writes. The
  first call after that pays for the reload (about 100 ms more on a hybrid
  search in the test).
- `indexio mcp` no longer starts a tokio runtime (32 threads), and its two
  worker pools are capped at 16 threads.
- The server's per-session maps (`read_span` history, repair attempts) are
  bounded.

Settings (environment):

| Variable | Default | Meaning |
|---|---|---|
| `INDEXIO_MCP_THREADS` | 16 | Threads per worker pool of an MCP server; 0 = no cap |
| `INDEXIO_IDLE_TRIM_SECS` | 600 | Idle time before a server drops what it can rebuild; 0 = never |
| `INDEXIO_PREPARE_WINDOW_SECS` | 300 | How recently a call must have been made for a server to open an engine ahead of the next one |
| `INDEXIO_IDLE_HEAP_RELEASE` | on | Ask the allocator to return free memory at the idle trim |
| `INDEXIO_MAINT_INPROCESS` | off | Run maintenance inside the server, as 0.1.14 did |
| `INDEXIO_MAINT_TIMEOUT_SECS` | 3600 | Deadline of one maintenance child |

Checked on copies of a live data dir: 636 MCP calls replayed from real
sessions, 619 answers byte-identical to 0.1.14 and the other 17 identical once
both versions read the same copy (the two copies had synced the live repos at
different moments); a new server and 0.1.14 servers on one data dir for 5
minutes without an error; no file lost its vector rows.

Known and unchanged: a semantic search rescans at most `max(8k, 256)`
candidates per vector segment whatever the segment's size, so its answers
depend on how the rows are spread over segments and change when segments are
merged, in 0.1.15 as in 0.1.14.

## 0.1.14

Fixes a deadlock that left a long-running MCP server silent until it was
restarted. No change to search results or tool output.

- A background embed (a transcript import, a sync of other repos) that
  overlapped an edit's embed or the periodic model save could block every
  worker thread on the semantic model's lock while the holder of that lock
  waited for those same threads. The server then used no CPU and answered no
  further tool call; the harness gave up on each one after its 30 minute idle
  timeout. Work done under the model lock now runs on its own thread pool, the
  write lock is held per batch, and the server's call path no longer takes the
  lock at all.
- The per-repo write lock gives up at its deadline when the lock file can be
  neither created nor removed, instead of retrying without a pause.
- A/B against 0.1.12 on copies of a live data dir: 102 MCP calls with the same
  answers, median 29.0 → 31.6 ms, and a full `embed --rebuild-model` that
  writes a byte-identical model.

## 0.1.13

Cleanup of the CLI help and the docs, plus an rtk hook fix. No change to search
results or tool output.

- `indexio --help` and the subcommand help no longer carry internal design-doc
  tags such as `(SPEC-P7)`. The hook help now describes the in-place rewrite
  instead of the deny that 0.1.11 replaced, and lists the `powershell` and
  `session-start` hooks. The `--rerank` help says what it does without a
  reranker endpoint: nothing.
- `indexio hook install` keeps rtk's command in settings under a matcher that
  never runs, so rtk sees its hook and stops printing "No hook installed", and
  `rtk init -g` does not add the competing hook back.
- Docs: macOS is listed as build-from-source, since releases carry no macOS
  binaries. The README describes the PowerShell hook and `# raw` as they work
  now, and `docs/DEVELOPMENT.md` drops stale counts and commands.

## 0.1.12

0.1.11's in-place answers lost to rtk: with both hooks installed, a `grep`,
`cat`, `head` or `tail` that indexio answered was also rewritten by rtk's
Bash hook (`rtk grep`, `rtk read`), and Claude Code ran rtk's version. That
was 204 of the 224 commands 0.1.11 answers in the A/B replay.

- `indexio hook install` moves rtk's `rtk hook claude` entry into indexio's
  Bash hook (`hook bash --then 'rtk hook claude'`): indexio answers what the
  index can, and every other command goes to rtk unchanged, so each call gets
  one rewrite. Run `indexio hook install` again after `rtk init`.
- `indexio hook bash --then '<hook command>'` chains any hook the same way.

## 0.1.11

Shell reads are answered from the index in place instead of being denied.
A deny showed up as a hook error, cost a round trip, and stranded sessions
that could not call the indexio tools (MCP server disconnected, tools deferred
or missing in a subagent). A/B tested against 0.1.10 on a copy of the real
index by replaying the 570 Bash and PowerShell commands the hooks denied over
two weeks of Claude Code sessions.

### A/B results

| Case | 0.1.10 | 0.1.11 |
|---|---|---|
| Denied shell commands (570 replayed) | 302 still denied | 0 denied: 225 answered from the index, the rest run as typed |
| Output of the 217 answered commands that could be re-run | 218.7k tokens | 137.4k tokens (-37%) |
| Exit status differing from the typed command | — | 0 of 217 |
| `grep -n` answers missing a line the typed grep prints | — | 0 of 126 |
| Hook time, median | 37 ms | 14 ms |

### Hooks

- The Bash and PowerShell hooks rewrite a read or search the index answers
  exactly to `{ indexio tool <name> <args> || <typed pipeline>; }` and allow
  it. The typed command runs if the index cannot answer (tool error, a grep
  with no matches, a grep longer than the index lists).
- Only exact equivalents are served: grep flag bundles (`-nE`, `-rniw`),
  `-F/-w/-x/-i/-m/-A` are modelled; `-v/-c/-l/-B`, `--include`, several
  patterns, `sed` transforms, a filter after a read, comments and command
  substitutions run as typed. `grep -E` patterns are no longer mangled as
  basic regexes, and `\s`/`[^…]` never match across lines.
- PowerShell: `| Select-Object -First/-Last N` after `Select-String` is kept;
  `| ForEach-Object`/`Where-Object` and filtered `Get-ChildItem` run as typed.
- The Read hook still refuses whole-file reads of long indexed files, but lets
  them through when the caller cannot call indexio: its transcript shows
  `No such tool available: mcp__indexio__…`, or it is an agent whose `tools:`
  exclude indexio.
- New `indexio tool <name> [json|base64url]` runs one MCP tool from the shell.

### Search

- `code_grep` with `case:no` is case-insensitive (it was ignored: the pattern
  is a regex and `case:` only reached literals).
- `path:` filters take anchors: `path:^Cargo.toml$` is that one file,
  `path:^src/` a folder; a bare `path:x` is still a substring.

## 0.1.10

Hooks that follow how agents actually read files, a PowerShell hook, Claude Code
memory notes in `recall`, fewer repeated answers, and compaction that no longer
rewrites the whole index. 30 changes, every one A/B tested against 0.1.9 on a
copy of a real 49-repo, 12k-file index by replaying real calls from two weeks of
Claude Code sessions.

### A/B results

Measured on Windows 11, 32 cores. "Before" is 0.1.9.

| Case | 0.1.9 | 0.1.10 |
|---|---|---|
| Greps with 5+ alternatives (1,972 real calls) | some files dropped | 82 calls gain lines, 0 lose any |
| Hook that cannot decide in time | waits for the 10.7 s timeout | allows after 3 s |
| Time to deny a read | 40.8 ms median | 17.8 ms median |
| PowerShell reads of indexed files | not hooked | routed to indexio (108 denies over 2,065 calls, 394.6k chars) |
| Identical `read_span` answers repeated in a session | sent in full | one line; -10.3% `read_span` output |
| Repeated `code_grep` / `code_search` / `file_outline` answers | sent in full | -5.9% / -12.3% / -15.1% output |
| Reads of an agent worktree's identical copy | not hooked | routed to indexio (0.93M of 1.75M chars) |
| Failed calls from real sessions (55) | 39 answered | 45 answered, 0 broken |
| Grep across all repos (`fn locate`) | 17.4 ms | 9.7 ms |
| Shard compaction while shards are being written | 28-30 s, ~2.5 GB | 13-25 ms, 220 MB or less |
| `indexio compact` of 48 shards | 32.0 s | 0.9 s |
| Vector compaction of 13 segments | 11.2 s, 2.8 GB | 0.8 s, 101 MB |
| Hybrid answers after vector compaction (vs before it) | 83% identical | 100% identical |

1,500 real hook calls and 1,520 real search calls return the same verdicts and
answers as 0.1.9 wherever a change was not meant to alter them.

### Hooks

- New PreToolUse hook for PowerShell: `Get-Content`, `Select-String`,
  `Get-ChildItem | Select-String`, `-Tail N`, and `$c = Get-Content f` followed
  by line ranges or loops get the same treatment as the Bash hook. Run
  `indexio hook install` again to add it.
- A hook gives a verdict within 3 s or allows the call.
- The re-index after a deny runs in a detached process, and is skipped for the
  session's own repo (the server already watches it).
- Reads of 60 lines or less go through, whether a Read range, `sed -n`,
  `head`, `tail`, `Get-Content`, or a whole file that short.
- Sending a denied call again unchanged lets it through.
- Byte views and counts (`cat -A`, `head -c`, `tail -f`, `| wc`,
  `| uniq -c`), `grep -c/-l/-L/-q/-o` and Python byte-analysis one-liners are
  no longer denied.
- `tail -n N` and multi-range `sed -n 'A,Bp;C,Dp'` are answered with exact
  `read_span` ranges instead of a whole-file outline.
- A read of a file in `.claude/worktrees/<wt>/` that is byte-identical to the
  indexed file is redirected to it; an edited copy is left alone.

### Search and lookups

- Regex prefilters keep every alternation branch (5+ branches lost files).
- `(?i)` regexes use the trigram index instead of a brute-force scan.
- Lookaround regexes return a superset with a note instead of an error.
- `code_grep` and lexical `code_search` leave session transcripts out of the
  search itself unless asked for (`repo:sessions`).
- File tools without `repo` use the session repo when it has the path, else
  the one repo that does; `repo` plus a path that starts with the repo folder
  name resolves.
- `code_search` accepts `code_grep`'s `pattern`, `repo` and `path`.
- An answer identical to one the session got in the last 20 minutes from
  `read_span`, `code_grep`, `code_search` or `file_outline` (400+ chars) comes
  back as one line. Sending it again returns the text; a compaction or
  `/clear` resets this.
- `read_span`, `code_grep`, `file_outline`, `code_search`, `recall` and
  `list_files` are marked always-load, so Claude Code skips a ToolSearch round
  trip before using them.

### Sources

- Claude Code memory notes (`~/.claude/projects/*/memory/`) are indexed with
  the transcripts; `recall` searches them, this project's notes first.
- A session whose unregistered checkout sits beside three or more registered
  repos adds it (git or a plain project folder up to 20,000 files, never a
  folder of repos). Opt out with `INDEXIO_NO_AUTO_ADD` or
  `<data_dir>/auto-add-skip`.
- A repo with no commit yet is indexed from its working tree.
- Config files opened by name are indexed: `Caddyfile`, `Dockerfile.*`,
  `.gitignore`, `.dockerignore`, `*.example`, `*.inf`, `*.patch` and similar.
  Secret files are still skipped.

### Compaction

- Shard compaction merges the cheapest run of adjacent shards instead of
  always the oldest, so the big base shard is not rewritten for every few
  small deltas. Once tombstones pass 30% the oldest run is merged, which drops
  dead docs.
- Vector compaction merges only the small segments when that is enough and
  carries the large one over untouched.

## 0.1.9

Faster freshness, a self-healing semantic plane, a team server built for many
developers at once, and a much cheaper `impact_of_diff`. 57 changes, every one
A/B tested against the build before it on a copy of a real 49-repo, 12k-file
index. Replays of 1,500+ real MCP calls from a week of Claude Code sessions
return byte-identical output except where a change meant to alter it.

### A/B results

Measured on Windows 11, 32 cores. "Before" is 0.1.8 unless the row says
otherwise.

**Local sessions (stdio MCP server)**

| Case | 0.1.8 | 0.1.9 |
|---|---|---|
| Next call after a file is touched | 50 ms | 0.8 ms |
| First call after an edit | 93 ms | 50 ms |
| Second call after an edit | 20 ms | 0.5 ms |
| First call after another session writes the index | 22 ms | 3 ms |
| First refresh in a new session (large repo, cold) | 5.4 s | 1 ms |
| Transcript import before a compaction | 1.2 s | 0.2 s |
| Files with no semantic vectors (wedged plane) | 986 | 36 (empty files) |
| `impact_of_diff` on a 158-file working tree | 2.8 s, 140 KB | 0.4–0.6 s, 23 KB |
| `impact_of_diff` text, small / medium / large diff | 756 / 5.8k / 12.8k tokens | 603 / 4.6k / 4.9k tokens |
| `code_search` p50 over 1,529 real calls | 14.5 ms | 12.4 ms |
| Bash/Read hook denying a file read | 115 ms | 21–23 ms |
| Bash hook denying a grep | 115 ms | 57 ms |

Replay of 1,862 real calls: 9 calls that failed now answer, 4 greps that
returned nothing find the real code, 1 grep that matched the wrong file
matches the right one, 11 empty greps say the path filter matches no indexed
file, outlines are 2.5–4.3% smaller. 600 real hook calls: identical decisions.

**Team server (`indexio serve`)**

| Case | 0.1.8 | 0.1.9 |
|---|---|---|
| Light call while 16 users run heavy queries (p50 / p95) | 182 / 630 ms | 1.3 / 14 ms |
| `/health` p99 under that load | 493 ms | 0.4 ms |
| Heavy-query throughput, 16 users | 1x | 5.9x (3.3x, then 1.8x, each A/B'd against the build before) |
| A sync's changes visible to users | after `/admin/reload` | ~1 ms after the sync |
| First hybrid search after startup | 77–192 ms | 20 ms |
| Memory per developer with an overlay (24 users) | 33.6 MB | 1.2 MB |
| First call after a developer's edit | 36 ms | 0.5 ms |
| Server time to apply an uploaded edit | ~166 ms | ~95 ms |
| Team-sync hook on every indexio call (no new edits) | 281 ms | 113 ms |
| Bytes on the wire for 300 real calls | 824 KB | 370 KB |
| Remote answers identical to a local session's (400 calls) | 96% | 100% |

### Semantic plane

- Vector and BM25 segments are written as a pair and become visible together;
  a half-written pair left by a crash is reaped, which un-wedges embeds.
- Embed failures leave a marker and `index_stats` reports an unhealthy plane.
- Abandoned `.tmp` files are cleaned up.

### Freshness

- After an edit only the files the watcher saw change are re-checked; a
  `.gitignore` edit still triggers a full pass.
- Per-repo stat caches are saved to disk and shared by the server, the hooks,
  `refresh_index`, transcript and log imports, plain folders and the CLI.
- Index writes by other processes are reopened and warmed in the background;
  no double reopen after the server's own edit, none after a background embed.
- One server per 10 minutes runs the background sync of other repos.

### Search and lookups

- `read_span` and `file_outline` default to the session's repo and accept
  `repo:path` and absolute paths.
- `code_grep`: doubled backslashes retried as single escapes, path filters
  with a repo name or an absolute path, `(a|b)` groups, and a note when the
  path filter matches no indexed file.
- Impact and `who_calls` ignore call sites in other language families;
  `who_calls` judges sites in output order and stops at the limit (hub names
  ~15x less CPU).
- Literals are verified rarest first, so candidates missing a rare word fail
  before the common words are scanned.
- Prose documents up to 2 MiB are indexed (was 256 KiB).
- Outlines drop redundant `N-N` ranges and `method` labels; impact changed
  lines print as ranges.
- Content and outline caches keep their working set (two generations) instead
  of clearing when full; the content cache is bounded by bytes.

### `impact_of_diff`

- Both sides of every changed file are parsed in parallel through a
  content-keyed outline cache; import searches run once per module key, side
  by side; the caller walk looks names up in parallel chunks.
- The report lists changed definitions once per file, names roots only when
  they add something, and caps very long lists (150 definitions, 40
  importers) with counts for the rest.

### Team server

- Requests run off the async runtime, and the engine is swapped without
  holding a lock across a request.
- The server follows `<data_dir>/shards` by itself and parses the semantic
  plane at startup and after each embed.
- Developer overlays sit on the one shared index instead of copying it, and
  are prebuilt right after each upload.
- One shared content cache, `INDEXIO_CONTENT_CACHE_MB` (default 1024), serves
  every user's searches.
- Small lookups stay off the shared thread pool while the server is busy.
- Responses are gzipped; the hook uploads large patches gzipped.
- Remote sessions get a current repo (`X-Indexio-Repo`, else the repo they
  last synced) and `impact_of_diff` over their synced worktree.
- Applying an upload takes 3 git calls instead of 6; overlay stamps are kept
  in memory.
- The team-sync hook needs two git calls when nothing changed.
- A relative `--data-dir` no longer breaks overlays.

### Hooks

- The indexed check is one scoped lookup; a denied single-file read refreshes
  that file only; repo roots are matched before canonicalizing them.

### Build

- `tools/build-release.sh` also retries rustc's illegal-instruction crash.
