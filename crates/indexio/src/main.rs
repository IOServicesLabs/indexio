//! indexio: binary crate — CLI (clap), HTTP server (axum) and MCP server
//! (stdio JSON-RPC) for the indexio engine.

#![allow(clippy::type_complexity)]
#![recursion_limit = "256"]

mod client_setup;
mod impact_cli;
mod mcp;
mod hook;
mod mcp_text;
mod redact;
mod runs;
mod sessions;
mod usage;
mod watch;
mod serve;
mod sysmem;
#[cfg(feature = "memstat")]
mod memstat;

#[cfg(all(feature = "memstat", not(feature = "dhat-heap")))]
#[global_allocator]
static GLOBAL: memstat::Counting = memstat::Counting;

#[cfg(feature = "dhat-heap")]
#[global_allocator]
static GLOBAL: dhat::Alloc = dhat::Alloc;

#[cfg(all(feature = "mimalloc", not(feature = "memstat"), not(feature = "dhat-heap")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::Context;
use clap::{ArgGroup, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use indexio_embed::embed::{Embedder, HashEmbedder, HttpEmbedder};
use indexio_embed::rindex::RandomIndexingEmbedder;
use indexio_embed::pipeline::EmbedReport;
use indexio_embed::rerank::{HttpReranker, NoopReranker, Reranker};
use indexio_embed::store::EmbedCas;
use indexio_index::ShardSet;
use indexio_ingest::org_sync::{OrgSyncOptions, OrgSyncReport};
use indexio_ingest::sources::{self, SyncOptions, SyncReport};
use indexio_ingest::{Cas, IndexReport};
use indexio_query::{Engine, FusionAlgo, SearchMode};
use indexio_types::{EngineStats, SearchHit};

#[derive(Parser)]
#[command(name = "indexio", version, about = "indexio: local code search engine")]
struct Cli {
    /// Data directory (shards/, cas/, repos/).
    /// Overrides $INDEXIO_DATA_DIR; default ~/.indexio.
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Add a source and index it now. A source is a local folder
    /// (every git repo under it, any depth; a folder with no repos is
    /// indexed as-is), `github:ORG`, `github:OWNER/REPO`,
    /// `azdo:ORG/PROJECT`, `azdo:ORG/PROJECT/REPO`, or any clone URL.
    /// Remembered in <data-dir>/sources.json so `indexio sync` keeps it fresh.
    Add {
        /// Folder path, github:…, azdo:…, or a git URL.
        source: String,
        /// Where remote repos are cloned (default <data-dir>/remotes/…).
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Include forked repos (GitHub).
        #[arg(long)]
        include_forks: bool,
        /// Include archived (GitHub) / disabled (Azure DevOps) repos.
        #[arg(long)]
        include_archived: bool,
        /// Full clone instead of --depth 1.
        #[arg(long)]
        full_clone: bool,
        /// Cap the number of repos taken from a remote source (trial run).
        #[arg(long)]
        limit: Option<usize>,
        /// Remember the source but do not sync it now.
        #[arg(long)]
        no_sync: bool,
        /// Skip the embed step after indexing.
        #[arg(long)]
        no_embed: bool,
        /// Folder sources: a folder under it (relative path) never indexed,
        /// neither as a repo nor as loose files. Repeatable; remembered.
        #[arg(long = "exclude", value_name = "PATH")]
        exclude: Vec<String>,
        /// Folder sources: index the text layer of PDFs among the files that
        /// are not in a repository, instead of their name only. Remembered.
        #[arg(long)]
        pdf_text: bool,
    },
    /// Sync every remembered source (clone/pull, discover, delta re-index)
    /// plus any repo registered outside a source, then embed. Cron this.
    Sync {
        /// Skip the embed step.
        #[arg(long)]
        no_embed: bool,
        /// Cap repos per remote source (trial run).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// List remembered sources and registered repos.
    Sources,
    /// Forget a source (indexed repos stay searchable until compacted away).
    Remove {
        /// The source as typed for `indexio add`.
        source: String,
    },
    /// Index a local git repo at HEAD (or a plain folder without git).
    Index {
        /// Path to the git repository.
        repo_path: PathBuf,
        /// Repo name (default: directory basename).
        #[arg(long)]
        name: Option<String>,
    },
    /// Delta re-index of registered repo(s).
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["repo", "all"]))]
    Reindex {
        /// Re-index this registered repo.
        #[arg(long)]
        repo: Option<String>,
        /// Re-index all registered repos.
        #[arg(long)]
        all: bool,
        /// Index the WORKING TREE (uncommitted edits, untracked files not
        /// ignored by git) instead of HEAD; delta by content hash.
        #[arg(long)]
        worktree: bool,
    },
    /// Import a SCIP protobuf or LSIF JSON compiler index into a registered repo.
    ///
    /// Writes one atomic delta shard (preserving service_json slots and verified
    /// compact compiler keys), tombstones superseded old docs, and publishes
    /// CompilerStore manifests without changing git HEAD/worktree or RepoState.
    /// Exit codes: 0 = committed, 1 = aborted before shard, 2 = partial durability.
    #[command(name = "import-compiler", visible_aliases = ["import-scip", "import-lsif"])]
    ImportCompiler {
        /// Registered repo name (as in <data-dir>/repos/<repo>.json).
        #[arg(long)]
        repo: String,
        /// Path to a SCIP protobuf index (index.scip) or LSIF NDJSON dump file.
        #[arg(long)]
        file: PathBuf,
        /// Input format: auto-detect from bytes (default), scip, or lsif.
        #[arg(long, default_value = "auto", value_parser = ["auto", "scip", "lsif"])]
        format: String,
        /// CompilerStore root (default <data-dir>/compiler-store).
        #[arg(long)]
        store_root: Option<PathBuf>,
        /// Max milliseconds to wait for the per-repo RepoLock (default 5000).
        #[arg(long, default_value_t = 5000)]
        lock_wait_ms: u64,
        /// Force shard rewrite even when live docs are already identical.
        #[arg(long)]
        force: bool,
        /// Write raw bincode compiler slots instead of zstd-compressed slots.
        #[arg(long)]
        raw_compiler_slots: bool,
        /// Print the import report and bounded diagnostics as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Search the index.
    Search {
        /// Query string (literals, "phrases", /regex/, repo:/lang:/path:/case: filters).
        query: String,
        /// Maximum number of hits.
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Print the SearchResult as JSON.
        #[arg(long)]
        json: bool,
        /// Search mode: lexical (exact identifiers/regex), semantic
        /// (natural-language concepts), hybrid (RRF fusion of both).
        #[arg(long, default_value = "lexical")]
        mode: String,
        /// Rerank the hybrid results. Only valid with
        /// --mode hybrid; uses the INDEXIO_RERANK_BASE endpoint, and without one
        /// leaves the fused order as it is.
        #[arg(long)]
        rerank: bool,
        /// Fusion algorithm for --mode hybrid: rrf
        /// (reciprocal-rank, k=60; default) or combmnz (min-max normalized
        /// scores, sum x number of legs).
        #[arg(long, default_value = "rrf", value_name = "rrf|combmnz")]
        fusion: String,
        /// Embedder for semantic/hybrid modes: "hash" selects
        /// the legacy HashEmbedder (A/B escape hatch), "rindex" the default
        /// self-contained random-indexing model. INDEXIO_EMBED_BASE (HTTP)
        /// overrides this flag.
        #[arg(long, value_name = "hash|rindex")]
        embedder: Option<String>,
    },
    /// Embed repos into the semantic vector sidecar (chunk -> CAS-deduped
    /// embed -> quantized vec index).
    #[command(group = ArgGroup::new("embtarget").multiple(false).args(["repo", "all"]))]
    Embed {
        /// Embed only this repo.
        #[arg(long)]
        repo: Option<String>,
        /// Embed all repos (default).
        #[arg(long)]
        all: bool,
        /// Chunk size cap in source chars.
        #[arg(long, default_value_t = indexio_embed::pipeline::MAX_CHARS)]
        max_chars: usize,
        /// Embedder: "hash" selects the legacy HashEmbedder (A/B escape
        /// hatch), "rindex" the default self-contained random-indexing
        /// model. INDEXIO_EMBED_BASE (HTTP) overrides this flag.
        #[arg(long, value_name = "hash|rindex")]
        embedder: Option<String>,
        /// Rebuild the semantic model from scratch: delete
        /// the on-disk model and this model's embcas namespace, then
        /// re-observe ALL chunks (every chunk becomes a CAS miss). Needed
        /// because the RI model state still includes contributions of
        /// documents deleted since it was built (observe only ever adds).
        #[arg(long)]
        rebuild_model: bool,
    },
    /// Sync and index every repo of a GitHub organization.
    OrgSync {
        /// GitHub organization name.
        #[arg(long)]
        org: String,
        /// Env var holding the GitHub PAT (unauthenticated when unset/empty).
        #[arg(long, default_value = "GITHUB_TOKEN")]
        token_env: String,
        /// Clone destination (default: <data-dir>/org-repos/<org>).
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Cap the number of repos (for trials).
        #[arg(long)]
        limit: Option<usize>,
        /// Include forked repos.
        #[arg(long)]
        include_forks: bool,
        /// Include archived repos.
        #[arg(long)]
        include_archived: bool,
        /// Full clone instead of --depth 1.
        #[arg(long)]
        full_clone: bool,
    },
    /// Embedding CAS statistics (semantic plane).
    EmbcasStats {
        /// Print stats as JSON.
        #[arg(long)]
        json: bool,
        /// Per repo: indexed files without a live vector row (the semantic
        /// and BM25 legs cannot find them), with sample paths.
        #[arg(long)]
        coverage: bool,
    },
    /// Find a symbol by name: exact (case-sensitive) matches; definitions
    /// whose name contains NAME only when none is named exactly NAME.
    Symbol { name: String },
    /// Find callers of a function/method.
    Calls { name: String },
    /// Coding-client hooks. Shell lookups become `indexio tool` calls with the
    /// original command as fallback; native Read/Grep/Glob calls are redirected
    /// only when a fresh indexed equivalent exists. `hook install --client all`
    /// installs every adapter and `hook doctor --all` checks their configuration.
    Hook {
        /// bash, powershell, read, native, session-start, install, doctor, or a
        /// client adapter: kimi, cursor, codex, antigravity, gemini, copilot,
        /// devin, windsurf.
        which: String,
        /// install/doctor: client (default claude), or `all`.
        #[arg(long)]
        client: Option<String>,
        /// install/doctor: override the client's configuration directory.
        #[arg(long)]
        config_dir: Option<PathBuf>,
        /// install/doctor: operate on every supported client.
        #[arg(long)]
        all: bool,
        /// doctor: print machine-readable diagnostics.
        #[arg(long)]
        json: bool,
        /// install: Claude config dir (default: $CLAUDE_CONFIG_DIR or ~/.claude).
        #[arg(long)]
        claude_dir: Option<PathBuf>,
        /// install: show the changes without writing settings.json.
        #[arg(long)]
        print_only: bool,
        /// freshen (spawned by a hook): the repo to bring up to date.
        #[arg(long, hide = true)]
        repo: Option<String>,
        /// freshen: only this repo-relative file.
        #[arg(long, hide = true)]
        path: Option<String>,
        /// bash: a hook to run for every call indexio leaves alone (`hook
        /// install` moves rtk's `rtk hook claude` here, so the two hooks'
        /// rewrites never compete).
        #[arg(long)]
        then: Option<String>,
    },
    /// Import Claude Code session transcripts into the `sessions` source
    /// that `recall` searches: `<claude dir>/projects/*/*.jsonl` become compact
    /// Markdown under `<data-dir>/sessions`, registered as a plain-folder
    /// source and re-indexed. Idempotent; only changed transcripts are
    /// re-rendered. Meant for a PreCompact hook and the MCP server.
    Sessions {
        /// Claude config dir (default: $CLAUDE_CONFIG_DIR or ~/.claude).
        #[arg(long)]
        claude_dir: Option<PathBuf>,
        /// Only this project folder (a Claude project slug).
        #[arg(long)]
        project: Option<String>,
        /// Render only; do not re-index.
        #[arg(long)]
        no_index: bool,
        /// Print nothing unless something failed.
        #[arg(long)]
        quiet: bool,
    },
    /// Run a command and keep its output out of the model's context:
    /// short output is printed as it is; long output is
    /// stored under `<data-dir>/runs/<repo>/` (indexed, searchable, rolled
    /// off after $INDEXIO_RETAIN_DAYS, default 30) and a digest with the
    /// error lines and a `read_span` pointer is printed instead. The Bash
    /// hook routes scripts and builds through this.
    Run {
        /// Working directory (default: the current one).
        #[arg(long)]
        cwd: Option<PathBuf>,
        /// The command, after `--`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        command: Vec<String>,
    },
    /// Aggregate the MCP usage log (`<data-dir>/usage/*.jsonl`): calls,
    /// result size and latency per tool and per repo, and what the
    /// harness's own tools would have returned for the same calls.
    Usage {
        /// Only the last N days (default 7).
        #[arg(long, default_value_t = 7)]
        days: u64,
        /// Machine-readable output.
        #[arg(long)]
        json: bool,
    },
    /// Compact shards (merge oldest down to --max-shards).
    Compact {
        /// Target maximum shard count.
        #[arg(long, default_value_t = 4)]
        max_shards: usize,
        /// Also fold every vector segment into one (re-encodes older f32
        /// segments as int8 rows).
        #[arg(long)]
        vectors: bool,
    },
    /// One maintenance pass over the data dir, as a process of its own:
    /// merge shards, compact the semantic segments, re-embed after model
    /// drift, whichever is due, under the cross-process compaction lock. An
    /// MCP server starts this instead of doing the work itself, so the
    /// gigabytes a pass needs for a moment never become part of a
    /// long-lived server. Exit status 3 = another process holds the lock.
    #[command(hide = true)]
    Maintain {
        /// The semantic plane to maintain (default: the configured embedder's).
        #[arg(long)]
        model: Option<String>,
    },
    /// Engine + CAS statistics.
    Stats {
        /// Print stats as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Content-addressed store statistics.
    CasStats,
    /// Run the HTTP server (loopback unless --bind says otherwise).
    Serve {
        /// Port to bind.
        #[arg(long, default_value_t = 7717)]
        port: u16,
        /// Address to bind. The default is loopback; anything else (a
        /// container's 0.0.0.0, a LAN address) requires --auth-token or
        /// --acl-file so the index is never on a network unauthenticated.
        /// Falls back to $INDEXIO_BIND when unset.
        #[arg(long, value_name = "ADDR")]
        bind: Option<std::net::IpAddr>,
        /// Bearer token required on all routes except GET /health.
        /// Falls back to $INDEXIO_AUTH_TOKEN when unset.
        #[arg(long, value_name = "TOKEN")]
        auth_token: Option<String>,
        /// JSON ACL file: {"tokens":{"tok":{"allow":["core","team-*"]}}}.
        /// Supersedes --auth-token; adds per-token repo allowlists and
        /// admin-route gating (allow must contain exactly "*").
        #[arg(long, value_name = "PATH")]
        acl_file: Option<PathBuf>,
        /// OIDC issuer URL for enterprise SSO (Entra ID, Google Workspace,
        /// Keycloak, ...). Bearer tokens must be RS256 JWTs from this
        /// issuer, validated against its JWKS; the ACL file's "users"
        /// section maps identities (email or sub) to allow patterns.
        /// Supersedes --acl-file/--auth-token.
        #[arg(long, value_name = "URL")]
        oidc_issuer: Option<String>,
        /// OIDC audience (the client/application ID tokens are issued for).
        /// Required with --oidc-issuer.
        #[arg(long, value_name = "ID")]
        oidc_audience: Option<String>,
    },
    /// Run the MCP server over stdio (newline-delimited JSON-RPC 2.0).
    Mcp {
        /// The registered repo this session works in: its hits are listed
        /// first. Default: $INDEXIO_REPO, else the repo whose folder
        /// contains the current working directory.
        #[arg(long)]
        repo: Option<String>,
    },
    /// Register indexio's MCP server and lookup hooks with a coding client.
    /// Claude keeps its existing `claude mcp add` flow; other supported clients
    /// use their native JSON/TOML configuration and hook adapter.
    Setup {
        /// Harness: claude, kimi, cursor, codex, antigravity, gemini, copilot, devin.
        harness: String,
        /// Configuration scope: user, project or local. Defaults to user except
        /// Devin, whose documented hook setup defaults to project.
        #[arg(long)]
        scope: Option<String>,
        /// Non-Claude configuration root (for example .cursor, .codex or .agents).
        #[arg(long, value_name = "DIR")]
        config_dir: Option<PathBuf>,
        /// Append the guidance block to this CLAUDE.md (created if missing).
        #[arg(long, value_name = "PATH")]
        claude_md: Option<PathBuf>,
        /// Only print what would be done.
        #[arg(long)]
        print_only: bool,
        /// Package and install Antigravity's native plugin instead of standalone
        /// hook/MCP configuration. The bundle is validated before installation.
        #[arg(long)]
        plugin: bool,
        /// Staging directory for the generated Antigravity plugin bundle.
        #[arg(long, value_name = "DIR", requires = "plugin")]
        plugin_dir: Option<PathBuf>,
        /// Also install the team worktree-sync hook: write the script into the
        /// Claude config dir and print the PreToolUse settings.json entry that
        /// sends the caller's uncommitted work to the indexio server before
        /// each indexio MCP tool call (needs INDEXIO_URL in the environment).
        #[arg(long)]
        team_sync: bool,
    },
    /// Impact analysis: what else does a change touch? Exactly
    /// one of --symbol / --diff / --diff-file / --file selects the target.
    Impact {
        /// Root symbol name to walk (repeatable).
        #[arg(long = "symbol", value_name = "NAME")]
        symbols: Vec<String>,
        /// Registered repo: analyse `git diff -U0 <base>` of its working tree.
        #[arg(long, value_name = "REPO")]
        diff: Option<String>,
        /// Git base ref for --diff (default HEAD = all uncommitted changes).
        #[arg(long, default_value = "HEAD")]
        base: String,
        /// Read a unified diff from this file ("-" = stdin); requires --repo.
        #[arg(long, value_name = "PATCH")]
        diff_file: Option<PathBuf>,
        /// Registered repo the --diff-file patch applies to.
        #[arg(long)]
        repo: Option<String>,
        /// REPO:PATH — importers + impact of every definition in the file.
        #[arg(long, value_name = "REPO:PATH")]
        file: Option<String>,
        /// Reverse-call hops to follow (1 = direct callers).
        #[arg(long, default_value_t = 2)]
        depth: u32,
        /// Stop after this many call sites (sets truncated).
        #[arg(long, default_value_t = 500)]
        max_sites: usize,
        /// Call sites consumed per symbol name (hub protection).
        #[arg(long, default_value_t = 200)]
        max_fanout: usize,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Definitions with line ranges for one indexed file (REPO:PATH).
    Outline {
        target: String,
        #[arg(long)]
        json: bool,
    },
    /// Print lines of an indexed file: REPO:PATH START[:END] (max 400 lines).
    Span { target: String, range: String },
    /// Run one MCP tool without a server and print its answer, exactly as
    /// the MCP tool returns it (`indexio tool read_span '{"repo":"r",
    /// "path":"a.rs","start":1,"end":40}'`). The shell hooks rewrite a read
    /// the index can answer into this call. Exit status 1 = the tool failed.
    Tool {
        /// Tool name (code_grep, read_span, file_outline, ...), or `batch`
        /// with {"calls":[{"name":..,"args":{..}},..]}.
        name: String,
        /// The tool's arguments: JSON, or the same JSON base64url-encoded.
        args: Option<String>,
        /// The session's repo, whose hits rank first (default: the repo
        /// holding the current directory).
        #[arg(long)]
        current: Option<String>,
    },
}

/// Exactly one impact target must be selected.
pub(crate) fn validate_impact_target(
    symbols: &[String],
    diff: Option<&str>,
    diff_file: Option<&Path>,
    repo: Option<&str>,
    file: Option<&str>,
) -> anyhow::Result<()> {
    let n = usize::from(!symbols.is_empty())
        + usize::from(diff.is_some())
        + usize::from(diff_file.is_some())
        + usize::from(file.is_some());
    if n != 1 {
        anyhow::bail!("select exactly one of --symbol, --diff, --diff-file, --file");
    }
    if diff_file.is_some() && repo.is_none() {
        anyhow::bail!("--diff-file requires --repo");
    }
    Ok(())
}

/// `setup claude --team-sync`: materialise the worktree-sync hook script in
/// the Claude config dir and print the PreToolUse settings.json entry that
/// runs it before every indexio MCP tool call, so the shared server always
/// sees the caller's uncommitted work (team overlays).
fn install_team_sync_hook(print_only: bool) -> anyhow::Result<()> {
    // `*.sh` is `eol=lf` in .gitattributes, so this embeds LF line endings.
    const SCRIPT: &str = include_str!("../../../integrations/claude-code/indexio-team-sync.sh");
    let script = if print_only {
        None
    } else {
        let dir = sessions::default_claude_dir()
            .context("resolving the Claude config dir (set CLAUDE_CONFIG_DIR)")?;
        let script = dir.join("hooks").join("indexio-team-sync.sh");
        std::fs::create_dir_all(script.parent().expect("hooks dir"))
            .with_context(|| format!("creating {}", script.parent().expect("hooks dir").display()))?;
        if std::fs::read_to_string(&script).unwrap_or_default() != SCRIPT {
            std::fs::write(&script, SCRIPT)
                .with_context(|| format!("writing {}", script.display()))?;
            println!("wrote {}", script.display());
        } else {
            println!("{} is already up to date", script.display());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755));
        }
        Some(script)
    };
    let command = match &script {
        Some(p) => format!("bash \"{}\"", p.display()),
        None => "bash ~/.claude/hooks/indexio-team-sync.sh".to_string(),
    };
    // The command string is embedded in a JSON double-quoted string.
    let json_command = command.replace('\\', "\\\\").replace('"', "\\\"");
    println!();
    if print_only {
        println!("Team worktree sync (nothing written with --print-only): the script would go to");
        println!("~/.claude/hooks/indexio-team-sync.sh. To use it, the environment needs");
    } else {
        let path = script.as_ref().expect("written");
        println!("Team worktree sync: add this PreToolUse entry to your Claude Code settings.json");
        println!("({}). The environment needs", path.display());
    }
    println!("INDEXIO_URL (the server), and with one shared token also INDEXIO_TOKEN + INDEXIO_USER:");
    println!();
    println!("  \"hooks\": {{");
    println!("    \"PreToolUse\": [");
    println!("      {{");
    println!("        \"matcher\": \"mcp__indexio__.*\",");
    println!("        \"hooks\": [");
    println!("          {{ \"type\": \"command\", \"command\": \"{json_command}\", \"timeout\": 60 }}");
    println!("        ]");
    println!("      }}");
    println!("    ]");
    println!("  }}");
    Ok(())
}

/// No async runtime here: only `serve` needs one and builds it in its own arm.
/// `#[tokio::main]` gave every subcommand a worker thread per logical CPU
/// (32 on the machine this was measured on), which the MCP server, the hooks
/// and `tool` (all synchronous) kept parked for their whole life.
fn install_hook_clients(
    data_dir: &Path,
    client: Option<&str>,
    all: bool,
    config_dir: Option<PathBuf>,
    claude_dir: Option<PathBuf>,
    print_only: bool,
) -> anyhow::Result<()> {
    let selected = client.unwrap_or("claude");
    let all = all || selected == "all";
    if all && config_dir.is_some() {
        anyhow::bail!("--config-dir selects one client; omit it with --all");
    }
    let exe = std::env::current_exe().context("locating the indexio binary")?;
    if all || selected == "claude" {
        let root = match claude_dir.or_else(|| config_dir.clone()).or_else(sessions::default_claude_dir) {
            Some(root) => root,
            None => anyhow::bail!("Claude config directory not found; pass --claude-dir"),
        };
        hook::install(&root, &exe, print_only)?;
    }
    let cwd = std::env::current_dir()?;
    let hook_data_dir = if data_dir.is_absolute() {
        data_dir.to_path_buf()
    } else {
        cwd.join(data_dir)
    };
    for name in hook::clients::CLIENTS.iter().copied().filter(|name| all || *name == selected) {
        let root = match config_dir.clone().or_else(|| hook::clients::default_root(name, &cwd)) {
            Some(root) => root,
            None => anyhow::bail!("{name} config directory not found; pass --config-dir"),
        };
        let path = hook::clients::install_with_data_dir(name, &root, &exe, &hook_data_dir, print_only)?;
        println!("{name}: {}", path.display());
    }
    if !all && selected != "claude" && !hook::clients::CLIENTS.contains(&selected) {
        anyhow::bail!("unknown hook client '{selected}' (expected claude, all, {})", hook::clients::CLIENTS.join(", "));
    }
    Ok(())
}

fn doctor_hook_clients(
    data_dir: &Path,
    client: Option<&str>,
    all: bool,
    config_dir: Option<PathBuf>,
    claude_dir: Option<PathBuf>,
    json: bool,
) -> anyhow::Result<()> {
    let selected = client.unwrap_or("claude");
    let all = all || selected == "all";
    if all && config_dir.is_some() {
        anyhow::bail!("--config-dir selects one client; omit it with --all");
    }
    let cwd = std::env::current_dir()?;
    let exe = std::env::current_exe().context("locating the indexio binary")?;
    let mut reports = Vec::new();
    for name in std::iter::once("claude").chain(hook::clients::CLIENTS.iter().copied()).filter(|name| all || *name == selected) {
        let root = if name == "claude" {
            claude_dir.clone().or_else(|| config_dir.clone()).or_else(sessions::default_claude_dir)
        } else {
            config_dir.clone().or_else(|| hook::clients::default_root(name, &cwd))
        };
        let Some(root) = root else { continue };
        reports.push(hook::clients::doctor(name, &root, &exe, data_dir));
    }
    if reports.is_empty() {
        anyhow::bail!("unknown hook client '{selected}'");
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
    } else {
        println!(
            "{:<13} {:<7} {:<7} {:<7} {:<7} {:<7} {:<12} CONFIG",
            "CLIENT", "READY", "VALID", "HOOK", "MCP", "PROJECT", "TRUST"
        );
        for report in reports {
            let mcp = match report["mcp_registered"].as_bool() {
                Some(value) => value.to_string(),
                None => "external".to_string(),
            };
            println!(
                "{:<13} {:<7} {:<7} {:<7} {:<7} {:<7} {:<12} {}",
                report["client"].as_str().unwrap_or(""),
                report["ready"].as_bool().unwrap_or(false),
                report["config_valid"].as_bool().unwrap_or(false),
                report["hook_command_present"].as_bool().unwrap_or(false),
                mcp,
                report["project_registered"].as_bool().unwrap_or(false),
                report["trust_state"].as_str().unwrap_or("unknown"),
                report["config"].as_str().unwrap_or("")
            );
        }
        println!("Runtime loading is not verified; use --json for activation notes and missing requirements.");
    }
    Ok(())
}

fn setup_non_claude(
    harness: &str,
    scope: Option<&str>,
    config_dir: Option<PathBuf>,
    print_only: bool,
    plugin: bool,
    plugin_dir: Option<PathBuf>,
    data_dir: &Path,
) -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("locating the indexio binary")?;
    let cwd = std::env::current_dir()?;
    if plugin {
        anyhow::ensure!(harness == "antigravity", "--plugin is supported only by setup antigravity");
        anyhow::ensure!(scope.is_none() && config_dir.is_none(), "--plugin uses --plugin-dir, not --scope or --config-dir");
        let dir = plugin_dir.unwrap_or_else(|| data_dir.join("plugins").join("antigravity"));
        let report = client_setup::install_antigravity_plugin(&dir, &exe, data_dir, print_only, true)?;
        println!("antigravity plugin: {}", report.plugin_dir.display());
        println!("effective MCP server: {}", report.effective_server_name);
        if print_only {
            println!("print-only: plugin bundle was not written or installed");
        } else {
            let output = std::process::Command::new("agy")
                .args(["plugin", "install"])
                .arg(&dir)
                .output()
                .context("running `agy plugin install` (is Antigravity CLI `agy` on PATH?)")?;
            anyhow::ensure!(
                output.status.success(),
                "agy plugin install failed ({}):\n{}{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            print!("{}", String::from_utf8_lossy(&output.stdout));
            println!("installed plugin; open a new Antigravity session");
        }
        for note in report.notes {
            println!("note: {note}");
        }
        return Ok(());
    }
    anyhow::ensure!(plugin_dir.is_none(), "--plugin-dir requires --plugin");
    let report = client_setup::setup_client(
        harness,
        &cwd,
        config_dir.as_deref(),
        data_dir,
        &exe,
        scope.unwrap_or(""),
        print_only,
    )?;
    println!("{} setup ({} scope)", report.client, report.scope);
    println!("MCP: {}", report.mcp_config_path.display());
    println!("hook: {}", report.hook_config_path.display());
    for note in report.notes {
        println!("note: {note}");
    }
    Ok(())
}

fn main() -> ExitCode {
    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::builder()
        .file_name(std::env::var("INDEXIO_DHAT_OUT").unwrap_or_else(|_| "dhat-heap.json".into()))
        .build();
    #[cfg(feature = "memstat")]
    memstat::start_timer();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        // Never write logs to stdout: `indexio mcp` speaks JSON-RPC there.
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    configure_threads(&cli.command);
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if let Some(iec) = e.downcast_ref::<ImportCliExit>() {
                return ExitCode::from(iec.0);
            }
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// Worker threads per pool of an `indexio mcp` server unless
/// `INDEXIO_MCP_THREADS` says otherwise. One server runs per agent session
/// and most of them sit idle: with a worker per logical CPU in the global
/// rayon pool and again in the model pool, each kept ~64 parked threads on a
/// 32-CPU machine for calls that take a few milliseconds.
const MCP_THREADS: usize = 16;

/// The pool size for this run, `None` to leave every pool at its default.
///
/// * `mcp`: `INDEXIO_MCP_THREADS=N` (`0` = no cap), else `RAYON_NUM_THREADS`
///   as rayon reads it, else [`MCP_THREADS`], never more than the CPUs.
/// * everything else (`sync`, `embed`, `compact`, the maintenance child an
///   MCP server spawns, hooks): one worker per logical CPU, as before.
fn pool_size(is_mcp: bool, explicit: Option<&str>, rayon_env_set: bool, cpus: usize) -> Option<usize> {
    if !is_mcp {
        return None;
    }
    match explicit.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None if rayon_env_set => None,
        None => Some(MCP_THREADS.min(cpus.max(1))),
    }
}

/// Size the process's worker pools before anything can build one (see
/// [`pool_size`]): the global rayon pool here, the model pool through
/// `indexio_types::threads` when it is first used.
fn configure_threads(cmd: &Commands) {
    let cpus = std::thread::available_parallelism().map_or(MCP_THREADS, |n| n.get());
    let Some(n) = pool_size(
        matches!(cmd, Commands::Mcp { .. }),
        std::env::var("INDEXIO_MCP_THREADS").ok().as_deref(),
        std::env::var_os("RAYON_NUM_THREADS").is_some(),
        cpus,
    ) else {
        return;
    };
    indexio_types::threads::set_worker_threads(n);
    if let Err(e) = rayon::ThreadPoolBuilder::new().num_threads(n).build_global() {
        tracing::warn!(error = %e, threads = n, "could not size the global thread pool");
    }
}

/// Custom exit code for `import-compiler` when a report was already emitted.
#[derive(Debug)]
struct ImportCliExit(u8);

impl std::fmt::Display for ImportCliExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "import-compiler exited with code {}", self.0)
    }
}

impl std::error::Error for ImportCliExit {}

const MAX_IMPORT_CLI_DIAGNOSTICS: usize = 50;
const MAX_IMPORT_DIAGNOSTIC_MESSAGE_CHARS: usize = 300;

#[derive(Debug, Clone, Default, serde::Serialize)]
struct ImportCliOutput {
    ok: bool,
    fully_committed: bool,
    exit_code: u8,
    durability: String,
    repo: String,
    input_file: String,
    input_format: Option<String>,
    planner_generation: Option<u64>,
    docs_planned: u64,
    docs_written: u64,
    docs_unchanged: u64,
    tombstones_written: u64,
    store_entries_upserted: u64,
    store_payloads_written: u64,
    store_payloads_reused: u64,
    unrelated_live_docs_untouched: u64,
    shard_path: Option<String>,
    store_root: Option<String>,
    shard_committed: bool,
    tombstones_committed: bool,
    store_published: bool,
    error_kind: Option<String>,
    error: Option<String>,
    retry_hint: Option<String>,
    diagnostics_total: usize,
    diagnostics: Vec<indexio_scip::diagnostic::Diagnostic>,
}

fn import_durability_name(d: indexio_compiler_ingest::ImportDurability) -> &'static str {
    match d {
        indexio_compiler_ingest::ImportDurability::Committed => "committed",
        indexio_compiler_ingest::ImportDurability::AbortedBeforeShard => "aborted_before_shard",
        indexio_compiler_ingest::ImportDurability::ShardCommittedTombstonesIncomplete => {
            "shard_committed_tombstones_incomplete"
        }
        indexio_compiler_ingest::ImportDurability::ShardCommittedStoreNotPublished => {
            "shard_committed_store_not_published"
        }
    }
}

fn import_error_kind_name(k: indexio_compiler_ingest::ImportErrorKind) -> &'static str {
    use indexio_compiler_ingest::ImportErrorKind as K;
    match k {
        K::LockTimeout => "lock_timeout",
        K::RepoNotRegistered => "repo_not_registered",
        K::InvalidRepoName => "invalid_repo_name",
        K::InvalidPlan => "invalid_plan",
        K::ShardWriteFailed => "shard_write_failed",
        K::TombstoneFailed => "tombstone_failed",
        K::StorePublishFailed => "store_publish_failed",
        K::IoFailed => "io_failed",
    }
}

fn bound_cli_diagnostics(mut diags: Vec<indexio_scip::diagnostic::Diagnostic>) -> (usize, Vec<indexio_scip::diagnostic::Diagnostic>) {
    let total = diags.len();
    diags.truncate(MAX_IMPORT_CLI_DIAGNOSTICS);
    for d in diags.iter_mut() {
        if d.message.chars().count() > MAX_IMPORT_DIAGNOSTIC_MESSAGE_CHARS {
            let truncated: String = d.message.chars().take(MAX_IMPORT_DIAGNOSTIC_MESSAGE_CHARS).collect();
            d.message = format!("{truncated}…");
        }
        if let Some(rec) = d.record.as_mut() {
            if rec.chars().count() > MAX_IMPORT_DIAGNOSTIC_MESSAGE_CHARS {
                *rec = rec.chars().take(MAX_IMPORT_DIAGNOSTIC_MESSAGE_CHARS).collect();
            }
        }
    }
    (total, diags)
}

fn import_cli_retry_hint(
    data_dir: &Path,
    repo: &str,
    file: &Path,
    format: &str,
    store_root: Option<&Path>,
    force: bool,
    raw_compiler_slots: bool,
) -> String {
    let mut s = format!(
        "re-run the same import to converge store state (partial durability; no data rolled back): {} --data-dir {} import-compiler --repo {} --file {} --format {}",
        std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "indexio".to_string()),
        data_dir.display(),
        repo,
        file.display(),
        format
    );
    if let Some(sr) = store_root {
        s.push_str(&format!(" --store-root {}", sr.display()));
    }
    if force {
        s.push_str(" --force");
    }
    if raw_compiler_slots {
        s.push_str(" --raw-compiler-slots");
    }
    s
}

fn emit_import_cli_output(
    out: &mut dyn std::io::Write,
    err_out: &mut dyn std::io::Write,
    json: bool,
    o: &ImportCliOutput,
) -> u8 {
    if json {
        match serde_json::to_string_pretty(o) {
            Ok(s) => {
                let _ = writeln!(out, "{s}");
            }
            Err(e) => {
                let _ = writeln!(err_out, "import-compiler: failed to serialize report: {e}");
            }
        }
    } else {
        let _ = writeln!(out, "durability: {}", o.durability);
        let _ = writeln!(out, "fully_committed: {}", o.fully_committed);
        let _ = writeln!(out, "docs_planned: {}", o.docs_planned);
        let _ = writeln!(out, "docs_written: {}", o.docs_written);
        let _ = writeln!(out, "docs_unchanged: {}", o.docs_unchanged);
        let _ = writeln!(out, "tombstones_written: {}", o.tombstones_written);
        let _ = writeln!(out, "store_entries_upserted: {}", o.store_entries_upserted);
        let _ = writeln!(out, "store_payloads_written: {}", o.store_payloads_written);
        let _ = writeln!(out, "store_payloads_reused: {}", o.store_payloads_reused);
        let _ = writeln!(out, "unrelated_live_docs_untouched: {}", o.unrelated_live_docs_untouched);
        let _ = writeln!(
            out,
            "shard_path: {}",
            o.shard_path.as_deref().unwrap_or("-")
        );
        let _ = writeln!(
            out,
            "store_root: {}",
            o.store_root.as_deref().unwrap_or("-")
        );
        let _ = writeln!(
            out,
            "diagnostics: showing {} of {}",
            o.diagnostics.len(),
            o.diagnostics_total
        );
        for d in &o.diagnostics {
            let sev = match d.severity {
                indexio_scip::diagnostic::DiagnosticSeverity::Error => "error",
                indexio_scip::diagnostic::DiagnosticSeverity::Warning => "warning",
                indexio_scip::diagnostic::DiagnosticSeverity::Info => "info",
            };
            let _ = writeln!(out, "diagnostic: [{sev}] {}: {}", d.code, d.message);
        }
        if let Some(kind) = &o.error_kind {
            let _ = writeln!(out, "error_kind: {kind}");
        }
        if let Some(e) = &o.error {
            let _ = writeln!(out, "error: {e}");
        }
        if let Some(h) = &o.retry_hint {
            let _ = writeln!(out, "retry_hint: {h}");
        }
    }

    if o.exit_code != 0 {
        let _ = writeln!(
            err_out,
            "import-compiler: {} (durability: {}, exit code {})",
            o.error.as_deref().unwrap_or("import failed"),
            o.durability,
            o.exit_code
        );
        if let Some(h) = &o.retry_hint {
            let _ = writeln!(err_out, "{h}");
        }
    }
    o.exit_code
}

#[allow(clippy::too_many_arguments)]
fn run_import_compiler_io(
    data_dir: &Path,
    repo: &str,
    file: &Path,
    format: &str,
    store_root: Option<&Path>,
    lock_wait_ms: u64,
    force: bool,
    raw_compiler_slots: bool,
    json: bool,
    out: &mut dyn std::io::Write,
    err_out: &mut dyn std::io::Write,
) -> u8 {
    let default_store_str = store_root
        .map(|p| p.display().to_string())
        .or_else(|| Some(data_dir.join("compiler-store").display().to_string()));
    let base_out = ImportCliOutput {
        repo: repo.to_string(),
        input_file: file.display().to_string(),
        store_root: default_store_str,
        ..Default::default()
    };

    let reader_opts = indexio_scip::ReadOptions {
        retain_source_text: true,
        ..Default::default()
    };

    let fail_output = |kind: &str, msg: String, diags: Vec<indexio_scip::diagnostic::Diagnostic>| {
        let (total, dslice) = bound_cli_diagnostics(diags);
        ImportCliOutput {
            ok: false,
            fully_committed: false,
            exit_code: 1,
            durability: "aborted_before_shard".to_string(),
            error_kind: Some(kind.to_string()),
            error: Some(msg),
            diagnostics_total: total,
            diagnostics: dslice,
            ..base_out.clone()
        }
    };

    let file_handle = match std::fs::File::open(file) {
        Ok(f) => f,
        Err(e) => {
            let o = fail_output("input_open_failed", format!("opening {}: {e}", file.display()), Vec::new());
            return emit_import_cli_output(out, err_out, json, &o);
        }
    };
    if let Ok(meta) = file_handle.metadata() {
        if meta.len() > reader_opts.limits.max_input_bytes {
            let o = fail_output(
                "input_too_large",
                format!(
                    "input file {} bytes exceeds max_input_bytes {}",
                    meta.len(),
                    reader_opts.limits.max_input_bytes
                ),
                Vec::new(),
            );
            return emit_import_cli_output(out, err_out, json, &o);
        }
    }
    let buf_reader = std::io::BufReader::new(file_handle);
    let loaded = match format {
        "scip" => indexio_scip::read_scip_reader(buf_reader, &reader_opts),
        "lsif" => indexio_scip::read_lsif_reader(buf_reader, &reader_opts),
        "auto" => indexio_scip::read_auto_reader(buf_reader, &reader_opts),
        other => {
            let o = fail_output("invalid_format", format!("unsupported format {other:?}"), Vec::new());
            return emit_import_cli_output(out, err_out, json, &o);
        }
    };

    let loaded = match loaded {
        Ok(l) => l,
        Err(e) => {
            let o = fail_output("load_error", format!("reading compiler index failed: {e}"), Vec::new());
            return emit_import_cli_output(out, err_out, json, &o);
        }
    };

    let indexio_scip::LoadOutput {
        index: normalized_index,
        diagnostics: mut diags,
    } = loaded;
    let input_format_str = match normalized_index.metadata.format {
        Some(indexio_scip::IndexFormat::Scip) => "scip".to_string(),
        Some(indexio_scip::IndexFormat::Lsif) => "lsif".to_string(),
        None => format.to_string(),
    };
    let mut base_with_format = base_out.clone();
    base_with_format.input_format = Some(input_format_str);

    // Plan against registered repo root with DropUnverified and exact compact keys.
    let state = match indexio_ingest::repo_state(data_dir, repo) {
        Ok(s) if s.name == repo => s,
        Ok(_) => {
            let o = fail_output_with("repo_not_registered", format!("repo state name mismatch for '{repo}'"), diags, &base_with_format);
            return emit_import_cli_output(out, err_out, json, &o);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let o = fail_output_with("repo_not_registered", format!("repo '{repo}' is not registered"), diags, &base_with_format);
            return emit_import_cli_output(out, err_out, json, &o);
        }
        Err(e) => {
            let o = fail_output_with("io_failed", format!("reading RepoState for '{repo}': {e}"), diags, &base_with_format);
            return emit_import_cli_output(out, err_out, json, &o);
        }
    };

    let plan_opts = indexio_compiler_ingest::PlanOptions {
        repo_id: 0,
        repo_root: Some(state.path.clone()),
        stale_position_policy: indexio_compiler_ingest::StalePositionPolicy::DropUnverified,
        compact_keys: indexio_compiler_ingest::CompactKeyPolicy::default(),
        ..Default::default()
    };
    let source_provider = indexio_compiler_ingest::FsSourceProvider::new(&state.path, plan_opts.max_source_bytes);
    let plan = indexio_compiler_ingest::plan_index(&normalized_index, &source_provider, plan_opts);

    let import_opts = indexio_compiler_ingest::RepoImportOptions {
        lock_wait: std::time::Duration::from_millis(lock_wait_ms),
        store_root: store_root.map(Path::to_path_buf),
        include_compiler_doc: true,
        compress_compiler: !raw_compiler_slots,
        skip_identical_live_docs: !force,
        fault_point: None,
        ..Default::default()
    };

    let res = indexio_compiler_ingest::import_plan_to_repo(data_dir, repo, &plan, &import_opts);
    match res {
        Ok(rep) => {
            diags.extend(rep.diagnostics.iter().cloned());
            let (total, dslice) = bound_cli_diagnostics(diags);
            let o = ImportCliOutput {
                ok: true,
                fully_committed: rep.is_fully_committed(),
                exit_code: 0,
                durability: import_durability_name(rep.durability).to_string(),
                repo: rep.repo.clone(),
                input_file: file.display().to_string(),
                input_format: base_with_format.input_format.clone(),
                planner_generation: Some(rep.planner_generation),
                docs_planned: rep.docs_planned,
                docs_written: rep.docs_written,
                docs_unchanged: rep.docs_unchanged,
                tombstones_written: rep.tombstones_written,
                store_entries_upserted: rep.store_entries_upserted,
                store_payloads_written: rep.store_payloads_written,
                store_payloads_reused: rep.store_payloads_reused,
                unrelated_live_docs_untouched: rep.unrelated_live_docs_untouched,
                shard_path: rep.shard_path.as_ref().map(|p| p.display().to_string()),
                store_root: Some(rep.store_root.display().to_string()),
                shard_committed: rep.shard_committed,
                tombstones_committed: rep.tombstones_committed,
                store_published: rep.store_published,
                diagnostics_total: total,
                diagnostics: dslice,
                ..ImportCliOutput::default()
            };
            emit_import_cli_output(out, err_out, json, &o)
        }
        Err(ie) => {
            diags.extend(ie.report.diagnostics.iter().cloned());
            let (total, dslice) = bound_cli_diagnostics(diags);
            let code: u8 = match ie.report.durability {
                indexio_compiler_ingest::ImportDurability::Committed => 0,
                indexio_compiler_ingest::ImportDurability::AbortedBeforeShard => 1,
                _ => 2,
            };
            let retry_hint = if code == 2 {
                Some(import_cli_retry_hint(
                    data_dir,
                    repo,
                    file,
                    format,
                    store_root,
                    force,
                    raw_compiler_slots,
                ))
            } else {
                None
            };
            let o = ImportCliOutput {
                ok: code == 0,
                fully_committed: ie.report.is_fully_committed(),
                exit_code: code,
                durability: import_durability_name(ie.report.durability).to_string(),
                repo: ie.report.repo.clone(),
                input_file: file.display().to_string(),
                input_format: base_with_format.input_format.clone(),
                planner_generation: Some(ie.report.planner_generation),
                docs_planned: ie.report.docs_planned,
                docs_written: ie.report.docs_written,
                docs_unchanged: ie.report.docs_unchanged,
                tombstones_written: ie.report.tombstones_written,
                store_entries_upserted: ie.report.store_entries_upserted,
                store_payloads_written: ie.report.store_payloads_written,
                store_payloads_reused: ie.report.store_payloads_reused,
                unrelated_live_docs_untouched: ie.report.unrelated_live_docs_untouched,
                shard_path: ie.report.shard_path.as_ref().map(|p| p.display().to_string()),
                store_root: Some(ie.report.store_root.display().to_string()),
                shard_committed: ie.report.shard_committed,
                tombstones_committed: ie.report.tombstones_committed,
                store_published: ie.report.store_published,
                error_kind: Some(import_error_kind_name(ie.kind).to_string()),
                error: Some(ie.message.clone()),
                retry_hint,
                diagnostics_total: total,
                diagnostics: dslice,
            };
            emit_import_cli_output(out, err_out, json, &o)
        }
    }
}

fn fail_output_with(
    kind: &str,
    msg: String,
    diags: Vec<indexio_scip::diagnostic::Diagnostic>,
    base: &ImportCliOutput,
) -> ImportCliOutput {
    let (total, dslice) = bound_cli_diagnostics(diags);
    ImportCliOutput {
        ok: false,
        fully_committed: false,
        exit_code: 1,
        durability: "aborted_before_shard".to_string(),
        error_kind: Some(kind.to_string()),
        error: Some(msg),
        diagnostics_total: total,
        diagnostics: dslice,
        ..base.clone()
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    let data_dir = resolve_data_dir(&cli);
    match cli.command {
        Commands::Add {
            source,
            dest,
            include_forks,
            include_archived,
            full_clone,
            limit,
            no_sync,
            no_embed,
            exclude,
            pdf_text,
        } => {
            let mut src = sources::parse_source(&source)?;
            src.dest = dest;
            src.include_forks = include_forks;
            src.include_archived = include_archived;
            src.shallow = !full_clone;
            src.exclude = exclude;
            src.pdf_text = pdf_text;
            let added = sources::add_source(&data_dir, src.clone())?;
            // the stored source: excludes accumulate across adds
            let src = sources::load_sources(&data_dir)?
                .into_iter()
                .find(|s| s.kind == src.kind && s.spec == src.spec)
                .unwrap_or(src);
            println!(
                "{} source {}",
                if added { "added" } else { "updated" },
                src.label()
            );
            if !no_sync {
                let cas = Cas::open(&data_dir.join("cas"))?;
                let opts = SyncOptions {
                    limit,
                    ..SyncOptions::default()
                };
                let report = sources::sync_source(&src, &data_dir, &cas, &opts)?;
                print_sync_report(&report);
                if !no_embed {
                    embed_after_sync(&data_dir, &report.indexed)?;
                }
                print_next_steps(&data_dir);
            }
        }
        Commands::Sync { no_embed, limit } => {
            let cas = Cas::open(&data_dir.join("cas"))?;
            let opts = SyncOptions {
                limit,
                ..SyncOptions::default()
            };
            let reports = sources::sync_all(&data_dir, &cas, &opts)?;
            if reports.is_empty() {
                println!("nothing to sync: add a source first, e.g. `indexio add ~/code` or `indexio add github:my-org`");
            }
            for r in &reports {
                print_sync_report(r);
            }
            if !no_embed && !reports.is_empty() {
                let indexed: Vec<IndexReport> = reports.iter().flat_map(|r| r.indexed.iter().cloned()).collect();
                embed_after_sync(&data_dir, &indexed)?;
            }
        }
        Commands::Sources => {
            let srcs = sources::load_sources(&data_dir)?;
            println!("sources ({}):", srcs.len());
            for s in &srcs {
                let mut flags = Vec::new();
                if s.include_forks {
                    flags.push("forks");
                }
                if s.include_archived {
                    flags.push("archived");
                }
                if !s.shallow {
                    flags.push("full-clone");
                }
                if let Some(d) = &s.dest {
                    flags.push(Box::leak(format!("dest={}", d.display()).into_boxed_str()));
                }
                if s.pdf_text {
                    flags.push("pdf-text");
                }
                if !s.exclude.is_empty() {
                    flags.push(Box::leak(format!("exclude={}", s.exclude.join(",")).into_boxed_str()));
                }
                println!(
                    "  {:<12} {}{}",
                    format!("{:?}", s.kind).to_lowercase(),
                    s.label(),
                    if flags.is_empty() { String::new() } else { format!("  [{}]", flags.join(", ")) }
                );
            }
            let names = sources::registered_repo_names(&data_dir)?;
            println!("registered repos ({}):", names.len());
            for n in &names {
                match indexio_ingest::repo_state(&data_dir, n) {
                    Ok(st) => println!(
                        "  {:<28} {}{}  (indexed {})",
                        n,
                        st.path.display(),
                        if st.is_plain() { "  [plain folder]" } else { "" },
                        st.indexed_at
                    ),
                    Err(_) => println!("  {n}"),
                }
            }
        }
        Commands::Remove { source } => {
            if sources::remove_source(&data_dir, &source)? {
                println!("removed source {source}");
            } else {
                anyhow::bail!("no such source: {source} (see `indexio sources`)");
            }
        }
        Commands::Index { repo_path, name } => {
            let name = match name {
                Some(n) => n,
                None => repo_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
                    .context("cannot derive repo name from path; pass --name")?,
            };
            let cas = Cas::open(&data_dir.join("cas"))?;
            let report = indexio_ingest::index_repo(&repo_path, &name, &data_dir, &cas)?;
            print_report(&report);
        }
        Commands::Reindex { repo, all, worktree } => {
            let cas = Cas::open(&data_dir.join("cas"))?;
            let names: Vec<String> = if all {
                registered_repos(&data_dir)?
            } else {
                vec![repo.expect("clap group guarantees --repo")]
            };
            if names.is_empty() {
                println!("no registered repos");
            }
            for name in names {
                let report = if worktree {
                    indexio_ingest::reindex_worktree(&name, &data_dir, &cas)?
                } else {
                    indexio_ingest::reindex_repo(&name, &data_dir, &cas)?
                };
                print_report(&report);
            }
        }
        Commands::ImportCompiler {
            repo,
            file,
            format,
            store_root,
            lock_wait_ms,
            force,
            raw_compiler_slots,
            json,
        } => {
            let code = run_import_compiler_io(
                &data_dir,
                &repo,
                &file,
                &format,
                store_root.as_deref(),
                lock_wait_ms,
                force,
                raw_compiler_slots,
                json,
                &mut std::io::stdout().lock(),
                &mut std::io::stderr().lock(),
            );
            if code != 0 {
                return Err(anyhow::Error::new(ImportCliExit(code)));
            }
        }
        Commands::Search {
            query,
            limit,
            json,
            mode,
            rerank,
            fusion,
            embedder: embedder_flag,
        } => {
            if mode == "bm25" {
                // evaluation aid: the chunk-BM25 leg alone
                let engine = Engine::open(&data_dir)
                    .with_context(|| format!("opening index at {}", data_dir.display()))?;
                let embedder = select_embedder(embedder_flag.as_deref(), &data_dir)?;
                let scope = engine.repo_scope(&query);
                let hits = engine.search_bm25_in(&query, limit, embedder.model_id(), scope.as_deref())?;
                if json {
                    let arr: Vec<serde_json::Value> =
                        hits.iter().map(|h| serde_json::to_value(h).expect("SearchHit is Serialize")).collect();
                    println!("{}", serde_json::json!({ "hits": arr }));
                } else {
                    print_hits(&hits);
                }
                return Ok(());
            }
            let mode = SearchMode::parse(&mode).map_err(anyhow::Error::msg)?;
            validate_rerank_flag(mode, rerank)?;
            let fusion = FusionAlgo::parse(&fusion).map_err(anyhow::Error::msg)?;
            if fusion != FusionAlgo::Rrf && mode != SearchMode::Hybrid {
                anyhow::bail!("--fusion requires --mode hybrid");
            }
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            match mode {
                SearchMode::Lexical => {
                    let q = indexio_query::parse(&query).map_err(|e| anyhow::anyhow!("{e}"))?;
                    let res = engine.search(&q, limit);
                    if json {
                        println!("{}", serve::search_result_to_json(&res));
                    } else {
                        print_hits(&res.hits);
                        if res.truncated {
                            println!("(results truncated)");
                        }
                    }
                }
                SearchMode::Semantic => {
                    let embedder = select_embedder(embedder_flag.as_deref(), &data_dir)?;
                    let scope = engine.repo_scope(&query);
                    let hits = engine.search_semantic_in(&query, limit, embedder.as_ref(), scope.as_deref())?;
                    if json {
                        let arr: Vec<serde_json::Value> = hits
                            .iter()
                            .map(|h| serde_json::to_value(h).expect("SearchHit is Serialize"))
                            .collect();
                        println!("{}", serde_json::json!({ "hits": arr }));
                    } else {
                        print_hits(&hits);
                    }
                }
                SearchMode::Hybrid => {
                    let embedder = select_embedder(embedder_flag.as_deref(), &data_dir)?;
                    let fused = if rerank {
                        let reranker = select_reranker()?;
                        engine.search_hybrid_fused_reranked(
                            &query,
                            limit,
                            embedder.as_ref(),
                            reranker.as_ref(),
                            fusion,
                        )?
                    } else {
                        let scope = engine.repo_scope(&query);
                        engine.search_hybrid_in(&query, limit, embedder.as_ref(), fusion, scope.as_deref())?
                    };
                    if json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "hits": fused.iter().map(serve::hybrid_hit_to_json).collect::<Vec<_>>(),
                            })
                        );
                    } else {
                        print_hybrid_hits(&fused);
                    }
                }
            }
        }
        Commands::Embed {
            repo,
            all: _,
            max_chars,
            embedder: embedder_flag,
            rebuild_model,
        } => {
            let embedder = select_embedder(embedder_flag.as_deref(), &data_dir)?;
            // a rebuild of the whole plane replaces the segments a compaction
            // merges: one of the two at a time (one repo is an append, which
            // every writer does beside a compaction)
            let _lock = if repo.is_none() || rebuild_model { compact_lock(&data_dir)? } else { None };
            let embedder = if rebuild_model {
                // wipe the on-disk semantic model and this
                // model's embcas namespace, then re-observe ALL chunks
                // (with the CAS gone, every chunk is a miss, so the
                // pipeline observes all of them). Drift note: incremental
                // observe() only ever ADDS contributions, so docs deleted
                // since the model was built keep contributing until this
                // rebuild.
                let model_file = data_dir
                    .join("sem")
                    .join(format!("{}.rimodel", embedder.model_id()));
                if model_file.exists() {
                    std::fs::remove_file(&model_file).with_context(|| {
                        format!("removing {}", model_file.display())
                    })?;
                }
                let cas_dir = data_dir.join("embcas").join(embedder.model_id());
                if cas_dir.exists() {
                    std::fs::remove_dir_all(&cas_dir)
                        .with_context(|| format!("removing {}", cas_dir.display()))?;
                }
                // the incremental embed carries rows of unchanged
                // files, which would keep the OLD model's vectors.
                indexio_embed::pipeline::clear_segments(&data_dir, embedder.model_id());
                // Re-open so no stale in-memory model state survives.
                select_embedder(embedder_flag.as_deref(), &data_dir)?
            } else {
                embedder
            };
            let shards_dir = data_dir.join("shards");
            let set = ShardSet::open_dir(&shards_dir)
                .with_context(|| format!("opening shards at {}", shards_dir.display()))?;
            let reports = match repo {
                Some(r) => vec![indexio_embed::pipeline::embed_repo_with(
                    &set,
                    &data_dir,
                    &r,
                    embedder.as_ref(),
                    max_chars,
                )?],
                None => indexio_embed::pipeline::embed_all_with(
                    &set,
                    &data_dir,
                    embedder.as_ref(),
                    max_chars,
                )?,
            };
            print_embed_reports(&reports);
        }
        Commands::OrgSync {
            org,
            token_env,
            dest,
            limit,
            include_forks,
            include_archived,
            full_clone,
        } => {
            let token = std::env::var(&token_env).ok().filter(|t| !t.is_empty());
            let dest_dir = dest.unwrap_or_else(|| data_dir.join("org-repos").join(&org));
            let opts = OrgSyncOptions {
                org: org.clone(),
                token,
                dest_dir,
                include_forks,
                include_archived,
                limit,
                shallow: !full_clone,
            };
            let cas = Cas::open(&data_dir.join("cas"))?;
            let report = indexio_ingest::org_sync::sync_org(&opts, &data_dir, &cas)?;
            print_org_sync_report(&report);
        }
        Commands::EmbcasStats { coverage: true, .. } => {
            let embedder = select_embedder(None, &data_dir)?;
            let engine = Engine::open(&data_dir).with_context(|| format!("opening index at {}", data_dir.display()))?;
            let Some(idx) = engine.vec_index(embedder.model_id())? else {
                anyhow::bail!("no vector plane for {}", embedder.model_id());
            };
            let embedded: std::collections::HashSet<(&str, &str)> = idx.live_files().collect();
            let (files, _) = engine.list_paths("**", None, usize::MAX);
            let mut per: std::collections::BTreeMap<String, (usize, Vec<String>)> = std::collections::BTreeMap::new();
            for (repo, path) in files {
                let e = per.entry(repo.clone()).or_default();
                e.0 += 1;
                if !embedded.contains(&(repo.as_str(), path.as_str())) {
                    e.1.push(path);
                }
            }
            let (mut tot, mut miss) = (0, 0);
            println!("{:<28}{:>7}{:>9}  sample", "repo", "files", "no vector");
            for (repo, (n, missing)) in &per {
                tot += n;
                miss += missing.len();
                if !missing.is_empty() {
                    println!("{repo:<28}{n:>7}{:>9}  {}", missing.len(), missing.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
                }
            }
            println!("total: {miss} of {tot} indexed files have no vector row");
        }
        Commands::EmbcasStats { json, .. } => {
            let embedder = select_embedder(None, &data_dir)?;
            let cas = EmbedCas::open_for(&data_dir, embedder.as_ref());
            let (entries, bytes) = cas.stats();
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "model_id": embedder.model_id(),
                        "entries": entries,
                        "bytes": bytes,
                    })
                );
            } else {
                println!("embcas model:   {}", embedder.model_id());
                println!("embcas entries: {entries}");
                println!("embcas bytes:   {bytes}");
            }
        }
        Commands::Symbol { name } => {
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            let hits = engine.find_symbol(&name, 50);
            if indexio_query::is_substring_fallback(&hits) {
                eprintln!("{}", mcp_text::substring_fallback_note(&name));
            }
            print_hits(&hits);
        }
        Commands::Calls { name } => {
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            print_hits(&engine.who_calls(&name, 50));
        }
        Commands::Usage { days, json } => {
            print_usage(&data_dir, days, json)?;
        }
        Commands::Tool { name, args, current } => {
            let code = hook::run_tool(&data_dir, &name, args.as_deref(), current.as_deref());
            if code != 0 {
                std::process::exit(code);
            }
        }
        Commands::Hook { which, client, config_dir, all, json, claude_dir, print_only, repo, path, then } => match which.as_str() {
            "freshen" => {
                if let Some(repo) = repo {
                    hook::run_freshen(&data_dir, &repo, path.as_deref());
                }
            }
            "bash" => {
                if let Err(e) = hook::run_bash_hook(&data_dir, then.as_deref()) {
                    tracing::debug!(error = %e, "hook bash: allowing");
                }
            }
            "read" => {
                if let Err(e) = hook::run_read_hook(&data_dir) {
                    tracing::debug!(error = %e, "hook read: allowing");
                }
            }
            "native" => {
                if let Err(e) = hook::run_native_hook(&data_dir) {
                    tracing::debug!(error = %e, "hook native: allowing");
                }
            }
            "powershell" => {
                if let Err(e) = hook::run_powershell_hook(&data_dir) {
                    tracing::debug!(error = %e, "hook powershell: allowing");
                }
            }
            "session-start" => {
                if let Some(claude) = claude_dir.clone().or_else(sessions::default_claude_dir) {
                    if let Err(e) = hook::run_session_start_hook(&claude, &data_dir) {
                        tracing::debug!(error = %e, "hook session-start: no context");
                    }
                }
            }
            "install" => install_hook_clients(&data_dir, client.as_deref(), all, config_dir, claude_dir, print_only)?,
            "doctor" => doctor_hook_clients(&data_dir, client.as_deref(), all, config_dir, claude_dir, json)?,
            name if hook::clients::CLIENTS.contains(&name) => {
                let exe = std::env::current_exe().context("locating the indexio binary")?;
                // Every adapter fails open; stdout is reserved for its wire JSON.
                if let Err(e) = hook::clients::run(name, &data_dir, &exe) {
                    tracing::debug!(error = %e, client = name, "hook: allowing");
                }
            }
            other => anyhow::bail!("unknown hook '{other}' (expected bash, powershell, read, native, session-start, install, doctor, or a client adapter)"),
        },
        Commands::Run { cwd, command } => {
            let cwd = match cwd {
                Some(c) => c,
                None => std::env::current_dir()?,
            };
            let code = runs::run(&data_dir, &cwd, &runs::shell_join(&command))?;
            if code != 0 {
                // the command's own status, without an "error:" line of ours
                std::process::exit(code.clamp(1, 255));
            }
        }
        Commands::Sessions { claude_dir, project, no_index, quiet } => {
            let claude = match claude_dir.or_else(sessions::default_claude_dir) {
                Some(d) => d,
                None => anyhow::bail!("cannot locate the Claude config dir; pass --claude-dir"),
            };
            let out = data_dir.join("sessions");
            let report = sessions::import(&claude, &out, project.as_deref())?;
            let rolled = runs::retain(&data_dir, runs::retain_days());
            if rolled > 0 && !quiet {
                println!("runs: {rolled} log(s) older than {} days removed", runs::retain_days());
            }
            if !quiet {
                println!(
                    "sessions: {} seen, {} imported ({} parts, {} KB)",
                    report.sessions_seen,
                    report.sessions_imported,
                    report.parts_written,
                    report.bytes_written / 1024
                );
            }
            if !no_index && report.sessions_imported > 0 {
                let cas = Cas::open(&data_dir.join("cas"))?;
                // the saved stat cache: only rewritten parts are read (the
                // PreCompact hook used to re-hash every transcript)
                let mut cache = indexio_ingest::WorktreeCache::default();
                let r = sessions::index_sessions(&data_dir, &cas, Some(&mut cache))?;
                if !quiet {
                    println!("indexed: +{} -{} ={} docs", r.docs_added, r.docs_deleted, r.docs_unchanged);
                }
            }
            if !no_index {
                let cas = Cas::open(&data_dir.join("cas"))?;
                let mut cache = indexio_ingest::WorktreeCache::default();
                match sessions::index_memory(&claude, &data_dir, &cas, Some(&mut cache)) {
                    Ok(r) if !quiet => println!("memory: +{} -{} ={} docs", r.docs_added, r.docs_deleted, r.docs_unchanged),
                    Ok(_) => {}
                    Err(e) if !quiet => println!("memory: not indexed ({e})"),
                    Err(_) => {}
                }
            }
        }
        Commands::Maintain { model } => {
            mcp::maintain::arm_child_deadline();
            let embedder = select_embedder(None, &data_dir)?;
            let code = mcp::maintain::run_child(&data_dir, embedder.as_ref(), model.as_deref());
            if code != 0 {
                std::process::exit(code);
            }
        }
        Commands::Compact { max_shards, vectors } => {
            // one compaction at a time across the data dir: a server's
            // maintenance process may be merging the same shards right now
            let _lock = compact_lock(&data_dir)?;
            let shards_dir = data_dir.join("shards");
            let mut set = ShardSet::open_dir(&shards_dir)?;
            let before = set.len();
            set.merge(&shards_dir, max_shards)?;
            let after = set.len();
            if after < before {
                println!("compacted: {before} -> {after} shards");
            } else {
                println!("nothing to compact ({before} shards, max {max_shards})");
            }
            // semantic plane: fold delta segments / purge tombstones
            let model = select_embedder(None, &data_dir).map(|e| e.model_id().to_string());
            if let Ok(model) = model {
                let (n, rows, dead) = indexio_embed::index::segment_stats(&data_dir.join("vec"), &model);
                match indexio_embed::pipeline::compact_vectors_opts(&data_dir, &model, vectors) {
                    Ok(true) => {
                        let (m, _, _) = indexio_embed::index::segment_stats(&data_dir.join("vec"), &model);
                        println!("vector segments: {n} -> {m} ({rows} rows, {dead} were tombstoned)");
                    }
                    Ok(false) => println!("vector segments: nothing to compact ({n} segments, {dead}/{rows} tombstoned)"),
                    Err(e) => println!("vector segments: compaction failed: {e:#}"),
                }
            }
        }
        Commands::Stats { json } => {
            let stats = merged_stats(&data_dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                print_stats(&stats);
            }
        }
        Commands::CasStats => {
            let (entries, bytes) = cas_stats(&data_dir);
            println!("cas entries: {entries}");
            println!("cas bytes:   {bytes}");
        }
        Commands::Serve {
            port,
            bind,
            auth_token,
            acl_file,
            oidc_issuer,
            oidc_audience,
        } => {
            let auth = resolve_auth_config(
                auth_token,
                acl_file.as_deref(),
                oidc_issuer.as_deref(),
                oidc_audience.as_deref(),
            )?;
            let bind = bind
                .or_else(|| std::env::var("INDEXIO_BIND").ok().and_then(|s| s.trim().parse().ok()))
                .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
            if !bind.is_loopback() && matches!(auth, serve::AuthConfig::Open) {
                anyhow::bail!(
                    "--bind {bind} is not a loopback address: pass --auth-token (or $INDEXIO_AUTH_TOKEN) or --acl-file before exposing the index beyond this host"
                );
            }
            let users = match acl_file.as_deref() {
                Some(p) => serve::load_acl_users(p)?,
                None => Default::default(),
            };
            // the one async subcommand: the runtime is built here, not in `main`
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("starting the async runtime")?
                .block_on(serve::run_server(data_dir, bind, port, auth, users))?;
        }
        Commands::Mcp { repo } => {
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            // A server observes a few chunks per edit: persist the model
            // at most every few minutes instead of on every refresh.
            let embedder: Arc<dyn Embedder> = if std::env::var_os("INDEXIO_EMBED_BASE").is_none() {
                Arc::new(
                    RandomIndexingEmbedder::open(&data_dir)?
                        .with_lazy_flush(std::time::Duration::from_secs(300)),
                )
            } else {
                select_embedder(None, &data_dir)?
            };
            let reranker = select_reranker()?;
            let current = mcp::resolve_current_repo(&data_dir, repo.as_deref());
            let server = mcp::McpServer::new(engine, embedder, reranker).with_current_repo(current);
            server.prewarm_sidecars();
            run_mcp_stdio(server)?;
        }
        Commands::Setup {
            harness,
            scope,
            config_dir,
            claude_md,
            print_only,
            plugin,
            plugin_dir,
            team_sync,
        } => {
            if harness != "claude" {
                anyhow::ensure!(claude_md.is_none(), "--claude-md requires setup claude");
                anyhow::ensure!(!team_sync, "--team-sync requires setup claude");
                setup_non_claude(
                    &harness,
                    scope.as_deref(),
                    config_dir,
                    print_only,
                    plugin,
                    plugin_dir,
                    &data_dir,
                )?;
                return Ok(());
            }
            anyhow::ensure!(config_dir.is_none(), "--config-dir requires a non-Claude setup client");
            anyhow::ensure!(!plugin && plugin_dir.is_none(), "--plugin requires setup antigravity");
            let scope = scope.as_deref().unwrap_or("user");
            if !matches!(scope, "user" | "project" | "local") {
                anyhow::bail!("--scope must be user, project or local");
            }
            let exe = std::env::current_exe().context("locating the indexio binary")?;
            let cmd = format!(
                "claude mcp add --scope {scope} indexio -- \"{}\" mcp --data-dir \"{}\"",
                exe.display(),
                data_dir.display()
            );
            if team_sync {
                install_team_sync_hook(print_only)?;
            }
            if print_only {
                println!("{cmd}");
            } else {
                println!("running: {cmd}");
                let out = std::process::Command::new("claude")
                    .args(["mcp", "add", "--scope", &scope, "indexio", "--"])
                    .arg(&exe)
                    .arg("mcp")
                    .arg("--data-dir")
                    .arg(&data_dir)
                    .output()
                    .context("running `claude` (is Claude Code installed and on PATH?)")?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    anyhow::ensure!(
                        stderr.contains("already exists"),
                        "claude mcp add failed ({status}): {stderr}",
                        status = out.status
                    );
                    println!("claude mcp add: indexio is already registered, continuing");
                }
            }
            if let Some(path) = claude_md {
                if !print_only {
                    let existing = std::fs::read_to_string(&path).unwrap_or_default();
                    if existing.contains("## indexio (code index MCP server)") {
                        println!("{} already has the indexio guidance block", path.display());
                    } else {
                        let mut s = existing;
                        if !s.is_empty() && !s.ends_with('\n') {
                            s.push('\n');
                        }
                        s.push('\n');
                        s.push_str(mcp::HARNESS_GUIDANCE);
                        std::fs::write(&path, s)
                            .with_context(|| format!("writing {}", path.display()))?;
                        println!("appended the indexio guidance block to {}", path.display());
                    }
                }
            } else {
                println!();
                println!("Add this to your CLAUDE.md (project or ~/.claude/CLAUDE.md) so the agent reaches for the index first:");
                println!();
                print!("{}", mcp::HARNESS_GUIDANCE);
                println!();
                println!("(or re-run with --claude-md <path> to append it)");
            }
        }
        Commands::Impact {
            symbols,
            diff,
            base,
            diff_file,
            repo,
            file,
            depth,
            max_sites,
            max_fanout,
            json,
        } => {
            validate_impact_target(
                &symbols,
                diff.as_deref(),
                diff_file.as_deref(),
                repo.as_deref(),
                file.as_deref(),
            )?;
            let opts = impact_cli::options(depth, max_sites, max_fanout);
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            let (changed, report) = if !symbols.is_empty() {
                (None, engine.impact_symbols(&symbols, &opts))
            } else if let Some(target) = file {
                let (r, p) = impact_cli::parse_repo_path(&target)?;
                (None, engine.impact_file(&r, &p, &opts))
            } else {
                // --diff REPO (run git) or --diff-file PATCH --repo REPO.
                let repo_name = diff.clone().or(repo).expect("validated above");
                let repo_path = impact_cli::resolve_repo_path(&data_dir, &repo_name)?;
                let patch = match diff_file {
                    Some(p) if p.as_os_str() == "-" => {
                        let mut s = String::new();
                        std::io::stdin().lock().read_to_string(&mut s)?;
                        s
                    }
                    Some(p) => std::fs::read_to_string(&p)
                        .with_context(|| format!("reading {}", p.display()))?,
                    None => impact_cli::git_diff(&repo_path, &base)?,
                };
                let provider = impact_cli::working_tree_provider(Some(repo_path));
                let (c, r) = engine.impact_diff(&repo_name, &patch, &provider, &opts);
                (Some(c), r)
            };
            if json {
                println!("{}", impact_cli::impact_to_json(changed.as_deref(), &report));
            } else {
                impact_cli::print_impact(changed.as_deref(), &report);
            }
        }
        Commands::Outline { target, json } => {
            let (r, p) = impact_cli::parse_repo_path(&target)?;
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            let items = engine
                .outline(&r, &p)
                .with_context(|| format!("{r}:{p} is not indexed"))?;
            if json {
                println!("{}", impact_cli::outline_to_json(&r, &p, &items));
            } else {
                impact_cli::print_outline(&r, &p, &items);
            }
        }
        Commands::Span { target, range } => {
            let (r, p) = impact_cli::parse_repo_path(&target)?;
            let (start, end) = impact_cli::parse_line_range(&range)?;
            let engine = Engine::open(&data_dir)
                .with_context(|| format!("opening index at {}", data_dir.display()))?;
            let (text, last) = engine
                .read_span(&r, &p, start, end)
                .with_context(|| format!("{r}:{p} is not indexed"))?;
            print!("{text}");
            if last < end {
                eprintln!("(stopped at line {last})");
            }
        }
    }
    Ok(())
}

/// How long a command waits for another process's compaction pass.
const COMPACT_LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(20 * 60);

/// The cross-process compaction lock for a command that merges shards or
/// rewrites the semantic plane: taken at once when free, else after waiting
/// for the pass that holds it (an MCP server's maintenance process, another
/// command). `None` for a data dir that does not exist yet: nothing there
/// to compact, and nothing to collide with.
pub(crate) fn compact_lock(data_dir: &Path) -> anyhow::Result<Option<indexio_embed::pipeline::CompactLock>> {
    use indexio_embed::pipeline::CompactLock;
    if !data_dir.is_dir() {
        return Ok(None);
    }
    if let Some(lock) = CompactLock::try_acquire(data_dir) {
        return Ok(Some(lock));
    }
    eprintln!("another process is compacting {}; waiting for it to finish", data_dir.display());
    match CompactLock::acquire(data_dir, COMPACT_LOCK_WAIT) {
        Some(lock) => Ok(Some(lock)),
        None => anyhow::bail!(
            "another process still holds the compaction lock ({}) after {} minutes",
            data_dir.join("compact.lock").display(),
            COMPACT_LOCK_WAIT.as_secs() / 60
        ),
    }
}

/// Embedder selection, in precedence order:
/// 1. INDEXIO_EMBED_BASE set -> `HttpEmbedder::from_env()` (production:
///    OpenAI-compatible /v1/embeddings); overrides `--embedder`.
/// 2. `--embedder hash` -> deterministic offline `HashEmbedder::new(512)`
///    (A/B escape hatch).
/// 3. default (`--embedder rindex` or no flag) ->
///    `RandomIndexingEmbedder::open(data_dir)`, the self-contained
///    CPU-only random-indexing model (created on first `indexio embed`).
pub(crate) fn select_embedder(
    embedder: Option<&str>,
    data_dir: &Path,
) -> anyhow::Result<Arc<dyn Embedder>> {
    if std::env::var_os("INDEXIO_EMBED_BASE").is_some() {
        return Ok(Arc::new(HttpEmbedder::from_env()?));
    }
    match embedder {
        Some("hash") => Ok(Arc::new(HashEmbedder::new(512))),
        Some("rindex") | None => Ok(Arc::new(RandomIndexingEmbedder::open(data_dir)?)),
        Some(other) => Err(anyhow::anyhow!(
            "unknown --embedder '{other}' (expected 'hash' or 'rindex')"
        )),
    }
}

/// Embedder selection that never fails (HTTP server startup): falls back
/// to the HashEmbedder with a warning when the configured embedder cannot
/// be initialized (e.g. INDEXIO_EMBED_BASE set but incomplete, or an
/// unreadable rindex model directory).
pub(crate) fn select_embedder_or_fallback(data_dir: &Path) -> Arc<dyn Embedder> {
    match select_embedder(None, data_dir) {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!("embedder init failed ({e}); using HashEmbedder");
            Arc::new(HashEmbedder::new(512))
        }
    }
}

/// Reranker selection: `HttpReranker::from_env()` when
/// INDEXIO_RERANK_BASE is set (production: TEI/vLLM/Jina-style /rerank), else
/// a no-op. The offline `OverlapReranker` used to be the fallback; on 80
/// model-written questions over the registered repos it halved hybrid
/// recall@5 (67.5 → 35 %), so `rerank` without a configured
/// reranker now leaves the fused order alone.
pub(crate) fn select_reranker() -> anyhow::Result<Arc<dyn Reranker>> {
    if let Some(r) = HttpReranker::from_env()? {
        Ok(Arc::new(r))
    } else {
        Ok(Arc::new(NoopReranker))
    }
}

/// Reranker selection that never fails (HTTP server startup): falls back
/// to the no-op with a warning when the HttpReranker env configuration is
/// incomplete.
pub(crate) fn select_reranker_or_fallback() -> Arc<dyn Reranker> {
    match select_reranker() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("INDEXIO_RERANK_BASE set but HttpReranker init failed ({e}); rerank is a no-op");
            Arc::new(NoopReranker)
        }
    }
}

/// `--rerank` is only valid with `--mode hybrid`. Clap cannot
/// express "flag valid only for one value of another arg" declaratively,
/// so this check runs right after parsing, before any index is opened.
pub(crate) fn validate_rerank_flag(mode: SearchMode, rerank: bool) -> anyhow::Result<()> {
    if rerank && mode != SearchMode::Hybrid {
        anyhow::bail!("--rerank requires --mode hybrid");
    }
    Ok(())
}

/// Serve auth selection: --oidc-issuer supersedes
/// --acl-file, which supersedes --auth-token; --auth-token falls back to
/// $INDEXIO_AUTH_TOKEN; neither -> open.
pub(crate) fn resolve_auth_config(
    auth_token: Option<String>,
    acl_file: Option<&Path>,
    oidc_issuer: Option<&str>,
    oidc_audience: Option<&str>,
) -> anyhow::Result<serve::AuthConfig> {
    if let Some(issuer) = oidc_issuer {
        let audience = oidc_audience.ok_or_else(|| {
            anyhow::anyhow!("--oidc-audience is required with --oidc-issuer")
        })?;
        let users = serve::load_acl_oidc_users(
            acl_file.ok_or_else(|| {
                anyhow::anyhow!("OIDC mode needs --acl-file with a \"users\" section")
            })?,
        )?;
        return Ok(serve::AuthConfig::Oidc(serve::OidcAuth::discover(
            issuer, audience, users,
        )?));
    }
    if let Some(aud) = oidc_audience {
        anyhow::bail!("--oidc-audience requires --oidc-issuer (got audience '{aud}')");
    }
    if let Some(path) = acl_file {
        let map = serve::load_acl_file(path)?;
        return Ok(serve::AuthConfig::Acl(Arc::new(map)));
    }
    let token = auth_token.or_else(|| {
        std::env::var("INDEXIO_AUTH_TOKEN")
            .ok()
            .filter(|t| !t.is_empty())
    });
    Ok(match token {
        Some(t) => serve::AuthConfig::Token(t),
        None => serve::AuthConfig::Open,
    })
}

/// `indexio usage`: per-tool and per-repo aggregates of the MCP usage log,
/// including the built-in-tool comparison.
fn print_usage(data_dir: &Path, days: u64, as_json: bool) -> anyhow::Result<()> {
    let r = usage::aggregate(data_dir, days);
    if as_json {
        println!("{}", usage::to_json(&r));
        return Ok(());
    }
    println!("{}", usage::render(&r));
    Ok(())
}

/// MCP stdio loop: newline-delimited JSON-RPC 2.0 messages (one per line;
/// Content-Length framing is NOT supported). Notifications produce no line.
fn run_mcp_stdio(server: mcp::McpServer) -> anyhow::Result<()> {
    /// Ends the idle timer when the loop is left, however it is left (the
    /// scope below waits for the timer thread).
    struct StopTimer<'a>(&'a mcp::McpServer);
    impl Drop for StopTimer<'_> {
        fn drop(&mut self) {
            self.0.stop_idle_timer();
        }
    }
    std::thread::scope(|scope| {
        // the server's one timer: a parked thread that trims an idle server
        let timer = std::thread::Builder::new().name("idle".into());
        if let Err(e) = timer.spawn_scoped(scope, || server.run_idle_timer()) {
            tracing::warn!(error = %e, "cannot start the idle timer; an idle server keeps its caches");
        }
        let _stop = StopTimer(&server);
        serve_mcp_stdio(&server)
    })?;
    server.finish_background_work();
    Ok(())
}

fn serve_mcp_stdio(server: &mcp::McpServer) -> anyhow::Result<()> {
    #[cfg(feature = "memstat")]
    if memstat::enabled() {
        memstat::report("ready");
    }
    serve_mcp_stdio_io(
        server,
        std::io::stdin().lock(),
        std::io::BufWriter::new(std::io::stdout()),
    )
    .map(|_| ())
}

/// Pipelined MCP stdio serving over generic input/output: a fixed pool of
/// `server.max_readers()` worker threads handles lines from `input` via
/// `McpServer::handle` (which gates concurrent reads vs exclusive refreshes).
/// One writer thread writes complete response lines (each flushed at once),
/// so lines never interleave and a batch's JSON array stays one line. Clients
/// match out-of-order responses by JSON-RPC id; notifications produce none.
///
/// Both channels are bounded so a client pipelining ahead of the server or
/// slow stdout backpressures the reader instead of growing memory (or
/// threads) without bound. On input EOF the job sender is dropped, workers
/// drain queued jobs, and the writer flushes every response before joining.
fn serve_mcp_stdio_io<R, W>(server: &mcp::McpServer, input: R, out: W) -> anyhow::Result<W>
where
    R: std::io::BufRead,
    W: std::io::Write + Send,
{
    let workers = server.max_readers().max(1);
    let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<String>(workers * 4);
    let (resp_tx, resp_rx) = std::sync::mpsc::sync_channel::<String>(workers);
    let job_rx = std::sync::Mutex::new(job_rx);
    let stop = std::sync::atomic::AtomicBool::new(false);

    std::thread::scope(|scope| -> anyhow::Result<W> {
        let mut worker_handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let job_rx = &job_rx;
            let resp_tx = resp_tx.clone();
            let stop = &stop;
            worker_handles.push(scope.spawn(move || loop {
                let line = {
                    let rx = job_rx.lock().unwrap_or_else(|e| e.into_inner());
                    rx.recv()
                };
                let Ok(line) = line else { break };
                #[cfg(feature = "memstat")]
                if memstat::enabled() {
                    memstat::report("call");
                }
                if let Some(resp) = server.handle(&line) {
                    if resp_tx.send(resp).is_err() {
                        stop.store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                }
            }));
        }
        drop(resp_tx);

        let writer = {
            let stop = &stop;
            scope.spawn(move || -> std::io::Result<W> {
                let mut out = out;
                for resp in resp_rx {
                    if let Err(e) = writeln!(out, "{resp}").and_then(|()| out.flush()) {
                        stop.store(true, std::sync::atomic::Ordering::Release);
                        return Err(e);
                    }
                }
                Ok(out)
            })
        };

        let mut read_err: Option<anyhow::Error> = None;
        'read: for line in input.lines() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    read_err = Some(e.into());
                    break;
                }
            };
            let mut pending = line;
            loop {
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    break 'read;
                }
                match job_tx.try_send(pending) {
                    Ok(()) => break,
                    Err(std::sync::mpsc::TrySendError::Full(p)) => {
                        pending = p;
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break 'read,
                }
            }
        }
        drop(job_tx);

        for h in worker_handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
        let out = writer.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload));
        if let Some(e) = read_err {
            return Err(e);
        }
        Ok(out?)
    })
}

/// Expand a leading "~/" to $HOME.
/// Home directory: `HOME`, else `USERPROFILE` (Windows processes launched
/// outside a Unix-style shell usually have no `HOME`).
fn home_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(std::env::var_os)
        .find(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn expand_tilde(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        if let Some(home) = home_dir() {
            return home.join(rest);
        }
    }
    p.to_path_buf()
}

/// Data dir resolution: --data-dir flag > $INDEXIO_DATA_DIR > ~/.indexio.
fn resolve_data_dir(cli: &Cli) -> PathBuf {
    if let Some(d) = &cli.data_dir {
        return expand_tilde(d);
    }
    if let Some(d) = std::env::var_os("INDEXIO_DATA_DIR") {
        if !d.is_empty() {
            return expand_tilde(Path::new(&d));
        }
    }
    home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".indexio")
}

/// Names of registered repos (<data_dir>/repos/*.json), sorted.
fn registered_repos(data_dir: &Path) -> anyhow::Result<Vec<String>> {
    let dir = data_dir.join("repos");
    let mut out = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    out.push(stem.to_string());
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// CAS (entries, bytes); zeros when the CAS dir does not exist yet.
fn cas_stats(data_dir: &Path) -> (u64, u64) {
    let cas_dir = data_dir.join("cas");
    if !cas_dir.is_dir() {
        return (0, 0);
    }
    match Cas::open(&cas_dir) {
        Ok(cas) => cas.stats(),
        Err(_) => (0, 0),
    }
}

/// Engine::stats (which already sums shard file sizes into index_bytes)
/// merged with CAS stats.
fn merged_stats(data_dir: &Path) -> anyhow::Result<EngineStats> {
    let engine = Engine::open(data_dir)
        .with_context(|| format!("opening index at {}", data_dir.display()))?;
    let mut stats = engine.stats();
    let (entries, bytes) = cas_stats(data_dir);
    stats.cas_entries = entries;
    stats.cas_bytes = bytes;
    Ok(stats)
}

/// `repo:path:line:col` locator for one hit.
fn hit_location(h: &SearchHit) -> String {
    format!("{}:{}:{}:{}", h.repo, h.path, h.line, h.col)
}

/// Human search output: `repo:path:line:col  score  snippet`, aligned.
fn print_hits(hits: &[SearchHit]) {
    let locs: Vec<String> = hits.iter().map(hit_location).collect();
    let w = locs.iter().map(|l| l.len()).max().unwrap_or(0);
    for (h, loc) in hits.iter().zip(locs.iter()) {
        println!("{loc:<w$}  {:.2}  {}", h.score, h.snippet);
    }
}

/// Human hybrid output: locator + fused RRF score + ranks (+ rerank score
/// when a reranker ran) + snippet.
fn print_hybrid_hits(hits: &[indexio_query::HybridHit]) {
    let locs: Vec<String> = hits.iter().map(|h| hit_location(&h.hit)).collect();
    let w = locs.iter().map(|l| l.len()).max().unwrap_or(0);
    for (h, loc) in hits.iter().zip(locs.iter()) {
        let rank = |r: Option<usize>| r.map(|n| n.to_string()).unwrap_or_else(|| "-".into());
        let rr = h
            .rerank_score
            .map(|s| format!("  rerank {s:.4}"))
            .unwrap_or_default();
        println!(
            "{loc:<w$}  rrf {:.4}  lex {}  sem {}{}  {}",
            h.rrf,
            rank(h.lex_rank),
            rank(h.sem_rank),
            rr,
            h.hit.snippet.replace('\n', " / ")
        );
    }
}

/// Embed reports as a small table: repo, chunks, cas_hits, cas_misses,
/// embedded, ms.
fn print_embed_reports(reports: &[EmbedReport]) {
    println!(
        "{:<24} {:>7} {:>8} {:>10} {:>8} {:>6}",
        "repo", "chunks", "cas_hits", "cas_misses", "embedded", "ms"
    );
    for r in reports {
        println!(
            "{:<24} {:>7} {:>8} {:>10} {:>8} {:>6}",
            r.repo, r.chunks, r.cas_hits, r.cas_misses, r.embedded, r.elapsed_ms
        );
    }
    if let Some(r) = reports.first() {
        println!(
            "index build (vec + bm25, once for all repos above): {} ms",
            r.index_build_ms
        );
    }
}

/// `indexio add` / `indexio sync`: embed what the sync changed
/// — the repos whose docs were added or deleted, incrementally into a
/// delta segment — and rebuild the whole plane only when there is none yet.
/// (Before: every `add` of one folder rebuilt every repo's vectors, 25 s
/// and a 500 MB segment that every running server had to reopen.)
fn embed_after_sync(data_dir: &Path, indexed: &[IndexReport]) -> anyhow::Result<()> {
    let embedder = select_embedder(None, data_dir)?;
    let shards_dir = data_dir.join("shards");
    if !shards_dir.is_dir() {
        return Ok(());
    }
    let set = ShardSet::open_dir(&shards_dir)?;
    let changed: Vec<String> = indexed
        .iter()
        .filter(|r| r.docs_added > 0 || r.docs_deleted > 0)
        .map(|r| r.repo.clone())
        .collect();
    let reports = if !indexio_embed::pipeline::plane_exists(data_dir, embedder.model_id()) {
        // (a whole-plane build: under the compaction lock, like `embed`)
        let _lock = compact_lock(data_dir)?;
        indexio_embed::pipeline::embed_all(&set, data_dir, embedder.as_ref())?
    } else if changed.is_empty() {
        Vec::new()
    } else {
        indexio_embed::pipeline::embed_repos_with(
            &set,
            data_dir,
            &changed,
            embedder.as_ref(),
            indexio_embed::pipeline::MAX_CHARS,
        )?
    };
    if !reports.is_empty() {
        println!("semantic plane:");
        print_embed_reports(&reports);
    }
    Ok(())
}

fn print_sync_report(r: &SyncReport) {
    let added: u64 = r.indexed.iter().map(|i| i.docs_added).sum();
    let deleted: u64 = r.indexed.iter().map(|i| i.docs_deleted).sum();
    let unchanged: u64 = r.indexed.iter().map(|i| i.docs_unchanged).sum();
    println!(
        "{}: {} repos ({} skipped), {} files added, {} deleted, {} unchanged{}",
        r.source,
        r.indexed.len(),
        r.skipped,
        added,
        deleted,
        unchanged,
        if r.failed.is_empty() { String::new() } else { format!(", {} FAILED", r.failed.len()) }
    );
    for ir in &r.indexed {
        println!(
            "  {:<28} +{} -{} ={}  {} ms",
            ir.repo, ir.docs_added, ir.docs_deleted, ir.docs_unchanged, ir.elapsed_ms
        );
    }
    for (name, err) in &r.failed {
        println!("  FAILED {name}: {err}");
    }
}

fn print_next_steps(data_dir: &Path) {
    println!();
    println!("ready. try:");
    println!("  indexio search \"<identifier or words>\" --mode hybrid --data-dir {}", data_dir.display());
    println!("  indexio mcp --data-dir {}      # for Claude Code / any MCP harness", data_dir.display());
    println!("  indexio sync --data-dir {}     # keep it fresh (cron every 15 min)", data_dir.display());
}

fn print_org_sync_report(r: &OrgSyncReport) {
    println!("org sync: {} listed, {} cloned/updated, {} skipped", r.repos_listed, r.repos_cloned, r.repos_skipped);
    for (name, err) in &r.repos_failed {
        println!("  FAILED {name}: {err}");
    }
    for ir in &r.indexed {
        print_report(ir);
    }
}

fn print_report(r: &IndexReport) {
    let short_commit: String = r.commit.chars().take(12).collect();
    println!("repo '{}' @ {short_commit}", r.repo);
    println!(
        "  docs:    {} added, {} deleted, {} unchanged",
        r.docs_added, r.docs_deleted, r.docs_unchanged
    );
    println!("  cas:     {} hits, {} misses", r.cas_hits, r.cas_misses);
    println!("  bytes:   {} indexed", r.bytes_indexed);
    println!("  elapsed: {} ms", r.elapsed_ms);
}

fn print_stats(s: &EngineStats) {
    println!("repos:           {}", s.repos.len());
    for r in &s.repos {
        println!("  - {r}");
    }
    println!("docs:            {}", s.doc_count);
    println!("total raw bytes: {}", s.total_raw_bytes);
    println!("shards:          {}", s.shard_count);
    println!("index bytes:     {}", s.index_bytes);
    println!("cas entries:     {}", s.cas_entries);
    println!("cas bytes:       {}", s.cas_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    mod import_compiler_cli {
        use super::*;
        use indexio_compiler_ingest::CompilerStore;
        use protobuf::{Message as _, MessageField};
        use scip::types::{
            symbol_information, Document, Metadata, Occurrence, PositionEncoding,
            SymbolInformation, ToolInfo,
        };

        const ALPHA_KEY: &str = "rust-analyzer cargo cliapp 1.0.0 cli/cli_alpha().";
        const BETA_KEY: &str = "rust-analyzer cargo cliapp 1.0.0 cli/cli_beta().";
        const EMBED_KEY: &str = "rust-analyzer cargo cliapp 1.0.0 emb/embedded_fallback_fn().";
        const EMBED_TEXT: &str = "pub fn embedded_fallback_fn() {}\n";
        const LIB_TEXT: &str = "pub fn cli_alpha() { cli_beta(); }\n";
        const OTHER_TEXT: &str = "pub fn cli_beta() {}\n";
        const LSIF_KEY: &str = "lsif:rust:cli_lsif_symbol";

        fn span_of(text: &str, needle: &str) -> Vec<i32> {
            let off = text.find(needle).unwrap();
            let line = text[..off].matches('\n').count() as i32;
            let ls = text[..off].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let sc = (off - ls) as i32;
            vec![line, sc, sc + needle.len() as i32]
        }

        fn si(key: &str, name: &str, kind: symbol_information::Kind) -> SymbolInformation {
            SymbolInformation {
                symbol: key.to_string(),
                display_name: name.to_string(),
                kind: kind.into(),
                ..Default::default()
            }
        }

        fn write_scip_fixture(path: &Path) {
            let mut def_a = Occurrence {
                symbol: ALPHA_KEY.to_string(),
                range: span_of(LIB_TEXT, "cli_alpha"),
                symbol_roles: 1,
                ..Default::default()
            };
            def_a.enclosing_range = vec![0, 0, 0, LIB_TEXT.len() as i32 - 1];
            let doc_a = Document {
                relative_path: "src/lib.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![si(ALPHA_KEY, "cli_alpha", symbol_information::Kind::Function)],
                occurrences: vec![
                    def_a,
                    Occurrence {
                        symbol: BETA_KEY.to_string(),
                        range: span_of(LIB_TEXT, "cli_beta"),
                        symbol_roles: 8,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            let mut def_b = Occurrence {
                symbol: BETA_KEY.to_string(),
                range: span_of(OTHER_TEXT, "cli_beta"),
                symbol_roles: 1,
                ..Default::default()
            };
            def_b.enclosing_range = vec![0, 0, 0, OTHER_TEXT.len() as i32 - 1];
            let doc_b = Document {
                relative_path: "src/other.rs".to_string(),
                language: "rust".to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![si(BETA_KEY, "cli_beta", symbol_information::Kind::Function)],
                occurrences: vec![def_b],
                ..Default::default()
            };
            // Not present on repo disk: planner must use retained embedded text.
            let doc_embed = Document {
                relative_path: "src/embedded_only.rs".to_string(),
                language: "rust".to_string(),
                text: EMBED_TEXT.to_string(),
                position_encoding: PositionEncoding::UTF8CodeUnitOffsetFromLineStart.into(),
                symbols: vec![si(EMBED_KEY, "embedded_fallback_fn", symbol_information::Kind::Function)],
                occurrences: vec![Occurrence {
                    symbol: EMBED_KEY.to_string(),
                    range: span_of(EMBED_TEXT, "embedded_fallback_fn"),
                    symbol_roles: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let idx = scip::types::Index {
                metadata: MessageField::some(Metadata {
                    project_root: "file:///repo".to_string(),
                    tool_info: MessageField::some(ToolInfo {
                        name: "cli-test-scip".to_string(),
                        version: "1.0".to_string(),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                documents: vec![doc_a, doc_b, doc_embed],
                ..Default::default()
            };
            std::fs::write(path, idx.write_to_bytes().unwrap()).unwrap();
        }

        fn write_lsif_fixture(path: &Path) {
            let lines = vec![
                serde_json::json!({"id": "m", "type": "vertex", "label": "metaData", "version": "0.6.0", "positionEncoding": "utf-8", "projectRoot": "file:///lsifroot"}).to_string(),
                serde_json::json!({"id": "d", "type": "vertex", "label": "document", "uri": "file:///lsifroot/src/lib.rs", "languageId": "rust"}).to_string(),
                serde_json::json!({"id": "r", "type": "vertex", "label": "range", "start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 16}, "tag": {"type": "definition", "text": "cli_alpha", "kind": 12}}).to_string(),
                serde_json::json!({"id": "mk", "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": "cli_lsif_symbol", "unique": "scheme", "kind": "export"}).to_string(),
                serde_json::json!({"id": "e1", "type": "edge", "label": "contains", "outV": "d", "inVs": ["r"]}).to_string(),
                serde_json::json!({"id": "e2", "type": "edge", "label": "moniker", "outV": "r", "inV": "mk"}).to_string(),
            ];
            std::fs::write(path, format!("{}\n", lines.join("\n"))).unwrap();
        }

        fn setup_registered_plain_repo(data_dir: &Path, repo: &str) -> PathBuf {
            let work = data_dir.join("work");
            std::fs::create_dir_all(work.join("src")).unwrap();
            std::fs::write(work.join("src/lib.rs"), LIB_TEXT).unwrap();
            std::fs::write(work.join("src/other.rs"), OTHER_TEXT).unwrap();
            std::fs::create_dir_all(data_dir).unwrap();
            let cas = indexio_ingest::Cas::open(&data_dir.join("cas")).unwrap();
            indexio_ingest::index_repo(&work, repo, data_dir, &cas).unwrap();
            work
        }

        fn run_cli(
            data_dir: &Path,
            repo: &str,
            file: &Path,
            format: &str,
            store_root: Option<&Path>,
            force: bool,
            raw_slots: bool,
            json: bool,
        ) -> (u8, String, String) {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = run_import_compiler_io(
                data_dir, repo, file, format, store_root, 2000, force, raw_slots, json,
                &mut out, &mut err,
            );
            (
                code,
                String::from_utf8(out).unwrap(),
                String::from_utf8(err).unwrap(),
            )
        }

        #[test]
        fn aliases_and_flags_parse() {
            for name in ["import-compiler", "import-scip", "import-lsif"] {
                let cli = Cli::try_parse_from([
                    "indexio", "--data-dir", "/tmp/d", name, "--repo", "r", "--file", "x.scip",
                ]).unwrap();
                match cli.command {
                    Commands::ImportCompiler { format, lock_wait_ms, force, json, .. } => {
                        assert_eq!(format, "auto");
                        assert_eq!(lock_wait_ms, 5000);
                        assert!(!force);
                        assert!(!json);
                    }
                    _ => panic!("expected ImportCompiler for {name}"),
                }
            }
            let cli = Cli::try_parse_from([
                "indexio", "--data-dir", "/tmp/d", "import-scip", "--repo", "r", "--file", "x.lsif",
                "--format", "lsif", "--store-root", "/tmp/s", "--lock-wait-ms", "123", "--force",
                "--raw-compiler-slots", "--json",
            ]).unwrap();
            assert!(matches!(cli.command, Commands::ImportCompiler {
                format, lock_wait_ms: 123, force: true, raw_compiler_slots: true, json: true, ..
            } if format == "lsif"));
            assert!(Cli::try_parse_from([
                "indexio", "import-compiler", "--repo", "r", "--file", "f", "--format", "yaml"
            ]).is_err(), "invalid format rejected by clap value_parser");
        }

        #[test]
        fn scip_text_json_noop_force_and_embedded_text_fallback() {
            let tmp = tempfile::tempdir().unwrap();
            let data_dir = tmp.path().join("data");
            let repo = "cli-scip-repo";
            setup_registered_plain_repo(&data_dir, repo);
            let scip_file = tmp.path().join("index.scip");
            write_scip_fixture(&scip_file);

            // Text success with auto format.
            let (code, out, err) = run_cli(&data_dir, repo, &scip_file, "auto", None, false, false, false);
            assert_eq!(code, 0, "stdout={out}\nstderr={err}");
            assert!(out.contains("durability: committed"), "{out}");
            assert!(out.contains("fully_committed: true"));
            assert!(out.contains("docs_written: 3"), "{out}");

            // Embedded text fallback imported embedded-only source bytes.
            let engine = Engine::open(&data_dir).unwrap();
            assert_eq!(
                engine.file_content(repo, "src/embedded_only.rs").unwrap(),
                EMBED_TEXT.as_bytes(),
                "embedded SCIP text used for fallback source bytes"
            );
            drop(engine);

            // Force rewrite via JSON.
            let (code, out, err) = run_cli(&data_dir, repo, &scip_file, "scip", None, true, false, true);
            assert_eq!(code, 0, "{err}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["fully_committed"], true);
            assert_eq!(v["docs_written"], 3);
            assert_eq!(v["input_format"], "scip");

            // Identical repeat without force is a shard no-op, still publishing store counts.
            let (code, out, err) = run_cli(&data_dir, repo, &scip_file, "auto", None, false, false, true);
            assert_eq!(code, 0, "{err}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["fully_committed"], true);
            assert_eq!(v["docs_written"], 0);
            assert_eq!(v["tombstones_written"], 0);
            assert_eq!(v["docs_unchanged"], 3);
            assert_eq!(v["store_entries_upserted"], 3);
            assert_eq!(v["store_payloads_reused"], 3);
            assert!(v["shard_path"].is_null());
            assert!(v["diagnostics"].as_array().unwrap().len() <= 50);
        }

        #[test]
        fn lsif_json_and_raw_compiler_slots_and_custom_store_root() {
            let tmp = tempfile::tempdir().unwrap();
            let data_dir = tmp.path().join("data");
            let repo = "cli-lsif-repo";
            setup_registered_plain_repo(&data_dir, repo);
            let lsif_file = tmp.path().join("dump.lsif");
            write_lsif_fixture(&lsif_file);
            let custom_store = tmp.path().join("custom-store");

            let (code, out, err) = run_cli(
                &data_dir, repo, &lsif_file, "auto", Some(&custom_store), false, true, true,
            );
            assert_eq!(code, 0, "out={out}\nerr={err}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["fully_committed"], true);
            assert_eq!(v["input_format"], "lsif");
            assert_eq!(v["docs_written"], 1);

            let ss = indexio_index::ShardSet::open_dir(&data_dir.join("shards")).unwrap();
            assert!(!ss.compiler_symbol_postings(LSIF_KEY).is_empty());
            assert!(CompilerStore::open(&custom_store).unwrap().lookup(repo, "src/lib.rs", indexio_types::BlobId::from_content(LIB_TEXT.as_bytes())).unwrap().is_some());
        }

        #[test]
        fn unregistered_missing_file_malformed_and_partial_failure_reports() {
            let tmp = tempfile::tempdir().unwrap();
            let data_dir = tmp.path().join("data");
            let repo = "cli-fail-repo";
            setup_registered_plain_repo(&data_dir, repo);
            let scip_file = tmp.path().join("index.scip");
            write_scip_fixture(&scip_file);

            // Unregistered repo -> exit 1 JSON with error_kind and aborted durability.
            let (code, out, err) = run_cli(&data_dir, "missing-repo", &scip_file, "auto", None, false, false, true);
            assert_eq!(code, 1, "{err}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["fully_committed"], false);
            assert_eq!(v["durability"], "aborted_before_shard");
            assert_eq!(v["error_kind"], "repo_not_registered");
            assert!(!err.is_empty());

            // Missing file -> exit 1 aborted_before_shard.
            let (code, out, _) = run_cli(&data_dir, repo, &tmp.path().join("missing.scip"), "auto", None, false, false, true);
            assert_eq!(code, 1);
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["durability"], "aborted_before_shard");
            assert_eq!(v["fully_committed"], false);

            // Malformed LSIF (120 bad JSON lines) -> bounded diagnostics (50 shown of total), no panic.
            let bad_lsif = tmp.path().join("bad.lsif");
            let mut content = String::new();
            for _ in 0..120 {
                content.push_str("{not valid json line\n");
            }
            std::fs::write(&bad_lsif, content).unwrap();
            let (code, out, _) = run_cli(&data_dir, repo, &bad_lsif, "lsif", None, false, false, true);
            assert_eq!(code, 0, "malformed lines recover with diagnostics; out={out}");
            let v: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["docs_written"], 0);
            assert!(v["diagnostics_total"].as_u64().unwrap() >= 120, "{v}");
            assert_eq!(v["diagnostics"].as_array().unwrap().len(), 50, "diagnostics output capped at 50");

            // Partial durability via store_root where manifest path is a DIRECTORY -> store write fails after shard commits.
            for json in [true, false] {
                let custom_store = tmp.path().join(format!("bad-store-{json}"));
                let store = CompilerStore::open(&custom_store).unwrap();
                let mpath = store.manifest_path_for_repo(repo).unwrap();
                drop(store);
                std::fs::create_dir_all(&mpath).unwrap();

                let (code, out, err) = run_cli(
                    &data_dir, repo, &scip_file, "auto", Some(&custom_store), false, false, json,
                );
                assert_eq!(code, 2, "partial durability must exit 2: out={out} err={err}");
                if json {
                    let v: serde_json::Value = serde_json::from_str(&out).expect("clean JSON stdout on partial failure");
                    assert_eq!(v["fully_committed"], false);
                    assert_eq!(v["ok"], false);
                    assert_eq!(v["exit_code"], 2);
                    assert_eq!(v["durability"], "shard_committed_store_not_published");
                    assert_eq!(v["shard_committed"], true);
                    assert_eq!(v["tombstones_committed"], true);
                    assert_eq!(v["store_published"], false);
                    assert_eq!(v["docs_written"], 3);
                    assert_eq!(v["error_kind"], "store_publish_failed");
                    assert!(v["error"].as_str().unwrap().len() > 0);
                    let hint = v["retry_hint"].as_str().unwrap();
                    assert!(hint.contains("import-compiler") && hint.contains("--repo"));
                    assert!(!err.is_empty());
                } else {
                    assert!(out.contains("durability: shard_committed_store_not_published"), "{out}");
                    assert!(out.contains("fully_committed: false"));
                    assert!(out.contains("retry_hint:"), "{out}");
                    assert!(!err.is_empty());
                }

                // Shard committed durably: engine reopens and compiler keys resolve.
                let engine = Engine::open(&data_dir).unwrap();
                let r = engine.graph_resolve(&indexio_query::GraphSelector::by_compiler(ALPHA_KEY), None, 5);
                assert!(r.resolved, "committed shard compiler keys resolvable via Engine after store failure");
                drop(engine);

                // Clean up directory blocker and retry via normal store_root -> full commit.
                std::fs::remove_dir_all(&mpath).unwrap();
                let (code, out, err) = run_cli(&data_dir, repo, &scip_file, "auto", Some(&custom_store), false, false, true);
                assert_eq!(code, 0, "retry converges: {out} {err}");
                let v: serde_json::Value = serde_json::from_str(&out).unwrap();
                assert_eq!(v["fully_committed"], true);
            }
        }
    }

    /// Only the MCP server caps its pools; an explicit count wins, `0` and
    /// `RAYON_NUM_THREADS` leave the pools to rayon, and the cap never
    /// exceeds the machine.
    #[test]
    fn pool_size_caps_the_mcp_server_only() {
        // every other subcommand keeps one worker per CPU
        assert_eq!(pool_size(false, None, false, 32), None);
        assert_eq!(pool_size(false, Some("4"), false, 32), None);
        // the server: the default cap, bounded by the CPUs
        assert_eq!(pool_size(true, None, false, 32), Some(MCP_THREADS));
        assert_eq!(pool_size(true, None, false, 4), Some(4));
        assert_eq!(pool_size(true, None, false, 0), Some(1));
        // INDEXIO_MCP_THREADS
        assert_eq!(pool_size(true, Some("6"), false, 32), Some(6));
        assert_eq!(pool_size(true, Some(" 64 "), true, 32), Some(64));
        assert_eq!(pool_size(true, Some("0"), false, 32), None, "0 = no cap");
        assert_eq!(pool_size(true, Some("many"), false, 32), Some(MCP_THREADS), "not a number: the default");
        // RAYON_NUM_THREADS alone: rayon reads it for both pools
        assert_eq!(pool_size(true, None, true, 32), None);
    }

    #[test]
    fn maintain_is_a_hidden_subcommand() {
        let cli = Cli::try_parse_from(["indexio", "--data-dir", "d", "maintain", "--model", "rindex-v2"]).unwrap();
        match cli.command {
            Commands::Maintain { model } => assert_eq!(model.as_deref(), Some("rindex-v2")),
            _ => panic!("expected maintain"),
        }
        let help = Cli::command().render_long_help().to_string();
        assert!(!help.contains("maintain"), "the maintenance child is not a user command");
    }

    #[test]
    fn parse_search_flags() {
        let cli = Cli::try_parse_from(["indexio", "search", "foo", "--limit", "5", "--json"]).unwrap();
        match cli.command {
            Commands::Search {
                query,
                limit,
                json,
                mode,
                rerank,
                fusion,
                embedder,
            } => {
                assert_eq!(query, "foo");
                assert_eq!(limit, 5);
                assert!(json);
                assert_eq!(mode, "lexical");
                assert!(!rerank);
                assert_eq!(fusion, "rrf"); // the default
                assert!(embedder.is_none());
            }
            _ => panic!("expected search"),
        }
        // --embedder flag parses on search.
        let cli =
            Cli::try_parse_from(["indexio", "search", "foo", "--mode", "semantic", "--embedder", "hash"])
                .unwrap();
        match cli.command {
            Commands::Search { embedder, .. } => {
                assert_eq!(embedder.as_deref(), Some("hash"))
            }
            _ => panic!("expected search"),
        }
        // defaults
        let cli = Cli::try_parse_from(["indexio", "search", "foo"]).unwrap();
        match cli.command {
            Commands::Search { limit, json, mode, rerank, .. } => {
                assert_eq!(limit, 50);
                assert!(!json);
                assert_eq!(mode, "lexical");
                assert!(!rerank);
            }
            _ => panic!("expected search"),
        }
        let cli =
            Cli::try_parse_from(["indexio", "search", "foo", "--mode", "hybrid"]).unwrap();
        match cli.command {
            Commands::Search { mode, .. } => assert_eq!(mode, "hybrid"),
            _ => panic!("expected search"),
        }
        // --rerank flag parses (validation is post-parse, see below)
        let cli =
            Cli::try_parse_from(["indexio", "search", "foo", "--mode", "hybrid", "--rerank"]).unwrap();
        match cli.command {
            Commands::Search { rerank, mode, .. } => {
                assert!(rerank);
                assert_eq!(mode, "hybrid");
            }
            _ => panic!("expected search"),
        }
        // --fusion parses; value validation is post-parse.
        let cli = Cli::try_parse_from([
            "indexio", "search", "foo", "--mode", "hybrid", "--fusion", "combmnz",
        ])
        .unwrap();
        match cli.command {
            Commands::Search { fusion, mode, .. } => {
                assert_eq!(fusion, "combmnz");
                assert_eq!(mode, "hybrid");
                assert_eq!(
                    FusionAlgo::parse(&fusion).unwrap(),
                    FusionAlgo::CombMnz
                );
            }
            _ => panic!("expected search"),
        }
    }

    #[test]
    fn rerank_flag_requires_hybrid_mode() {
        // --rerank is only valid with --mode hybrid.
        assert!(validate_rerank_flag(SearchMode::Hybrid, true).is_ok());
        assert!(validate_rerank_flag(SearchMode::Hybrid, false).is_ok());
        assert!(validate_rerank_flag(SearchMode::Lexical, false).is_ok());
        let err = validate_rerank_flag(SearchMode::Lexical, true).unwrap_err();
        assert!(format!("{err}").contains("--mode hybrid"), "{err}");
        let err = validate_rerank_flag(SearchMode::Semantic, true).unwrap_err();
        assert!(format!("{err}").contains("--mode hybrid"), "{err}");
        // End-to-end at the clap layer: the invalid combination parses
        // (clap cannot express the cross-arg value rule) but validation
        // rejects it before any engine work.
        let cli =
            Cli::try_parse_from(["indexio", "search", "foo", "--mode", "lexical", "--rerank"])
                .unwrap();
        match cli.command {
            Commands::Search { mode, rerank, .. } => {
                let mode = SearchMode::parse(&mode).unwrap();
                assert!(validate_rerank_flag(mode, rerank).is_err());
            }
            _ => panic!("expected search"),
        }
    }

    #[test]
    fn parse_serve_auth_flags() {
        // defaults: no auth flags -> open behavior
        let cli = Cli::try_parse_from(["indexio", "serve"]).unwrap();
        match cli.command {
            Commands::Serve {
                port,
                bind,
                auth_token,
                acl_file,
                oidc_issuer,
                oidc_audience,
            } => {
                assert_eq!(port, 7717);
                assert!(bind.is_none(), "loopback unless asked");
                assert!(auth_token.is_none());
                assert!(acl_file.is_none());
                assert!(oidc_issuer.is_none() && oidc_audience.is_none());
            }
            _ => panic!("expected serve"),
        }
        let cli = Cli::try_parse_from(["indexio", "serve", "--bind", "0.0.0.0", "--port", "8080"]).unwrap();
        match cli.command {
            Commands::Serve { port, bind, .. } => {
                assert_eq!(port, 8080);
                assert!(!bind.unwrap().is_loopback());
            }
            _ => panic!("expected serve"),
        }
        let cli = Cli::try_parse_from([
            "indexio", "serve", "--port", "9000", "--auth-token", "tok",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve {
                port,
                bind: _,
                auth_token,
                acl_file,
                ..
            } => {
                assert_eq!(port, 9000);
                assert_eq!(auth_token.as_deref(), Some("tok"));
                assert!(acl_file.is_none());
            }
            _ => panic!("expected serve"),
        }
        let cli = Cli::try_parse_from(["indexio", "serve", "--acl-file", "/tmp/acl.json"]).unwrap();
        match cli.command {
            Commands::Serve { acl_file, .. } => {
                assert_eq!(acl_file.as_deref(), Some(Path::new("/tmp/acl.json")));
            }
            _ => panic!("expected serve"),
        }
        let cli = Cli::try_parse_from([
            "indexio",
            "serve",
            "--oidc-issuer",
            "https://idp.example.com",
            "--oidc-audience",
            "indexio-api",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve { oidc_issuer, oidc_audience, .. } => {
                assert_eq!(oidc_issuer.as_deref(), Some("https://idp.example.com"));
                assert_eq!(oidc_audience.as_deref(), Some("indexio-api"));
            }
            _ => panic!("expected serve"),
        }
        // --oidc-audience without --oidc-issuer is an error at resolve time,
        // but parsing itself must succeed so the error message is clean
        let cli = Cli::try_parse_from(["indexio", "serve", "--oidc-audience", "x"]).unwrap();
        assert!(matches!(cli.command, Commands::Serve { .. }));
    }

    #[test]
    fn resolve_auth_config_precedence() {
        // acl-file supersedes --auth-token
        let tmp = tempfile::tempdir().unwrap();
        let acl = tmp.path().join("acl.json");
        std::fs::write(&acl, r#"{"tokens":{"t":{"allow":["*"]}}}"#).unwrap();
        let cfg = resolve_auth_config(Some("tok".to_string()), Some(&acl), None, None).unwrap();
        assert!(matches!(cfg, serve::AuthConfig::Acl(_)));
        // token flag without acl-file
        let cfg = resolve_auth_config(Some("tok".to_string()), None, None, None).unwrap();
        assert!(matches!(cfg, serve::AuthConfig::Token(ref t) if t == "tok"));
        // env fallback when the flag is absent
        std::env::set_var("INDEXIO_AUTH_TOKEN", "env-tok");
        let cfg = resolve_auth_config(None, None, None, None).unwrap();
        assert!(matches!(cfg, serve::AuthConfig::Token(ref t) if t == "env-tok"));
        // neither flag nor env -> open
        std::env::remove_var("INDEXIO_AUTH_TOKEN");
        let cfg = resolve_auth_config(None, None, None, None).unwrap();
        assert!(matches!(cfg, serve::AuthConfig::Open));
        // missing acl file -> error, not panic
        assert!(resolve_auth_config(None, Some(Path::new("/definitely/missing.json")), None, None).is_err());
        // OIDC requires --acl-file with a "users" section and an audience
        assert!(resolve_auth_config(None, Some(&acl), Some("https://idp.example"), None).is_err());
        assert!(resolve_auth_config(None, None, Some("https://idp.example"), Some("aud")).is_err());
        let users_acl = tmp.path().join("users-acl.json");
        std::fs::write(&users_acl, r#"{"users":{"a@b.c":{"allow":["*"]}}}"#).unwrap();
        assert!(resolve_auth_config(None, Some(&users_acl), Some("https://idp.example"), Some("aud")).is_err());
    }

    #[test]
    fn parse_embed_and_org_sync_and_embcas() {
        // embed defaults: no target flag = all repos, MAX_CHARS default.
        let cli = Cli::try_parse_from(["indexio", "embed"]).unwrap();
        match cli.command {
            Commands::Embed {
                repo,
                all,
                max_chars,
                embedder,
                rebuild_model,
            } => {
                assert!(repo.is_none());
                assert!(!all);
                assert_eq!(max_chars, indexio_embed::pipeline::MAX_CHARS);
                assert!(embedder.is_none());
                assert!(!rebuild_model);
            }
            _ => panic!("expected embed"),
        }
        // --embedder + --rebuild-model parse on embed.
        let cli =
            Cli::try_parse_from(["indexio", "embed", "--embedder", "rindex", "--rebuild-model"])
                .unwrap();
        match cli.command {
            Commands::Embed {
                embedder,
                rebuild_model,
                ..
            } => {
                assert_eq!(embedder.as_deref(), Some("rindex"));
                assert!(rebuild_model);
            }
            _ => panic!("expected embed"),
        }
        let cli = Cli::try_parse_from(["indexio", "embed", "--repo", "x", "--max-chars", "800"]).unwrap();
        match cli.command {
            Commands::Embed { repo, max_chars, .. } => {
                assert_eq!(repo.as_deref(), Some("x"));
                assert_eq!(max_chars, 800);
            }
            _ => panic!("expected embed"),
        }
        // --repo and --all conflict
        assert!(Cli::try_parse_from(["indexio", "embed", "--repo", "x", "--all"]).is_err());

        // org-sync smoke: flags parse; --org is required
        assert!(Cli::try_parse_from(["indexio", "org-sync"]).is_err());
        let cli = Cli::try_parse_from([
            "indexio", "org-sync", "--org", "acme", "--limit", "5",
            "--include-forks", "--include-archived", "--full-clone",
        ])
        .unwrap();
        match cli.command {
            Commands::OrgSync {
                org,
                token_env,
                dest,
                limit,
                include_forks,
                include_archived,
                full_clone,
            } => {
                assert_eq!(org, "acme");
                assert_eq!(token_env, "GITHUB_TOKEN");
                assert!(dest.is_none());
                assert_eq!(limit, Some(5));
                assert!(include_forks && include_archived && full_clone);
            }
            _ => panic!("expected org-sync"),
        }

        assert!(Cli::try_parse_from(["indexio", "embcas-stats"]).is_ok());
        assert!(Cli::try_parse_from(["indexio", "embcas-stats", "--json"]).is_ok());
    }

    #[test]
    fn mode_parse_invalid_is_error() {
        assert!(SearchMode::parse("lexical").is_ok());
        let err = SearchMode::parse("bogus").unwrap_err();
        assert!(err.contains("bogus"), "{err}");
    }

    #[test]
    fn parse_index_and_defaults() {
        let cli = Cli::try_parse_from(["indexio", "index", "/tmp/repo"]).unwrap();
        match cli.command {
            Commands::Index { repo_path, name } => {
                assert_eq!(repo_path, PathBuf::from("/tmp/repo"));
                assert!(name.is_none());
            }
            _ => panic!("expected index"),
        }
        let cli = Cli::try_parse_from(["indexio", "index", "/tmp/repo", "--name", "mine"]).unwrap();
        match cli.command {
            Commands::Index { name, .. } => assert_eq!(name.as_deref(), Some("mine")),
            _ => panic!("expected index"),
        }
    }

    #[test]
    fn parse_reindex_group() {
        // exactly one of --repo / --all is required
        assert!(Cli::try_parse_from(["indexio", "reindex"]).is_err());
        assert!(Cli::try_parse_from(["indexio", "reindex", "--all"]).is_ok());
        assert!(Cli::try_parse_from(["indexio", "reindex", "--repo", "x"]).is_ok());
        assert!(Cli::try_parse_from(["indexio", "reindex", "--repo", "x", "--all"]).is_err());
    }

    #[test]
    fn parse_global_data_dir_after_subcommand() {
        let cli = Cli::try_parse_from(["indexio", "stats", "--data-dir", "/tmp/x"]).unwrap();
        assert_eq!(cli.data_dir, Some(PathBuf::from("/tmp/x")));
    }

    #[test]
    fn parse_serve_and_compact_defaults() {
        let cli = Cli::try_parse_from(["indexio", "serve"]).unwrap();
        match cli.command {
            Commands::Serve { port, .. } => assert_eq!(port, 7717),
            _ => panic!("expected serve"),
        }
        let cli = Cli::try_parse_from(["indexio", "compact"]).unwrap();
        match cli.command {
            Commands::Compact { max_shards, vectors } => assert_eq!((max_shards, vectors), (4, false)),
            _ => panic!("expected compact"),
        }
    }

    #[test]
    fn data_dir_flag_wins_over_env() {
        std::env::set_var("INDEXIO_DATA_DIR", "/tmp/from-env");
        let cli = Cli::try_parse_from(["indexio", "stats", "--data-dir", "/tmp/from-flag"]).unwrap();
        assert_eq!(resolve_data_dir(&cli), PathBuf::from("/tmp/from-flag"));
        let cli = Cli::try_parse_from(["indexio", "stats"]).unwrap();
        assert_eq!(resolve_data_dir(&cli), PathBuf::from("/tmp/from-env"));
        std::env::remove_var("INDEXIO_DATA_DIR");
    }

    #[test]
    fn tilde_expansion() {
        let home = std::env::var_os("HOME").unwrap();
        assert_eq!(
            expand_tilde(Path::new("~/x/y")),
            PathBuf::from(home).join("x/y")
        );
        assert_eq!(expand_tilde(Path::new("/abs")), PathBuf::from("/abs"));
    }

    /// embedder selection precedence + the random-indexing
    /// embedder wired end-to-end through the pipeline and Engine.
    #[test]
    fn embedder_selection_and_rindex_end_to_end() {
        use indexio_index::{ShardSet, ShardWriter};
        use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

        // INDEXIO_EMBED_BASE would take precedence in selection; ensure unset.
        let saved_base = std::env::var_os("INDEXIO_EMBED_BASE");
        std::env::remove_var("INDEXIO_EMBED_BASE");

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();

        // Selection precedence: default -> rindex-v2, flag -> hash-v1.
        let e = select_embedder(None, data_dir).unwrap();
        assert_eq!(e.model_id(), "rindex-v2");
        assert_eq!(e.dim(), indexio_embed::rindex::DIM);
        let e = select_embedder(Some("rindex"), data_dir).unwrap();
        assert_eq!(e.model_id(), "rindex-v2");
        let e = select_embedder(Some("hash"), data_dir).unwrap();
        assert_eq!(e.model_id(), "hash-v1");
        assert!(select_embedder(Some("bogus"), data_dir).is_err());

        // Build a tiny 1-repo shard set under data_dir/shards.
        let shards_dir = data_dir.join("shards");
        std::fs::create_dir_all(&shards_dir).unwrap();
        let mut w = ShardWriter::new(&shards_dir).unwrap();
        let docs: [(u32, &str, &[u8]); 3] = [
            (
                0,
                "src/auth.rs",
                b"fn authenticate_user(password: &str) -> Session { login(password) }\n",
            ),
            (
                0,
                "src/db.rs",
                b"fn database_pool_connection() -> Pool { Pool::open() }\n",
            ),
            (
                0,
                "src/main.rs",
                b"fn main() { let s = authenticate_user(\"hunter2\"); }\n",
            ),
        ];
        for (repo_id, path, content) in &docs {
            let meta = DocMeta {
                blob: BlobId::from_content(content),
                repo_id: *repo_id,
                path: path.to_string(),
                lang: Lang::from_path(path),
                raw_len: content.len() as u32,
            };
            let art = ExtractedArtifact {
                lang: meta.lang,
                raw_len: content.len() as u32,
                ..Default::default()
            };
            w.add_doc(&meta, content, &art).unwrap();
        }
        w.finish(&["r1".to_string()]).unwrap();

        // Default-selected embedder drives the pipeline; model file lands
        // under <data_dir>/sem, vec index under rindex-v2.
        let embedder = select_embedder(None, data_dir).unwrap();
        let set = ShardSet::open_dir(&shards_dir).unwrap();
        let reports =
            indexio_embed::pipeline::embed_all(&set, data_dir, embedder.as_ref()).unwrap();
        assert_eq!(reports.len(), 1);
        assert!(reports[0].embedded > 0);
        assert!(RandomIndexingEmbedder::model_path(data_dir).is_file());

        // Engine::search_semantic works end-to-end on the rindex vectors.
        let engine = Engine::open(data_dir).unwrap();
        let hits = engine
            .search_semantic("user authentication login", 5, embedder.as_ref())
            .unwrap();
        assert!(!hits.is_empty(), "semantic search returned no hits");
        assert!(
            hits[0].path.contains("auth.rs"),
            "top hit should be the auth chunk: {:?}",
            hits.iter().map(|h| &h.path).collect::<Vec<_>>()
        );

        if let Some(v) = saved_base {
            std::env::set_var("INDEXIO_EMBED_BASE", v);
        }
    }

    /// impact/outline/span parse; exactly one impact target.
    #[test]
    fn parse_impact_outline_span() {
        let cli = Cli::try_parse_from([
            "indexio", "impact", "--symbol", "a", "--symbol", "b", "--depth", "3", "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Impact {
                symbols,
                diff,
                base,
                diff_file,
                repo,
                file,
                depth,
                max_sites,
                max_fanout,
                json,
            } => {
                assert_eq!(symbols, vec!["a".to_string(), "b".to_string()]);
                assert!(diff.is_none() && diff_file.is_none() && repo.is_none() && file.is_none());
                assert_eq!(base, "HEAD");
                assert_eq!((depth, max_sites, max_fanout, json), (3, 500, 200, true));
                validate_impact_target(&symbols, None, None, None, None).unwrap();
            }
            _ => panic!("expected impact"),
        }
        let cli = Cli::try_parse_from(["indexio", "impact", "--diff", "core", "--base", "main"]).unwrap();
        match cli.command {
            Commands::Impact { diff, base, .. } => {
                assert_eq!(diff.as_deref(), Some("core"));
                assert_eq!(base, "main");
            }
            _ => panic!("expected impact"),
        }
        // target validation (post-parse)
        assert!(validate_impact_target(&[], None, None, None, None).is_err());
        assert!(validate_impact_target(&["a".into()], Some("r"), None, None, None).is_err());
        assert!(validate_impact_target(&[], None, Some(Path::new("p.diff")), None, None).is_err());
        assert!(validate_impact_target(&[], None, Some(Path::new("p.diff")), Some("r"), None).is_ok());
        assert!(validate_impact_target(&[], None, None, None, Some("r:p")).is_ok());

        let cli = Cli::try_parse_from(["indexio", "outline", "core:src/a.rs", "--json"]).unwrap();
        match cli.command {
            Commands::Outline { target, json } => {
                assert_eq!(target, "core:src/a.rs");
                assert!(json);
            }
            _ => panic!("expected outline"),
        }
        let cli = Cli::try_parse_from(["indexio", "span", "core:src/a.rs", "10:20"]).unwrap();
        match cli.command {
            Commands::Span { target, range } => {
                assert_eq!(target, "core:src/a.rs");
                assert_eq!(range, "10:20");
            }
            _ => panic!("expected span"),
        }
        assert!(Cli::try_parse_from(["indexio", "span", "core:src/a.rs"]).is_err());
    }

    /// add / sync / sources / remove parse.
    #[test]
    fn parse_add_sync_sources_remove() {
        let cli = Cli::try_parse_from([
            "indexio", "add", "github:acme", "--include-forks", "--full-clone", "--limit", "5", "--no-embed",
        ])
        .unwrap();
        match cli.command {
            Commands::Add { source, include_forks, include_archived, full_clone, limit, no_sync, no_embed, dest, exclude, pdf_text } => {
                assert_eq!(source, "github:acme");
                assert!(include_forks && full_clone && no_embed);
                assert!(!include_archived && !no_sync);
                assert_eq!(limit, Some(5));
                assert!(dest.is_none() && exclude.is_empty() && !pdf_text);
            }
            _ => panic!("expected add"),
        }
        match Cli::try_parse_from(["indexio", "add", "~/code", "--exclude", "secrets", "--exclude", "old/copy"]).unwrap().command {
            Commands::Add { exclude, .. } => assert_eq!(exclude, ["secrets", "old/copy"]),
            _ => panic!("expected add"),
        }
        assert!(Cli::try_parse_from(["indexio", "add"]).is_err());
        assert!(matches!(Cli::try_parse_from(["indexio", "sync"]).unwrap().command, Commands::Sync { no_embed: false, limit: None }));
        assert!(matches!(Cli::try_parse_from(["indexio", "sync", "--no-embed"]).unwrap().command, Commands::Sync { no_embed: true, .. }));
        assert!(matches!(Cli::try_parse_from(["indexio", "sources"]).unwrap().command, Commands::Sources));
        match Cli::try_parse_from(["indexio", "remove", "azdo:acme/p"]).unwrap().command {
            Commands::Remove { source } => assert_eq!(source, "azdo:acme/p"),
            _ => panic!("expected remove"),
        }
    }

    #[test]
    fn parse_setup() {
        let cli = Cli::try_parse_from(["indexio", "setup", "claude", "--scope", "project", "--print-only"]).unwrap();
        match cli.command {
            Commands::Setup { harness, scope, claude_md, print_only, team_sync, .. } => {
                assert_eq!(harness, "claude");
                assert_eq!(scope.as_deref(), Some("project"));
                assert!(claude_md.is_none() && print_only && !team_sync);
            }
            _ => panic!("expected setup"),
        }
        let cli = Cli::try_parse_from(["indexio", "setup", "claude", "--team-sync", "--print-only"]).unwrap();
        match cli.command {
            Commands::Setup { team_sync, print_only, .. } => assert!(team_sync && print_only),
            _ => panic!("expected setup"),
        }
        let cli = Cli::try_parse_from([
            "indexio", "setup", "antigravity", "--plugin", "--plugin-dir", "bundle",
            "--print-only",
        ])
        .unwrap();
        match cli.command {
            Commands::Setup { harness, plugin, plugin_dir, print_only, scope, .. } => {
                assert_eq!(harness, "antigravity");
                assert!(plugin && print_only && scope.is_none());
                assert_eq!(plugin_dir, Some(PathBuf::from("bundle")));
            }
            _ => panic!("expected setup"),
        }
        let cli = Cli::try_parse_from(["indexio", "setup", "devin", "--print-only"]).unwrap();
        match cli.command {
            Commands::Setup { harness, scope, .. } => {
                assert_eq!(harness, "devin");
                assert!(scope.is_none());
            }
            _ => panic!("expected setup"),
        }
        assert!(Cli::try_parse_from(["indexio", "setup", "cursor", "--plugin-dir", "x"]).is_err());
        assert!(Cli::try_parse_from(["indexio", "setup"]).is_err());
    }

    #[test]
    fn hit_location_format() {
        let h = SearchHit {
            repo: "r".into(),
            path: "src/a.rs".into(),
            line: 12,
            col: 3,
            snippet: "x".into(),
            score: 1.0,
            lang: indexio_types::Lang::Rust,
        };
        assert_eq!(hit_location(&h), "r:src/a.rs:12:3");
    }

    // ------------------------------------------------------------------
    // Pipelined MCP stdio: bounded pool, id matching, EOF drain
    // ------------------------------------------------------------------

    fn mcp_stdio_fixture(
        max_readers: usize,
        probe: Option<std::sync::Arc<mcp::CallProbe>>,
    ) -> (tempfile::TempDir, mcp::McpServer) {
        use indexio_core::grams::{self, CommonGrams};
        use indexio_index::ShardWriter;
        use indexio_types::{BlobId, DocMeta, ExtractedArtifact, Lang};

        let tmp = tempfile::tempdir().unwrap();
        let shards = tmp.path().join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        let mut w = ShardWriter::new(&shards).unwrap();
        for (path, content) in [
            ("src/foo.rs", "fn foo_bar_123(x: i32) -> i32 {\n    helper(x)\n}\n"),
            ("src/baz.rs", "fn another_fn() -> i32 {\n    7\n}\n"),
        ] {
            let bytes = content.as_bytes();
            let art = ExtractedArtifact {
                ngrams: grams::extract(bytes, &CommonGrams::empty()),
                lang: Lang::Rust,
                raw_len: bytes.len() as u32,
                ..Default::default()
            };
            let meta = DocMeta {
                blob: BlobId::from_content(bytes),
                repo_id: 0,
                path: path.to_string(),
                lang: Lang::Rust,
                raw_len: bytes.len() as u32,
            };
            w.add_doc(&meta, bytes, &art).unwrap();
        }
        w.finish(&["alpha".to_string()]).unwrap();
        let engine = Engine::open(tmp.path()).unwrap();
        let mut s = mcp::McpServer::with_format(
            engine,
            Arc::new(HashEmbedder::new(512)),
            Arc::new(NoopReranker),
            mcp::OutputFormat::Json,
        )
        .with_max_readers(max_readers);
        if let Some(p) = probe {
            s = s.with_call_probe(p);
        }
        (tmp, s)
    }

    #[test]
    fn mcp_stdio_pipelined_matches_ids_and_keeps_batches_and_notifications_valid() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        struct State {
            active_reads: usize,
            active_writes: usize,
            violations: usize,
            id2_done: bool,
            forced_out_of_order: bool,
        }
        let st = Arc::new((Mutex::new(State {
            active_reads: 0,
            active_writes: 0,
            violations: 0,
            id2_done: false,
            forced_out_of_order: false,
        }), Condvar::new()));
        let finished_calls = Arc::new(AtomicUsize::new(0));

        let probe: std::sync::Arc<mcp::CallProbe> = {
            let st = Arc::clone(&st);
            let finished = Arc::clone(&finished_calls);
            std::sync::Arc::new(move |msg: &serde_json::Value, write: bool, run: &dyn Fn() -> Option<serde_json::Value>| {
                let is_first = msg.get("id") == Some(&serde_json::json!(1));
                let is_second = msg.get("id") == Some(&serde_json::json!(2));
                {
                    let mut s = st.0.lock().unwrap();
                    if (write && (s.active_reads > 0 || s.active_writes > 0)) || (!write && s.active_writes > 0) {
                        s.violations += 1;
                    }
                    if write {
                        s.active_writes += 1;
                    } else {
                        s.active_reads += 1;
                    }
                    if is_first {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                        while !s.id2_done && std::time::Instant::now() < deadline {
                            let (next, _) = st.1.wait_timeout(s, std::time::Duration::from_millis(10)).unwrap();
                            s = next;
                        }
                        if s.id2_done {
                            s.forced_out_of_order = true;
                        }
                    }
                }
                let out = run();
                finished.fetch_add(1, Ordering::AcqRel);
                {
                    let mut s = st.0.lock().unwrap();
                    if write {
                        s.active_writes -= 1;
                    } else {
                        s.active_reads -= 1;
                    }
                    if is_second {
                        s.id2_done = true;
                    }
                }
                st.1.notify_all();
                out
            })
        };

        let (_tmp, server) = mcp_stdio_fixture(4, Some(probe));
        let mut input = String::new();
        let mut expected_ids: Vec<serde_json::Value> = Vec::new();
        // id 1 waits for id 2 to finish inside the probe: only possible if
        // both lines are in flight at once on the worker pool.
        for id in [1, 2] {
            input.push_str(&format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"ping\"}}\n"));
            expected_ids.push(serde_json::json!(id));
        }
        input.push_str("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n");
        input.push_str("{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}\n");
        input.push_str("{\"jsonrpc\":\"2.0\",\"method\":\"tools/call\",\"params\":{\"name\":\"refresh_index\",\"arguments\":{}}}\n");

        for id in 10..40 {
            let line = if id % 3 == 0 {
                format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/call\",\"params\":{{\"name\":\"code_search\",\"arguments\":{{\"query\":\"foo_bar_123\",\"mode\":\"lexical\"}}}}}}\n")
            } else if id % 3 == 1 {
                format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/call\",\"params\":{{\"name\":\"read_span\",\"arguments\":{{\"repo\":\"alpha\",\"path\":\"src/foo.rs\",\"start\":1,\"end\":2}}}}}}\n")
            } else {
                format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"ping\"}}\n")
            };
            input.push_str(&line);
            expected_ids.push(serde_json::json!(id));
        }
        // Interleave real refreshes among pipelined reads (plus a refresh
        // notification above): all must exclude every active read.
        for id in 200..204 {
            input.push_str(&format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/call\",\"params\":{{\"name\":\"refresh_index\",\"arguments\":{{}}}}}}\n"));
            expected_ids.push(serde_json::json!(id));
        }
        input.push_str("{\"jsonrpc\":\"2.0\",\"id\":500,\"method\":\"ping\"}\n");
        expected_ids.push(serde_json::json!(500));
        input.push_str("[{\"jsonrpc\":\"2.0\",\"id\":100,\"method\":\"ping\"},{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"},{\"jsonrpc\":\"2.0\",\"id\":101,\"method\":\"ping\"},{\"jsonrpc\":\"2.0\",\"id\":102,\"method\":\"ping\"}]\n");
        input.push_str("[{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}]\n");
        input.push_str("\n");
        input.push_str("{not valid json\n");

        let t0 = std::time::Instant::now();
        let bytes = serve_mcp_stdio_io(
            &server,
            std::io::BufReader::new(std::io::Cursor::new(input.as_bytes())),
            Vec::new(),
        )
        .unwrap();
        let elapsed = t0.elapsed();
        let text = String::from_utf8(bytes).unwrap();
        let mut got_single = std::collections::HashMap::new();
        let mut got_arrays: Vec<Vec<serde_json::Value>> = Vec::new();
        let mut parse_error_ids = 0;
        let mut lines_count = 0;
        for line in text.lines() {
            lines_count += 1;
            let v: serde_json::Value = serde_json::from_str(line).expect("each output line is complete JSON");
            if let Some(arr) = v.as_array() {
                got_arrays.push(arr.clone());
            } else if v["id"].is_null() {
                assert_eq!(v["error"]["code"], -32700, "{v}");
                parse_error_ids += 1;
            } else {
                assert!(got_single.insert(v["id"].clone(), v).is_none(), "duplicate id in output");
            }
        }
        let mut missing: Vec<_> = expected_ids.iter().filter(|id| !got_single.contains_key(*id)).collect();
        missing.sort_by_key(|v| v.as_u64().unwrap_or(0));
        assert!(missing.is_empty(), "missing responses for ids {missing:?}");
        assert_eq!(got_single.len(), expected_ids.len(), "no unexpected ids: keys={:?}", got_single.keys().collect::<Vec<_>>());
        assert_eq!(got_arrays.len(), 1, "only the non-trivial batch produces an array line");
        let arr_ids: Vec<&serde_json::Value> = got_arrays[0].iter().map(|r| &r["id"]).collect();
        assert_eq!(arr_ids, vec![&serde_json::json!(100), &serde_json::json!(101), &serde_json::json!(102)]);
        assert_eq!(parse_error_ids, 1);
        assert_eq!(lines_count, expected_ids.len() + 2, "one line per single response + batch line + parse error");
        let expected_runs: usize = input
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| match serde_json::from_str::<serde_json::Value>(l) {
                Ok(serde_json::Value::Array(a)) => a.len(),
                Ok(_) => 1,
                Err(_) => 0,
            })
            .sum();
        assert_eq!(finished_calls.load(Ordering::Acquire) as usize, expected_runs, "every valid message executed");

        let s = st.0.lock().unwrap();
        assert_eq!(s.violations, 0, "refreshes excluded from all concurrent reads and writes");
        assert!(s.forced_out_of_order, "id 2 completed while id 1 was still in flight (real pipelining)");
        assert_eq!((s.active_reads, s.active_writes), (0, 0));
        println!("mcp_stdio pipelined {} lines produced {} response lines in {elapsed:?}", input.lines().count(), lines_count);
    }

    #[test]
    fn mcp_stdio_eof_waits_for_in_flight_work_and_joins_workers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let entered_block = std::sync::Arc::new(AtomicBool::new(false));
        let release_block = std::sync::Arc::new(AtomicBool::new(false));
        let done_count = std::sync::Arc::new(AtomicUsize::new(0));
        let probe: std::sync::Arc<mcp::CallProbe> = {
            let entered = entered_block.clone();
            let release = release_block.clone();
            let done = done_count.clone();
            std::sync::Arc::new(move |msg: &serde_json::Value, _write: bool, run: &dyn Fn() -> Option<serde_json::Value>| {
                let is_block = msg.get("id") == Some(&serde_json::json!("block"));
                if is_block {
                    entered.store(true, Ordering::Release);
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                    while !release.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                }
                let out = run();
                done.fetch_add(1, Ordering::AcqRel);
                out
            })
        };
        let (_tmp, server) = mcp_stdio_fixture(2, Some(probe));
        let input = "{\"jsonrpc\":\"2.0\",\"id\":\"block\",\"method\":\"ping\"}\n\
                     {\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n\
                     {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n\
                     {\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}\n";

        std::thread::scope(|scope| {
            let runner = scope.spawn(|| {
                serve_mcp_stdio_io(
                    &server,
                    std::io::BufReader::new(std::io::Cursor::new(input.as_bytes())),
                    Vec::new(),
                )
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !entered_block.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(entered_block.load(Ordering::Acquire), "blocked worker entered");
            // stdin is already at EOF, yet shutdown must wait for in-flight work.
            std::thread::sleep(std::time::Duration::from_millis(80));
            assert!(!runner.is_finished(), "server must not exit with a call still in flight");
            assert!(done_count.load(Ordering::Acquire) < 4);
            release_block.store(true, Ordering::Release);
            let bytes = runner.join().unwrap().unwrap();
            let text = String::from_utf8(bytes).unwrap();
            let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            assert_eq!(lines.len(), 4, "all in-flight responses flushed on EOF: {text}");
            for id in [serde_json::json!("block"), serde_json::json!(1), serde_json::json!(2), serde_json::json!(3)] {
                assert!(lines.iter().any(|v| v["id"] == id), "missing {id} in {text}");
            }
            assert_eq!(done_count.load(Ordering::Acquire), 4, "every call completed before return");
        });
    }

    #[test]
    fn hook_install_propagates_current_and_default_data_dirs_to_non_claude_hooks() {
        let tmp = tempfile::tempdir().unwrap();
        let config_dir = tmp.path().join("gemini-cfg");
        let custom = tmp.path().join("custom dd & Bob's $stash");
        install_hook_clients(&custom, Some("gemini"), false, Some(config_dir.clone()), None, false).unwrap();
        let read_cmd = || -> String {
            let text = std::fs::read_to_string(config_dir.join("settings.json")).unwrap();
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            v["hooks"]["BeforeTool"].as_array().unwrap().iter()
                .flat_map(|g| g["hooks"].as_array().unwrap())
                .filter_map(|h| h["command"].as_str())
                .find(|c| c.contains("hook gemini"))
                .unwrap()
                .to_string()
        };
        let cmd = read_cmd();
        assert!(cmd.contains("--data-dir") && cmd.ends_with("hook gemini"), "{cmd}");
        let dd_fwd = custom.to_string_lossy().replace('\\', "/");
        assert!(cmd.replace("\\$", "$").replace("''", "'").contains(&dd_fwd), "{cmd}");
        assert!(hook::is_indexio_hook_command(&cmd, "gemini"));

        let default_like = tmp.path().join("home").join(".indexio");
        install_hook_clients(&default_like, Some("gemini"), false, Some(config_dir.clone()), None, false).unwrap();
        let cmd2 = read_cmd();
        assert!(cmd2.contains("--data-dir"), "default data dir must still be explicit: {cmd2}");
        assert!(hook::is_indexio_hook_command(&cmd2, "gemini"));
    }

}
