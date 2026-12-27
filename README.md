# indexio

[![release](https://img.shields.io/github/v/release/IOServicesLabs/indexio?label=release)](https://github.com/IOServicesLabs/indexio/releases)
[![npm](https://img.shields.io/npm/v/indexio?label=npm)](https://www.npmjs.com/package/indexio)
[![PyPI](https://img.shields.io/pypi/v/indexio-cli?label=pypi)](https://pypi.org/project/indexio-cli/)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

indexio is a code search engine for AI coding agents. It indexes all the repositories of an
organization one time. It answers a query in milliseconds. It gives the index to agents as
a tool through the Model Context Protocol (MCP) and through an HTTP API.

indexio is one binary, written in Rust. It does not need a database or an external
service. The index is a set of files in one data directory. You can copy that directory to
another machine.

## Let your agent install it

Paste the block below to Claude Code, Cursor, Codex or any coding agent that can run
shell commands. It installs indexio, indexes your code, registers the MCP server and
verifies the result. Replace `~/code` with the folder that holds your repositories.

````text
Install indexio (https://github.com/IOServicesLabs/indexio) on this machine and connect it
to me. Do these steps in order and stop at the first failure with the exact error.

1. Install the binary.
   - Linux:  curl -fsSL https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.sh | sh
   - Windows (PowerShell):  irm https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.ps1 | iex
   - macOS (no prebuilt binary):  cargo install --git https://github.com/IOServicesLabs/indexio indexio
   - If the script fails, use `pip install indexio-cli`, `npm install -g indexio`, or the `cargo install` above.
   The binary lands in ~/.local/bin (Linux), %LOCALAPPDATA%\Programs\indexio (Windows) or ~/.cargo/bin (cargo).
   If `indexio --version` is not found afterwards, add that folder to PATH and open a new shell.
   `git` must be on PATH.

2. Index my code:  indexio add ~/code
   This registers every git repository under the folder at any depth and builds the index.
   Nothing is uploaded; the index lives in ~/.indexio.

3. Register the MCP server with the agent you are.
   - Claude Code:  indexio setup claude --claude-md ~/.claude/CLAUDE.md
     then  indexio hook install
     (the hooks route file reads and greps through the index; scripts and builds run as before)
   - Kimi/Cursor/Codex/Antigravity/Gemini/Copilot:  indexio setup <client>
     (Devin:  indexio setup devin --scope project; run from the repository)
   - Any other MCP client: add this server to its MCP configuration and restart the client:
       command: indexio   args: ["mcp"]
     Use the absolute path of the binary if the client does not search PATH.

4. Verify. All four must succeed:
   - indexio --version                  prints a version
   - indexio stats                      lists the repositories and a file count above zero
   - indexio search "TODO" --limit 3    returns hits from my code
   - indexio usage                      prints a report (it is empty until I use the tools)

5. Tell me what was installed, where the data directory is, which repositories were
   indexed, and that I must restart my agent session so it picks up the new MCP server.
   Do not modify any file inside my repositories.
````

What the agent gets afterwards: 19 MCP tools — `code_search`, `semantic_search`,
`code_grep`, `list_files`, `find_symbol`, `who_calls`, `resolve_symbol`,
`find_references`, `graph_traverse`, `index_stats`, `recall`, `refresh_index`,
`impact_of_symbol`, `impact_of_diff`, `file_outline`, `read_span`,
`context_for_symbol`, `affected_tests` and `service_graph` — answered from the index.
The [tools table](#the-tools) describes each one.

## Install

Pick one. Each one gives you the `indexio` command.

| Platform | Command |
|---|---|
| Linux | `curl -fsSL https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.sh \| sh` |
| Windows (PowerShell) | `irm https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.ps1 \| iex` |
| npm (Linux, Windows) | `npm install -g indexio` |
| pip (Linux, Windows) | `pip install indexio-cli` |
| Docker | `docker pull ghcr.io/ioserviceslabs/indexio` |
| Homebrew, winget | not yet; use a script or a package above |
| From source (Rust 1.85+; the way to install on macOS) | `cargo install --git https://github.com/IOServicesLabs/indexio indexio` |

The scripts and the npm package download the binary of the latest
[release](https://github.com/IOServicesLabs/indexio/releases) for your OS and CPU and
check its SHA-256. The pip wheels carry the binary inside them, one wheel per platform.
The pip package is called `indexio-cli` because `indexio` on PyPI belongs to an unrelated
project; the command it installs is `indexio`. The container image works with no install
at all: see [Deploy with Docker](#deploy-with-docker). `git` must be on the PATH. No service, no database and no model download
is necessary.

## Upgrade

Run the same install command again. The index in `~/.indexio` stays, and you do not
index again.

| Installed with | Upgrade command |
|---|---|
| Script, Linux | `curl -fsSL https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.sh \| sh` |
| Script, Windows | `irm https://raw.githubusercontent.com/IOServicesLabs/indexio/main/install.ps1 \| iex` |
| npm | `npm install -g indexio@latest` |
| pip | `pip install -U indexio-cli` |
| Docker | `docker pull ghcr.io/ioserviceslabs/indexio:latest`, then recreate the container |
| Source | `cargo install --git https://github.com/IOServicesLabs/indexio indexio --force` |

Then do two more steps:

1. Run `indexio hook install`. It adds the hooks that the new version brings and repairs the
   others. It keeps your own hooks.
2. Restart your agent sessions. A running session keeps its indexio server until it
   restarts.

Running sessions do not stop you from upgrading:

- The two scripts replace the binary while sessions use it. On Windows, `install.ps1` moves
  the running `indexio.exe` to `indexio.old.exe` and copies the new one in.
- On Windows, npm and pip try to overwrite the binary in place, and Windows does not allow
  that while it runs. Close your agent sessions first, or use the script.
- Sessions that still run the old version can read an index that the new version wrote.
- The first new server does its one-time work in the background: it embeds files that have
  no vectors and it writes session cards. Calls are not blocked.

## Quick start

Three commands. The third one is only for Claude Code.

```bash
indexio add ~/code            # 1. index every git repository under a folder
indexio search parse_config   # 2. search it (add --mode hybrid for a question in words)
indexio setup claude          # 3. register the MCP server with Claude Code
```

Then restart Claude Code. Its sessions now have the indexio tools. Two optional commands
make the savings larger:

```bash
indexio hook install          # reads and greps of indexed files go through the index
indexio sync                  # run from cron or a timer to keep the index current
```

`indexio stats` shows what is indexed. `indexio usage` shows the tokens the index served
against what the built-in tools would have returned.

All data goes into one directory: `--data-dir`, `$INDEXIO_DATA_DIR`, or `~/.indexio`.

## Contents

1. [Let your agent install it](#let-your-agent-install-it)
2. [What indexio does](#what-indexio-does)
3. [Add sources](#add-sources)
4. [Keep the index current](#keep-the-index-current)
5. [Embeddings](#embeddings)
6. [What is never indexed](#what-is-never-indexed)
7. [Secure the HTTP API](#secure-the-http-api)
8. [Team indexing: live worktree overlays](#team-indexing-live-worktree-overlays)
9. [Enterprise setup](#enterprise-setup)
10. [Use indexio with Claude Code](#use-indexio-with-claude-code)
11. [Token savings, measured](#token-savings-measured)
12. [Code property graph](#code-property-graph)
13. [Compiler indexes (SCIP and LSIF)](#compiler-indexes-scip-and-lsif)
14. [Service graph](#service-graph)
15. [Impact analysis](#impact-analysis)
16. [Use indexio from other tools](#use-indexio-from-other-tools)
17. [Command reference](#command-reference)
18. [Environment variables](#environment-variables)
19. [Deploy with Docker](#deploy-with-docker)
20. [Architecture](#architecture)
21. [Measured performance](#measured-performance)
22. [Limits](#limits)
23. [Development and releases](#development-and-releases)

## What indexio does

indexio answers three kinds of question about the code of an organization.

| Kind | Example | Method |
|---|---|---|
| Lexical | Where is `WalkState::new` defined? Which Rust files match `/fn parse_*/`? | Trigram index, regex, exact identifiers |
| Semantic | How do we buffer printer output? Where do we refresh the auth token? | Vector search over syntax-aware code chunks |
| Hybrid | Any question | Lexical, BM25 and semantic results, fused by Reciprocal Rank Fusion (RRF) |

indexio also knows the definitions and the call graph of the code. It can tell you where a
symbol is defined, who calls it, and what breaks if you change it.

## Add sources

Each `add` indexes the source immediately and builds the semantic plane.

```bash
indexio add ~/code                             # every git repository under the folder, at any depth
indexio add /srv/checkouts/legacy-monolith     # a folder without git: indexed as-is
indexio add github:my-org                      # a GitHub organization or user
indexio add github:my-org/payments             # one GitHub repository
indexio add azdo:my-org/Platform               # an Azure DevOps project
indexio add https://gitlab.example.com/g/r.git # any git host
```

Search:

```bash
indexio search parse_config
indexio search "how is backpressure applied" --mode hybrid
```

Serve the index to agents:

```bash
indexio mcp                           # MCP over stdio
indexio serve                         # HTTP API on http://127.0.0.1:7717
```

indexio remembers each source in `<data-dir>/sources.json`. `indexio sources` lists the
sources and the registered repositories. `indexio remove <source>` forgets a source.

Useful flags for `add`: `--limit 20` (trial run on a large organization), `--include-forks`,
`--include-archived`, `--full-clone`, `--dest DIR` (where remote clones go), `--no-embed`,
`--exclude PATH`, `--pdf-text`.

**Folders with repositories and other files.** A folder often holds git repositories and
files that are not in any repository: notes, specs, exports, PDFs. `indexio add` indexes
each repository as a repository, and the other files as one more repository with the
folder's name:

```
projectA/                     indexio add ~/projectA
├── backend/   (git)    →     repository "backend"
├── frontend/  (git)    →     repository "frontend"
├── docs/notes.md       →     repository "projectA": the contents
├── docs/spec.pdf       →     repository "projectA": the name only
└── old-copy/           →     left out with --exclude old-copy
```

- Text files are indexed by contents, up to the size limit (256 KiB for text, 4 MiB for code).
- Documents (PDF, Word, Excel, PowerPoint, OpenDocument, RTF, EPUB) and text files over the
  limit are indexed by name only. `list_files` and a search for words of the name find them.
  `read_span` on one says that its contents are not indexed; read the file itself. The hooks
  let a Read of such a file through.
- `--pdf-text` indexes the text layer of these PDFs instead of their name. A PDF that was
  exported from a document (Word, Google Docs, a browser) has one, so a search finds words
  inside it. A scanned PDF has no text layer and keeps its name-only entry: indexio does
  no OCR. The extracted text has the text size limit. A PDF over 64 MiB, or one that
  takes longer than 20 seconds to read, keeps its name-only entry. The option is
  remembered with the source.
- Images, media, archives and other binary files are not indexed.
- `--exclude PATH` (repeatable, relative to the folder) keeps a folder out: it is not a
  repository and its files are not indexed. Excludes are remembered with the source and
  accumulate when you run `add` again.
- A folder that is registered on its own is not indexed a second time.

**Credentials.** indexio reads credentials from the environment only: `GITHUB_TOKEN` (or
`GH_TOKEN`) and `AZDO_TOKEN` (or `AZURE_DEVOPS_EXT_PAT`, `SYSTEM_ACCESSTOKEN`). It sends
them to the listing APIs and to `git` as an authorization header. It never puts them in a
clone URL, in a log, or in `.git/config`. Public repositories do not need a token.

## Keep the index current

Run `indexio sync` from cron or a timer, for example every 15 minutes. Each run is
incremental:

- New repositories are cloned.
- Changed git repositories are delta-indexed by commit.
- Changed plain folders are delta-indexed by content hash.
- New and changed chunks are embedded. All other chunks are cache hits.

A folder tree of 156 repositories and 17,530 files syncs as a no-op in 11 s.

A running `indexio mcp` server does more on its own:

- It watches the repository the session works in. It re-indexes the working tree before
  each call when files changed. Uncommitted and untracked edits are searchable at once;
  their embeddings follow on a background thread within a few hundred milliseconds.
- Every 10 minutes it probes the other repositories for a moved HEAD and re-indexes the
  ones that moved, and re-indexes changed plain folders by content (after the first pass,
  an unchanged file costs one stat).
- A session that starts before its folder is registered adopts the repository within one
  minute of `indexio add`. No restart is necessary.
- A session whose checkout is not registered but sits beside three or more registered
  repositories adds it on its own (a git repository or a plain project folder of up to
  20,000 files, never a folder that holds repositories). Set `INDEXIO_NO_AUTO_ADD`, or
  create `<data_dir>/auto-add-skip`, to turn this off.
- An answer from `read_span`, `code_grep`, `code_search` or `file_outline` that is
  identical to one this session got in the last 20 minutes comes back as a one-line
  note. Sending the same call again returns the full text, and a compaction or `/clear`
  resets this.

## Embeddings

### The built-in model

The default embedder is Random Indexing (`rindex`). It is a semantic model that indexio
builds in-process from your own code, on the CPU, in one streaming pass. It needs no
training infrastructure, no download and no GPU. It learns the vocabulary of your
organization: internal service names, code names and APIs that no pretrained model knows.

Each new chunk is an incremental update, so `indexio sync` stays cheap.

Measured on 20 hard concept queries (`bench/`): hybrid recall@5 is 60 % and MRR is 0.397.
Lexical search alone gives 5 % and 0.050 on the same queries.

### An optional neural endpoint

For maximum retrieval quality, point indexio at any OpenAI-compatible embeddings endpoint,
for example Qwen3-Embedding on vLLM or TEI. The two model namespaces coexist.

```bash
export INDEXIO_EMBED_BASE=http://embed.internal.example:8080
export INDEXIO_EMBED_MODEL=Qwen/Qwen3-Embedding-8B
export INDEXIO_EMBED_DIM=1024
export INDEXIO_EMBED_KEY=...                                    # only if the gateway needs it
indexio embed                                                   # builds vec/<model-id>.*.civec
```

Embeddings are content-addressed by `(chunk hash, model id)`. Two repositories that share a
file share its embedding. Duplicate chunks across an organization cost nothing extra.

### An optional reranker

Add a reranker endpoint, for example Qwen3-Reranker on TEI or vLLM. indexio uses it when a
query asks for it: `indexio search --mode hybrid --rerank`, `rerank=1` over HTTP, or
`rerank: true` over MCP. Without an endpoint, `--rerank` has no effect.

```bash
export INDEXIO_RERANK_BASE=http://rerank.internal.example:8081
export INDEXIO_RERANK_MODEL=Qwen/Qwen3-Reranker-8B
export INDEXIO_RERANK_KEY=...
```

## What is never indexed

- Files without a known code, document, configuration, script or data extension, such as
  databases, images, archives and compiled output.
- Binary content: a NUL byte in the first 8 KiB skips the file. Files over 4 MiB, and
  text files over 256 KiB. In a plain folder, these files and documents (PDF, Office) are
  indexed by name only (see [Add sources](#add-sources)).
- Build output, dependency and cache folders (`node_modules`, `target`, `dist`, `vendor`,
  any folder with a `CACHEDIR.TAG`), git-ignored files, hidden folders except the
  configuration ones (`.github`, `.cargo`, `.vscode`, `.devcontainer` …), lock, minified
  and source-map files.
- Credentials: `.env` files, private keys and certificates (`pem`, `key`, `p12`, `pfx`,
  `jks`, `gpg` …), `.netrc`, `.npmrc`, Terraform state. A credential file indexed by an
  earlier version is removed by the next sync. `.env.example` and `*.pub` are kept.

The session transcripts and run logs that `recall` searches are redacted before they are
stored: values of secret-looking settings, passwords in URLs, API keys, bearer tokens,
JWTs and private-key blocks are replaced with `<redacted>`.

## Secure the HTTP API

`indexio serve` binds to the loopback address by default.

```bash
indexio serve --auth-token $(openssl rand -hex 32)               # one bearer token
```

For per-token repository access, use an ACL file:

```bash
cat > acl.json <<'EOF'
{"tokens":{"indexio-reader":{"allow":["team-*","core"]},"indexio-admin":{"allow":["*"]}}}
EOF
indexio serve --acl-file acl.json
```

With an ACL file:

- An unknown token gets HTTP 401.
- Hits outside the allowed patterns are removed from `/search`, `/symbol` and `/calls`.
- Admin routes need a token with `allow: ["*"]`. Other tokens get HTTP 403.
- `GET /health` is always open.

**Caution.** A bind address other than loopback (`--bind 0.0.0.0`) is refused unless you
also set `--auth-token`, `$INDEXIO_AUTH_TOKEN` or `--acl-file`. The MCP server over stdio
runs as the local user and has no authentication by design. Put a network-facing MCP
server behind your own gateway.

## Team indexing: live worktree overlays

`indexio serve` can layer every developer's uncommitted changes on top of the
shared index, so an agent answering *you* sees *your* working tree — edits,
untracked files, deletions — while everyone else keeps seeing the pushed
state. Nothing to install on the developer machine beyond a shell hook in
the agent harness: no indexio client.

### How it works

1. The server indexes the pushed repositories (the usual `add` + `sync`).
2. A `PreToolUse` hook in the agent harness runs
   `integrations/claude-code/indexio-team-sync.sh` before every indexio tool
   call. The script diffs the working tree (untracked files included)
   against the merge-base with the remote default branch and POSTs the patch
   to `/team/worktree`.
3. The server applies the patch into a small overlay shard keyed by the
   caller's user name, layered over the base shards: changed paths shadow
   the base index, deleted paths are hidden, everything else reads from the
   shared index. Applying uses git plumbing on a scratch index — no
   checkouts, no worktrees.
4. A hash of the last accepted patch is kept on disk, so repeated calls
   with unchanged work cost nothing. The hook prints nothing and always
   exits 0: it can never block a tool call or pollute the agent's context.

Overlays expire after `INDEXIO_TEAM_TTL_DAYS` (default 7) without an update.

### Server setup

Serve with an ACL file whose tokens carry a `"user"` — that name keys the
overlay:

```bash
cat > acl.json <<'EOF'
{"tokens":{
  "tok-alice":{"allow":["*"],"user":"alice"},
  "tok-bob":  {"allow":["*"],"user":"bob"},
  "tok-ci":   {"allow":["*"]}
}}
EOF
indexio serve --acl-file acl.json --bind 0.0.0.0
```

A token without `"user"` works for reading but has no overlay (CI, above).
With a single `--auth-token` instead of an ACL file, clients pick their user
with the `X-Indexio-User` header.

### Developer setup

```bash
indexio setup claude --team-sync              # writes the hook script, prints the entry
export INDEXIO_URL=https://indexio.example.com
export INDEXIO_TOKEN=tok-alice
```

`setup claude --team-sync` writes the hook script into the Claude config
dir and prints the `PreToolUse` entry for `settings.json` — matcher
`mcp__indexio__.*`, so the sync runs right before any indexio tool call.
With one shared token instead of per-user tokens, also set `INDEXIO_USER`
to the name to act as.

### What is enforced server-side

- Credential paths are never accepted into an
  overlay, and neither are patches over 32 MiB.
- ACL `allow` patterns filter what each user reads — on the documents
  themselves for MCP (rendered text cannot be un-shown), as hit-filtering
  on the REST API.
- Overlay user names are constrained to `[A-Za-z0-9._@-]`, no leading dot,
  so overlay state stays path-safe (SSO identities are usually emails).

### Serving many developers at once

- The server reopens its index by itself when a `sync`, `reindex` or
  compaction writes new shards: the new engine is opened and warmed off the
  request path and swapped in, so nobody calls `/admin/reload` and no
  request waits for it. The semantic plane is parsed at startup and after
  each embed.
- Every request runs on a worker pool, and small lookups stay off the shared
  parallel pool, so a `find_symbol` or `read_span` answers in about a
  millisecond while other users run broad greps and hybrid searches.
- A developer's view is their overlay layered over the one shared index:
  about 1 MB per developer, opened in milliseconds, and opened in the
  background right after each upload.
- One content cache serves everyone: `INDEXIO_CONTENT_CACHE_MB` (default
  1024) holds decompressed files for every user's searches.
- Responses are gzipped for clients that accept it; the hook uploads large
  patches gzipped.
- A session's own repo comes first in results and is the default of
  `read_span` and `file_outline`, as in a local session: the repo the client
  names in an `X-Indexio-Repo` header (a name or the origin URL), else the
  repo the developer last synced edits for.
- `impact_of_diff` without a `diff` maps the developer's synced worktree
  against its merge-base.

### Team limits

- Overlays are lexical planes. Vector search ranks the base content; edits
  to tracked files surface through every tool, while brand-new untracked
  files and deletions are visible to the lexical, symbol and outline tools.
- The base must be a commit the server has (the merge-base with
  `origin/HEAD`, else `origin/main`, `origin/master`, or the upstream
  branch), otherwise the upload is refused with HTTP 409 and retried on the
  next call. The server fetches the origin itself, rate-limited to once a
  minute.
- The hook ships tuned for Claude Code; the `PreToolUse` contract is the
  one other harnesses are converging on, but only Claude Code is tested.

## Enterprise setup

Everything above runs on one machine. The same binary scales to a team
server or an organization-wide deployment; the moving parts are the
network edge and authentication.

### Inside the network (LAN / VPN)

The simplest topology: one indexio server on an internal host, bound to a
private interface; TLS optional on a trusted network.

```bash
indexio serve --bind 10.0.0.5 --acl-file acl.json
```

Developers aim their team-sync hook at it with `INDEXIO_URL` +
`INDEXIO_TOKEN`. Start with an ACL file; move to SSO (below) when
handing out tokens becomes the chore.

### Facing the internet

The server speaks plain HTTP and refuses to bind wide without
credentials, so put it behind a reverse proxy that terminates TLS and
forwards to the loopback port. A minimal Caddy site:

```
indexio.example.com {
	reverse_proxy 127.0.0.1:7717
}
```

Then serve with SSO rather than static tokens: a short-lived identity
token beats a long-lived bearer on a laptop.

### SSO with an OIDC provider (Entra ID, Google, Keycloak)

`--oidc-issuer` + `--oidc-audience` replace the static-token modes. The
server discovers the provider at
`<issuer>/.well-known/openid-configuration`, caches its JWKS, and
validates every bearer token (RS256, issuer, audience, expiry) before
looking the identity up — fail closed:

```bash
cat > users.json <<'EOF'
{"users":{
  "alice@corp.example":{"allow":["*"],"user":"alice"},
  "bob@corp.example":{"allow":["payments-*"]}
}}
EOF
indexio serve \
  --oidc-issuer https://login.microsoftonline.com/<tenant-id>/v2.0 \
  --oidc-audience <application-id-uri> \
  --acl-file users.json --bind 0.0.0.0
```

- The identity is the token's `email` claim (else `sub`). An identity
  not present in `users.json` gets HTTP 401: provisioning is your
  existing directory, mirrored into this file by hand or by a sync job.
- `allow` works exactly like the token ACL; `/admin` still needs `*`.
  `"user"` sets the team-overlay name — without it the email is used.
- IdP specifics. Entra ID: an app registration with an exposed API; the
  audience is the Application ID URI. Google Workspace: a Web
  application OAuth client; the audience is the client ID. Keycloak: a
  confidential client in your realm; the audience is the client ID and
  the issuer `https://<host>/realms/<realm>`.
- Signing keys rotate without a restart: an unknown `kid` refetches the
  JWKS on demand.
- OIDC mode supersedes `--auth-token`/`INDEXIO_AUTH_TOKEN`; leave them
  unset. `--oidc-audience` requires `--oidc-issuer`.

### Try it: Google Workspace in ten minutes

The exact flow, verified end-to-end against a live server on 2026-09-27.

1. Google Cloud console: create a project (`indexio-pilot`, say).
2. **APIs & Services → OAuth consent screen**: External; app name
   `indexio pilot`; scopes `openid` and `email`; add your own Google
   account under **Test users** — while the app is in "Testing", only
   test users can consent. This is the step everyone forgets.
3. **Credentials → Create OAuth client ID → Web application**: add
   authorized redirect URI `https://developers.google.com/oauthplayground`.
4. Mint a real ID token at
   https://developers.google.com/oauthplayground: gear icon → "Use your
   own OAuth credentials" → paste the client ID and secret → scope
   `openid email` → **Authorize APIs** → consent → **Exchange
   authorization code for tokens** → copy the `id_token`.
5. Serve with the client ID as the audience and your email in the users
   file:

   ```bash
   cat > users.json <<'EOF'
   {"users":{"you@corp.example":{"allow":["*"],"user":"pilot-you"}}}
   EOF
   indexio serve --bind 0.0.0.0 \
     --oidc-issuer https://accounts.google.com \
     --oidc-audience <client-id>.apps.googleusercontent.com \
     --acl-file users.json
   ```

6. Smoke test from anywhere:

   ```bash
   curl -H "Authorization: Bearer $ID_TOKEN" http://indexio.example.com:7717/search?q=parse
   # 200 with the token; 401 without. The token lives one hour — re-run
   # the playground exchange for a fresh one.
   ```

Beyond the playground, anything that can run the OAuth consent flow can
produce a bearer the server accepts: an IDE plugin, a small login page
in front of the server, or a CI job.

### GitHub

GitHub is not a general OIDC provider for your own API, but two
patterns cover it:

- **GitHub Actions → indexio is OIDC already.** A job with
  `permissions: id-token: write` requests a JWT (issuer
  `https://token.actions.githubusercontent.com`, audience of your
  choosing) and hands it to indexio clients as the bearer token. The
  server validates it like any OIDC token:

  ```bash
  indexio serve --oidc-issuer https://token.actions.githubusercontent.com \
    --oidc-audience indexio --acl-file users.json
  ```

  CI machines hold no static token, and the allow list in `users.json`
  scopes what each workflow may read.
- **Humans with GitHub accounts.** Put an OIDC gateway in front
  (oauth2-proxy configured for GitHub) and keep ACL-file tokens between
  gateway and indexio, or move human access to Entra ID / Google, where
  directory-backed provisioning belongs.

### Humans vs agents

Keep the two populations on different credentials: humans on SSO
short-lived tokens, agents and CI on ACL-file tokens scoped to the
repositories they touch (`allow: ["payments-*"]`). Revoking a human is
disabling their directory account; revoking an agent is deleting one
line of the ACL file.

## Use indexio with Claude Code

indexio speaks MCP over stdio. This is the native tool interface of Claude Code, of the
Claude Agent SDK and of most coding agents.

### Register the server

Do one of these:

- Run `indexio setup claude`. It runs `claude mcp add` for this binary and data directory,
  and it prints the guidance block for your `CLAUDE.md`. Add `--claude-md ~/.claude/CLAUDE.md`
  to append the block.
- Run `claude mcp add indexio -- /usr/local/bin/indexio mcp --data-dir /var/lib/indexio`.
- Commit a `.mcp.json` to the project:

  ```json
  {
    "mcpServers": {
      "indexio": {
        "command": "/usr/local/bin/indexio",
        "args": ["mcp", "--data-dir", "/var/lib/indexio"]
      }
    }
  }
  ```

### Install the hooks

```bash
indexio hook install
```

This writes six Claude Code hooks into `~/.claude/settings.json`:

| Hook | Effect |
|---|---|
| PreToolUse, Bash | A shell read or search of an indexed file (`cat`, `sed -n`, `head`, `tail`, `grep`, `rg`, `find -name`) that the index can answer exactly is answered from the index in place: the hook rewrites that part of the command to `indexio tool …` (fresh, numbered lines, an outline for a long file), with the typed command as the fallback if the call fails. Reads of 60 lines or less, filters the index cannot reproduce (`grep -v`, `-c`, `-B`, `--include`, a `sed` transform, a filter after the read) and commands that also do other work run as typed. Nothing is refused, so a session without the indexio tools (MCP server down, a subagent without them) is never stuck. With rtk installed, `hook install` runs rtk's Bash hook from inside this one (`--then 'rtk hook claude'`), so a call gets one rewrite: indexio's when the index answers, rtk's otherwise. |
| PreToolUse, Read | A whole-file Read of an indexed file over 60 lines is refused. The refusal names `file_outline` and `read_span` (and, in a subagent, the `sed -n` that is answered from the index). A Read of an agent worktree's copy that is identical to the indexed file counts as a read of that file. When the caller cannot call indexio (its transcript shows `No such tool available: mcp__indexio__…`, or it is an agent type whose `tools:` exclude indexio), the Read goes through. |
| PreToolUse, Grep/Glob | Plain content searches and indexed file globs are redirected to `code_grep` and `list_files`. The index is refreshed before the replacement call. Unsupported output modes and filters, invalid expressions, sensitive or unindexed paths, empty preflight results, capped results, and an identical retry all use the native tool. |
| PreToolUse, PowerShell | The same in-place answers as the Bash hook, for `Get-Content`, `Select-String` and `Get-ChildItem \| Select-String` reads and searches, including `$c = Get-Content f` followed by line ranges, and a trailing `Select-Object -First/-Last N`. |
| PreCompact | Session transcripts and Claude Code memory notes (`~/.claude/projects/*/memory/`) are imported for the `recall` tool. |
| SessionStart | A new session gets one line about the previous session in the same project: its title, dates, files changed, commits and the `recall` call for its card (70–115 tokens). After a compaction, the session gets its own changed files and commits back (75–300 tokens). A resumed session gets nothing. |

The Bash hook also routes scripts and builds (`python`, `node`, `npm`, `pytest`, `go`,
`make` …) through `indexio run`, which keeps a long output out of the context: the first
lines, the error lines and the last lines are returned with a `runs:<repo>/<log>` pointer,
and the full output stays searchable for 30 days.

To keep a shell command from being rewritten, add `# raw` to it or set `INDEXIO_RAW=1`.

### Other coding clients

The same routing engine has native hook adapters for Kimi Code, Cursor, Codex,
Google Antigravity, Gemini CLI, GitHub Copilot and current Devin/Windsurf. Use
`setup` to register the `indexio mcp` server and install the hook together:

```bash
indexio setup kimi
indexio setup cursor
indexio setup codex
indexio setup antigravity
indexio setup gemini
indexio setup copilot
indexio setup devin                 # project scope by default
indexio setup cursor --scope project
indexio hook doctor --all
```

Setup defaults to user scope except for Devin, whose supported local adapter uses
`./.devin`. Kimi supports user scope; its project-hook contract is not documented.
`--config-dir DIR` overrides the client's actual configuration root (for example
`.cursor`, `.codex`, `.agents`, `.gemini`, `.copilot`, `.github`, or `.devin`), not
merely the repository root. `--print-only` validates and previews configuration without
writing; plugin strict validation runs on generated files in normal mode.
Existing settings, MCP servers and unrelated hooks are preserved; explicitly
disabled or malformed Indexio entries remain disabled rather than being silently
enabled. Both MCP and non-Claude hook commands carry the selected absolute
`--data-dir`, so custom indexes cannot drift apart. Codex additionally requires a
restart and trust through `/hooks`.

For Antigravity, a native plugin bundles the MCP server, hooks, an always-on rule,
and a graph/reference workflow skill. This command generates a machine-local bundle,
validates it with `agy plugin validate --strict`, and installs it through `agy`:

```bash
indexio setup antigravity --plugin
# Optional staging location; default: <data-dir>/plugins/antigravity
indexio setup antigravity --plugin --plugin-dir ./dist/indexio-antigravity
```

The plugin server key `indexio` is namespaced to `indexio_indexio`; native retry
instructions use that effective name automatically. ACP editor sessions currently
load workspace/global hooks rather than plugin-bundled hooks, so use standalone
`setup antigravity` for that surface. The portable source bundle is also checked in
at `integrations/antigravity/`.

To install only an adapter without changing MCP registration, use `hook install`:

```bash
indexio hook install --client kimi
indexio hook install --client antigravity
indexio hook install --all
```

The hook-only defaults are `~/.kimi-code`, `~/.cursor`, `~/.codex`,
`~/.gemini/config` (Antigravity), `~/.gemini` (Gemini), `~/.copilot`, `./.devin`
and `./.windsurf`. Installation is idempotent and preserves unrelated settings and
hooks. Project setup writes machine-local absolute executable/data paths by design;
it is local CLI/Desktop setup, not an ephemeral cloud-agent deployment.

Shell adapters rewrite an indexed lookup in place and retain the typed command as
fallback. Native Read/Grep/Glob tools cannot generally become MCP calls through an
argument rewrite, so the hook denies only a complete indexed equivalent and names
the Indexio tool to retry with. Native Read redirection is limited to explicit
61–400-line ranges that exist after an inline refresh; whole-file, offset-only,
out-of-range and sensitive reads run natively. Native routing also requires a
visible Indexio MCP server registration for that client. Unsupported filters,
ignored/sensitive/unindexed paths, unavailable access, result caps and repeated
attempts run natively. Real client aliases are normalized explicitly: Kimi
`line_offset`/`n_lines`, Antigravity `Path`/`StartLine`/`EndLine` plus legacy
`AbsolutePath`/`SearchPath`, and Copilot `paths`. Conflicting aliases, negative tail
reads, multi-path searches and unsupported options use the native tool. Copilot
retry instructions use its `indexio-<tool>` spelling; Cursor uses `mcp_indexio_<tool>`
and emits `{}` with `failClosed: false` for native pass-through without auto-approving
the call. Antigravity legacy `grep_search` redirects only `MatchPerLine: true`;
file-name-only searches stay native. Per-call `Cwd` is honored for shell rewrites.
Legacy Windsurf's real no-range `pre_read_code` payload runs natively; its shell
commands also run as typed because its hook API has no argument-rewrite response.

Gemini deliberately uses selective `BeforeTool` routing rather than a global
`BeforeToolSelection` allowlist. That event does not supply the active tool set and
unions allowlists from multiple hooks, so an Indexio allowlist could hide unrelated
MCP tools or erase another hook's restrictions.

`indexio hook doctor --all --json` reports full event/matcher coverage, the configured
executable, current-project registration, MCP visibility/effective server name, hook
data-dir agreement, known disable flags, trust state and missing requirements.
`ready` requires all structural checks, current-project coverage and (for non-Claude
clients) MCP registration plus a matching hook data directory.
`runtime_verified` remains false because static inspection does not prove that a client
loaded, trusted and executed the hook. The table is report-only and exits successfully
for unhealthy rows so fleet audits can collect every result. Cloud sandboxes and
client-specific trust remain activation steps.

### The tools

| Tool | Use it for |
|---|---|
| `code_search` | Literal or regex search (`mode: "lexical"`), concept search (`"semantic"`), hybrid (`"hybrid"`), or opt-in graph-aware hybrid (`"graph"`, see [Code property graph](#code-property-graph)). A lexical query that looks like a grep pattern and matches nothing runs as a regex. A lexical query of several words that matches nothing runs as hybrid. |
| `code_grep` | `grep -n` across all repositories: every matching line per file, ranked. `repo` and `path` arguments, or trailing `repo:`, `path:` and `lang:` filters. An unbalanced parenthesis is read as a literal. |
| `find_symbol` | Where a function, struct, class, trait, enum or type is defined. Name-based and intentionally broad. |
| `resolve_symbol` | Resolve one exact handle (`id`, `compiler`/`external_symbol`, `ref` or `symbol`) to a stable symbol ID and `repo:path:start-end` handle, with candidates instead of a guess when a name is ambiguous. |
| `find_references` | Typed incoming calls and other references for one resolved symbol, including the enclosing caller and resolution confidence. |
| `graph_traverse` | Bounded incoming/outgoing traversal of calls, references, imports, containment and implementation edges. |
| `who_calls` | Every recorded caller of a symbol. Legacy name-based lookup; use `find_references` when same-named methods must stay separate. |
| `semantic_search` | Vector search only. |
| `list_files` | A glob or substring over indexed paths, folded by directory. No pattern lists every file. |
| `file_outline` | Every definition of a file with its start and end lines, or the headings of a markdown file. A few hundred tokens instead of the file. The tests of a `mod tests` or a `Test…` class are on one line: name and start line. |
| `read_span` | An exact line range of an indexed file, a whole definition at the start line, or the source identified by a graph symbol `id`/`ref`. |
| `impact_of_symbol` | The transitive callers of a symbol across all repositories. Legacy `names` walk, or exact `targets`/`symbol_ids` (including compiler keys) to avoid same-name collisions. |
| `impact_of_diff` | The callers and importers touched by a patch or by the uncommitted working tree. |
| `context_for_symbol` | Budgeted bundle for one symbol selector: source span, docs, signature, callers, callees, implementations, imports and related tests with witness sites. Ambiguity returns candidates and no source or relations. |
| `affected_tests` | Ranked tests affected by `targets`/`symbol_ids`, a `diff` or `changed_files` (`repo` required with the latter two), with witness chains, runnable commands, package fallback and explicit ambiguity/coverage/truncation fields. |
| `service_graph` | Cross-service HTTP route/client, RPC, DI, config and SQL `lookup_*` operations, `match_fact`, `match_targets` and bounded `trace` over the live ACL/overlay view. Heuristic-labelled facts; config producer values redacted. |
| `refresh_index` | A delta re-index, embed and reload from inside the session. |
| `recall` | Search of earlier sessions, Claude Code memory notes and stored command output: requests, answers, tool calls, results, build and test logs. A lone hit comes with its exchange. With `brief: true`, it returns session cards instead: about 1,000 tokens per session with the requests, the files changed, the commits and the outcome. `query: ""` gives the latest sessions of this project. |
| `index_stats` | What is indexed, how current it is, and the last week of usage against the built-in tools. |

The server lists 19 tools. Six (`read_span`, `code_grep`, `file_outline`, `code_search`,
`recall`, `list_files`) carry `anthropic/alwaysLoad`; the other 13 stay deferred behind
ToolSearch. `resolve_symbol`, `find_references`, `graph_traverse`, `context_for_symbol`,
`affected_tests` and `service_graph` carry read-only/idempotent annotations and never use
the semantic plane. Over streamable HTTP `POST /mcp`, every tool runs against the
caller's ACL and overlay view, and `refresh_index` is not listed.

The server tells Claude which built-in tool each indexio tool replaces, and which
repositories are indexed. Claude then routes an identifier to lexical search and a
question to hybrid search on its own. It reads a file by outline and span instead of whole.

Results are dense plain text: grouped `repo:path` and `line: snippet` rows, folded file
lists, numbered spans. No scores, ranks or JSON punctuation. This costs 54 % fewer tokens
than compact JSON for the same hits. Set `INDEXIO_MCP_FORMAT=json` for the JSON form.

## Token savings, measured

### Against the built-in tools, on the same tasks

`bench/ab_readme.py` runs the tasks a coding agent does through the built-in tools of
Claude Code and through indexio, on the same repositories. `Grep` prints every match as
`path:line:text`. `Read` prints the whole file, 2,000 lines at most. `Glob` prints one path
per line. Tokens are counted with tiktoken. Three real repositories, 44 in the index, 10
symbols and 3 file types per repository, questions written by a model.

| Task | Built-in | indexio | Change |
|---|---|---|---|
| Find where a symbol is defined (30) | 814 | 1,421 | Worse. `find_symbol` lists every repository. A targeted grep finds one. |
| List the call sites of a symbol (30) | 2,018 | 1,409 | −30 % |
| Read one function, file known, lines unknown (30) | 419,380 | 41,612 | −90 % |
| List the files of one type (9) | 12,216 | 3,887 | −68 % |
| Answer a question about the code (11) | 1,144,842 | 1,883 | −99.8 % |
| All tasks | 1,579,270 | 50,212 | −97 % |

Where the built-in tool is cheaper, the difference is a few hundred tokens. Where it is
expensive, it is expensive by orders of magnitude, because `Read` returns files and `Grep`
returns every match of every word.

### On real traffic

The server logs every call with the bytes it returned. Where the built-in tool has a
mechanical equivalent, the server also logs what that tool would have returned:

| Call | Built-in equivalent |
|---|---|
| `read_span` | `Read` of the whole file, charged once per file version: again after the file changes |
| `find_symbol`, `who_calls`, `code_grep`, lexical `code_search` | `Grep` in the session's repository, first 250 rows |
| `list_files` | `Glob` as absolute paths |
| `file_outline` | None. Counted as cost. |
| hybrid search, `recall`, impact tools | None. Not compared. |

`index_stats` ends with the last seven days across all sessions. `indexio usage` prints
the same per tool and per repository. One day of real coding sessions on the author's
machine: 423 compared calls, 220k tokens served where the built-in tools would have
returned 596k, a reduction of 63 %. `read_span` alone: −71 %.

## Code property graph

The index also stores a typed property graph beside the lexical postings. Definition nodes
carry qualified names, signatures and source ranges; typed edges record calls, references,
imports, containment and inheritance/implementation. Per-document graph records are zstd
compressed in the same immutable shards, so delta indexing, streaming compaction, worktree
overlays and repository ACLs apply to them as they do to search. No database server is involved.

Resolve a name once, then pass its handle to the other graph tools:

```text
resolve_symbol  { symbol: "Client::run", repo: "my-service" }
find_references { id: "s…", scope: "repo" }
graph_traverse  { start: { id: "s…" }, edge_types: ["calls"], direction: "in", depth: 2 }
read_span       { id: "s…" }
```

A symbol ID is stable across body edits and line shifts; a `ref` is the directly readable
`repo:path:start-end` form. Ambiguous selectors return candidates and no references instead
of merging same-named methods. Same-file and import/module/receiver-resolved edges are the
precise default. Heuristic edges are labelled and included only on request. Repository-local
scope is the default, with explicit opt-in for cross-repository traversal. Depth, node, edge
and fan-out budgets are bounded and reported through `truncated`/pagination fields.

Older shards remain readable. Files without graph facts use the legacy symbol/call path where
possible and mark the answer with fallback/coverage metadata rather than claiming there are
no references. Run a full unscoped `refresh_index` after upgrading from a pre-graph index to
backfill unchanged code files (extraction generation 2 backfill; a scoped refresh of one repo
does not advance the recorded generation for other files).

### Exact compiler selectors

After importing a compiler index (below), shards carry compact `CompilerDoc`
`node_keys`/`ref_keys` postings. These selectors accept `compiler` (exact compiler symbol
key, such as a canonical SCIP moniker or LSIF moniker key) or its alias `external_symbol`:

- Top-level fields: `resolve_symbol`, `find_references`, `context_for_symbol`.
- Selector-object fields: `graph_traverse` `start`/`starts`, `impact_of_symbol` `targets`,
  `affected_tests` `targets` (each also takes `id`, `ref` or `symbol` strings).

Selector priority is `id` > `compiler` > `ref` > `symbol`. `id` combines with no other primary
selector; `compiler`/`external_symbol` cannot combine with `ref` or `symbol`, and passing both
`compiler` and `external_symbol` requires identical values. Narrow with `repo`, `path`,
`line` and `kind`. `read_span` accepts `id` or `ref` only — resolve a compiler key first.

Compiler-key lookup is exact in the postings, never a name search. Compiler refs and edges
carry `resolved_by: "compiler"` and `confidence: 1.0`. An unknown, external-only or unimported
key returns unresolved with empty results and `fallback_used: false` in JSON (`format: "json"`
over MCP); in default text format that is a one-line `no symbol matches selector` (or
`target symbol not found` on `find_references`). `indexio tool` always renders text. External
compiler refs only resolve or traverse to imported, ACL-visible target definitions within
`scope`. On an index never imported with `import-compiler`, compiler selectors likewise return
unresolved rather than falling back to names.

### Graph-aware search: `code_search` `mode=graph`

`code_search` with `mode: "graph"` is an opt-in graph-aware hybrid search. It is an MCP tool
mode only: `indexio search --mode` and HTTP `/search` still accept lexical/semantic/hybrid.
From a shell, call it with `indexio tool code_search '{"query":"RateLimiter","mode":"graph"}'`.

It fuses lexical, chunk-BM25 and semantic seed legs (`fusion: "rrf"` default, or `"combmnz"`;
absent sidecars simply drop out of the fusion), then expands bounded multi-hop graph
neighbors across five channels: non-test callers, test callers, callees, imports and
implementations. MCP parameters:

| Parameter | Default | Effect |
|---|---|---|
| `depth` | 1 | Graph expansion hops (`>= 0`); `0` runs seed fusion only. |
| `fanout` | 8 | Max kept graph neighbors per frontier symbol per channel (`>= 1`). |
| `graph_weight` | 0.75 | Graph score weight relative to normalized seed score (finite, `>= 0`). |
| `scope` | `start_repos` | Neighbor scope: `start_repos` (repos that produced fused seeds), `current` (session repo) or `all` (all ACL-visible repos). |

Heuristic expansion is off and not exposed as an option on this mode: MCP passes
`include_heuristic: false` and `min_confidence: 0.80`, excluding `heuristic` and `legacy`
edges. Exact identifier queries resolve through `graph_resolve` and pin exact identifier
hits at the top in fixed order, surviving seed-pool caps and high `graph_weight`/`depth`.
Ambiguous resolutions return `ambiguous_candidates` and never become exact symbol seeds or
graph expansion origins (ordinary lexical file seeds can still rank). Results report
coverage, truncation flags and per-hit graph provenance (relation, hop chain, witness
location, resolution method and confidence). `rerank: true` is rejected with an invalid
parameter error because reranking would reorder pinned exact hits; omit `rerank` or use
`mode: "hybrid"`. `mode=graph` uses the semantic plane for seed legs; keep `INDEXIO_HNSW_THRESHOLD`
and segment caveats in mind at large vector sizes.

## Compiler indexes (SCIP and LSIF)

`indexio import-compiler` imports a real SCIP protobuf index (`index.scip`) or LSIF NDJSON
dump into one already-registered repository. It writes compiler symbol monikers and
verified definitions/references into compact shard postings and graph edges alongside the
existing tree-sitter index, so overloads and cross-package references can be addressed by
compiler identity. indexio does not run SCIP/LSIF indexers itself and `add`/`sync`/watch do
not auto-import their output: build the compiler index with your language toolchain first,
then import it. The workspace crates involved are `indexio-scip` (readers/normalization) and
`indexio-compiler-ingest` (planner, `CompilerStore`, import).

### Command syntax and formats

```bash
indexio import-compiler --repo my-service --file /path/to/index.scip
indexio import-scip --repo my-service --file /path/to/index.scip --format scip --json
indexio import-lsif --repo my-service --file /path/to/dump.lsif --format lsif
indexio import-compiler --repo my-service --file /path/to/index.scip --data-dir /srv/indexio
```

`import-scip` and `import-lsif` are visible aliases of `import-compiler`: they accept the
exact same flags and still default to `--format auto` (bytes decide format, not the alias).
`--format` accepts `auto` (default), `scip` or `lsif`. SCIP is parsed as streamed protobuf
messages; LSIF is parsed line-by-line as NDJSON vertices/edges. Default reader limits include
a 256 MiB total input cap and an 8 MiB per-LSIF-line cap, plus document/occurrence/string
budgets; breaches and malformed records are reported as diagnostics, with global input
overflow aborting the load.

Options: `--store-root DIR` (default `<data-dir>/compiler-store`), `--lock-wait-ms N`
(default 5000 ms to acquire the per-repo `RepoLock`), `--force` (rewrite shard docs even when
identical to live docs), `--raw-compiler-slots` (store raw bincode `CompilerDoc` slots instead
of zstd-compressed ones) and `--json` (JSON report). `--repo` must already exist in
`<data-dir>/repos/<repo>.json` (`indexio add` or `indexio index` first); repo names must be
path/lock-safe and planned paths canonical, non-secret repo-relative paths.

### `DropUnverified` and exact compact keys

Planning prefers repository source bytes at the registered repo path on disk, falling back
to SCIP/LSIF embedded document text when a repo file is unavailable. Every compiler position
is checked against the chosen text. The CLI always sets
`StalePositionPolicy::DropUnverified`: positions that fail hash/token/range verification on
current source are omitted from graph and legacy facts, never token-reanchored or guessed.

Compact `CompilerDoc` keys follow `CompactKeyPolicy::default()`: only verified
`CompilerExact` positions with real compiler identities get non-empty `node_keys`/`ref_keys`
entries. Token-reanchored positions (even if enabled by a library caller) and `LsifRangeSpan`
positional fallback keys emit `""` (unindexed in `COMPILER_SYMBOL` postings). Consequence:
moniker-less LSIF ranges keyed only by document span, and stale positions dropped on changed
source, cannot be found by `compiler`/`external_symbol` — select them by `symbol` or `id`/`ref`.

Changed-source limitation: if files in the checkout moved since the SCIP/LSIF index was
built, source hashes differ from compiler embedded hashes. The importer writes the chosen
(current repo or fallback embedded) source bytes into its delta shard, drops compiler
positions that do not verify on those bytes, and emits mismatch/stale-dropped warning
diagnostics. Generate and import the compiler index against the same checkout state for full
precision; re-run the compiler indexer and re-import when it moves. When embedded text is
used for a file missing on disk, imported content is that embedded text even if worktree/HEAD
moved later. `RepoState` (`last_commit`, `worktree`, `indexed_at`) is never changed, so normal
git/worktree delta sync continues from its previous baseline; run a working-tree `reindex` or
`refresh_index` afterwards if you want tree-sitter extraction realigned with disk.

### Atomic durability, no-op and exit codes

The whole import holds one per-repo `RepoLock` across three phases:

1. Write at most one new delta `.cidx` shard via temp file + atomic rename. Each rewritten doc
   preserves the superseded live doc's `service_json` bytes. Unrelated paths and other repos
   are neither written nor tombstoned; paths absent from the plan keep their live docs and
   store manifest entries.
2. Tombstone superseded old docs by exact old shard file path (not shard-set index).
   `ShardSet` also shadows older same-`(repo, path)` docs newest-wins, so a partial tombstone
   failure does not show duplicate live docs.
3. Publish `CompilerStore` manifests: content-addressed artifacts first, repo manifest last
   via atomic temp+rename. A failed publish leaves the prior manifest file untouched.

The commit is atomic at shard granularity (each file appears by atomic rename), not one
all-or-nothing transaction across shard, tombstones and store: phases 2 or 3 can fail after
phase 1 committed. No rollback is attempted after partial failure.

A repeat import where every planned doc's live `blob`, compact `CompilerDoc`, `FileGraph` and
`has_graph` already match is a shard no-op: `docs_written: 0`, `tombstones_written: 0`,
`shard_path: null`, `docs_unchanged` counted, and store manifest entries still upserted
(reusing payloads). `--force` disables the skip. On a no-op, `shard_committed` and
`tombstones_committed` still report `true` in the summary to mean "nothing left to commit".

| Exit code | `durability` | Meaning |
|---|---|---|
| `0` | `committed` | Shard (if any), tombstones and store manifest committed; `fully_committed: true`. |
| `1` | `aborted_before_shard` | Nothing durable changed: input open/too-large/load error, unregistered or invalid repo, lock timeout, or shard write failure. |
| `2` | `shard_committed_tombstones_incomplete` | New shard is durable (and shadows old same-path docs), tombstones incomplete, store manifest not published. |
| `2` | `shard_committed_store_not_published` | New shard and tombstones are durable and queryable; store manifest left at its prior state. |

Exit-`2` reports are still emitted on stdout and never roll back the committed shard; stderr
carries the error and a `retry_hint` command that re-runs the same import to converge store and
tombstone state. One diagnostic subtlety: exit `0` means the import transaction committed, not
that every LSIF line parsed. Recoverable record/line errors can produce exit `0` with fewer
docs (even `docs_written: 0`) and warning/error entries in `diagnostics` — check
`docs_written`, `docs_planned` and `diagnostics_total` in automation. Output diagnostics are
capped at 50 entries with messages truncated to 300 chars; `diagnostics_total` has the real
count. `--json` emits `ok`, `fully_committed`, `exit_code`, `durability`, doc/tombstone/store
counts, `shard_committed`/`tombstones_committed`/`store_published` flags, `error_kind`,
`error`, `retry_hint` and the bounded diagnostics. Non-JSON output prints the same key fields.

### `CompilerStore` layout and role

```text
<store-root>/   (--store-root, default <data-dir>/compiler-store)
  manifests/<blake3(repo) hex>.manifest
      bounded raw bincode ManifestFile: BTreeMap<repo-relative path, ManifestEntry>
  artifacts/<facts_hex[0..2]>/<facts_hex>-<blob_hex>.cza
      zstd-compressed bounded bincode ArtifactEnvelope:
      ExtractedArtifact + compact CompilerDoc + FactsDigestContext + blob/facts digest
```

Manifest filenames hash the repo name so repo names never appear in paths; `BTreeMap` order
makes identical manifests byte-identical. Artifacts are content-and-context addressed by the
source blob hash and a facts digest covering planner generation, schema versions, compact
key/position policy, symbol package origins and relationships. `lookup` verifies blob,
payload and facts digests before returning a `VerifiedArtifact`. Publishing writes payloads
first and swaps the manifest last; readers never take the write lock and old unreferenced
payload files are left on disk so concurrent readers holding an older manifest never lose
their backing files.

`CompilerStore` is a verified artifact cache and manifest store for library callers. Engine,
MCP and HTTP queries read shard sections directly and never open `compiler-store`; normal
`sync`/`embed` do not consult it to apply compiler facts either. That is why a
`shard_committed_store_not_published` exit-`2` import is already visible to queries while
store lookups still see the prior manifest.

## Service graph

`indexio-service-graph` extracts cross-service facts at ingest write time into each doc's
`service_json` slot (`SERVICE_DOC`, shard section kind 24): HTTP routes and clients
(Express, Nest, axum, actix, Rocket, Flask, FastAPI, Spring/Feign and similar), RPC and
protobuf/gRPC services, dependency-injection providers/consumers, config keys and SQL
readers/writers. Extraction is best-effort and per-file bounded; non-UTF-8, empty-fact or
invalid docs simply omit the slot and never fail source indexing.

`INDEXIO_SERVICE_GRAPH` defaults to on. Set `0`, `false`, `off` or `no` (case-insensitive) to
disable new extraction; unset, empty or unrecognized values stay on. The switch only affects
docs written after it changes: readers always serve stored slots, `import-compiler` preserves
superseded docs' slots, and toggling it does not re-extract unchanged generation-2 files that
delta indexing skips. Populate missing slots on an older repo by indexing that repo fresh
(fresh data directory, or remove and re-add the source) or after real content changes.

### `service_graph` tool operations

`service_graph` requires one `op` and returns either dense text rows or a JSON envelope
(`format: "json"`, or `INDEXIO_MCP_FORMAT=json`):

| `op` | Main arguments | Result |
|---|---|---|
| `lookup_routes` | `method`, `path`, `path_contains`, `host`, `direction`, `repo`, `file_prefix`, `limit`, `cursor` (or nested `query`) | HTTP route/client facts (`limit` default 50, bounded page). |
| `lookup_rpc` | `service`, `method`, `protocol` (`grpc`, `protobuf`, `trpc`, `unknown`), `direction`, `repo`, `file_prefix` | RPC facts. |
| `lookup_di` | `key`, `implementation`, `qualifier`, `direction` | DI provider/consumer facts. |
| `lookup_config` | `key`, `env_key`, `direction` | Config key facts (values redacted). |
| `lookup_sql` | `operation`, `table`, `direction` | SQL read/write/schema facts. |
| `match_fact` | `fact_id` | Structural match result for one known fact. |
| `match_targets` | `target: {kind: "http"\|"rpc"\|"dependency_injection"\|"config"\|"sql", ...}` (or `kind` + fields) | Match candidates for a target shape. |
| `trace` | `fact_ids`, `max_depth` (4), `max_nodes` (100), `max_edges` (200), `max_neighbors_per_node` (64), `include_same_file` (false) | Bounded cross-service trace with edge kinds, reasons and truncation reasons. |

Filters can be passed top-level as above or nested under `query`. When `query` is present it
is used alone — top-level filter fields are not merged into it. For `trace`, `fact_ids` and
budget fields are read from `query` when given, else top-level (budget fields may also sit
in `query.options` or top-level `options`); `fact_ids` must be non-empty. Lookup `cursor`
values come from `next_cursor` and are bound to view generation and filters, so a cursor
from another view or filter set is rejected rather than mis-paged. Trace edges carry kinds
(`http_client_to_server`, `rpc_client_to_service`, `rpc_server_to_definition`,
`di_consumer_to_provider`, `config_consumer_to_producer`, `sql_reader_to_writer`, and opt-in
`same_file_cooccurrence`), `precision` and `reasons`. `include_same_file: true` adds
co-occurrence links that are explicitly non-causal and always heuristic. Every result is
bounded by `QueryBounds` (effective default trace caps are slightly tighter than the
absolute hard caps; lookup `limit` defaults to 50 and is clamped to 200 despite the schema's
`maximum: 500`).

### Redaction, heuristic labels and live view bounds

- **Heuristic by construction.** Textual extraction always sets fact `meta.precision` to
  `"heuristic"` (`Precise` is reserved for compiler/AST/LSP integrations and never emitted
  here), with `confidence`, `evidence` and `framework` fields. Cross-service matches and trace
  edges are also labelled heuristic; the envelope `meta` always reports `precision:
  "heuristic"` and `heuristic: true`. Do not read a `service_graph` match as compiler-grade
  call resolution. Match status is `unique`, `ambiguous` or `unmatched`; ambiguous matches
  return candidates with scores and reasons and never pick a winner.
- **Redaction.** Config producer `value` fields (which can hold secrets or credentials) are set
  to `None` before a `FileServiceDoc` is serialized into a shard and stripped again when the
  live view loads (`ServiceLoadOptions::redact_config_values` defaults to `true`). Config
  keys, `env_key`, direction and source locations remain. Route paths, host names and DI
  identifiers are structural metadata and are returned as indexed.
- **Live ACL/overlay view and bounded load.** `service_graph` reads only the caller's live
  `Engine` view: session repo plus overlays locally, or token ACL plus caller worktree overlay
  on HTTP `/mcp`. It is read-only, non-semantic and deferred behind ToolSearch (not
  `alwaysLoad`). Cached per-file entries are scoped by an ACL/visibility scope and dropped
  when ACL generation changes. Default load budgets are 500,000 visible files, 500,000 total
  facts and 512 MiB of service doc bytes; corrupt JSON, bad checksums, version mismatches,
  location/content/length mismatches and budget overflows are quarantined into bounded
  `issues` (default 100 details) with `issues_truncated` and load counters
  (`loaded_service_docs`, `missing_service_docs`, `rejected_service_docs`, `fact_count`,
  `graph_reused`) plus `view` generation in `meta`. Missing slots on un-reindexed files show
  up in `missing_service_docs`, not as an error.

## Impact analysis

```bash
indexio impact --symbol RateLimiter::acquire --depth 2     # transitive callers, all repositories
indexio impact --diff my-service                           # uncommitted working-tree changes
indexio impact --diff-file pr.patch --repo my-service      # a patch
indexio impact --file my-service:src/auth/token.rs         # every definition in a file, plus importers
indexio outline my-service:src/auth/token.rs               # definitions with line ranges
indexio span my-service:src/auth/token.rs 120:160          # exact lines
```

The walk is a breadth-first search over the reverse call graph that the index holds. It
costs nothing at index time and answers in milliseconds. A patch is mapped to definitions
with a tree-sitter pass over the changed files only. Changed files are excluded from the
result. Their importers are found with a language-aware import query.

The legacy `names` walk is name-based. `Foo::new` and `Bar::new` share the node `new`. Each
site carries its `caller`, `path` and `symbol`, so an agent can filter. For a precise walk,
pass a resolved graph ID/reference target instead. Fan-out caps keep hub names bounded;
`truncated: true` tells you when a cap fired.

The HTTP API has the same surface: `GET /impact/symbol`, `POST /impact/diff`,
`GET /outline`, `GET /span`. All of them apply the ACL.

## Use indexio from other tools

Any agent framework can use the HTTP API.

```bash
curl 'http://127.0.0.1:7717/search?q=auth%20token%20refresh&mode=hybrid&limit=10'
curl 'http://127.0.0.1:7717/symbol/RateLimiter'
curl 'http://127.0.0.1:7717/calls/RateLimiter::acquire'
```

A response is a JSON list of hits: repository, path, line, column, snippet, score.

## Command reference

Each command accepts `--data-dir DIR`. The default is `$INDEXIO_DATA_DIR`, then `~/.indexio`.

### Index code

```bash
indexio add ~/code                          # every git repository under a folder
indexio add ~/notes                         # a folder without git: indexed as-is
indexio add github:my-org                   # a GitHub organization
indexio add github:my-org/payments          # one repository
indexio add azdo:my-org/Platform            # an Azure DevOps project
indexio add https://gitlab.example.com/g/r.git
indexio add github:my-org --limit 20 --no-embed     # trial run: 20 repositories, lexical only
indexio add github:my-org --dest /srv/clones        # where remote clones go
indexio index ~/code/one-repo --name one            # one repository, no source bookkeeping
indexio sources                             # sources and registered repositories
indexio remove github:my-org                # forget a source
```

### Keep it current

```bash
indexio sync                                # pull, discover, delta re-index, embed. Run from cron.
indexio sync --no-embed                     # lexical plane only
indexio reindex --repo payments             # one repository, from HEAD
indexio reindex --repo payments --worktree  # from the working tree, uncommitted edits included
indexio reindex --all
```

### Search

```bash
indexio search parse_config                                  # exact identifier
indexio search 'parse_config repo:payments lang:rust'        # filters: repo: lang: path: case:
indexio search '"token refresh"'                             # phrase
indexio search '/fn (parse|load)_config\(/'                  # regex
indexio search 'how is backpressure applied' --mode hybrid   # question
indexio search 'retry with exponential backoff' --mode semantic --limit 10
indexio search 'rate limiter' --mode hybrid --fusion combmnz # alternative fusion
indexio search 'rate limiter' --mode hybrid --rerank         # needs INDEXIO_RERANK_BASE
indexio search parse_config --json
indexio tool code_search '{"query":"RateLimiter","mode":"graph","depth":1}'  # MCP-only graph mode
```

`indexio search --mode` and HTTP `/search` accept `lexical`, `semantic` and `hybrid` only;
`mode=graph` lives on the `code_search` MCP tool (also via `indexio tool` or `POST /mcp`).

### Import compiler indexes

```bash
indexio import-compiler --repo payments --file /path/to/index.scip
indexio import-scip --repo payments --file /path/to/index.scip --format scip --json
indexio import-lsif --repo payments --file /path/to/dump.lsif --format lsif
# flags, DropUnverified exactness, exit 0/1/2 and CompilerStore layout: "Compiler indexes (SCIP and LSIF)"
```

### Symbols and blast radius

```bash
indexio symbol parse_config                 # definitions
indexio calls parse_config                  # call sites
indexio impact --symbol parse_config        # transitive callers and importers, 2 hops
indexio impact --symbol parse_config --depth 3 --max-sites 1000
indexio impact --diff payments              # the uncommitted working tree
indexio impact --diff payments --base origin/main
git diff main | indexio impact --diff-file - --repo payments
indexio impact --file payments:src/config.rs
indexio impact --symbol parse_config --json
```

### Read from the index

```bash
indexio outline payments:src/config.rs      # definitions with start and end lines
indexio span payments:src/config.rs 120     # the definition at line 120
indexio span payments:src/config.rs 120:160 # a range, 400 lines at most
```

### Embeddings

```bash
indexio embed                               # embed every repository, incrementally
indexio embed --repo payments
indexio embed --all --rebuild-model         # retrain the built-in model from scratch
indexio embed --max-chars 800               # smaller chunks
indexio embcas-stats                        # embedding cache statistics
indexio embcas-stats --coverage             # per repository: indexed files without vectors
```

### Serve

```bash
indexio mcp                                 # MCP over stdio
indexio mcp --repo payments                 # pin the session's repository
indexio serve                               # HTTP on 127.0.0.1:7717
indexio serve --port 8080 --auth-token $(openssl rand -hex 32)
indexio serve --bind 0.0.0.0 --auth-token "$TOKEN"          # beyond localhost: a token is mandatory
indexio serve --acl-file acl.json
indexio serve --oidc-issuer https://idp.example.com --oidc-audience indexio-api --acl-file users.json
# team worktree overlays: POST /team/worktree (see "Team indexing" above)
```

### Agent setup

```bash
indexio setup claude
indexio setup claude --claude-md ~/.claude/CLAUDE.md
indexio setup claude --team-sync            # also install the team worktree-sync hook
indexio hook install
indexio hook install --print-only
indexio sessions                            # import Claude Code transcripts for recall
indexio sessions --project C--Users-me-code-payments
```

### Run commands without filling the context

```bash
indexio run -- python scripts/probe.py --fast    # short output printed as is; long output stored + digested
indexio run -- npm test                          # the Bash hook does this rewrite for you
indexio run --cwd ~/code/payments -- pytest -q
```

A stored log is `runs:<repo>/<stamp>-<command>.log`: `read_span` it for the lines the
digest left out, `recall` finds it later. Logs roll off after `INDEXIO_RETAIN_DAYS`.

### Measure and maintain

```bash
indexio stats                               # repositories, files, shards, index size
indexio usage                               # last 7 days of MCP calls, against the built-in tools
indexio usage --days 1 --json
indexio compact                             # merge shards
indexio compact --vectors                   # also merge vector segments
indexio cas-stats
```

## Environment variables

| Variable | Effect |
|---|---|
| `INDEXIO_DATA_DIR` | Data directory. Default `~/.indexio`. |
| `INDEXIO_REPO` | The repository an MCP session works in. Default: the one that contains the working directory. |
| `INDEXIO_BIND` | Bind address of `serve`. Not loopback needs a token or an ACL. |
| `INDEXIO_AUTH_TOKEN` | Bearer token of `serve`. |
| `INDEXIO_TEAM_TTL_DAYS` | Days a team worktree overlay is kept without an update. Default 7. |
| `INDEXIO_CONTENT_CACHE_MB` | Decompressed-content cache of `serve`, shared by all users. Default 1024. |
| `INDEXIO_URL`, `INDEXIO_TOKEN`, `INDEXIO_USER` | The team-sync hook's server, bearer token, and user to act as (only with a shared token). |
| `INDEXIO_EMBED_BASE`, `INDEXIO_EMBED_MODEL`, `INDEXIO_EMBED_DIM`, `INDEXIO_EMBED_KEY` | An OpenAI-compatible embeddings endpoint. |
| `INDEXIO_RERANK_BASE`, `INDEXIO_RERANK_MODEL`, `INDEXIO_RERANK_KEY` | A reranker endpoint. |
| `GITHUB_TOKEN` or `GH_TOKEN`, `AZDO_TOKEN` | Credentials for remote sources. Never written to disk. |
| `INDEXIO_MCP_FORMAT` | `text` (default) or `json` tool results. |
| `INDEXIO_FUSE_WEIGHTS` | Hybrid leg weights `lex,bm25,sem`. Default `0.5,1.0,0.3`. |
| `INDEXIO_EXPAND` | Enable thesaurus query expansion. Off by default; it measured worse. |
| `INDEXIO_RETAIN_DAYS` | Days that run logs and rendered session transcripts are kept. Default 30, 0 keeps everything. |
| `INDEXIO_NO_USAGE` | Do not write the usage log. For benchmarks. |
| `INDEXIO_NO_AUTO_ADD` | A session does not add its unregistered checkout to the index. |
| `INDEXIO_INGEST_THREADS` | Ingest read/extract pool threads. Unset or `0`/invalid = auto (power-of-two tiers up to 32, sized by CPUs, item count and ~32 KiB input bytes per thread). Positive integer override clamped to 1..=256 and item count. |
| `INDEXIO_SHARD_SPILL_BYTES` | `ShardWriter` buffered-payload byte budget before spilling a batch to scratch files. Default 32 MiB (values `> 0`). |
| `INDEXIO_SHARD_SPILL_THREADS` | Dedicated scoped threads used to build segment shards at writer `finish` (outside the global rayon pool). Default `min(4, logical CPUs)` (minimum 1). |
| `INDEXIO_SERVICE_GRAPH` | Write-time service-fact (`SERVICE_DOC`) extraction. Default on; `0`/`false`/`off`/`no` (case-insensitive) disable. Readers still serve stored slots. |
| `INDEXIO_CASEFOLD_INDEX` | Opt-in case-insensitive n-gram plane (shard sections 19/20). Default **off**; `1`/`true`/`on`/`yes` (case-insensitive) enables it in new shards. Mixed or off shards fall back to the legacy case-variant search with identical verified results. |
| `INDEXIO_GRAPH_CHUNKS` | Opt-in embed chunking from stored `FileGraph` spans without re-parsing tree-sitter. Default **off**; exact `1` enables it. Docs without a usable stored graph span use the legacy chunker. |
| `INDEXIO_MCP_WORKERS` | Stdio MCP request worker count and max concurrent read calls. Default: logical CPUs clamped to 2..=8; override clamped to 1..=64 (`1` = serial). `refresh_index` still runs exclusively. |
| `INDEXIO_MCP_THREADS` | Rayon and model worker pool cap for `indexio mcp` (default `min(16, CPUs)`; `0` = uncapped, `RAYON_NUM_THREADS` respected if set). Distinct from `INDEXIO_MCP_WORKERS`. |
| `INDEXIO_HNSW_THRESHOLD` | Per-segment row count at or above which vector segment writes build an HNSW `.cihnsw` sidecar (`n_rows >= threshold`). Default 1,000,000. |
| `INDEXIO_RAW` | Run a hooked Bash command as typed. |
| `INDEXIO_HOOK_DEBUG` | The Bash hook explains its decision on stderr. |

## Deploy with Docker

The release workflow publishes `ghcr.io/ioserviceslabs/indexio` for `linux/amd64` and
`linux/arm64`. The image runs as an unprivileged user. The data directory is `/data`.
`git` and CA certificates are included.

**If you are indexing your own machine for your own agent, install the binary instead.**
The container is for a shared index that several people or machines query over HTTP. On
your own laptop it costs you the Bash hooks, the instant working-tree refresh and a layer
of path translation, and buys nothing. Use [Install](#install) above. The rest of this
section is for the shared case, and for trying indexio without installing anything.

Index a folder on this machine and search it, with nothing installed but Docker:

```bash
docker run --rm -v indexio-data:/data -v ~/code:/repos:ro ghcr.io/ioserviceslabs/indexio add /repos
docker run --rm -v indexio-data:/data ghcr.io/ioserviceslabs/indexio search parse_config
docker run --rm -v indexio-data:/data ghcr.io/ioserviceslabs/indexio stats
```

Serve the HTTP API:

```bash
docker run -d --name indexio -p 127.0.0.1:7717:7717 -v indexio-data:/data   -e INDEXIO_AUTH_TOKEN="$(openssl rand -hex 32)" ghcr.io/ioserviceslabs/indexio
curl -H "Authorization: Bearer $TOKEN" 'http://127.0.0.1:7717/search?q=parse_config'
```

Give the container to an agent as an MCP server (stdio through `docker run -i`):

```bash
claude mcp add indexio -- docker run -i --rm -v indexio-data:/data -v ~/code:/repos:ro ghcr.io/ioserviceslabs/indexio mcp
```

### How the container indexes code on your machine

The container has no access to your disk beyond what you bind-mount into it. Two mounts
do the work, and they are not symmetric:

| Mount | Purpose | Access needed |
|---|---|---|
| `-v ~/code:/repos:ro` | The code to index. Mount anything: one repository, a checkout root, several `-v` flags. | Read-only is enough. Indexing never writes to your source. |
| `-v indexio-data:/data` | The index itself. | Writable. This is a Docker volume, not a folder on your host. |

`indexio add /repos` walks the mount, registers every git repository under it at any
depth, and indexes each one. A folder with no git repository in it is indexed as a plain
tree. Each repository is recorded in `/data/repos/<name>.json` with the path **as the
container sees it** — `/repos/my-service`, never `C:\Users\you\code\my-service`. Results
are repository-relative (`my-service:src/main.rs`), so searching is unaffected, but the
host path is nowhere in the index.

Three consequences worth knowing before you build a large index:

- **A container index and a host index are not interchangeable.** If you point the host
  binary at a data directory built in a container, the recorded `/repos/...` paths do not
  exist on the host, so re-indexing and `read_span` on unindexed content fail. Pick one
  and stay with it, or keep two data directories.
- **Freshness comes from the sync loop, not from a file watcher.** `indexio sync` on a
  local folder re-discovers the repositories under the root and delta re-indexes whatever
  is on disk right now. It does not clone, pull, or write to your source — only the remote
  source kinds (`github:`, `azdo:`, a git URL) fetch anything. The `sync` service in
  `docker-compose.yml` runs that every 15 minutes.
- **The auto-refresh does not survive the mount.** `indexio mcp` normally watches the
  current repository and re-indexes the working tree in about 25 ms after an edit.
  Filesystem events do not cross a Docker Desktop bind mount from a Windows or macOS host
  reliably, so in a container treat the index as fresh to the last `sync` or
  `refresh_index` call, not to the last keystroke. This is the main reason to run the host
  binary next to an agent that is editing code.

The Bash hooks (`indexio hook install`) also need the host binary: they rewrite commands
in your shell, which a container cannot see.

On Windows, generate the serve token in PowerShell rather than with the bash line above:

```powershell
$bytes = New-Object byte[] 32
[System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
$env:INDEXIO_AUTH_TOKEN = [System.BitConverter]::ToString($bytes).Replace('-','').ToLower()
```

The image sets `INDEXIO_BIND=0.0.0.0`, so `serve` refuses to start without
`INDEXIO_AUTH_TOKEN` or `--acl-file`: an index of all your source is not something to
publish unauthenticated. Do not "fix" that by setting `INDEXIO_BIND=127.0.0.1` in the
container — the service then binds the container's own loopback and published ports
cannot reach it. Keep the bind at `0.0.0.0`, set a token, and publish to
`127.0.0.1:7717:7717` so only your machine can connect.

### Continuously index one folder

Say the code lives in `C:\codebuilds` and you want it re-indexed on a timer, with an
agent querying it over MCP. You need no auth token for this: the token guards `serve`,
the HTTP API, and this setup does not run it.

Register the folder and build the index once. `add` records `/repos` as a persistent
source, which is what later syncs re-read:

```powershell
docker run --rm -v indexio-data:/data -v C:/codebuilds:/repos:ro `
  ghcr.io/ioserviceslabs/indexio add /repos
```

Then leave a container running that re-syncs on a loop. The image's entrypoint is the
binary, so override it to get a shell:

```powershell
docker run -d --name indexio-sync --restart unless-stopped `
  -v indexio-data:/data -v C:/codebuilds:/repos:ro `
  --entrypoint /bin/sh ghcr.io/ioserviceslabs/indexio `
  -c "while true; do indexio sync || true; sleep 900; done"
```

Point your agent at the same volume. The MCP server is stdio, so it needs no port and no
token:

```powershell
claude mcp add indexio -- docker run -i --rm -v indexio-data:/data -v C:/codebuilds:/repos:ro ghcr.io/ioserviceslabs/indexio mcp
```

Check it with `docker run --rm -v indexio-data:/data ghcr.io/ioserviceslabs/indexio stats`,
which should list every repository found under `C:\codebuilds`.

Use forward slashes in the mount (`C:/codebuilds`), and make sure the drive is shared in
Docker Desktop's file-sharing settings. Lower the `sleep` if 15 minutes is too coarse —
but an edit is visible only after the next sync, so if you want the index to track your
edits as you make them, run the host binary instead.

To use `docker-compose.yml` for the same thing, set the folder and start only the sync
service:

```powershell
$env:INDEXIO_REPOS = "C:/codebuilds"
docker compose up -d sync
docker compose exec sync indexio add /repos
```

Compose interpolates the whole file before it selects a service, so
`INDEXIO_AUTH_TOKEN` must still be set for the file to parse even when you are not
starting the `indexio` service. Set it as above, or use the plain `docker run` form.

`docker-compose.yml` runs two services on one volume:

- `indexio`: the HTTP API, published on localhost only.
- `sync`: `indexio sync` every 15 minutes. `GITHUB_TOKEN` and `AZDO_TOKEN` pass through.

1. Put the folders to index under `./repos`.
2. Start the services: `INDEXIO_AUTH_TOKEN=$(openssl rand -hex 32) docker compose up -d`
3. Index the folders one time: `docker compose exec sync indexio add /repos`

The container binds `0.0.0.0`. The binary refuses to start without `INDEXIO_AUTH_TOKEN` or
an ACL file. `docker build -t indexio .` builds the same image from source.

## Architecture

```
sources: git repos · plain folders · session worktree (RepoWatch) · SCIP/LSIF files
   │
   ▼
 ingest: indexio-ingest (git/content delta, RepoLock, adaptive pools, service facts)
         indexio-compiler-ingest (explicit import-compiler only, via indexio-scip)
   │
   ▼  one data directory of immutable files (copyable; no database server)
 ┌────────────────────┬──────────────────────────────┬───────────────────────────┐
 │ Lexical plane      │ Graph / compiler / service   │ Semantic plane            │
 │ trigram FST+post   │ graph nodes/refs/imports/IDs │ chunks (tree-sitter or    │
 │ optional casefold  │ CompilerDoc exact key slots  │ stored graph spans)       │
 │ symbols + calls    │ SERVICE_DOC slots (optional) │ embedder (rindex or HTTP) │
 │ (6 tree-sitter     │ all in .cidx sections, zstd  │ → CAS → int8/BQ prescan   │
 │ langs, AST dropped)│ tombstones + newest-wins     │ + optional per-seg HNSW   │
 └────────────────────┴──────────────┬───────────────┴────────────┬──────────────┘
                       │              │                            │
        indexio-query (planner, verify, ranking, RRF, graph resolve/traverse, impact)
        indexio-graph-retrieval (mode=graph) · indexio-agent (context/tests)
        indexio-service-graph (lookup/match/trace on live ACL/overlay Engine view)
                                   │
     CLI · HTTP (axum, incl. streamable POST /mcp) · MCP stdio (bounded workers + RW gate)
```

Five design decisions:

1. **A trigram index, not a resident AST.** indexio parses the AST, takes symbols, call
   edges, typed graph facts and chunk boundaries from it, and discards the AST. Graph
   documents and reverse postings persist compressed in the same shards; tree-sitter is
   only re-run for changed content or older extraction generations. Optional
   `INDEXIO_GRAPH_CHUNKS` reuses stored graph spans for embed chunking.
2. **A global content-addressed store.** Extracted artifacts and embeddings are keyed by
   content hash across the organization; compiler artifacts add a context/facts digest so
   schema, position policy and package/relationship changes never collide. A fork or
   duplicated file is indexed and embedded one time.
3. **Immutable mmap'd shards with tombstones and spill-bounded writers.** Builds and compiler
   imports write new `.cidx` shards by atomic rename; deletions are bitmap tombstones and
   `ShardSet` shadows superseded `(repo, path)` docs newest-wins. `ShardWriter` spills
   buffered batches to scratch files instead of holding a whole repo in RAM, and
   `indexio compact` streams merges in the background. Readers never block writers.
4. **Git-native delta indexing plus in-process MCP watch.** `sync`/`reindex` walk HEAD or
   worktree diffs by commit or content hash; unchanged generation-current files cost a
   stat/lookup. Inside `indexio mcp`, `RepoWatch` (`notify` filesystem events on the session
   repo) dirties changed paths for a pre-call working-tree delta, with background embeds
   and a 10-minute sync of other repos. Compiler imports hold the same per-repo `RepoLock`
   but deliberately leave `RepoState` and HEAD/worktree untouched.
5. **An independent semantic plane.** Vector and BM25 segments derive from stored chunks
   and are rebuilt per model namespace without touching lexical/graph shards. Below
   `INDEXIO_HNSW_THRESHOLD` (per segment) they use a parallel binary-code prescan with int8
   or exact rescore; at or above it a per-segment `.cihnsw` sidecar is optional and rebuildable.

Bounded concurrency and views: stdio MCP runs a fixed worker pool (`INDEXIO_MCP_WORKERS`,
1..=64) behind a writer-preferring gate — reads overlap up to the worker cap, `refresh_index`
runs exclusively, and JSON-RPC batches fan out on at most one batch's bounded helper set.
Ingest read/extract runs on small cached rayon pools (`INDEXIO_INGEST_THREADS` override,
auto cap 32) with 4 MiB minimum stacks. Every query — lexical, graph, compiler selector,
agent context/tests or service graph — runs against an `Engine` view carrying tombstones,
worktree overlays and (for HTTP `/mcp`) per-token ACL rules; caches for ID lookup and
service graphs are scoped per view/ACL generation.

Reliability bounds:

- **Serialized MCP reload and retry.** `reload_lock` serializes each reload's check-open /
  adopt-swap-publish sequence; `shards_seen` is published only after a successful swap and
  a failed open/adopt re-sets `reload_needed` so a later call retries cleanly.
- **Defensive traversal and import ceilings.** `graph_traverse` hard-caps `depth` (32),
  nodes (10,000), edges (50,000), fan-out (5,000), page limit (10,000) and start count
  (1,000); per-node import-posting expansion budgets stay within 4,096–50,000 postings.
  `context_for_symbol` caps `max_imports` at 2,000 (`max_tokens` 200,000, `max_bytes` 2 MiB);
  `affected_tests` caps `depth` at 12 and `max_importers_per_file` at 1,000.
- **Bounded graph doc cache.** Each Engine's decoded graph/`DocData` cache is byte-bounded
  to 16 MiB (`GRAPH_DOC_CACHE_BYTES`) with bounded entries, so many overlay views do not
  multiply graph-cache memory without bound.
- **Atomic segment and HNSW sidecar pairing.** Vector+BM25 pairs write BM25 first and use the
  vector file rename as commit point. HNSW sidecar writes use per-writer unique temp names,
  atomic rename and clean only their own temp on failure; `CIHNSW2` verifies the segment
  byte-length/mtime stamp on open, and missing or mismatched sidecars fall back to prescan.
- **fs2 lock-protected spill cleanup.** Writers hold an exclusive `fs2` lock on their spill
  directory and stale-spill cleanup only removes directories it can exclusively lock — a
  live writer's directory is never reaped. Only shard writers run this reaper; readers
  never lock or reap spill directories.
- **Warm embed no-op.** A warm `indexio embed --all` computes zero vectors and keeps existing
  rows (CAS hits on unchanged chunks); incremental edits embed only new chunks, while
  explicit full rebuilds and model-drift rebuilds still re-embed all rows.

Data layout:

```
<data-dir>/
  shards/*.cidx          immutable index shards (mmap'd; graph/compiler/service/casefold sections)
  cas/v3/<hh>/<rest>     extracted lexical+graph artifacts (zstd; code uses .g2 keys)
  compiler-store/manifests/<blake3(repo) hex>.manifest  compiler path→entry manifests (atomic swap)
  compiler-store/artifacts/<hh>/<facts>-<blob>.cza      verified compiler artifact payloads (zstd)
  embcas/<model>/        content-addressed embeddings, one pack per model
  vec/<model>.*.civec    int8 vector segments with a binary prescan
  vec/*.cihnsw           optional per-segment HNSW sidecars (CIHNSW2 for v3 int8 segments)
  bm25/*.cibm25          chunk-level BM25 sidecar (mmap'd)
  sem/*.rimodel          the built-in semantic model (mmap'd)
  repos/<name>.json      per-repository RepoState (commit/worktree delta baseline + extract_gen)
  sessions/              rendered session transcripts for recall (30-day window)
  runs/<repo>/*.log      command output kept by `indexio run` (30-day window)
  usage/<day>.jsonl      the MCP usage log
```

## Measured performance

Storage and start-up, measured on the author's machine on a 44-repository, 10,000-file
data directory:

| Metric | Before | After |
|---|---|---|
| Data directory for 143 MB of source | 5.3 GB | 1.0 GB |
| Server start: time, bytes read, RSS | 188 ms, 302 MB, 417 MB | 10 ms, 0 MB, 74 MB |
| Hybrid query, warm process | 130 to 190 ms | 7 to 14 ms |
| Regex grep, warm process | 424 ms | 28 ms |
| `find_symbol`, `who_calls` | 12 ms | 0.5 ms |
| Working-tree re-index after an edit | not available | about 25 ms |

The same lookups through the shell and through the index (`bench/ab_speed.py`, this
repository, a 1,300-file TypeScript application gives the same picture). Wall-clock,
medians of 10, the index side includes the MCP transport:

| Lookup | Shell | indexio |
|---|---|---|
| Identifier grep (`rg -n`) | 32 ms | 0.6 ms |
| Regex grep (`rg -n`) | 34 ms | 2.5 ms |
| `grep -rn` over an application | 26 to 860 ms | 0.7 ms |
| Read 120 lines (`sed -n`) | 23 ms | 0.3 ms |
| `find -name` | 25 to 410 ms | 0.9 ms |
| Definition lookup | 33 ms | 0.1 ms |

Each Bash tool call also pays about 15 ms for the shell and about 30 ms for the two
PreToolUse hooks before its command runs. An MCP call pays neither. On real traffic
(5,355 calls in 7 days) the median is 0 ms for `read_span`, 12 ms for `code_search` and
29 ms for `code_grep`; the 90th percentile stays under 130 ms.

Duplication, measured on a sandbox with 2 cores and 4 GB of RAM:

| Scenario | Result |
|---|---|
| Index `serde`, then an identical fork | Fork: 100 % cache hits, 3.0 s instead of 10.0 s |
| Index `ripgrep`, then a fork with one changed file | Fork: 100 % cache hits, 2.5 s instead of 6.6 s |
| Re-embed 4 repositories, 19,977 chunk instances | 4,731 unique embeddings, 76 % deduplicated |

Lexical latency on the same sandbox: rare identifier 21 ms, common term 81 ms, regex
254 ms. Delta re-index of a one-file commit: 792 ms.

Semantic quality on 20 concept queries (`bench/known_answers20.json`, `bench/eval_modes.py`):

| Mode | MRR | recall@5 |
|---|---|---|
| lexical | 0.050 | 5 % |
| semantic | 0.293 | 40 % |
| hybrid | 0.397 | 60 % |

Measured and rejected: CombMNZ fusion scored below RRF on hybrid. An offline overlap reranker scored
below hybrid alone. Thesaurus query expansion scored below plain semantic search. An IVF
prescan gave no speed-up. These stay off by default (`combmnz` remains selectable for hybrid
and graph search).

The historical figures above predate the graph/compiler/service integration. The subsection
below is the verified measurement for the integrated working-tree release build.

### Current integrated A/B (full profile, measured 2026-12-23)

Measured with `bench/ab_improvements.py` at `--full --require-features` and `bench/ab_graph.py`
between control A (pre-integration binary, SHA-256 `4a5f55fe…`) and variant B (integrated
release build, SHA-256 `8ee1b449…`), both reporting `indexio 0.1.15`. This was a working-tree
measurement only: no version bump and no git release/tag was cut. Machine: Windows x86_64,
32 logical CPUs, ~32.5 GB RAM. Wall times are client-side medians (`time.perf_counter`); cold
means a fresh MCP process/data dir with OS page cache warm. Local JSON artifacts are
`.claude/improvement-ab/final_release_ab.json` (gitignored) and
`.claude/improvement-ab/final_graph_ab.json`; the reproducible commands are below.

**Gates:** `ab_improvements.py` passed **458/458** checks (with `--require-features` gating B)
and detected **130/130** injected mutants; `ab_graph.py` passed **77/77** checks; the Rust
`cargo test --workspace` suite passed. Legacy normalized answers matched control on the
harness's parity cases, and ANN/recall correctness floors passed.

Speed-ups below are `median_A / median_B` (>1 = B faster). They apply to the stated fixture
workloads — not every workload improved (see trade-offs):

| Workload | Control A | Variant B | Speed-up |
|---|---|---|---|
| Cold graph ID lookup | 125.58 ms | 3.55 ms | **35.41x** |
| Hub `find_references` (`limit: 1`, 4,000-caller hub) | 9,262.50 ms | 2.55 ms | **3,626.66x** |
| Hub `find_references` full 4,000 refs | 9,541.16 ms | 384.47 ms | **24.82x** |
| Hub reference pages | 9,189.65 ms | 5.28 ms | **1,740.46x** |
| Pagination sweep (total) | 82.34 ms | 7.51 ms | **10.97x** |
| Repeated graph batch | 20.36 ms | 6.35 ms | **3.21x** |
| Cold hub ingest | 5,229.36 ms | 3,817.59 ms | **1.37x** |
| MCP JSON-RPC batch array | 69.80 ms | 20.71 ms | **3.37x** |
| MCP pipelined burst | 110.12 ms | 24.01 ms | **4.59x** |
| MCP concurrent thread wave | 117.75 ms | 26.33 ms | **4.47x** |
| Default `embed` corpus build (HNSW threshold 1M, no graph built) | 1,647.20 ms | 1,641.76 ms | **1.00x (parity)** |
| Default `semantic_search` k=10 | 1.692 ms | 1.701 ms | **0.995x (parity)** |
| Default `code_search` semantic k=10 | 1.638 ms | 1.645 ms | **0.996x (parity)** |

Other measured wins (quality/efficiency metrics on the harness fixtures, not wall-time speed-ups):

- `context_for_symbol` text bundle replaced an equivalent 7-call MCP sequence
  (`resolve_symbol`, `read_span`, `find_references`, 2x `graph_traverse`, `file_outline`,
  `code_search`) with **1 call instead of 7** (6 fewer calls). Median text output was
  ~670 vs ~6,345 estimated tokens (**89.44% token reduction**, wire bytes 2,679 vs 25,371).
  JSON format reduced estimated tokens by 67.08% (2,089 vs 6,345).
- `affected_tests` selected **4 of 30** fixture tests for its target-symbol probe (with
  `include_package_fallback: false`), avoiding 26 (**86.67% fewer tests selected** on that
  probe/fixture). This is a test-selection count reduction on the fixture, not a guaranteed
  ratio on arbitrary repositories.

**Trade-offs and limits — not every workload is faster:**

- **Small main-repo ingest and refresh are slower.** Cold main graph-repos ingest was
  293.03 → 352.74 ms (**0.83x** speed-up, 1.20x time); `refresh_index` delta was
  **27.25 → 41.45 ms** (**0.66x** speed-up, 1.52x time).
- **Default semantic is parity (0.99–1.00x band), and some default hybrid/lexical queries
  regressed slightly.** Default semantic ratios above were within ~0.5% of A. On the default
  (non-forced-ANN) path, lexical common-term query went 36.96 → 48.67 ms (**0.76x**), warm BM25
  postings hybrid RRF 38.14 → 42.91 ms (**0.89x**), mixed postings CombMNZ hybrid 40.19 →
  47.11 ms (**0.85x**), and warm topic hybrid 3.61 → 4.41 ms (**0.82x**); hot-cut hybrid RRF
  edged faster at 1.03x.
- **Forced small-scale ANN regressed on both latency and topic metrics, and no 1M ANN claim
  is verified.** With HNSW forced on via `INDEXIO_HNSW_THRESHOLD=64` (harness `ann_threshold`
  64 on tiny segments, where B wrote `.cihnsw` sidecars and A stayed flat), corpus embed was
  1,631.15 → 2,787.69 ms (**0.59x**), `semantic_search` k10 was 1.62 → 4.52 ms (**0.36x**) and
  `code_search` semantic k10 1.58 → 4.32 ms (0.37x). On 32 planted topic queries, top-1 topic
  accuracy and mean topic hit fraction@10 fell from 1.000 to **0.9688**, and the worst
  per-query topic fraction@10 fell from 1.0 to **0.0** (repeat overlap stayed 1.0; these
  remained above the harness's non-zero recall floors so correctness gates still passed).
  Default `INDEXIO_HNSW_THRESHOLD` is 1,000,000 rows per segment: HNSW did not activate on
  default small segments, and this run provides **no verified 1M-row ANN performance or recall
  claim**.
- **Opt-in casefold and default-on service slots add storage/ingest cost on small files.**
  Casefold (`INDEXIO_CASEFOLD_INDEX=1` vs `0`, same binary): `+371,520` total `.cidx` bytes
  (**+45.2%**: 1,193,808 vs 822,288 B) on the casefold fixture, and 1,013.7 vs 707.5 ms on a
  single-rep cold build there. Service slots (`INDEXIO_SERVICE_GRAPH` default on, switch
  `=1` vs `=0` on B): `+380,008` `.cidx` bytes (**+65.6%**: 959,648 vs 579,640 B, `SERVICE_DOC`
  section 388,031 B) and 1.34x on/off ingest wall median (1,056 vs 787 ms) on a 1,002-small-file
  synthetic corpus, where relative overhead is magnified. Queries never depend on these
  sections for lexical correctness.

Reproduce the gates and record fresh numbers (write JSON under gitignored `.claude/`):

```bash
cargo build --release
cargo test --workspace

python bench/ab_improvements.py --full --require-features \
  --old .claude/improvement-ab/control/indexio.exe \
  --new target/release/indexio.exe \
  --json-out .claude/improvement-ab/final_release_ab.json

python bench/ab_graph.py \
  --old .claude/graph-ab/target-a/release/indexio.exe \
  --new target/release/indexio.exe \
  --json-out .claude/improvement-ab/final_graph_ab.json
```

Control A paths above are the local control binaries used in the recorded run; for another
machine, pass `--old` a pre-integration control build for `ab_improvements.py` and a pristine
pre-graph control build (13 tools) for `ab_graph.py`, and point `--new` at the release binary
you want to measure. Ratios depend on hardware and fixtures; re-run rather than assuming the
medians above transfer to a different corpus.

## Limits

- **Static tree-sitter graph resolution is best-effort, not compiler-complete.** Graph tools
  separate same-named definitions using local, import, module and receiver evidence and label
  the resolution confidence. Dynamic dispatch, reflection, macro-generated code and complex
  re-exports can still require review; heuristic edges are excluded unless
  `include_heuristic` is set. Legacy `who_calls` and name-based `impact_of_symbol` remain
  broad. Compiler-imported edges are labelled separately (`resolved_by: "compiler"`,
  confidence 1.0), but only where the imported SCIP/LSIF index covered them and positions
  verified against source — dynamic/reflection call targets a compiler index does not emit
  are still absent, and `code_search` `mode=graph` keeps `include_heuristic` off.
- **Compiler import and selector limits.** Compiler postings exist only for repos imported
  with `import-compiler`. Exact compiler keys never fall back to name search; external-only
  targets resolve only if imported and ACL-visible. `DropUnverified` drops positions that do
  not match current source, and default `CompactKeyPolicy` omits LSIF span-only and reanchored
  keys from compact postings. Checkout files that changed after the compiler index ran can
  therefore import with partial compiler facts, and `RepoState` is left unchanged (see
  [Compiler indexes](#compiler-indexes-scip-and-lsif)). Shard, tombstone and store phases are
  serialized by one `RepoLock` but not one rollback-able transaction: exit `2` leaves a
  committed shard with store/tombstone work to converge on re-run. `CompilerStore` itself is
  not read by queries or normal sync.
- **Service graph is heuristic and partially populated until written.** Service facts,
  matches and trace links are labelled `heuristic`, never compiler precision; ambiguous
  matches return candidates. Config producer `value` fields are stripped for redaction (so
  config value contents cannot be queried). Slots exist only on files extracted with
  `INDEXIO_SERVICE_GRAPH` on; missing/corrupt docs are skipped into bounded load counters and
  `issues`. Load, page, trace and candidate budgets cap memory and output.
- **ANN scale and approximation limits.** The default flat binary-code prescan scans O(rows)
  codes per segment and keeps `max(k*8, 256)` candidates per segment before exact rescore, so
  candidate pools and top-k results depend on how vectors are grouped into segments and can
  change on compaction; unscoped cross-repo queries still visit every segment. Repo-filtered
  and selective-predicate queries use exact repo-run/filtered prescan (not the quantized HNSW).
  HNSW is per segment (built at `n_rows >= INDEXIO_HNSW_THRESHOLD`, default 1,000,000), is
  approximate, and falls back to flat prescan when the sidecar is missing, stale or corrupt;
  graph build time and disk add cost on large segments. IVF prescan remains removed.
- **Graph handles and memory.** IDs survive body edits, line shifts, compaction and legacy
  backfill. Inserting or removing an earlier overload with the same kind and qualified name
  can change later same-name ordinals. ID lookup uses a lazy index per Engine/view: warm
  lookups are direct, while memory scales with visible symbols and concurrent overlay views.
- **Untracked files in `impact --diff`.** `git diff` does not include them. Stage them, or
  pass a patch.
- **The built-in model is not neural.** It is useful and cheap. For neural quality, set
  `INDEXIO_EMBED_BASE`.
- **MCP stdio has no authentication.** It runs as the local user over stdio. Do not expose
  it to a network without a gateway; shared network use goes through `serve` (HTTP `/mcp`
  included) with an auth token or ACL.
- **No web UI and no distributed query.** One binary, one data directory.

## Development and releases

The validation gate is the Rust workspace suite plus the A/B harnesses. Build the release
binary first: harnesses execute the exact binary paths passed to them, so a stale
`target/release/indexio` will not contain new features.

```bash
cargo test --workspace                  # all 13 crates
cargo clippy --workspace --all-targets
cargo build --release

# Integrated functional/performance A/B gate (primary gate for this work)
python bench/ab_improvements.py --self-test   # offline fixture/oracle/mutation checks, no binary
python bench/ab_improvements.py \
  --old /path/to/control/indexio --new target/release/indexio \
  --require-features
python bench/ab_improvements.py --quick --require-features \
  --old /path/to/control/indexio --new target/release/indexio   # smaller-profile iteration run

# Control-only baseline; with --require-features the gate applies to that baseline binary
python bench/ab_improvements.py --baseline --require-features \
  --old /path/to/control/indexio --json-out /tmp/indexio-baseline.json

# Property-graph functional A/B harness (expects a pristine pre-graph control)
python bench/ab_graph.py --old /path/to/pristine-control/indexio --new target/release/indexio
python bench/ab_graph.py --self-test
```

`bench/ab_improvements.py` runs each binary against isolated temp source trees and data
dirs (never `~/.indexio`). Defaults when `--old`/`--new` are omitted on Windows are
`.claude/improvement-ab/control/indexio.exe` and `target/release/indexio.exe` (`--control` and
`--variant` are aliases; `--baseline` is `--control-only`; `--full` is the default profile).
JSON results go to gitignored `.claude/improvement-ab/baseline.json` or `ab_latest.json`
unless `--json-out` is set; `--work-dir` and `--keep-work` preserve work dirs.

With `--require-features`, missing or incorrect `context_for_symbol`, `affected_tests`,
`code_search` `mode=graph` or `service_graph` (plus their HTTP ACL checks) fails variant B in
an A/B run. Control A is never penalized for lacking them, and without the flag missing
features are recorded as `unsupported` non-fatally. Compiler CLI import and exact compiler
selectors are covered by `cargo test --workspace`, not by `--require-features`. Exit code
is 0 iff executed correctness gates and oracle mutation tests pass (plus required feature
checks). Performance ratios and cross-binary deltas never gate; absent capability markers
(e.g. no `.cihnsw` sidecar observed, no casefold plane emitted) are recorded as skipped rather
than failed, while marker checks that do run on a capable binary (such as casefold `=1` vs
`=0` section markers) check plane correctness. Semantic recall and legacy answer parity
checks gate on returned results.

Offline self-tests and the full A/B gates pass. Offline: `bench/ab_improvements.py
--self-test` passes 149/149 checks with 130/130 mutation oracles detected, and
`bench/ab_graph.py --self-test` passes 31/31. `tools/functest.sh` now asserts 19 listed
tools including all 13 legacy tools (running its legacy JSON checks against
`INDEXIO_MCP_FORMAT=json`) and its full run reports `ALL PASS`, including the warm
`embed --all` zero-vector no-op check. Full A/B runs: `ab_improvements.py --full
--require-features` passed 458/458 checks with 130/130 mutants detected, `ab_graph.py`
passed 77/77, and `cargo test --workspace` passed (measured numbers and reproduction
commands in [Measured performance](#current-integrated-ab-full-profile-measured-2026-12-23)).
`bench/ab_graph.py` live runs still require a pristine pre-graph control (its control
check rejects controls that already list graph tools); its `code_search` and
`impact_of_diff` schema checks allow additive `mode=graph`/graph options and `maximum`
ceilings while rejecting removal or constraint changes to existing fields.

Crates (13): `indexio-types` (shared types, graph/compiler records, posting codec),
`indexio-core` (n-grams, literal/regex verification), `indexio-index` (shards, graph/compiler/
service/casefold sections, spill writer, merge, tombstones), `indexio-symbols` (tree-sitter
symbols, typed graph extraction, calls and chunks for 6 languages), `indexio-scip` (SCIP
protobuf and LSIF NDJSON readers/normalization), `indexio-compiler-ingest` (compiler plan,
`CompilerStore`, shard import), `indexio-ingest` (git/worktree delta, CAS, bounded ingest
pools, sources), `indexio-embed` (embedders, embedding store, int8/HNSW vector index, graph
chunk option, pipeline), `indexio-query` (planner, ranking, fusion, graph resolve/traverse,
compiler selectors, impact), `indexio-graph-retrieval` (`mode=graph` graph-hybrid retrieval),
`indexio-agent` (`context_for_symbol`, `affected_tests`), `indexio-service-graph` (service
facts and lookup/match/trace), `indexio` (CLI incl. `import-compiler`, HTTP, MCP stdio/HTTP,
watch, hooks).

CI (`.github/workflows/ci.yml`) runs on each push and pull request. It checks that the
manifests parse, the scripts compile and the workflows are valid. It is killed after 90
seconds. The build and the test suite run locally; they do not fit that budget.

Releases (`.github/workflows/release.yml`) come from `main`:

1. Set `version` in `Cargo.toml` (`[workspace.package]`).
2. Merge to `main`. In less than 90 seconds the workflow creates the tag `v<version>` and a
   GitHub release with generated notes. A merge without a version change does nothing.
3. The same workflow then builds the binaries for Linux (x86_64, aarch64) and Windows
   (x86_64), attaches each archive with a `.sha256` and a pip
   wheel to the release, publishes the container image to `ghcr.io`, publishes the npm
   package when the `NPM_TOKEN` secret exists, and publishes the `indexio-cli` wheels to
   PyPI when the `PYPI_API_TOKEN` secret exists. These jobs compile Rust and take some
   minutes.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
