#!/usr/bin/env python3
"""Functional A/B harness for the persistent code property graph.

Runs a pristine-HEAD control binary (A) and the graph variant binary (B) against
separate data directories and identical temporary multi-repo fixture copies over
stdio MCP, then checks:

  * tool discovery, schemas, the six always-loaded tools, deferred graph tools;
  * normalized legacy compatibility (A vs B, and B before/after compaction);
  * resolve_symbol / find_references / graph_traverse / read_span(id|ref) /
    impact_of_symbol(targets|symbol_ids) exact contracts and precision oracles;
  * edit + refresh_index visibility, stable IDs across line shifts, tombstones;
  * compaction equivalence and graph shard sections via ab_storage;
  * legacy-index fallback + full-refresh backfill, control reading variant shards,
    variant reading control-compacted (graph-stripped) shards;
  * validator regression checks: exact line containment, pre-backfill legacy method IDs
    surviving/equaling graph IDs after backfill, module handles from import traversal
    resolving and working in read_span, mixed graph-target/legacy-caller scope=current
    and scope=all excluding unqualified cross-repo legacy refs, non-Rust legacy parity,
    and empty-graph/empty-repo coverage without false fallback.

Modes:
  python bench/ab_graph.py                         # full A/B gate
  python bench/ab_graph.py --self-test              # fixture/oracle/storage unit checks (no binary needed)
  python bench/ab_graph.py --control-only           # live control-binary setup/legacy/compaction checks

Defaults:
  --old  .claude/graph-ab/target-a/release/indexio.exe
  --new  target/release/indexio.exe
"""
import argparse
import copy
import json
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_storage  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OLD = os.path.join(ROOT, ".claude", "graph-ab", "target-a", "release", "indexio.exe")
DEFAULT_NEW = os.path.join(ROOT, "target", "release", "indexio.exe")

NEW_TOOLS = ("resolve_symbol", "find_references", "graph_traverse")
ALWAYS_LOAD = {"read_span", "code_grep", "file_outline", "code_search", "recall", "list_files"}
LEGACY_TOOLS = [
    "code_search", "semantic_search", "code_grep", "list_files", "find_symbol",
    "who_calls", "index_stats", "recall", "refresh_index", "impact_of_symbol",
    "impact_of_diff", "file_outline", "read_span",
]
RESOLVED_BY_LABELS = {"local", "import", "module", "receiver", "heuristic", "legacy", "compiler"}


class CheckFailure(AssertionError):
    pass


def require(cond, msg):
    if not cond:
        raise CheckFailure(msg)


class CheckBook:
    def __init__(self, verbose=True):
        self.checks = []
        self.verbose = verbose

    def _emit(self, text):
        if self.verbose:
            print(text, flush=True)

    def record(self, name, group, ok, detail=""):
        entry = {"name": name, "group": group, "ok": bool(ok), "detail": detail}
        self.checks.append(entry)
        status = "PASS" if ok else "FAIL"
        line = f"[{status}] {group}/{name}"
        if detail and not ok:
            line += f" -- {detail}"
        elif detail and isinstance(detail, str) and len(detail) <= 120:
            line += f" ({detail})"
        self._emit(line)
        return bool(ok)

    def run(self, name, group, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
            ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(detail, str) or detail is None or isinstance(detail, dict):
                entry = {"name": name, "group": group, "ok": True, "ms": round(ms, 1), "detail": detail or ""}
            else:
                entry = {"name": name, "group": group, "ok": True, "ms": round(ms, 1), "detail": str(detail)}
        except Exception as e:  # noqa: BLE001 - harness records every failed oracle and continues
            ms = (time.perf_counter() - t0) * 1000.0
            entry = {
                "name": name,
                "group": group,
                "ok": False,
                "ms": round(ms, 1),
                "detail": f"{type(e).__name__}: {e}"[:1200],
            }
        self.checks.append(entry)
        status = "PASS" if entry["ok"] else "FAIL"
        line = f"[{status}] {group}/{name} ({ms:.0f} ms)"
        if entry["detail"] and (not entry["ok"] or isinstance(entry["detail"], str)):
            text = str(entry["detail"])
            line += f" -- {text if entry['ok'] and len(text) <= 120 else text[:1200] if not entry['ok'] else ''}"
        self._emit(line)
        return entry["ok"]

    def summary(self):
        total = len(self.checks)
        failed = sum(1 for c in self.checks if not c["ok"])
        groups = {}
        for c in self.checks:
            g = groups.setdefault(c["group"], {"passed": 0, "failed": 0})
            g["passed" if c["ok"] else "failed"] += 1
        return {"ok": failed == 0 and total > 0, "passed": total - failed, "failed": failed, "total": total, "groups": groups}


# ---------------------------------------------------------------------------
# Deterministic multi-repo fixture and ground-truth oracle
# ---------------------------------------------------------------------------

ALPHA_CARGO = """[package]
name = "alpha"
version = "0.1.0"
edition = "2021"

[lib]
path = "src/lib.rs"
"""

BETA_CARGO = """[package]
name = "beta"
version = "0.1.0"
edition = "2021"

[dependencies]
alpha = { path = "../alpha" }
"""

GAMMA_CARGO = """[package]
name = "gamma"
version = "0.1.0"
edition = "2021"

[dependencies]
alpha = { path = "../alpha" }
"""

ALPHA_LIB = """pub mod engine;
pub mod types;
pub mod util;

pub use types::Foo;
"""

ALPHA_TYPES = """pub struct Foo {
    pub base: u32,
}

pub struct Bar {
    pub factor: u32,
}

pub trait Runner {
    fn execute(&self) -> u32;
}

impl Foo {
    pub fn new(base: u32) -> Self {
        Foo { base }
    }

    pub fn run(&self, n: u32) -> u32 {
        self.base + n
    }
}

impl Bar {
    pub fn new(factor: u32) -> Self {
        Bar { factor }
    }

    pub fn run(&self, n: u32) -> u32 {
        self.factor * n
    }
}

impl Runner for Foo {
    fn execute(&self) -> u32 {
        self.run(1)
    }
}

impl Runner for Bar {
    fn execute(&self) -> u32 {
        self.run(2)
    }
}
"""

ALPHA_UTIL = """pub fn level_two() -> u32 {
    level_three()
}

pub fn level_three() -> u32 {
    shared_seed()
}

pub fn shared_seed() -> u32 {
    11
}

pub fn parse_config(text: &str) -> u32 {
    text.len() as u32
}
"""

ALPHA_ENGINE = """use crate::types::{Bar, Foo};
use crate::util::level_two;

pub fn level_one() -> u32 {
    level_two() + 1
}

pub fn calls_foo_run(f: &Foo) -> u32 {
    f.run(3)
}

pub fn calls_bar_run(b: &Bar) -> u32 {
    b.run(4)
}

pub fn calls_both_methods(f: &Foo, b: &Bar) -> u32 {
    let x = f.run(1);
    let y = b.run(2);
    x + y
}

pub fn local_chain_runner() -> u32 {
    let f = Foo::new(5);
    f.run(6)
}

pub fn foo_chain_with_parse() -> u32 {
    let f = Foo::new(7);
    f.run(8) + crate::util::parse_config("abc")
}

pub fn alpha_cycle_a(n: u32) -> u32 {
    if n == 0 { 0 } else { alpha_cycle_b(n - 1) }
}

pub fn alpha_cycle_b(n: u32) -> u32 {
    alpha_cycle_a(n)
}
"""

BETA_LIB = """pub mod client;
pub mod extra;
"""

BETA_CLIENT = """use alpha::engine::calls_foo_run;
use alpha::types::Foo as AliasedFoo;
use alpha::types::{Bar, Foo};
use alpha::util::level_three as aliased_level_three;
use alpha::util::parse_config;

pub fn cross_file_chain_entry(text: &str) -> u32 {
    parse_config(text) + alpha::util::level_three()
}

pub fn call_aliased_util() -> u32 {
    aliased_level_three()
}

pub fn call_aliased_foo_new() -> u32 {
    let f: AliasedFoo = AliasedFoo::new(2);
    f.run(7)
}

pub fn remote_foo_caller(f: &Foo) -> u32 {
    f.run(10)
}

pub fn remote_bar_caller(b: &Bar) -> u32 {
    b.run(20)
}

pub fn beta_uses_foo_caller(f: &Foo) -> u32 {
    calls_foo_run(f) + remote_foo_caller(f)
}
"""

BETA_EXTRA = """pub fn extra_helper() -> u32 {
    99
}
"""

GAMMA_LIB = """pub fn gamma_entry() -> u32 {
    alpha::util::parse_config("gamma")
}
"""

ALPHA_ISLAND = """pub fn totally_uncalled_island() -> u32 {
    4242
}
"""

ALPHA_EMPTY_MODULE = """// intentionally no code definitions
"""

ALPHA_PY_CALC = """def py_helper(x):
    return x + 1


def py_caller(y):
    return py_helper(y)
"""

BETA_TS_UTIL = """export function tsHelper(v: number): number {
    return v * 2;
}

export function tsCaller(w: number): number {
    return tsHelper(w);
}
"""

# Finding 5 reproduction: line 4 is an unqualified legacy method call `b.run(5)` in a separate repo.
MIXED_BETA_LIB = """use alpha::types::Bar;

pub fn call_bar(b: &Bar) -> u32 {
    b.run(5)
}
"""

FIXTURE_FILES = {
    ("alpha", "Cargo.toml"): ALPHA_CARGO,
    ("alpha", "src/lib.rs"): ALPHA_LIB,
    ("alpha", "src/types.rs"): ALPHA_TYPES,
    ("alpha", "src/util.rs"): ALPHA_UTIL,
    ("alpha", "src/engine.rs"): ALPHA_ENGINE,
    ("alpha", "src/island.rs"): ALPHA_ISLAND,
    ("alpha", "src/empty_module.rs"): ALPHA_EMPTY_MODULE,
    ("alpha", "py/calc.py"): ALPHA_PY_CALC,
    ("beta", "Cargo.toml"): BETA_CARGO,
    ("beta", "src/lib.rs"): BETA_LIB,
    ("beta", "src/client.rs"): BETA_CLIENT,
    ("beta", "src/extra.rs"): BETA_EXTRA,
    ("beta", "web/util.ts"): BETA_TS_UTIL,
    ("gamma", "Cargo.toml"): GAMMA_CARGO,
    ("gamma", "src/lib.rs"): GAMMA_LIB,
}

REPO_NAMES = ("alpha", "beta", "gamma")


def find_line_no(text, needle, after_anchor=None, start_line=1):
    lines = text.splitlines()
    start = max(0, start_line - 1)
    if after_anchor is not None:
        for i, ln in enumerate(lines):
            if after_anchor in ln:
                start = i + 1
                break
        else:
            raise AssertionError(f"anchor {after_anchor!r} not found in fixture text")
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i + 1
    raise AssertionError(f"needle {needle!r} not found after anchor {after_anchor!r}")


class FixtureOracle:
    """All expected symbol coordinates and call-site lines computed from source text."""

    def __init__(self):
        types = ALPHA_TYPES
        engine = ALPHA_ENGINE
        util = ALPHA_UTIL
        client = BETA_CLIENT
        self.files = dict(FIXTURE_FILES)
        self.repos = list(REPO_NAMES)

        foo_impl = find_line_no(types, "impl Foo {")
        bar_impl = find_line_no(types, "impl Bar {")
        runner_foo_impl = find_line_no(types, "impl Runner for Foo {")
        runner_bar_impl = find_line_no(types, "impl Runner for Bar {")
        foo_run_line = find_line_no(types, "pub fn run(", start_line=foo_impl + 1)
        bar_run_line = find_line_no(types, "pub fn run(", start_line=bar_impl + 1)
        foo_new_line = find_line_no(types, "pub fn new(", start_line=foo_impl + 1)

        self.defs = {
            "foo_struct": {"repo": "alpha", "path": "src/types.rs", "line": find_line_no(types, "pub struct Foo {"), "name": "Foo", "qname": "Foo"},
            "bar_struct": {"repo": "alpha", "path": "src/types.rs", "line": find_line_no(types, "pub struct Bar {"), "name": "Bar", "qname": "Bar"},
            "runner_trait": {"repo": "alpha", "path": "src/types.rs", "line": find_line_no(types, "pub trait Runner {"), "name": "Runner", "qname": "Runner"},
            "foo_new": {"repo": "alpha", "path": "src/types.rs", "line": foo_new_line, "name": "new", "qname": "Foo::new"},
            "foo_run": {"repo": "alpha", "path": "src/types.rs", "line": foo_run_line, "name": "run", "qname": "Foo::run"},
            "bar_run": {"repo": "alpha", "path": "src/types.rs", "line": bar_run_line, "name": "run", "qname": "Bar::run"},
            "level_one": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn level_one("), "name": "level_one", "qname": "level_one"},
            "level_two": {"repo": "alpha", "path": "src/util.rs", "line": find_line_no(util, "pub fn level_two("), "name": "level_two", "qname": "level_two"},
            "level_three": {"repo": "alpha", "path": "src/util.rs", "line": find_line_no(util, "pub fn level_three("), "name": "level_three", "qname": "level_three"},
            "shared_seed": {"repo": "alpha", "path": "src/util.rs", "line": find_line_no(util, "pub fn shared_seed("), "name": "shared_seed", "qname": "shared_seed"},
            "parse_config": {"repo": "alpha", "path": "src/util.rs", "line": find_line_no(util, "pub fn parse_config("), "name": "parse_config", "qname": "parse_config"},
            "calls_foo_run": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn calls_foo_run("), "name": "calls_foo_run", "qname": "calls_foo_run"},
            "calls_bar_run": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn calls_bar_run("), "name": "calls_bar_run", "qname": "calls_bar_run"},
            "alpha_cycle_a": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn alpha_cycle_a("), "name": "alpha_cycle_a", "qname": "alpha_cycle_a"},
            "alpha_cycle_b": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn alpha_cycle_b("), "name": "alpha_cycle_b", "qname": "alpha_cycle_b"},
            "calls_both_methods": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn calls_both_methods("), "name": "calls_both_methods", "qname": "calls_both_methods"},
            "local_chain_runner": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn local_chain_runner("), "name": "local_chain_runner", "qname": "local_chain_runner"},
            "foo_chain_with_parse": {"repo": "alpha", "path": "src/engine.rs", "line": find_line_no(engine, "pub fn foo_chain_with_parse("), "name": "foo_chain_with_parse", "qname": "foo_chain_with_parse"},
            "remote_foo_caller": {"repo": "beta", "path": "src/client.rs", "line": find_line_no(client, "pub fn remote_foo_caller("), "name": "remote_foo_caller", "qname": "remote_foo_caller"},
            "remote_bar_caller": {"repo": "beta", "path": "src/client.rs", "line": find_line_no(client, "pub fn remote_bar_caller("), "name": "remote_bar_caller", "qname": "remote_bar_caller"},
            "call_aliased_util": {"repo": "beta", "path": "src/client.rs", "line": find_line_no(client, "pub fn call_aliased_util("), "name": "call_aliased_util", "qname": "call_aliased_util"},
            "call_aliased_foo_new": {"repo": "beta", "path": "src/client.rs", "line": find_line_no(client, "pub fn call_aliased_foo_new("), "name": "call_aliased_foo_new", "qname": "call_aliased_foo_new"},
            "cross_file_chain_entry": {"repo": "beta", "path": "src/client.rs", "line": find_line_no(client, "pub fn cross_file_chain_entry("), "name": "cross_file_chain_entry", "qname": "cross_file_chain_entry"},
            "foo_execute": {"repo": "alpha", "path": "src/types.rs", "line": find_line_no(types, "fn execute(", start_line=runner_foo_impl), "name": "execute", "qname": "Foo::execute"},
            "bar_execute": {"repo": "alpha", "path": "src/types.rs", "line": find_line_no(types, "fn execute(", start_line=runner_bar_impl), "name": "execute", "qname": "Bar::execute"},
            "island": {"repo": "alpha", "path": "src/island.rs", "line": find_line_no(ALPHA_ISLAND, "pub fn totally_uncalled_island("), "name": "totally_uncalled_island", "qname": "totally_uncalled_island"},
        }

        # Call sites keyed by stable logical id: (repo, path, line, enclosing fn, token on that line).
        raw_sites = {
            "eng_foo": ("alpha", "src/engine.rs", find_line_no(engine, "f.run(3)"), "calls_foo_run", "f.run(3)"),
            "eng_bar": ("alpha", "src/engine.rs", find_line_no(engine, "b.run(4)"), "calls_bar_run", "b.run(4)"),
            "both_foo": ("alpha", "src/engine.rs", find_line_no(engine, "f.run(1)"), "calls_both_methods", "f.run(1)"),
            "both_bar": ("alpha", "src/engine.rs", find_line_no(engine, "b.run(2)"), "calls_both_methods", "b.run(2)"),
            "local_foo": ("alpha", "src/engine.rs", find_line_no(engine, "f.run(6)"), "local_chain_runner", "f.run(6)"),
            "parse_in_chain": ("alpha", "src/engine.rs", find_line_no(engine, 'crate::util::parse_config("abc")'), "foo_chain_with_parse", "parse_config("),
            "exec_foo": ("alpha", "src/types.rs", find_line_no(types, "self.run(1)", after_anchor=None, start_line=runner_foo_impl), "execute", "self.run(1)"),
            "exec_bar": ("alpha", "src/types.rs", find_line_no(types, "self.run(2)", start_line=runner_bar_impl), "execute", "self.run(2)"),
            "chain_l1_l2": ("alpha", "src/engine.rs", find_line_no(engine, "level_two() + 1"), "level_one", "level_two()"),
            "chain_l2_l3": ("alpha", "src/util.rs", find_line_no(util, "level_three()", after_anchor="pub fn level_two"), "level_two", "level_three()"),
            "chain_l3_seed": ("alpha", "src/util.rs", find_line_no(util, "shared_seed()", after_anchor="pub fn level_three"), "level_three", "shared_seed()"),
            "beta_foo": ("beta", "src/client.rs", find_line_no(client, "f.run(10)"), "remote_foo_caller", "f.run(10)"),
            "beta_bar": ("beta", "src/client.rs", find_line_no(client, "b.run(20)"), "remote_bar_caller", "b.run(20)"),
            "beta_alias_foo_run": ("beta", "src/client.rs", find_line_no(client, "f.run(7)", after_anchor="pub fn call_aliased_foo_new"), "call_aliased_foo_new", "f.run(7)"),
            "beta_alias_l3": ("beta", "src/client.rs", find_line_no(client, "aliased_level_three()", after_anchor="pub fn call_aliased_util"), "call_aliased_util", "aliased_level_three()"),
            "beta_parse": ("beta", "src/client.rs", find_line_no(client, "parse_config(text)", after_anchor="pub fn cross_file_chain_entry"), "cross_file_chain_entry", "parse_config(text)"),
            "beta_qual_l3": ("beta", "src/client.rs", find_line_no(client, "alpha::util::level_three()", after_anchor="pub fn cross_file_chain_entry"), "cross_file_chain_entry", "alpha::util::level_three()"),
            "gamma_parse": ("gamma", "src/lib.rs", find_line_no(self.files[("gamma", "src/lib.rs")], "alpha::util::parse_config"), "gamma_entry", "parse_config("),
        }
        self.sites = {}
        for key, (repo, path, line, enclosing, token) in raw_sites.items():
            self.sites[key] = {"key": key, "repo": repo, "path": path, "line": line, "enclosing": enclosing, "token": token}

        self.foo_pos_same_repo = ["eng_foo", "both_foo", "exec_foo"]
        self.foo_decoys = ["eng_bar", "both_bar", "exec_bar", "beta_bar"]
        self.bar_pos_same_repo = ["eng_bar", "both_bar", "exec_bar"]
        self.bar_decoys = ["eng_foo", "both_foo", "exec_foo", "beta_foo"]
        self.foo_cross_repo = ["beta_foo"]
        self.foo_aliased_pos = ["beta_alias_foo_run", "local_foo"]
        self.level_three_pos = ["chain_l2_l3", "beta_qual_l3"]
        self.level_three_alias = ["beta_alias_l3"]
        self.parse_config_pos = ["parse_in_chain", "beta_parse", "gamma_parse"]

        self.sites["foo_chain_foo"] = {
            "key": "foo_chain_foo", "repo": "alpha", "path": "src/engine.rs",
            "line": find_line_no(engine, "f.run(8)"), "enclosing": "foo_chain_with_parse", "token": "f.run(8)",
        }
        self.callers_of_def = {
            "foo_run": ["eng_foo", "both_foo", "exec_foo", "local_foo", "foo_chain_foo", "beta_foo", "beta_alias_foo_run"],
            "bar_run": ["eng_bar", "both_bar", "exec_bar", "beta_bar"],
            "level_two": ["chain_l1_l2"],
            "level_three": ["chain_l2_l3", "beta_qual_l3", "beta_alias_l3"],
            "shared_seed": ["chain_l3_seed"],
            "parse_config": ["parse_in_chain", "beta_parse", "gamma_parse"],
        }
        # Typed call edges (caller def key -> callee def key) for traversal oracles.
        self.call_edges = [
            ("level_one", "level_two"),
            ("level_two", "level_three"),
            ("level_three", "shared_seed"),
            ("calls_foo_run", "foo_run"),
            ("calls_both_methods", "foo_run"),
            ("calls_both_methods", "bar_run"),
            ("local_chain_runner", "foo_run"),
            ("foo_chain_with_parse", "foo_run"),
            ("foo_execute", "foo_run"),
            ("bar_execute", "bar_run"),
            ("calls_bar_run", "bar_run"),
            ("remote_foo_caller", "foo_run"),
            ("remote_bar_caller", "bar_run"),
            ("alpha_cycle_a", "alpha_cycle_b"),
            ("alpha_cycle_b", "alpha_cycle_a"),
        ]


def validate_oracle_static(oracle, root=None):
    for (repo, rel), text in oracle.files.items():
        if root is not None:
            full = os.path.join(root, repo, *rel.split("/"))
            require(os.path.isfile(full), f"fixture file missing on disk: {full}")
            with open(full, encoding="utf-8", newline="\n") as fh:
                disk_text = fh.read()
            require(disk_text == text, f"disk text differs from oracle text for {repo}:{rel}")
        lines = text.splitlines()
        for key, spec in oracle.defs.items():
            if spec["path"] == rel and spec["repo"] == repo:
                line = lines[spec["line"] - 1]
                require(spec["name"] in line or spec["qname"].split("::")[-1] in line, f"def {key} line {spec['line']} lacks name: {line}")
    require(oracle.defs["foo_run"]["line"] != oracle.defs["bar_run"]["line"], "Foo::run and Bar::run must be distinct lines")

    types_lines = oracle.files[("alpha", "src/types.rs")].splitlines()
    foo_def_l = oracle.defs["foo_run"]["line"]
    bar_def_l = oracle.defs["bar_run"]["line"]
    require("pub fn run" in types_lines[foo_def_l - 1], "foo_run def line lost signature")
    require("pub fn run" in types_lines[bar_def_l - 1], "bar_run def line lost signature")
    require("self.base + n" in types_lines[foo_def_l], "Foo::run body token missing on expected line")
    require("self.factor * n" in types_lines[bar_def_l], "Bar::run body token missing on expected line")

    def enclosing_impl(line_no):
        for i in range(line_no - 2, -1, -1):
            if types_lines[i].startswith("impl "):
                return types_lines[i]
        return ""

    require("impl Foo" in enclosing_impl(oracle.defs["foo_run"]["line"]), "foo_run oracle line is not inside impl Foo")
    require("impl Bar" in enclosing_impl(oracle.defs["bar_run"]["line"]), "bar_run oracle line is not inside impl Bar")

    for key, s in oracle.sites.items():
        lines = oracle.files[(s["repo"], s["path"])].splitlines()
        require(1 <= s["line"] <= len(lines), f"site {key} line out of range")
        require(s["token"] in lines[s["line"] - 1], f"site {key} token {s['token']!r} not on line {s['line']}: {lines[s['line'] - 1]!r}")

    foo_pos_lines = {(oracle.sites[k]["path"], oracle.sites[k]["line"]) for k in oracle.foo_pos_same_repo}
    foo_decoy_lines = {(oracle.sites[k]["path"], oracle.sites[k]["line"]) for k in oracle.foo_decoys}
    require(not (foo_pos_lines & foo_decoy_lines), f"Foo positive and decoy call lines overlap: {foo_pos_lines & foo_decoy_lines}")


def write_fixture(template_root):
    os.makedirs(template_root, exist_ok=True)
    git_env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Graph AB Fixture",
        GIT_AUTHOR_EMAIL="graph-ab@example.invalid",
        GIT_COMMITTER_NAME="Graph AB Fixture",
        GIT_COMMITTER_EMAIL="graph-ab@example.invalid",
        GIT_AUTHOR_DATE="2024-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2024-01-01T00:00:00Z",
    )
    for repo in REPO_NAMES:
        rdir = os.path.join(template_root, repo)
        for (r, rel), text in FIXTURE_FILES.items():
            if r != repo:
                continue
            full = os.path.join(rdir, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        cmds = [
            ["init", "-q", "-b", "main"],
            ["add", "."],
            ["-c", "user.name=Graph AB Fixture", "-c", "user.email=graph-ab@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture init"],
        ]
        for args in cmds:
            res = subprocess.run(["git", "-C", rdir] + args, env=git_env, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                raise RuntimeError(f"git {args} failed in {rdir}: {res.stderr}")
    oracle = FixtureOracle()
    validate_oracle_static(oracle, template_root)
    return oracle


def git_head(repo_dir):
    res = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
    require(res.returncode == 0, f"git rev-parse failed for {repo_dir}: {res.stderr}")
    return res.stdout.strip()


def clone_fixture_tree(template_root, dest_root):
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)
    shutil.copytree(template_root, dest_root)
    for repo in REPO_NAMES:
        require(
            git_head(os.path.join(template_root, repo)) == git_head(os.path.join(dest_root, repo)),
            f"cloned repo {repo} HEAD mismatch",
        )


# ---------------------------------------------------------------------------
# Legacy result normalization
# ---------------------------------------------------------------------------

DROP_TIMING_KEYS = {"took_ms", "elapsed_ms", "build_ms", "index_build_ms", "elapsed_secs"}


def normalize_legacy(value, roots=()):
    norm_roots = []
    for r in roots:
        if r:
            norm_roots.extend([r, r.replace("\\", "/"), r.replace("/", "\\")])
    norm_roots = sorted(set(norm_roots), key=len, reverse=True)

    def rec(v, path=""):
        if isinstance(v, dict):
            out = {}
            for k, val in v.items():
                if k in DROP_TIMING_KEYS:
                    continue
                out[k] = rec(val, f"{path}.{k}")
            return out
        if isinstance(v, list):
            items = [rec(x, path) for x in v]
            if items and all(isinstance(x, dict) for x in items):
                items.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
            return items
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, str):
            for r in norm_roots:
                v = v.replace(r, "<ROOT>")
            return v
        return v

    return rec(value)


# ---------------------------------------------------------------------------
# MCP stdio client and CLI helpers
# ---------------------------------------------------------------------------


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(f"RPC error {code}: {message}")
        self.code = code
        self.message = message


class ToolFailure(Exception):
    pass


class McpClient:
    def __init__(self, exe, data_dir, cwd, extra_env=None, timeout=60.0):
        self.exe = exe
        self.data_dir = data_dir
        self.timeout = timeout
        os.makedirs(data_dir, exist_ok=True)
        self.err_path = os.path.join(data_dir, "mcp-stderr.log")
        self._err_fh = open(self.err_path, "ab")
        env = dict(os.environ)
        for k in ("INDEXIO_EMBED_BASE", "INDEXIO_REPO", "RUST_LOG"):
            env.pop(k, None)
        env.update({
            "INDEXIO_NO_USAGE": "1",
            "INDEXIO_MCP_FORMAT": "json",
            "INDEXIO_NO_AUTO_ADD": "1",
            "CLAUDE_CONFIG_DIR": os.path.join(data_dir, "isolated-claude-config"),
        })
        os.makedirs(env["CLAUDE_CONFIG_DIR"], exist_ok=True)
        if extra_env:
            env.update(extra_env)
        self.proc = subprocess.Popen(
            [exe, "--data-dir", data_dir, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err_fh,
            cwd=cwd,
            env=env,
        )
        self.q = queue.Queue()
        self._closed = False
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()
        self.rid = 0
        self.initialize()

    def _reader(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.q.put(None)

    def _send(self, msg):
        raw = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

    def call(self, method, params=None, timeout=None):
        self.rid += 1
        rid = self.rid
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"MCP {method} timed out; stderr tail: {self.stderr_tail()}")
            try:
                line = self.q.get(timeout=min(left, 1.0))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise ToolFailure(f"MCP server exited rc={self.proc.returncode} during {method}: {self.stderr_tail()}")
                continue
            if line is None:
                raise ToolFailure(f"MCP server closed stdout during {method}: {self.stderr_tail()}")
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("id") == rid:
                return obj

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def initialize(self):
        self.call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "indexio-graph-ab", "version": "1"},
        })
        self.notify("notifications/initialized")

    def list_tools(self):
        resp = self.call("tools/list", {})
        if "error" in resp:
            raise RpcError(resp["error"].get("code"), resp["error"].get("message"))
        return resp["result"]["tools"]

    def tool_raw(self, name, args):
        try:
            resp = self.call("tools/call", {"name": name, "arguments": args})
        except Exception as e:  # noqa: BLE001
            return False, {"transport_error": str(e)}
        if resp.get("error") is not None:
            return False, {"rpc_error": resp["error"]}
        res = resp.get("result") or {}
        content = res.get("content") or []
        texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        text = texts[0] if len(texts) == 1 else "\n".join(texts)
        parsed = None
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = {"_text": text}
        if res.get("isError"):
            return False, {"isError": True, "payload": parsed}
        return True, parsed

    def tool(self, name, args):
        ok, payload = self.tool_raw(name, args)
        if not ok:
            raise ToolFailure(f"{name}({args}) failed: {json.dumps(payload, default=str)[:800]}")
        return payload

    def stderr_tail(self, limit=1500):
        try:
            with open(self.err_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - limit))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            try:
                self.proc.kill()
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass
        try:
            self._t.join(timeout=2)
        except Exception:  # noqa: BLE001
            pass
        self._err_fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def cli_env(data_dir):
    env = dict(os.environ)
    for k in ("INDEXIO_EMBED_BASE", "INDEXIO_REPO", "RUST_LOG"):
        env.pop(k, None)
    env.update({
        "INDEXIO_NO_USAGE": "1",
        "INDEXIO_NO_AUTO_ADD": "1",
        "CLAUDE_CONFIG_DIR": os.path.join(data_dir, "isolated-claude-config"),
    })
    os.makedirs(env["CLAUDE_CONFIG_DIR"], exist_ok=True)
    return env


def cli_run(exe, data_dir, args, timeout=180):
    cmd = [exe, "--data-dir", data_dir] + list(args)
    res = subprocess.run(cmd, env=cli_env(data_dir), capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise CheckFailure(
            f"CLI failed rc={res.returncode}: {' '.join(cmd)}\nstdout: {res.stdout[-1000:]}\nstderr: {res.stderr[-1500:]}"
        )
    return res


def index_fixture(exe, data_dir, fixture_root):
    for repo in REPO_NAMES:
        cli_run(exe, data_dir, ["index", os.path.join(fixture_root, repo), "--name", repo])


def compact_data(exe, data_dir, max_shards=1):
    cli_run(exe, data_dir, ["compact", "--max-shards", str(max_shards)])


def shard_files(data_dir):
    import glob
    return sorted(glob.glob(os.path.join(data_dir, "shards", "*.cidx")))


# ---------------------------------------------------------------------------
# Schema-adaptive graph caller and response field helpers
# ---------------------------------------------------------------------------


def tool_schemas(tools):
    return {t["name"]: (t.get("inputSchema") or {}) for t in tools if isinstance(t, dict) and "name" in t}


def schema_props(schema):
    return schema.get("properties") or {}


def pick_enum(prop_schema, candidates):
    if not prop_schema:
        return None
    enum = prop_schema.get("enum")
    if enum is None and isinstance(prop_schema.get("items"), dict):
        enum = prop_schema["items"].get("enum")
    if not enum:
        return candidates[0] if candidates else None
    for cand in candidates:
        for val in enum:
            if isinstance(val, str) and val.lower() == cand.lower():
                return val
    return None


def _as_list_val(val, prop_schema):
    if prop_schema and prop_schema.get("type") == "array" and not isinstance(val, list):
        return [val]
    if prop_schema and prop_schema.get("type") == "string" and isinstance(val, list):
        return val[0] if val else None
    return val


def line_span(obj):
    if not isinstance(obj, dict):
        return None, None
    s = obj.get("start_line", obj.get("line"))
    e = obj.get("end_line", obj.get("end"))
    rng = obj.get("range")
    if isinstance(rng, dict):
        s = rng.get("start_line", rng.get("start", s))
        e = rng.get("end_line", rng.get("end", e))
    elif isinstance(rng, (list, tuple)) and rng:
        s = rng[0]
        if len(rng) > 1:
            e = rng[1]
    if s is None and isinstance(obj.get("lines"), (list, tuple)) and obj["lines"]:
        s = obj["lines"][0]
        if len(obj["lines"]) > 1:
            e = obj["lines"][1]
    return (s if isinstance(s, int) else None), (e if isinstance(e, int) else None)


def sym_id_of(s):
    if isinstance(s, dict):
        v = s.get("id") or s.get("symbol_id")
        if isinstance(v, str) and v:
            return v
    return None


def sym_ref_of(s):
    if isinstance(s, dict):
        v = s.get("ref")
        if isinstance(v, str) and v:
            return v
    return None


class GraphCaller:
    def __init__(self, mcp, tools):
        self.mcp = mcp
        self.tools = tools
        self.schemas = tool_schemas(tools)
        self._trav_style = None

    def resolve(self, args):
        return self.mcp.tool("resolve_symbol", args)

    def refs(self, args):
        return self.mcp.tool("find_references", args)

    def _traverse_common(self, direction=None, edge_kind=None, extra=None):
        props = schema_props(self.schemas.get("graph_traverse", {}))
        args = {}
        if direction:
            cand = ["in", "incoming"] if direction == "in" else ["out", "outgoing"]
            val = pick_enum(props.get("direction"), cand)
            if val is not None:
                args["direction"] = val
        if edge_kind:
            cand_map = {
                "calls": ["calls", "call"],
                "imports": ["imports", "import"],
                "containment": ["containment", "contains"],
                "implements": ["inheritance", "implements", "implement", "inherit", "inherits"],
                "references": ["references", "reference", "refs"],
            }
            val = pick_enum(props.get("edge_types"), cand_map.get(edge_kind, [edge_kind]))
            if val is not None:
                lv = _as_list_val(val, props.get("edge_types"))
                if lv is not None:
                    args["edge_types"] = lv
        if extra:
            args.update(extra)
        return args

    def traverse(self, selectors, direction=None, edge_kind=None, extra=None, single=False):
        """selectors: list of selector dicts such as [{"id": ...}] or [{"symbol": ...}]."""
        if isinstance(selectors, dict):
            selectors = [selectors]
        common = self._traverse_common(direction, edge_kind, extra)
        props = schema_props(self.schemas.get("graph_traverse", {}))

        obj_forms = []
        for sel in selectors:
            opts = [sel]
            sid = sym_id_of(sel) or (sel.get("id") if isinstance(sel.get("id"), str) else None)
            sref = sel.get("ref") if isinstance(sel.get("ref"), str) else None
            if sid:
                opts.append(sid)
            elif sref:
                opts.append(sref)
            elif isinstance(sel.get("symbol"), str):
                opts.append(sel["symbol"])
            obj_forms.append(opts)

        candidates = []
        has_start = "start" in props or ("starts" not in props)
        has_starts = "starts" in props or ("start" not in props)
        if single and has_start:
            n_forms = len(obj_forms[0])
            for fi in range(n_forms):
                candidates.append(("start", fi, {"start": obj_forms[0][fi], **common}))
        if has_starts:
            n_forms = min(len(o) for o in obj_forms) if obj_forms else 1
            for fi in range(n_forms):
                candidates.append(("starts", fi, {"starts": [o[min(fi, len(o) - 1)] for o in obj_forms], **common}))
        if not single and has_start:
            for fi in range(len(obj_forms[0])):
                candidates.append(("start", fi, {"start": obj_forms[0][fi], **common}))
        if not candidates:
            candidates = [("starts", 0, {"starts": selectors, **common})]

        if self._trav_style is not None:
            candidates.sort(key=lambda c: 0 if (c[0], c[1]) == self._trav_style else 1)

        errors = []
        for kind, fi, args in candidates:
            ok, payload = self.mcp.tool_raw("graph_traverse", args)
            if ok and isinstance(payload, dict) and "nodes" in payload and "edges" in payload:
                self._trav_style = (kind, fi)
                return payload
            errors.append({"args": args, "err": payload if not ok else sorted(payload.keys()) if isinstance(payload, dict) else str(payload)})
        raise CheckFailure(f"graph_traverse rejected all selector forms: {json.dumps(errors, default=str)[:1200]}")

    def impact(self, args):
        return self.mcp.tool("impact_of_symbol", args)

    def read_span(self, args):
        return self.mcp.tool("read_span", args)


# ---------------------------------------------------------------------------
# Legacy compatibility suite
# ---------------------------------------------------------------------------

def default_legacy_coords(oracle):
    return {
        "foo_line": oracle.defs["foo_run"]["line"],
        "bar_line": oracle.defs["bar_run"]["line"],
        "eng_foo_line": oracle.sites["eng_foo"]["line"],
        "eng_bar_call_line": oracle.sites["eng_bar"]["line"],
        "l1_l2_line": oracle.sites["chain_l1_l2"]["line"],
        "body_text": "        self.base + n",
    }


def edited_legacy_coords(applied):
    return {
        "foo_line": applied["foo_line"],
        "bar_line": applied["bar_line"],
        "eng_foo_line": applied["eng_foo_line"],
        "eng_bar_call_line": applied["both_bar_line"],
        "l1_l2_line": applied["l1_l2_line"],
        "body_text": "        self.base + n + 1",
    }


def impact_diff_sample(oracle, coords=None):
    c = coords or default_legacy_coords(oracle)
    body_line = c["foo_line"] + 1
    body_text = c["body_text"]
    return (
        "--- a/src/types.rs\n+++ b/src/types.rs\n"
        f"@@ -{body_line},1 +{body_line},1 @@\n"
        f"-{body_text}\n+{body_text} + 1\n"
    )


def legacy_cases(oracle, coords=None):
    c = coords or default_legacy_coords(oracle)
    return [
        ("find_symbol_run", "find_symbol", {"name": "run"}),
        ("find_symbol_foo", "find_symbol", {"name": "Foo"}),
        ("find_symbol_parse_config", "find_symbol", {"name": "parse_config"}),
        ("who_calls_run", "who_calls", {"name": "run"}),
        ("who_calls_level_two", "who_calls", {"name": "level_two"}),
        ("file_outline_types", "file_outline", {"repo": "alpha", "path": "src/types.rs"}),
        ("file_outline_engine", "file_outline", {"repo": "alpha", "path": "src/engine.rs"}),
        ("read_span_types_foo", "read_span", {"repo": "alpha", "path": "src/types.rs", "start": c["foo_line"], "end": c["foo_line"] + 2}),
        ("impact_names_run_d1", "impact_of_symbol", {"names": ["run"], "depth": 1}),
        ("impact_names_level_three", "impact_of_symbol", {"names": ["level_three"], "depth": 2}),
        ("impact_of_diff_types", "impact_of_diff", {"repo": "alpha", "diff": impact_diff_sample(oracle, c), "depth": 2}),
        ("list_files_rs", "list_files", {"pattern": "**/*.rs"}),
        ("code_search_lexical_parse", "code_search", {"query": "parse_config", "mode": "lexical", "limit": 20}),
        ("code_grep_pub_fn_run", "code_grep", {"pattern": "pub fn run"}),
        ("find_symbol_py_helper", "find_symbol", {"name": "py_helper"}),
        ("find_symbol_ts_helper", "find_symbol", {"name": "tsHelper"}),
        ("who_calls_py_helper", "who_calls", {"name": "py_helper"}),
        ("who_calls_ts_helper", "who_calls", {"name": "tsHelper"}),
        ("file_outline_py_calc", "file_outline", {"repo": "alpha", "path": "py/calc.py"}),
        ("file_outline_ts_util", "file_outline", {"repo": "beta", "path": "web/util.ts"}),
        ("read_span_py_helper", "read_span", {"repo": "alpha", "path": "py/calc.py", "start": 1, "end": 2}),
        ("code_search_lexical_ts_helper", "code_search", {"query": "tsHelper", "mode": "lexical", "limit": 20}),
        ("code_grep_def_py_helper", "code_grep", {"pattern": "def py_helper"}),
        ("list_files_python", "list_files", {"pattern": "**/*.py"}),
        ("list_files_ts", "list_files", {"pattern": "**/*.ts"}),
    ]


def run_legacy_suite(mcp, oracle, coords=None):
    return {cid: mcp.tool(tool, args) for cid, tool, args in legacy_cases(oracle, coords)}


def legacy_oracle_checks(oracle, out, coords=None):
    req = require
    c = coords or default_legacy_coords(oracle)
    foo_line, bar_line = c["foo_line"], c["bar_line"]
    fs_run = out["find_symbol_run"]
    req(isinstance(fs_run, list), f"find_symbol JSON should be a list, got {type(fs_run)}")
    fs_lines = {h["line"] for h in fs_run if h.get("path") == "src/types.rs" and h.get("repo") == "alpha"}
    req(foo_line in fs_lines and bar_line in fs_lines,
        f"find_symbol('run') missed Foo/Bar run lines: {fs_lines} (expected {foo_line}, {bar_line})")

    wc_run = out["who_calls_run"]
    req(isinstance(wc_run, list), "who_calls JSON should be a list")
    wc_pairs = {(h.get("repo"), h.get("path"), h.get("line")) for h in wc_run}
    req(("alpha", "src/engine.rs", c["eng_foo_line"]) in wc_pairs,
        f"legacy who_calls('run') missed Foo call line {c['eng_foo_line']}")
    req(("alpha", "src/engine.rs", c["eng_bar_call_line"]) in wc_pairs,
        f"legacy who_calls('run') missed second engine run call line {c['eng_bar_call_line']} (expected broad name collision)")

    wc_l2 = out["who_calls_level_two"]
    req(any(h.get("repo") == "alpha" and h.get("path") == "src/engine.rs" and h.get("line") == c["l1_l2_line"] for h in wc_l2),
        f"who_calls('level_two') missed level_one caller: {wc_l2}")

    outline = out["file_outline_types"]
    names = {i.get("name") for i in outline.get("items", [])}
    req({"Foo", "Bar", "run"} <= names, f"outline of types.rs missing symbols: {names}")

    span = out["read_span_types_foo"]
    req("pub fn run" in span.get("text", ""), f"read_span did not return Foo::run body: {span}")

    imp3 = out["impact_names_level_three"]
    sites3 = imp3.get("sites", []) if isinstance(imp3, dict) else []
    req(len(sites3) >= 2 and any(s.get("caller") == "level_two" for s in sites3),
        f"impact_of_symbol(level_three) missing callers: {imp3}")

    diff_res = out["impact_of_diff_types"]
    if isinstance(diff_res, dict) and "changed" in diff_res:
        req(any(c.get("name") == "run" for c in diff_res.get("changed", [])), f"impact_of_diff missed run: {diff_res.get('changed')}")

    fs_py = out["find_symbol_py_helper"]
    req(isinstance(fs_py, list) and any(h.get("path") == "py/calc.py" for h in fs_py), f"find_symbol py_helper missing: {fs_py}")
    fs_ts = out["find_symbol_ts_helper"]
    req(isinstance(fs_ts, list) and any(h.get("path") == "web/util.ts" for h in fs_ts), f"find_symbol tsHelper missing: {fs_ts}")
    req(isinstance(out["who_calls_py_helper"], list) and any(h.get("path") == "py/calc.py" for h in out["who_calls_py_helper"]),
        f"who_calls py_helper missing py_caller: {out['who_calls_py_helper']}")
    req(isinstance(out["who_calls_ts_helper"], list) and any(h.get("path") == "web/util.ts" for h in out["who_calls_ts_helper"]),
        f"who_calls tsHelper missing tsCaller: {out['who_calls_ts_helper']}")
    py_items = {i.get("name") for i in out["file_outline_py_calc"].get("items", [])}
    ts_items = {i.get("name") for i in out["file_outline_ts_util"].get("items", [])}
    req({"py_helper", "py_caller"} <= py_items, f"py outline missing functions: {py_items}")
    req({"tsHelper", "tsCaller"} <= ts_items, f"ts outline missing functions: {ts_items}")
    req("def py_helper" in out["read_span_py_helper"].get("text", ""), f"py read_span wrong text: {out['read_span_py_helper']}")
    lex_ts = out["code_search_lexical_ts_helper"].get("hits", [])
    req(any(h.get("path") == "web/util.ts" for h in lex_ts), f"lexical search tsHelper missing: {lex_ts}")
    grep_py = out["code_grep_def_py_helper"].get("hits", [])
    req(any(h.get("path") == "py/calc.py" for h in grep_py), f"code_grep def py_helper missing: {grep_py}")
    req(any(f.get("path") == "py/calc.py" for f in out["list_files_python"].get("files", [])), "list_files **/*.py missed calc.py")
    req(any(f.get("path") == "web/util.ts" for f in out["list_files_ts"].get("files", [])), "list_files **/*.ts missed util.ts")


# ---------------------------------------------------------------------------
# Tool schema contracts
# ---------------------------------------------------------------------------


def always_load_set(tools):
    return {t["name"] for t in tools if (t.get("_meta") or {}).get("anthropic/alwaysLoad") is True}


def check_control_tools(tools):
    names = {t["name"] for t in tools}
    require(set(LEGACY_TOOLS) <= names, f"control missing legacy tools: {set(LEGACY_TOOLS) - names}")
    require(not (set(NEW_TOOLS) & names), f"control unexpectedly has graph tools: {set(NEW_TOOLS) & names}")
    require(always_load_set(tools) == ALWAYS_LOAD, f"control alwaysLoad set mismatch: {always_load_set(tools)}")
    for t in tools:
        require(t.get("inputSchema", {}).get("type") == "object", f"tool {t.get('name')} inputSchema not object type")


def check_code_search_additive(old_schema, new_schema):
    old_schema = old_schema or {}
    new_schema = new_schema or {}
    require(new_schema.get("type") == old_schema.get("type"), "code_search inputSchema type changed")
    old_extra = {k: v for k, v in old_schema.items() if k not in ("properties", "required", "description")}
    new_extra = {k: v for k, v in new_schema.items() if k not in ("properties", "required", "description")}
    require(old_extra == new_extra, f"code_search inputSchema constraints changed: {old_extra} -> {new_extra}")
    old_req = old_schema.get("required") or []
    new_req = new_schema.get("required") or []
    require(set(old_req) == set(new_req), f"code_search required fields changed: {old_req} -> {new_req}")

    strip = lambda d: {pk: pv for pk, pv in (d or {}).items() if pk != "description"}
    for k, v in schema_props(old_schema).items():
        nv = schema_props(new_schema).get(k)
        require(nv is not None, f"code_search legacy property {k} removed")
        a, b = dict(v or {}), dict(nv or {})
        oe, ne = a.pop("enum", None), b.pop("enum", None)
        require(strip(a) == strip(b), f"code_search legacy property {k} type/constraints changed")
        if oe is not None or ne is not None:
            require(isinstance(oe, list) and isinstance(ne, list), f"code_search {k} enum added/removed")
            if k == "mode":
                missing = set(oe) - set(ne)
                added = set(ne) - set(oe)
                require(not missing, f"code_search mode enum values removed: {sorted(missing)}")
                require(added <= {"graph"}, f"code_search mode enum gained non-graph values: {sorted(added)}")
            else:
                require(oe == ne, f"code_search {k} enum changed: {oe} -> {ne}")


def check_impact_of_diff_additive(old_schema, new_schema):
    old_schema = old_schema or {}
    new_schema = new_schema or {}
    require(new_schema.get("type") == old_schema.get("type"), "impact_of_diff inputSchema type changed")
    old_extra = {k: v for k, v in old_schema.items() if k not in ("properties", "required", "description")}
    new_extra = {k: v for k, v in new_schema.items() if k not in ("properties", "required", "description")}
    require(old_extra == new_extra, f"impact_of_diff inputSchema constraints changed: {old_extra} -> {new_extra}")
    old_req = old_schema.get("required") or []
    new_req = new_schema.get("required") or []
    require(set(old_req) == set(new_req), f"impact_of_diff required fields changed: {old_req} -> {new_req}")

    op = schema_props(old_schema)
    np = schema_props(new_schema)
    for k in new_req:
        require(k in old_req, f"impact_of_diff field {k} newly made required")
    for k, v in op.items():
        nv = np.get(k)
        require(nv is not None, f"impact_of_diff legacy property {k} removed")
        a, b = dict(v or {}), dict(nv or {})
        om, nm = a.pop("maximum", None), b.pop("maximum", None)
        a.pop("description", None)
        b.pop("description", None)
        require(a == b, f"impact_of_diff legacy property {k} type/minimum/enum/constraints changed")
        if om is None:
            if nm is not None:
                require(isinstance(nm, (int, float)) and not isinstance(nm, bool),
                        f"impact_of_diff {k} maximum must be numeric: {nm!r}")
        else:
            require(nm is not None, f"impact_of_diff {k} existing maximum ceiling removed")
            require(isinstance(nm, (int, float)) and not isinstance(nm, bool) and nm <= om,
                    f"impact_of_diff {k} maximum ceiling loosened: {om} -> {nm}")


def check_variant_tools(old_tools, new_tools):
    old_by = {t["name"]: t for t in old_tools}
    new_by = {t["name"]: t for t in new_tools}
    names = set(new_by)
    require(set(LEGACY_TOOLS) <= names, f"variant missing legacy tools: {set(LEGACY_TOOLS) - names}")
    require(set(NEW_TOOLS) <= names, f"variant missing new graph tools: {set(NEW_TOOLS) - names}")
    require(always_load_set(new_tools) == ALWAYS_LOAD, f"variant alwaysLoad set changed: {always_load_set(new_tools)}")
    for n in NEW_TOOLS:
        require(not (new_by[n].get("_meta") or {}).get("anthropic/alwaysLoad"), f"new tool {n} must stay deferred")

    for name, ot in old_by.items():
        nt = new_by.get(name)
        require(nt is not None, f"legacy tool {name} removed")
        require((ot.get("_meta") or {}) == (nt.get("_meta") or {}), f"legacy tool {name} _meta changed")
        op = schema_props(ot.get("inputSchema") or {})
        np = schema_props(nt.get("inputSchema") or {})
        if name not in ("read_span", "impact_of_symbol", "code_search", "impact_of_diff"):
            require((ot.get("inputSchema") or {}) == (nt.get("inputSchema") or {}), f"legacy tool {name} schema changed")
        elif name == "code_search":
            check_code_search_additive(ot.get("inputSchema") or {}, nt.get("inputSchema") or {})
        elif name == "impact_of_diff":
            check_impact_of_diff_additive(ot.get("inputSchema") or {}, nt.get("inputSchema") or {})
        elif name == "read_span":
            for k, v in op.items():
                nv = np.get(k)
                strip = lambda d: {pk: pv for pk, pv in (d or {}).items() if pk != "description"}
                require(nv is not None and strip(nv) == strip(v), f"read_span legacy property {k} type/constraints changed")
            require("id" in np and "ref" in np, f"read_span missing id/ref properties: {sorted(np)}")
            nreq = (nt.get("inputSchema") or {}).get("required") or []
            require("path" not in nreq, f"read_span still requires path alongside id/ref: {nreq}")
        elif name == "impact_of_symbol":
            strip = lambda d: {pk: pv for pk, pv in (d or {}).items() if pk != "description"}
            require("names" in np and strip(np["names"]) == strip(op.get("names")), "impact_of_symbol legacy names property changed")
            require("targets" in np and "symbol_ids" in np, f"impact_of_symbol missing targets/symbol_ids: {sorted(np)}")

    for name in ("resolve_symbol", "find_references"):
        req = (new_by[name].get("inputSchema") or {}).get("required") or []
        require(len(req) <= 1, f"{name} inputSchema requires multiple selectors at once: {req}")
    trav_req = (new_by["graph_traverse"].get("inputSchema") or {}).get("required") or []
    require(not ("start" in trav_req and "starts" in trav_req), f"graph_traverse requires both start and starts: {trav_req}")

    resolve_p = schema_props(new_by["resolve_symbol"]["inputSchema"])
    for k in ("id", "ref", "symbol", "repo", "path", "line", "kind", "limit"):
        require(k in resolve_p, f"resolve_symbol schema missing {k}")

    ref_p = schema_props(new_by["find_references"]["inputSchema"])
    for k in ("id", "ref", "symbol", "repo", "path", "line", "kind", "scope", "include_heuristic", "offset", "limit"):
        require(k in ref_p, f"find_references schema missing {k}")
    require("ref_kind" in ref_p or "ref_kinds" in ref_p, "find_references schema missing ref_kind/ref_kinds filter")

    trav_p = schema_props(new_by["graph_traverse"]["inputSchema"])
    require("starts" in trav_p or "start" in trav_p, "graph_traverse schema has neither starts nor start")
    for k in ("edge_types", "direction", "depth", "scope", "include_heuristic", "max_nodes", "max_edges", "max_fanout", "offset", "limit"):
        require(k in trav_p, f"graph_traverse schema missing {k}")


# ---------------------------------------------------------------------------
# Variant graph oracles
# ---------------------------------------------------------------------------


def is_resolved(r):
    return isinstance(r, dict) and r.get("resolved") is True and isinstance(r.get("symbol"), dict) and not r.get("ambiguous")


def is_ambiguous(r):
    return (
        isinstance(r, dict)
        and r.get("ambiguous") is True
        and isinstance(r.get("candidates"), list)
        and len(r["candidates"]) >= 2
        and not r.get("symbol")
    )


def sym_line_ok(s, expected_line):
    start, end = line_span(s)
    if start is None:
        return False
    if start == expected_line:
        return True
    return end is not None and start <= expected_line <= end


def sym_path_of(s):
    p = s.get("path")
    if isinstance(p, str):
        return p.replace("\\", "/")
    return None


def ref_loc(r):
    return (r.get("repo"), r.get("path"), r.get("line"))


def ref_at_site(r, s):
    return r.get("repo") == s["repo"] and r.get("path") == s["path"] and r.get("line") == s["line"]


def enclosing_matches(enc, name):
    if isinstance(enc, str):
        return enc == name or enc.endswith("::" + name)
    if isinstance(enc, dict):
        for k in ("qualified_name", "name", "qname"):
            v = enc.get(k)
            if isinstance(v, str) and (v == name or v.endswith("::" + name)):
                return True
    return False


def node_blob(n):
    if not isinstance(n, dict):
        return {}
    out = dict(n)
    for k in ("symbol", "node"):
        if isinstance(n.get(k), dict):
            merged = dict(n[k])
            merged.update(out)
            out = merged
    return out


def node_matches_def(n, spec, known_id=None):
    b = node_blob(n)
    nid = sym_id_of(b) or (b.get("id") if isinstance(b.get("id"), str) else None)
    if known_id and nid == known_id:
        return True
    bpath = b.get("path")
    if isinstance(bpath, str):
        bpath = bpath.replace("\\", "/")
    nstart, nend = line_span(b)
    qname = b.get("qualified_name") or b.get("qname") or ""
    name = b.get("name") or ""

    if bpath and spec.get("path") and bpath != spec["path"]:
        return False
    if spec.get("qname") and "::" in spec["qname"] and isinstance(qname, str) and qname:
        if qname.endswith(spec["qname"]):
            return True
    if bpath and bpath == spec["path"] and nstart is not None:
        return nstart == spec["line"] or (nend is not None and nstart <= spec["line"] <= nend)
    if spec.get("name") and (name == spec["name"] or (isinstance(qname, str) and qname.endswith("::" + spec["name"]))):
        # Only unique non-method names are safe to match by bare name alone.
        return "::" not in spec.get("qname", "") and spec["name"] not in ("run", "new", "execute")
    return False


def nodes_have_def(nodes, spec, known_id=None):
    return any(node_matches_def(n, spec, known_id) for n in nodes)


def nodes_have_fn(nodes, fn_name):
    for n in nodes:
        b = node_blob(n)
        nm = b.get("name")
        qn = b.get("qualified_name") or b.get("qname") or ""
        if nm == fn_name or (isinstance(qn, str) and qn.endswith("::" + fn_name)):
            return True
    return False


def check_ref_fields(refs, ctx_label=""):
    require(isinstance(refs, list), f"{ctx_label} references is not a list: {type(refs)}")
    required = ("repo", "path", "line", "col", "ref_kind", "enclosing", "resolved_by")
    for i, r in enumerate(refs):
        require(isinstance(r, dict), f"{ctx_label} ref[{i}] not object")
        missing = [k for k in required if k not in r]
        require(not missing, f"{ctx_label} ref[{i}] missing fields {missing}: {r}")
        require(isinstance(r["line"], int) and r["line"] >= 1, f"{ctx_label} ref[{i}] bad line: {r}")
        require(isinstance(r["col"], int) and r["col"] >= 0, f"{ctx_label} ref[{i}] bad col: {r}")
        require(isinstance(r["ref_kind"], str) and r["ref_kind"], f"{ctx_label} ref[{i}] bad ref_kind: {r}")
        require(isinstance(r["resolved_by"], str) and r["resolved_by"], f"{ctx_label} ref[{i}] bad resolved_by: {r}")


def check_traverse_envelope(r, label):
    for k in ("starts", "nodes", "edges", "truncated", "fallback_used"):
        require(k in r, f"{label} graph_traverse missing {k}: keys={sorted(r.keys()) if isinstance(r, dict) else type(r)}")
    require(isinstance(r["starts"], list), f"{label} starts not list")
    require(isinstance(r["nodes"], list), f"{label} nodes not list")
    require(isinstance(r["edges"], list), f"{label} edges not list")
    require(isinstance(r["truncated"], bool), f"{label} truncated not bool")
    require(isinstance(r["fallback_used"], bool), f"{label} fallback_used not bool")


def refs_with_scope_fallback(g, base_args, want_pred):
    """Try default scope first, then common cross-repo scope values; return best matching response."""
    tried = []
    ok_resp = None
    best = None
    best_count = -1

    candidates = [dict(base_args)]
    scope_prop = schema_props(g.schemas.get("find_references", {})).get("scope")
    enum = (scope_prop or {}).get("enum") or []
    scope_vals = []
    for v in ["all"] + list(enum) + ["cross_repo", "all_repos", "workspace"]:
        if isinstance(v, str) and v not in scope_vals:
            scope_vals.append(v)
    for sv in scope_vals:
        a = dict(base_args)
        a["scope"] = sv
        candidates.append(a)

    for a in candidates:
        ok, r = g.mcp.tool_raw("find_references", a)
        if not ok or not isinstance(r, dict):
            tried.append({"args": a, "err": r})
            continue
        refs = r.get("references")
        if not isinstance(refs, list):
            continue
        if want_pred(r):
            return r, tried
        if len(refs) > best_count:
            best_count = len(refs)
            best = r
        if a.get("scope") is None and ok_resp is None:
            ok_resp = r
    return best or ok_resp or {"references": []}, tried


def run_line_containment_checks(g, oracle, ctx, rec, group="variant_resolve"):
    """Finding 1 regression: line= must match only definitions containing that line (sl <= line <= el)."""
    types = ALPHA_TYPES
    foo_l = oracle.defs["foo_run"]["line"]
    bar_l = oracle.defs["bar_run"]["line"]
    gap_l = find_line_no(types, "impl Bar {")
    require(gap_l > foo_l + 2 and gap_l < bar_l - 1, f"impl Bar line {gap_l} not in gap between Foo::run and Bar::run")

    def line_in_span(s, line_no):
        st, en = line_span(s)
        return st is not None and st <= line_no and (en if en is not None else st) >= line_no

    def start_line_exact():
        for label, ln in (("bar", bar_l), ("foo", foo_l)):
            r = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": ln})
            require(is_resolved(r), f"line={ln} ({label}::run start) was not uniquely resolved: {json.dumps(r)[:500]}")
            s = r["symbol"]
            require(sym_path_of(s) == "src/types.rs", f"line={ln} returned wrong path: {sym_path_of(s)}")
            st, en = line_span(s)
            require(st == ln and (en is None or en >= ln), f"line={ln} returned non-containing span {st}..{en}")
            if ctx.get("foo_id") and ctx.get("bar_id"):
                want_id = ctx["bar_id"] if label == "bar" else ctx["foo_id"]
                other_id = ctx["foo_id"] if label == "bar" else ctx["bar_id"]
                require(sym_id_of(s) == want_id and sym_id_of(s) != other_id,
                        f"line={ln} returned wrong symbol id {sym_id_of(s)} (expected {want_id}, not {other_id})")

    rec.run("resolve_line_exact_start_selects_only_containing_def", group, start_line_exact)

    def body_line_exact():
        # Body lines foo_l+1 (self.base + n) and bar_l+1 (self.factor * n) are strictly inside their own method.
        for label, body_ln, want_start in (("bar", bar_l + 1, bar_l), ("foo", foo_l + 1, foo_l)):
            r = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": body_ln})
            require(is_resolved(r), f"line={body_ln} ({label} body) returned ambiguous/unresolved instead of one definition: {json.dumps(r)[:600]}")
            s = r["symbol"]
            st, en = line_span(s)
            require(line_in_span(s, body_ln) and st == want_start,
                    f"line={body_ln} returned span {st}..{en} which does not start at {label}::run ({want_start})")
            other_start = foo_l if label == "bar" else bar_l
            require(st != other_start, f"line={body_ln} matched earlier {label}-other definition at {st} (start_line<=line bug)")
            if ctx.get("foo_id") and ctx.get("bar_id"):
                want_id = ctx["bar_id"] if label == "bar" else ctx["foo_id"]
                require(sym_id_of(s) == want_id, f"line={body_ln} resolved wrong method id")

    rec.run("resolve_line_body_line_selects_only_containing_def", group, body_line_exact)

    def non_containing_gap_line():
        ok, r = g.mcp.tool_raw("resolve_symbol", {"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": gap_l})
        if not ok:
            return f"gap line rejected with selector error (acceptable): {str(r)[:120]}"
        require(isinstance(r, dict) and not is_resolved(r) and not r.get("symbol"),
                f"line={gap_l} (outside any run definition) resolved to a symbol: {json.dumps(r)[:500]}")
        return f"line={gap_l} resolved=False"

    rec.run("resolve_line_outside_definition_does_not_match", group, non_containing_gap_line)


def is_module_node_dict(n):
    b = node_blob(n)
    if b.get("kind") == "module":
        return True
    nid = b.get("id") or sym_id_of(b)
    return isinstance(nid, str) and re.fullmatch(r"m[0-9a-fA-F]{8,}", nid) is not None


def run_module_handle_checks(g, oracle, ctx, rec, group="variant_modules"):
    """Finding 4 regression: every module id/ref emitted by import traversal resolves and works in read_span."""
    module_nodes = {}

    def collect_module_handles():
        starts = []
        if ctx.get("level_one_id"):
            starts.append({"id": ctx["level_one_id"]})
        starts += [
            {"symbol": "level_one", "repo": "alpha"},
            {"symbol": "call_aliased_util", "repo": "beta"},
            {"symbol": "cross_file_chain_entry", "repo": "beta"},
        ]
        envelopes_ok = 0
        for sel in starts:
            for direction in ("out", "in"):
                tr = g.traverse(sel, direction=direction, edge_kind="imports",
                                extra={"scope": "all", "depth": 2, "limit": 200})
                check_traverse_envelope(tr, f"imports-mod-{direction}")
                envelopes_ok += 1
                for n in list(tr["nodes"]) + list(tr.get("starts", [])):
                    if not is_module_node_dict(n):
                        continue
                    b = node_blob(n)
                    mid = b.get("id") or sym_id_of(b)
                    if isinstance(mid, str) and mid:
                        rec_entry = dict(b)
                        module_nodes[mid] = rec_entry
        require(envelopes_ok >= 1, "no import traversals succeeded")
        require(len(module_nodes) >= 1,
                "import traversal emitted zero module nodes; cannot verify module handle follow-ups (non-vacuity check)")
        return f"{len(module_nodes)} distinct module nodes from {envelopes_ok} import traversals"

    rec.run("import_traverse_emits_module_nodes_nonvacuous", group, collect_module_handles)

    resolved_module_ids = {}

    def module_ids_resolve():
        require(module_nodes, "module nodes were not collected")
        failures = []
        for mid, mnode in sorted(module_nodes.items()):
            r = g.resolve({"id": mid})
            if not is_resolved(r):
                failures.append(f"resolve(id={mid[:12]}..., ref={mnode.get('ref')}) not resolved: {str(r)[:180]}")
                continue
            got_id = sym_id_of(r["symbol"])
            if got_id != mid:
                failures.append(f"resolve(id={mid}) returned different symbol id {got_id}")
                continue
            resolved_module_ids[mid] = sym_id_of(r["symbol"])
            mpath = mnode.get("path")
            rpath = sym_path_of(r["symbol"])
            if mpath and rpath and rpath != mpath:
                failures.append(f"module id {mid} resolved to path {rpath} != {mpath}")
        require(not failures, f"{len(failures)}/{len(module_nodes)} module IDs failed resolve_symbol(id): " + " | ".join(failures[:4]))
        return f"{len(resolved_module_ids)} module ids resolved"

    rec.run("module_ids_resolve_via_resolve_symbol", group, module_ids_resolve)

    def module_refs_resolve():
        require(module_nodes, "module nodes were not collected")
        with_ref = [(mid, m.get("ref")) for mid, m in module_nodes.items() if isinstance(m.get("ref"), str) and m.get("ref")]
        require(with_ref, "module nodes emitted by traversal carried no ref handles")
        failures = []
        for mid, mref in with_ref:
            r = g.resolve({"ref": mref})
            if not is_resolved(r):
                failures.append(f"resolve(ref={mref}) not resolved: {str(r)[:180]}")
                continue
            got_id = sym_id_of(r["symbol"])
            if got_id != mid:
                failures.append(f"resolve(ref={mref}) returned id {got_id} != module id {mid}")
        require(not failures, f"{len(failures)}/{len(with_ref)} module refs failed resolve_symbol(ref): " + " | ".join(failures[:4]))
        return f"{len(with_ref)} module refs resolved"

    rec.run("module_refs_resolve_via_resolve_symbol", group, module_refs_resolve)

    def module_ids_read_span():
        require(module_nodes, "module nodes were not collected")
        failures = []
        ref_span_ok = 0
        for mid, mnode in sorted(module_nodes.items()):
            ok, r = g.mcp.tool_raw("read_span", {"id": mid})
            if not ok or not isinstance(r, dict) or not isinstance(r.get("text"), str) or not r["text"].strip():
                failures.append(f"read_span(id={mid}) failed/empty: {str(r)[:200]}")
            elif mnode.get("path") and r.get("path") and str(r["path"]).replace("\\", "/") != str(mnode["path"]).replace("\\", "/"):
                failures.append(f"read_span(id={mid}) path {r.get('path')} != module path {mnode.get('path')}")
            mref = mnode.get("ref")
            if isinstance(mref, str) and mref:
                ok2, r2 = g.mcp.tool_raw("read_span", {"ref": mref})
                if ok2 and isinstance(r2, dict) and isinstance(r2.get("text"), str) and r2["text"].strip():
                    ref_span_ok += 1
        require(not failures, f"{len(failures)} module id read_span follow-ups failed: " + " | ".join(failures[:4]))
        return f"{len(module_nodes)} module ids readable via read_span (module ref spans supported: {ref_span_ok})"

    rec.run("module_ids_work_with_read_span", group, module_ids_read_span)


def run_island_empty_ref_checks(g, oracle, rec, group="empty_graph_coverage"):
    """An empty graph (graph-backed doc with 0 incoming refs) must report fallback_used=False and empty references."""
    st = {}

    def resolve_island():
        spec = oracle.defs["island"]
        r = g.resolve({"symbol": spec["name"], "repo": spec["repo"], "path": spec["path"], "line": spec["line"]})
        require(is_resolved(r), f"uncalled island symbol did not resolve: {str(r)[:400]}")
        st["id"] = sym_id_of(r["symbol"])
        require(st["id"], "island symbol missing id")

    rec.run("uncalled_island_symbol_resolves", group, resolve_island)

    def island_empty_refs_no_fallback():
        require(st.get("id"), "island id unavailable")
        r = g.refs({"id": st["id"], "limit": 50})
        require(isinstance(r.get("references"), list) and r["references"] == [],
                f"uncalled island returned non-empty references: {str(r.get('references'))[:400]}")
        require("fallback_used" in r and r["fallback_used"] is False,
                f"graph-backed symbol with 0 references reported fallback/missing coverage: fallback_used={r.get('fallback_used')}, coverage={r.get('coverage')}")
        sym = r.get("symbol") or {}
        if isinstance(sym, dict) and "graph_backed" in sym:
            require(sym["graph_backed"] is True, f"island symbol not marked graph_backed after variant index: {sym}")
        if "ambiguous" in r:
            require(r["ambiguous"] is False, f"island find_references reported ambiguous: {r.get('ambiguous')}")

    rec.run("empty_graph_zero_refs_fallback_used_false", group, island_empty_refs_no_fallback)

    def island_traverse_empty_no_fallback():
        require(st.get("id"), "island id unavailable")
        tr = g.traverse({"id": st["id"]}, direction="in", edge_kind="calls", extra={"depth": 2})
        check_traverse_envelope(tr, "island-traverse")
        require(tr["fallback_used"] is False, "graph-backed uncalled island traverse reported fallback_used=True")
        require(tr["truncated"] is False, "island traverse unexpectedly truncated")
        require(len(tr["edges"]) == 0, f"uncalled island incoming call walk returned edges: {tr['edges'][:3]}")

    rec.run("empty_graph_traverse_empty_edges_no_fallback", group, island_traverse_empty_no_fallback)


def run_resolve_checks(g, oracle, rec, group="variant_resolve"):
    ctx = {}

    def ambiguous_run():
        r = g.resolve({"symbol": "run", "repo": "alpha", "limit": 20})
        require(is_ambiguous(r), f"expected ambiguous candidates for bare run, got {json.dumps(r)[:600]}")
        require("resolved" in r, "resolve_symbol response missing resolved key")
        lines = set()
        for c in r["candidates"]:
            if not isinstance(c, dict):
                continue
            cp = sym_path_of(c)
            start, _ = line_span(c)
            if cp and cp.endswith("src/types.rs") and start is not None:
                lines.add(start)
        exp_foo = oracle.defs["foo_run"]["line"]
        exp_bar = oracle.defs["bar_run"]["line"]
        require(exp_foo in lines and exp_bar in lines, f"ambiguous candidates missing Foo/Bar lines ({exp_foo}, {exp_bar}): {lines}")
        return f"candidates={len(r['candidates'])}"

    rec.run("ambiguous_bare_run_returns_candidates", group, ambiguous_run)

    def foo_exact():
        r = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": oracle.defs["foo_run"]["line"]})
        require(is_resolved(r), f"expected resolved Foo::run: {json.dumps(r)[:600]}")
        s = r["symbol"]
        sid = sym_id_of(s)
        sref = sym_ref_of(s)
        require(sid and sref, f"symbol missing id/ref: {s}")
        require(sym_path_of(s) == "src/types.rs", f"symbol path mismatch: {s}")
        require(s.get("repo") in (None, "alpha"), f"symbol repo mismatch: {s}")
        require(sym_line_ok(s, oracle.defs["foo_run"]["line"]), f"symbol line span mismatch: {s}")
        require(sref.startswith("alpha:src/types.rs:"), f"ref is not repo:path:start-end form: {sref}")
        ctx["foo_id"] = sid
        ctx["foo_ref"] = sref
        ctx["foo_symbol"] = s
        return {"id": sid, "ref": sref}

    rec.run("resolve_foo_by_path_line", group, foo_exact)

    def bar_exact():
        r = g.resolve({"symbol": "Bar::run", "repo": "alpha"})
        if not is_resolved(r):
            r2 = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": oracle.defs["bar_run"]["line"]})
            require(is_resolved(r2), f"Bar::run selector failed by qname and path/line: {r} / {r2}")
            r = r2
        s = r["symbol"]
        require(sym_path_of(s) == "src/types.rs" and sym_line_ok(s, oracle.defs["bar_run"]["line"]), f"Bar symbol mismatch: {s}")
        ctx["bar_id"] = sym_id_of(s)
        ctx["bar_ref"] = sym_ref_of(s)
        ctx["bar_symbol"] = s
        require(ctx.get("bar_id") and ctx.get("bar_ref"), f"Bar symbol missing id/ref: {s}")
        if ctx.get("foo_id"):
            require(ctx["bar_id"] != ctx["foo_id"], "Foo::run and Bar::run share the same symbol id")

    rec.run("resolve_bar_distinct_id", group, bar_exact)

    def qualified_foo():
        r = g.resolve({"symbol": "Foo::run", "repo": "alpha"})
        require(is_resolved(r) and sym_id_of(r["symbol"]) == ctx.get("foo_id"), f"Foo::run qualified selector mismatch: {r}")

    rec.run("resolve_by_qualified_name", group, qualified_foo)

    def by_id():
        require(ctx.get("foo_id"), "foo_id not available")
        r = g.resolve({"id": ctx["foo_id"]})
        require(is_resolved(r) and sym_id_of(r["symbol"]) == ctx["foo_id"], f"resolve by id failed: {r}")

    rec.run("resolve_by_id_roundtrip", group, by_id)

    def by_ref():
        require(ctx.get("foo_ref"), "foo_ref not available")
        r = g.resolve({"ref": ctx["foo_ref"]})
        require(is_resolved(r) and sym_id_of(r["symbol"]) == ctx["foo_id"], f"resolve by ref failed: {r}")

    rec.run("resolve_by_ref_roundtrip", group, by_ref)

    def kind_filter():
        props = schema_props(g.schemas.get("resolve_symbol", {}))
        if "kind" not in props:
            raise CheckFailure("resolve_symbol schema lacks kind parameter")
        base = {"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": oracle.defs["foo_run"]["line"]}
        kval = pick_enum(props.get("kind"), ["fn", "method", "Fn", "function"])
        vals = []
        for cand in [kval, "fn", "method", "Fn", "function"]:
            if cand and cand not in vals:
                vals.append(cand)
        last_err = None
        for kv in vals:
            a = dict(base, kind=kv)
            ok, r = g.mcp.tool_raw("resolve_symbol", a)
            if ok and is_resolved(r):
                return f"kind={kv}"
            last_err = r
        raise CheckFailure(f"kind filter calls failed: {last_err}")

    rec.run("resolve_kind_filter", group, kind_filter)

    def invalid_selectors():
        ok, payload = g.mcp.tool_raw("resolve_symbol", {})
        require(not ok, f"empty resolve_symbol selector unexpectedly succeeded: {payload}")
        ok2, payload2 = g.mcp.tool_raw("resolve_symbol", {"id": "indexio-nonexistent-symbol-id-000"})
        if ok2 and isinstance(payload2, dict):
            require(not is_resolved(payload2) and not payload2.get("symbol"), f"bogus id resolved to a symbol: {payload2}")
        return f"empty_err={payload}"

    rec.run("invalid_and_missing_selectors_do_not_guess", group, invalid_selectors)

    def chain_ids():
        for key in ("level_one", "level_three", "parse_config", "alpha_cycle_a", "foo_struct"):
            spec = oracle.defs[key]
            r = g.resolve({"symbol": spec["name"], "repo": spec["repo"], "path": spec["path"], "line": spec["line"]})
            require(is_resolved(r), f"resolve {key} failed: {json.dumps(r)[:400]}")
            ctx[f"{key}_id"] = sym_id_of(r["symbol"])
            require(ctx[f"{key}_id"], f"resolve {key} returned symbol without id")

    rec.run("resolve_chain_and_struct_ids", group, chain_ids)
    run_line_containment_checks(g, oracle, ctx, rec, group=group)
    return ctx


def run_reference_checks(g, oracle, ctx, rec, group="variant_references"):
    def foo_refs_precise():
        require(ctx.get("foo_id"), "foo_id unavailable")
        r = g.refs({"id": ctx["foo_id"], "limit": 100})
        require("references" in r, f"find_references response missing references: {sorted(r)}")
        require("fallback_used" in r, f"find_references missing fallback metadata fallback_used: {sorted(r)}")
        require(r["fallback_used"] is False, f"fresh variant index reported fallback_used=True: {r.get('coverage')}")
        refs = r["references"]
        check_ref_fields(refs, "foo")
        locs = {ref_loc(x) for x in refs}
        for k in oracle.foo_pos_same_repo:
            s = oracle.sites[k]
            require((s["repo"], s["path"], s["line"]) in locs, f"Foo::run missing true caller site {k} {s}: got {sorted(locs)}")
        for k in oracle.foo_decoys:
            s = oracle.sites[k]
            require(not any(ref_at_site(x, s) for x in refs), f"Foo::run returned Bar::run reference {k} {s} (cross-wired!)")
        for k in oracle.foo_pos_same_repo:
            s = oracle.sites[k]
            matches = [x for x in refs if ref_at_site(x, s)]
            require(matches[0]["ref_kind"] == "call", f"expected call ref_kind for {k}, got {matches[0]['ref_kind']}")
        for k in ("eng_foo", "both_foo"):
            s = oracle.sites[k]
            matches = [x for x in refs if ref_at_site(x, s)]
            require(enclosing_matches(matches[0].get("enclosing"), s["enclosing"]),
                    f"enclosing mismatch for {k}: {matches[0].get('enclosing')!r} != {s['enclosing']!r}")
        bad_labels = [x["resolved_by"] for x in refs if x["resolved_by"] not in RESOLVED_BY_LABELS]
        require(not bad_labels, f"unknown resolved_by labels: {bad_labels}")
        require(not any(x["resolved_by"] == "heuristic" for x in refs), "heuristic edges included by default")
        ctx["foo_default_refs"] = refs
        return f"refs={len(refs)}"

    rec.run("find_references_foo_exact_precision", group, foo_refs_precise)

    def bar_refs_precise():
        require(ctx.get("bar_id"), "bar_id unavailable")
        r = g.refs({"id": ctx["bar_id"], "limit": 100})
        require(r.get("fallback_used") is False, f"fresh variant Bar fallback_used not False: {r.get('fallback_used')}")
        refs = r.get("references")
        check_ref_fields(refs, "bar")
        locs = {ref_loc(x) for x in refs}
        for k in oracle.bar_pos_same_repo:
            s = oracle.sites[k]
            require((s["repo"], s["path"], s["line"]) in locs, f"Bar::run missing true caller site {k} {s}")
        for k in oracle.bar_decoys:
            s = oracle.sites[k]
            require(not any(ref_at_site(x, s) for x in refs), f"Bar::run returned Foo::run reference {k} {s} (cross-wired!)")
        ctx["bar_default_refs"] = refs

    rec.run("find_references_bar_exact_precision", group, bar_refs_precise)

    def by_ref_consistency():
        require(ctx.get("foo_ref") and ctx.get("foo_default_refs") is not None, "prerequisite refs unavailable")
        r = g.refs({"ref": ctx["foo_ref"], "limit": 100})
        a = {ref_loc(x) for x in r["references"]}
        b = {ref_loc(x) for x in ctx["foo_default_refs"]}
        require(a == b, f"find_references by ref differs from by id: {a ^ b}")

    rec.run("find_references_by_ref_matches_id", group, by_ref_consistency)

    def ref_kind_filter():
        require(ctx.get("foo_id"), "foo_id unavailable")
        ref_props = schema_props(g.schemas.get("find_references", {}))
        if "ref_kind" in ref_props:
            kval = pick_enum(ref_props["ref_kind"], ["call"]) or "call"
            args_f = {"id": ctx["foo_id"], "ref_kind": _as_list_val(kval, ref_props["ref_kind"]), "limit": 100}
        else:
            require("ref_kinds" in ref_props, "neither ref_kind nor ref_kinds in find_references schema")
            kval = pick_enum(ref_props["ref_kinds"], ["call"]) or "call"
            args_f = {"id": ctx["foo_id"], "ref_kinds": [kval], "limit": 100}
        r = g.refs(args_f)
        refs = r["references"]
        require(all(x.get("ref_kind") == "call" for x in refs), f"ref_kind filter leaked non-call refs: {refs[:3]}")
        s = oracle.sites["eng_foo"]
        require(any(ref_at_site(x, s) for x in refs), "ref_kind='call' filter dropped Foo call reference")

    rec.run("find_references_ref_kind_filter", group, ref_kind_filter)

    def cross_repo_foo():
        require(ctx.get("foo_id"), "foo_id unavailable")
        s_want = oracle.sites["beta_foo"]
        s_decoy = oracle.sites["beta_bar"]
        r, tried = refs_with_scope_fallback(
            g,
            {"id": ctx["foo_id"], "include_heuristic": False, "limit": 100},
            lambda resp: any(ref_at_site(x, s_want) for x in resp["references"]),
        )
        refs = r["references"]
        check_ref_fields(refs, "foo-xrepo")
        require(any(ref_at_site(x, s_want) for x in refs), f"cross-repo caller remote_foo_caller not found: {tried}")
        require(not any(ref_at_site(x, s_decoy) for x in refs), "cross-repo Bar caller leaked into Foo::run references")

    rec.run("find_references_cross_repo_caller", group, cross_repo_foo)

    def alias_and_module_import_refs():
        l3id = ctx.get("level_three_id")
        require(l3id, "level_three_id unavailable")
        want_l3 = [oracle.sites[k] for k in oracle.level_three_pos + oracle.level_three_alias]

        def pred(resp):
            refs = resp["references"]
            return all(any(ref_at_site(x, s) for x in refs) for s in want_l3)

        r, tried = refs_with_scope_fallback(g, {"id": l3id, "include_heuristic": False, "limit": 100}, pred)
        refs = r["references"]
        for s in want_l3:
            m = [x for x in refs if ref_at_site(x, s)]
            require(m, f"level_three missing import-resolved reference {s}: {tried}")
            if s["key"] == "beta_alias_l3":
                require(m[0]["resolved_by"] in ("import", "module"),
                        f"import alias reference resolved_by should be import/module, got {m[0]['resolved_by']}")
                require(m[0]["ref_kind"] == "call", f"alias call ref_kind wrong: {m[0]}")

        pid = ctx.get("parse_config_id")
        require(pid, "parse_config_id unavailable")
        pwant = [oracle.sites[k] for k in oracle.parse_config_pos]
        rp, _ = refs_with_scope_fallback(g, {"id": pid, "include_heuristic": False, "limit": 100},
                                        lambda resp: all(any(ref_at_site(x, s) for x in resp["references"]) for s in pwant))
        plocs = {(x["repo"], x["path"], x["line"]) for x in rp["references"]}
        for s in pwant:
            require((s["repo"], s["path"], s["line"]) in plocs,
                    f"parse_config missing module/import caller {s}: got {sorted(plocs)}")

    rec.run("import_aliases_and_module_paths_resolve", group, alias_and_module_import_refs)

    def ambiguous_refs_empty():
        r = g.refs({"symbol": "run", "repo": "alpha", "limit": 100})
        require(isinstance(r.get("references"), list) and r["references"] == [],
                f"ambiguous find_references must return empty references: {str(r)[:500]}")
        require(r.get("ambiguous") is True or len(r.get("candidates") or []) >= 2,
                f"ambiguous find_references must report ambiguity/candidates: {str(r)[:500]}")

    rec.run("ambiguous_target_returns_empty_references", group, ambiguous_refs_empty)

    def include_heuristic_param():
        require(ctx.get("foo_id"), "foo_id unavailable")
        r = g.refs({"id": ctx["foo_id"], "include_heuristic": True, "limit": 100})
        check_ref_fields(r.get("references"), "foo-heur")
        require(len(r["references"]) >= len(ctx.get("foo_default_refs", [])), "include_heuristic=True returned fewer references")

    rec.run("include_heuristic_true_accepted", group, include_heuristic_param)

    def pagination():
        require(ctx.get("foo_id"), "foo_id unavailable")
        full = g.refs({"id": ctx["foo_id"], "limit": 100})["references"]
        require(len(full) >= 3, f"expected >=3 Foo references for pagination test, got {len(full)}")
        p1 = g.refs({"id": ctx["foo_id"], "limit": 2, "offset": 0})["references"]
        p1b = g.refs({"id": ctx["foo_id"], "limit": 2, "offset": 0})["references"]
        p2 = g.refs({"id": ctx["foo_id"], "limit": 2, "offset": 2})["references"]
        require(p1 == p1b, "pagination page 1 is not deterministic across identical calls")
        require(len(p1) <= 2 and len(p2) <= 2, f"limit=2 not respected: {len(p1)}, {len(p2)}")
        k1 = {(x["repo"], x["path"], x["line"], x["col"]) for x in p1}
        k2 = {(x["repo"], x["path"], x["line"], x["col"]) for x in p2}
        kfull = {(x["repo"], x["path"], x["line"], x["col"]) for x in full}
        require(not (k1 & k2), f"pagination pages overlap: {k1 & k2}")
        require(k1 <= kfull and k2 <= kfull, "paginated items not in unpaginated result set")

    rec.run("pagination_deterministic_non_overlapping", group, pagination)


def run_traverse_checks(g, oracle, ctx, rec, group="variant_traverse"):
    def callers_in_of_foo():
        require(ctx.get("foo_id"), "foo_id unavailable")
        r = g.traverse({"id": ctx["foo_id"]}, direction="in", edge_kind="calls", extra={"depth": 1}, single=True)
        check_traverse_envelope(r, "callers-in")
        require(r["fallback_used"] is False, f"unexpected fallback_used on fresh variant index: {r['fallback_used']}")
        require(r["truncated"] is False, f"default budget truncated small callers walk: {r}")
        nodes = r["nodes"]
        require(nodes_have_def(nodes, oracle.defs["calls_foo_run"]), f"callers walk missing calls_foo_run: {nodes}")
        require(nodes_have_fn(nodes, "calls_both_methods"), "callers walk missing calls_both_methods")
        require(not nodes_have_fn(nodes, "calls_bar_run"), "Foo::run incoming callers walk included Bar caller calls_bar_run")
        require(not nodes_have_fn(nodes, "remote_bar_caller"), "Foo::run incoming callers walk included remote_bar_caller")
        require(len(r["edges"]) >= 1, "callers walk returned no edges")
        ctx["foo_callers_traverse"] = r

    rec.run("traverse_incoming_calls_excludes_sibling_method", group, callers_in_of_foo)

    def chain_depth_caps():
        l1 = ctx.get("level_one_id")
        require(l1, "level_one_id unavailable")
        r1 = g.traverse({"id": l1}, direction="out", edge_kind="calls", extra={"depth": 1})
        check_traverse_envelope(r1, "chain-d1")
        require(nodes_have_def(r1["nodes"], oracle.defs["level_two"], ctx.get("level_two_id")), f"depth 1 missed level_two: {r1['nodes']}")
        require(not nodes_have_fn(r1["nodes"], "level_three"), "depth 1 traversal leaked depth-2 node level_three")

        r3 = g.traverse({"id": l1}, direction="out", edge_kind="calls", extra={"depth": 3})
        check_traverse_envelope(r3, "chain-d3")
        require(nodes_have_fn(r3["nodes"], "level_two"), "depth 3 missed level_two")
        require(nodes_have_fn(r3["nodes"], "level_three"), "depth 3 missed level_three")
        for n in r3["nodes"]:
            b = node_blob(n)
            nm = b.get("name") or b.get("qualified_name")
            if nm == "level_two" and isinstance(b.get("depth"), int):
                require(b["depth"] == 1, f"level_two depth expected 1, got {b['depth']}")
            if nm == "level_three" and isinstance(b.get("depth"), int):
                require(b["depth"] == 2, f"level_three depth expected 2, got {b['depth']}")

    rec.run("traverse_outgoing_chain_depth_bounds", group, chain_depth_caps)

    def cycle_prevention():
        cid = ctx.get("alpha_cycle_a_id")
        require(cid, "alpha_cycle_a_id unavailable")
        r = g.traverse({"id": cid}, direction="out", edge_kind="calls", extra={"depth": 20})
        check_traverse_envelope(r, "cycle")
        require(nodes_have_fn(r["nodes"], "alpha_cycle_b"), f"cycle walk missed alpha_cycle_b: {r['nodes']}")
        require(len(r["nodes"]) < 20, f"cycle walk did not deduplicate nodes (len={len(r['nodes'])})")

    rec.run("traverse_cycle_prevention", group, cycle_prevention)

    def containment_walk():
        fid = ctx.get("foo_id")
        require(fid, "foo_id unavailable")
        r = g.traverse({"id": fid}, direction="in", edge_kind="containment", extra={"depth": 3})
        check_traverse_envelope(r, "containment")
        for n in r["nodes"]:
            b = node_blob(n)
            require(isinstance(b, dict) and len(b) > 0, f"containment node not an object: {n}")

    rec.run("traverse_containment_envelope", group, containment_walk)

    def implementation_walk():
        sid = ctx.get("foo_struct_id")
        require(sid, "foo_struct_id unavailable")
        r = g.traverse({"id": sid}, direction="out", edge_kind="implements", extra={"depth": 3})
        check_traverse_envelope(r, "implements")

    rec.run("traverse_implementation_envelope", group, implementation_walk)

    def import_edges_walk():
        aid = None
        if ctx.get("call_aliased_util_id"):
            aid = ctx["call_aliased_util_id"]
        if not aid:
            r = g.resolve({"symbol": "call_aliased_util", "repo": "beta"})
            require(is_resolved(r), f"could not resolve beta call_aliased_util: {r}")
            aid = sym_id_of(r["symbol"])
        for direction in ("out", "in"):
            t = g.traverse({"id": aid}, direction=direction, edge_kind="imports", extra={"depth": 2})
            check_traverse_envelope(t, f"imports-{direction}")

    rec.run("traverse_import_edges_envelope", group, import_edges_walk)

    def max_edges_budget_truncates():
        fid = ctx.get("foo_id")
        require(fid, "foo_id unavailable")
        r = g.traverse({"id": fid}, direction="in", edge_kind="calls", extra={"max_edges": 1, "depth": 1})
        check_traverse_envelope(r, "max-edges-1")
        require(len(r["edges"]) <= 1, f"max_edges=1 returned {len(r['edges'])} edges")
        require(r["truncated"] is True, "max_edges=1 on multi-caller symbol must set truncated=True")

    rec.run("max_edges_budget_truthful_truncation", group, max_edges_budget_truncates)

    def max_nodes_budget_truncates():
        l1 = ctx.get("level_one_id")
        require(l1, "level_one_id unavailable")
        r = g.traverse({"id": l1}, direction="out", edge_kind="calls", extra={"max_nodes": 2, "depth": 3})
        check_traverse_envelope(r, "max-nodes-2")
        require(len(r["nodes"]) <= 2, f"max_nodes=2 returned {len(r['nodes'])} nodes")
        require(r["truncated"] is True, "max_nodes=2 on multi-node chain must set truncated=True")

    rec.run("max_nodes_budget_truthful_truncation", group, max_nodes_budget_truncates)

    def traverse_pagination_deterministic():
        fid = ctx.get("foo_id")
        require(fid, "foo_id unavailable")
        p1 = g.traverse({"id": fid}, direction="in", edge_kind="calls", extra={"limit": 1, "offset": 0, "depth": 1})
        p1b = g.traverse({"id": fid}, direction="in", edge_kind="calls", extra={"limit": 1, "offset": 0, "depth": 1})
        check_traverse_envelope(p1, "trav-page1")
        require(normalize_legacy(p1) == normalize_legacy(p1b), "graph_traverse page 1 not deterministic")
        require(len(p1["nodes"]) <= 1 or len(p1["edges"]) <= 1,
                f"limit=1 bounded neither nodes ({len(p1['nodes'])}) nor edges ({len(p1['edges'])})")
        p2 = g.traverse({"id": fid}, direction="in", edge_kind="calls", extra={"limit": 1, "offset": 1, "depth": 1})
        check_traverse_envelope(p2, "trav-page2")

    rec.run("traverse_pagination_deterministic_and_bounded", group, traverse_pagination_deterministic)


def impact_sites(payload):
    if isinstance(payload, dict) and isinstance(payload.get("sites"), list):
        return payload["sites"]
    if isinstance(payload, list):
        return payload
    return []


def run_followup_tool_checks(g, oracle, ctx, rec, group="variant_followup"):
    def read_by_id():
        fid = ctx.get("foo_id")
        require(fid, "foo_id unavailable")
        r = g.read_span({"id": fid})
        require(isinstance(r, dict) and "text" in r, f"read_span(id) returned non-span payload: {r}")
        if r.get("repo") is not None:
            require(r["repo"] == "alpha", f"read_span(id) repo mismatch: {r.get('repo')}")
        if r.get("path") is not None:
            require(str(r["path"]).replace("\\", "/").endswith("src/types.rs"), f"read_span(id) path mismatch: {r.get('path')}")
        text = r["text"]
        require("pub fn run" in text and "self.base + n" in text, f"read_span(id) missing Foo::run body: {text[:300]}")
        require("self.factor * n" not in text, "read_span(id) returned Bar::run span too (not symbol-bounded)")

    rec.run("read_span_by_id_exact_span", group, read_by_id)

    def read_by_ref():
        fref = ctx.get("foo_ref")
        require(fref, "foo_ref unavailable")
        r = g.read_span({"ref": fref})
        require(isinstance(r, dict) and "text" in r and "pub fn run" in r["text"] and "self.factor * n" not in r["text"],
                f"read_span(ref) wrong span: {str(r)[:300]}")

    rec.run("read_span_by_ref_exact_span", group, read_by_ref)

    def check_impact_exact(r, label):
        sites = impact_sites(r)
        require(len(sites) >= 1, f"{label} impact returned no sites: {r}")
        eng_foo = oracle.sites["eng_foo"]
        eng_bar = oracle.sites["eng_bar"]
        callers = {s.get("caller") for s in sites if isinstance(s, dict)}
        has_foo_caller = any(c == "calls_foo_run" or (isinstance(c, str) and c.endswith("::calls_foo_run")) for c in callers) or any(
            s.get("path") == eng_foo["path"] and s.get("line") == eng_foo["line"] for s in sites
        )
        require(has_foo_caller, f"{label} exact impact missing calls_foo_run caller: {sites[:5]}")
        leaked = [
            s for s in sites
            if enclosing_matches(s.get("caller"), "calls_bar_run")
            or (s.get("path") == eng_bar["path"] and s.get("line") == eng_bar["line"])
            or (s.get("path") == oracle.sites["both_bar"]["path"] and s.get("line") == oracle.sites["both_bar"]["line"])
        ]
        require(not leaked, f"{label} exact impact leaked Bar::run call sites: {leaked}")

    def impact_symbol_ids():
        fid = ctx.get("foo_id")
        require(fid, "foo_id unavailable")
        r = g.impact({"symbol_ids": [fid], "depth": 1})
        check_impact_exact(r, "symbol_ids")

    rec.run("impact_of_symbol_symbol_ids_precise", group, impact_symbol_ids)

    def impact_targets():
        fref = ctx.get("foo_ref")
        require(fref, "foo_ref unavailable")
        r = g.impact({"targets": [fref], "depth": 1})
        check_impact_exact(r, "targets")

    rec.run("impact_of_symbol_targets_precise", group, impact_targets)

    def legacy_names_preserved():
        r = g.impact({"names": ["run"], "depth": 1})
        sites = impact_sites(r)
        eng_bar = oracle.sites["eng_bar"]
        req_bar = any(s.get("path") == eng_bar["path"] and s.get("line") == eng_bar["line"] or enclosing_matches(s.get("caller"), "calls_bar_run") for s in sites)
        require(req_bar, f"legacy names=['run'] impact lost broad name-based callers: {str(r)[:400]}")

    rec.run("impact_legacy_names_still_name_based", group, legacy_names_preserved)


def canonical_sorted(items):
    return sorted((json.dumps(x, sort_keys=True, ensure_ascii=False) for x in items))


def graph_fingerprint(g, oracle, ctx, foo_line=None):
    foo_line = foo_line or oracle.defs["foo_run"]["line"]
    r = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": foo_line})
    require(is_resolved(r), f"fingerprint resolve Foo::run failed: {r}")
    fid = sym_id_of(r["symbol"])
    refs = g.refs({"id": fid, "limit": 100}).get("references", [])
    ref_sig = sorted((x.get("repo"), x.get("path"), x.get("line"), x.get("ref_kind"), x.get("resolved_by")) for x in refs)

    l1 = g.resolve({"symbol": "level_one", "repo": "alpha", "path": "src/engine.rs"})
    require(is_resolved(l1), f"fingerprint resolve level_one failed: {l1}")
    l1id = sym_id_of(l1["symbol"])

    tr1 = g.traverse({"id": fid}, direction="in", edge_kind="calls", extra={"depth": 2})
    tr2 = g.traverse({"id": l1id}, direction="out", edge_kind="calls", extra={"depth": 3})
    check_traverse_envelope(tr1, "fp-tr1")
    check_traverse_envelope(tr2, "fp-tr2")
    return {
        "foo_id": fid,
        "refs": ref_sig,
        "callers_nodes": canonical_sorted(tr1["nodes"]),
        "callers_edges": canonical_sorted(tr1["edges"]),
        "chain_nodes": canonical_sorted(tr2["nodes"]),
        "chain_edges": canonical_sorted(tr2["edges"]),
        "fallback_used": bool(tr1.get("fallback_used")) or bool(tr2.get("fallback_used")),
    }


def fallback_reported(r):
    if not isinstance(r, dict):
        return False
    if r.get("fallback_used") is True:
        return True
    fb = r.get("fallback")
    if fb not in (None, False, "", 0):
        return True
    for k in ("coverage", "graph_coverage"):
        cov = r.get(k)
        if isinstance(cov, (int, float)) and not isinstance(cov, bool) and cov < 1.0:
            return True
        if isinstance(cov, dict):
            for sub in ("ratio", "fraction", "coverage"):
                if isinstance(cov.get(sub), (int, float)) and cov[sub] < 1.0:
                    return True
    return False


def check_graph_sections_present(data_dir):
    tot, raw = ab_storage.sections(os.path.join(data_dir, "shards"))
    gd = tot.get("GRAPH_DOC", 0)
    require(gd > 0, f"expected GRAPH_DOC section bytes > 0 in {data_dir}, got sections={tot}")
    return {"graph_doc_bytes": gd, "raw_text": raw, "sections": {str(k): v for k, v in sorted(tot.items(), key=lambda kv: str(kv[0]))}}


def grow_shards(exe, data_dir, repo_dir, rounds=3):
    probe = os.path.join(repo_dir, "src", "shard_growth_probe.rs")
    for i in range(rounds):
        with open(probe, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"pub fn shard_growth_marker_{i}() -> u32 {{ {i} }}\n")
        cli_run(exe, data_dir, ["reindex", "--repo", "alpha", "--worktree"])


# ---------------------------------------------------------------------------
# Live scenario helpers
# ---------------------------------------------------------------------------


def refresh_via_mcp(mcp, repo=None):
    args = {"embed": False, "worktree": True}
    if repo:
        args["repo"] = repo
    r = mcp.tool("refresh_index", args)
    if isinstance(r, dict) and "failed" in r:
        require(not r["failed"], f"refresh_index reported failed repos: {r['failed']}")
    return r


def compare_legacy_maps(a_map, b_map, roots=()):
    na = {k: normalize_legacy(v, roots) for k, v in a_map.items()}
    nb = {k: normalize_legacy(v, roots) for k, v in b_map.items()}
    diffs = []
    for k in sorted(set(na) | set(nb)):
        if k not in na or k not in nb:
            diffs.append(f"{k}: present only on one side")
        elif na[k] != nb[k]:
            sa = json.dumps(na[k], sort_keys=True, default=str)[:260]
            sb = json.dumps(nb[k], sort_keys=True, default=str)[:260]
            diffs.append(f"{k}: A={sa} != B={sb}")
    require(not diffs, f"legacy result mismatch ({len(diffs)} cases): " + " | ".join(diffs[:4]))
    return f"{len(na)} legacy cases normalized-identical"


def check_index_stats_parity(mcp_a, mcp_b):
    sa = mcp_a.tool("index_stats", {"format": "json"})
    sb = mcp_b.tool("index_stats", {"format": "json"})
    if isinstance(sa, dict) and isinstance(sb, dict) and "doc_count" in sa and "doc_count" in sb:
        require(sa["doc_count"] == sb["doc_count"], f"index_stats doc_count differs: {sa.get('doc_count')} vs {sb.get('doc_count')}")
        if "repos" in sa and "repos" in sb and isinstance(sa["repos"], list):
            ra = sorted(x if isinstance(x, str) else x.get("name") for x in sa["repos"])
            rb = sorted(x if isinstance(x, str) else x.get("name") for x in sb["repos"])
            require(ra == rb, f"index_stats repos differ: {ra} vs {rb}")
        return f"doc_count={sa['doc_count']}"
    return "index_stats JSON shape skipped detailed field equality"


def apply_fixture_edits(repo_root):
    types_path = os.path.join(repo_root, "alpha", "src", "types.rs")
    engine_path = os.path.join(repo_root, "alpha", "src", "engine.rs")
    with open(types_path, encoding="utf-8") as fh:
        types_orig = fh.read()
    with open(engine_path, encoding="utf-8") as fh:
        engine_orig = fh.read()

    types_edit = "// graph-ab line shift 1\n// graph-ab line shift 2\n" + types_orig.replace("self.base + n", "self.base + n + 1")
    engine_edit = (
        "// graph-ab engine shift\n"
        + engine_orig.replace("b.run(4)", "b.factor")
        + "\npub fn fresh_after_edit(f: &Foo) -> u32 {\n    f.run(77)\n}\n"
    )
    with open(types_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(types_edit)
    with open(engine_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(engine_edit)

    foo_line = find_line_no(types_edit, "pub fn run(", after_anchor="impl Foo {")
    bar_line = find_line_no(types_edit, "pub fn run(", after_anchor="impl Bar {")
    new_eng_foo = find_line_no(engine_edit, "f.run(3)")
    new_eng_bar_removed = find_line_no(engine_edit, "b.factor")
    fresh_line = find_line_no(engine_edit, "f.run(77)")
    new_both_foo = find_line_no(engine_edit, "f.run(1)")
    new_both_bar = find_line_no(engine_edit, "b.run(2)")
    new_exec_foo = find_line_no(types_edit, "self.run(1)")
    new_exec_bar = find_line_no(types_edit, "self.run(2)")
    return {
        "foo_line": foo_line,
        "bar_line": bar_line,
        "eng_foo_line": new_eng_foo,
        "eng_bar_old_line": new_eng_bar_removed,
        "fresh_line": fresh_line,
        "both_foo_line": new_both_foo,
        "both_bar_line": new_both_bar,
        "exec_foo_line": new_exec_foo,
        "exec_bar_line": new_exec_bar,
        "l1_l2_line": find_line_no(engine_edit, "level_two() + 1"),
    }


def run_edit_refresh_phase(mcp_a, mcp_b, g_b, oracle, ctx, repos_a, repos_b, rec):
    group = "refresh_edit"
    applied = {}

    def apply_and_refresh():
        applied.update(apply_fixture_edits(repos_a))
        coords_b = apply_fixture_edits(repos_b)
        for k, v in coords_b.items():
            require(applied[k] == v, f"identical edits produced different line {k}: {applied[k]} vs {v}")
        refresh_via_mcp(mcp_a)
        refresh_via_mcp(mcp_b)
        return f"new Foo::run line={applied['foo_line']}"

    rec.run("apply_edits_and_refresh_index_both", group, apply_and_refresh)

    def id_stable_after_shift_and_body_edit():
        require(applied and ctx.get("foo_id"), "prerequisites unavailable")
        r_by_id = g_b.resolve({"id": ctx["foo_id"]})
        require(is_resolved(r_by_id), f"resolve by pre-edit id failed after refresh: {r_by_id}")
        require(sym_line_ok(r_by_id["symbol"], applied["foo_line"]),
                f"Foo::run line did not shift after prepending lines: {r_by_id['symbol']}")
        r_by_sel = g_b.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": applied["foo_line"]})
        require(is_resolved(r_by_sel) and sym_id_of(r_by_sel["symbol"]) == ctx["foo_id"],
                f"symbol id changed after line shift/body edit: {sym_id_of(r_by_sel.get('symbol', {}))} != {ctx['foo_id']}")

    rec.run("symbol_id_survives_line_shift_and_body_edit", group, id_stable_after_shift_and_body_edit)

    def refs_reflect_new_and_shifted_callers():
        require(applied and ctx.get("foo_id"), "prerequisites unavailable")
        r = g_b.refs({"id": ctx["foo_id"], "limit": 100})
        refs = r.get("references", [])
        locs = {(x["repo"], x["path"], x["line"]) for x in refs}
        require(("alpha", "src/engine.rs", applied["fresh_line"]) in locs,
                f"refresh did not surface new caller fresh_after_edit line {applied['fresh_line']}: {sorted(locs)}")
        require(("alpha", "src/engine.rs", applied["eng_foo_line"]) in locs,
                f"shifted calls_foo_run line {applied['eng_foo_line']} missing: {sorted(locs)}")
        orig_old_line = oracle.sites["eng_foo"]["line"]
        with open(os.path.join(repos_b, "alpha", "src", "engine.rs"), encoding="utf-8") as fh:
            edited_line_text = fh.read().splitlines()[orig_old_line - 1]
        if ".run(" not in edited_line_text:
            require(("alpha", "src/engine.rs", orig_old_line) not in locs,
                    f"stale pre-edit line {orig_old_line} still returned as reference after shift")

    rec.run("references_see_new_caller_and_shifted_lines", group, refs_reflect_new_and_shifted_callers)

    def edited_out_call_removed():
        require(applied and ctx.get("bar_id"), "prerequisites unavailable")
        r = g_b.refs({"id": ctx["bar_id"], "limit": 100})
        refs = r.get("references", [])
        require(not any(x.get("repo") == "alpha" and x.get("path") == "src/engine.rs" and x.get("line") == applied["eng_bar_old_line"] for x in refs),
                f"Bar::run still has removed b.run(4) edge at line {applied['eng_bar_old_line']} (shadowed/tombstoned doc edge)")
        require(any(x.get("repo") == "alpha" and x.get("path") == "src/engine.rs" and x.get("line") == applied["both_bar_line"] for x in refs),
                "Bar::run lost surviving calls_both_methods caller after sibling edit")

    rec.run("edited_out_call_edge_removed_not_shadowed", group, edited_out_call_removed)

    def added_deleted_file_edges():
        require(ctx.get("foo_id"), "foo_id unavailable")
        rel_path = "src/added_caller.rs"
        text = "use crate::types::Foo;\n\npub fn added_caller(f: &Foo) -> u32 {\n    f.run(88)\n}\n"
        add_line = find_line_no(text, "f.run(88)")
        for root in (repos_a, repos_b):
            full = os.path.join(root, "alpha", "src", "added_caller.rs")
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        refresh_via_mcp(mcp_a)
        refresh_via_mcp(mcp_b)
        r1 = g_b.refs({"id": ctx["foo_id"], "limit": 200})
        require(any(x.get("repo") == "alpha" and x.get("path") == rel_path and x.get("line") == add_line for x in r1["references"]),
                f"added file caller missing after refresh: {rel_path}:{add_line}")

        for root in (repos_a, repos_b):
            os.remove(os.path.join(root, "alpha", "src", "added_caller.rs"))
        refresh_via_mcp(mcp_a)
        refresh_via_mcp(mcp_b)
        r2 = g_b.refs({"id": ctx["foo_id"], "limit": 200})
        require(not any(x.get("repo") == "alpha" and x.get("path") == rel_path for x in r2["references"]),
                f"deleted file edges still returned after refresh: {r2['references']}")

    rec.run("added_and_deleted_file_edges_track_refresh", group, added_deleted_file_edges)

    def legacy_parity_after_edits():
        coords = edited_legacy_coords(applied)
        out_a = run_legacy_suite(mcp_a, oracle, coords)
        out_b = run_legacy_suite(mcp_b, oracle, coords)
        legacy_oracle_checks(oracle, out_a, coords)
        legacy_oracle_checks(oracle, out_b, coords)
        compare_legacy_maps(out_a, out_b, [repos_a, repos_b])
        for m in (mcp_a, mcp_b):
            hits = m.tool("find_symbol", {"name": "fresh_after_edit"})
            require(isinstance(hits, list) and len(hits) >= 1, "legacy find_symbol missed newly added function after refresh")
        fa = mcp_a.tool("who_calls", {"name": "run"})
        fb = mcp_b.tool("who_calls", {"name": "run"})
        for label, hits in (("A", fa), ("B", fb)):
            require(not any(h.get("path") == "src/engine.rs" and h.get("line") == applied["eng_bar_old_line"] for h in hits),
                    f"{label} legacy who_calls still returns removed call line after refresh")

    rec.run("legacy_visibility_and_tombstones_match_control", group, legacy_parity_after_edits)
    return edited_legacy_coords(applied) if applied else default_legacy_coords(oracle)


def run_compaction_phase(old_exe, new_exe, data_a, data_b, repos_a, repos_b, oracle, coords, rec):
    group = "compaction"
    counts = {}

    def make_shards():
        grow_shards(old_exe, data_a, os.path.join(repos_a, "alpha"), rounds=3)
        grow_shards(new_exe, data_b, os.path.join(repos_b, "alpha"), rounds=3)
        counts["a_before"] = len(shard_files(data_a))
        counts["b_before"] = len(shard_files(data_b))
        require(counts["a_before"] >= 3 and counts["b_before"] >= 3,
                f"expected multiple shards before compaction: {counts}")

    rec.run("delta_shards_created_before_compaction", group, make_shards)

    pre = {}
    post = {}

    def snapshot_pre():
        with McpClient(old_exe, data_a, cwd=os.path.dirname(data_a)) as ma, McpClient(new_exe, data_b, cwd=os.path.dirname(data_b)) as mb:
            la = run_legacy_suite(ma, oracle, coords)
            lb = run_legacy_suite(mb, oracle, coords)
            compare_legacy_maps(la, lb, [repos_a, repos_b])
            legacy_oracle_checks(oracle, la, coords)
            legacy_oracle_checks(oracle, lb, coords)
            pre.update(la=la, lb=lb)
            gb = GraphCaller(mb, mb.list_tools())
            fp = graph_fingerprint(gb, oracle, {}, foo_line=coords["foo_line"])
            pre.update(fp=fp)
        return f"a_shards={counts['a_before']}, b_shards={counts['b_before']}"

    rec.run("pre_compaction_snapshot_and_legacy_parity", group, snapshot_pre)

    def run_compact():
        compact_data(old_exe, data_a, 1)
        compact_data(new_exe, data_b, 1)
        counts["a_after"] = len(shard_files(data_a))
        counts["b_after"] = len(shard_files(data_b))
        require(counts["a_after"] < counts["a_before"] and counts["b_after"] < counts["b_before"],
                f"shard count did not shrink on compaction: {counts}")

    rec.run("compact_reduces_shard_count", group, run_compact)

    rec.run("variant_compacted_shards_have_graph_sections",
            group, lambda: check_graph_sections_present(data_b))

    def snapshot_post_and_compare():
        require(pre.get("la") and pre.get("lb") and counts, "pre-compaction legacy snapshot unavailable")
        with McpClient(old_exe, data_a, cwd=os.path.dirname(data_a)) as ma, McpClient(new_exe, data_b, cwd=os.path.dirname(data_b)) as mb:
            la = run_legacy_suite(ma, oracle, coords)
            lb = run_legacy_suite(mb, oracle, coords)
            legacy_oracle_checks(oracle, la, coords)
            legacy_oracle_checks(oracle, lb, coords)
            compare_legacy_maps(pre["la"], la, [repos_a, repos_b])
            compare_legacy_maps(pre["lb"], lb, [repos_a, repos_b])
            compare_legacy_maps(la, lb, [repos_a, repos_b])
            post.update(la=la, lb=lb)
            require(pre.get("fp") is not None, "pre-compaction graph fingerprint unavailable")
            gb = GraphCaller(mb, mb.list_tools())
            post["fp"] = graph_fingerprint(gb, oracle, {}, foo_line=coords["foo_line"])
        a, b = pre["fp"], post["fp"]
        require(a["foo_id"] == b["foo_id"], f"Foo::run symbol id changed across compaction: {a['foo_id']} -> {b['foo_id']}")
        require(a["refs"] == b["refs"], f"find_references changed across compaction: {set(a['refs']) ^ set(b['refs'])}")
        for k in ("callers_nodes", "callers_edges", "chain_nodes", "chain_edges"):
            require(a[k] == b[k], f"graph_traverse {k} changed across compaction")
        require(b["fallback_used"] is False, "compacted variant shards fell back instead of serving persisted graph")

    rec.run("ids_references_traversal_identical_after_compaction", group, snapshot_post_and_compare)


BACKFILL_STABILITY_DEFS = [
    "foo_run", "bar_run", "foo_new", "foo_execute", "bar_execute", "level_two", "parse_config",
]
BACKFILL_METHOD_KEYS = ("foo_run", "bar_run", "foo_new", "foo_execute", "bar_execute")


def resolve_symbol_at_def_line(g, name, repo, path, line):
    """Resolve a definition by symbol/path/line; disambiguate via exact start_line candidates so this
    check stays independent of the `line` range-filter bug (tested separately in finding 1 checks)."""
    r = g.resolve({"symbol": name, "repo": repo, "path": path, "line": line})
    if is_resolved(r):
        s = r["symbol"]
        st, en = line_span(s)
        if sym_path_of(s) == path and st == line and (en is None or en >= line):
            return s
    r2 = g.resolve({"symbol": name, "repo": repo, "path": path})
    pool = list(r2.get("candidates") or [])
    if is_resolved(r2) and r2.get("symbol"):
        pool.append(r2["symbol"])
    exact = []
    seen = set()
    for c in pool:
        st, _ = line_span(c)
        cid = sym_id_of(c)
        if st == line and cid and cid not in seen:
            seen.add(cid)
            exact.append(c)
    return exact[0] if len(exact) == 1 else None


def run_legacy_backfill_id_checks(mcp, oracle, rec, group="legacy_backfill_id_stability"):
    """Finding 3 regression: IDs resolved on a legacy index survive full backfill unchanged and stay usable."""
    g = GraphCaller(mcp, mcp.list_tools())
    pre = {}
    backfill_done = []

    def resolve_pre_backfill_ids():
        failures = []
        for dkey in BACKFILL_STABILITY_DEFS:
            spec = oracle.defs[dkey]
            s = resolve_symbol_at_def_line(g, spec["name"], spec["repo"], spec["path"], spec["line"])
            if not isinstance(s, dict):
                failures.append(f"{dkey} not uniquely found at line {spec['line']} on legacy index")
                continue
            sid = sym_id_of(s)
            if not sid:
                failures.append(f"{dkey} symbol missing id on legacy index: {s}")
                continue
            pre[dkey] = {"id": sid, "ref": sym_ref_of(s), "symbol": s}
            rb = g.resolve({"id": sid})
            if not (is_resolved(rb) and sym_id_of(rb["symbol"]) == sid):
                failures.append(f"{dkey} legacy id {sid} did not resolve by id pre-backfill")
        require(len(pre) == len(BACKFILL_STABILITY_DEFS) and not failures,
                f"pre-backfill ID capture incomplete ({len(pre)}/{len(BACKFILL_STABILITY_DEFS)}): " + " | ".join(failures[:4]))
        return f"captured {len(pre)} pre-backfill IDs ({', '.join(BACKFILL_METHOD_KEYS[:3])}, ...)"

    rec.run("legacy_index_method_ids_resolved_before_backfill", group, resolve_pre_backfill_ids)

    def run_full_backfill():
        require(pre, "pre-backfill IDs unavailable")
        refresh_via_mcp(mcp)
        backfill_done.append(True)
        return "refresh_index completed"

    rec.run("full_refresh_backfill_for_id_stability", group, run_full_backfill)

    def old_ids_still_resolve_after_backfill():
        require(backfill_done and pre, "backfill step did not run")
        failures = []
        for dkey, info in pre.items():
            old_id = info["id"]
            ok, r = mcp.tool_raw("resolve_symbol", {"id": old_id})
            if not ok or not isinstance(r, dict) or not is_resolved(r):
                failures.append(f"{dkey}: resolve(id={old_id}) not resolved after backfill: {str(r)[:180]}")
                continue
            got_id = sym_id_of(r["symbol"])
            if got_id != old_id:
                failures.append(f"{dkey}: resolve by old id {old_id} returned different id {got_id}")
            if r.get("graph_backed") is False:
                failures.append(f"{dkey}: after full backfill still not graph_backed (fallback_used={r.get('fallback_used')})")
        require(not failures, f"{len(failures)}/{len(pre)} pre-backfill IDs broke after backfill: " + " | ".join(failures[:4]))
        return f"{len(pre)} pre-backfill IDs still resolve unchanged after backfill"

    rec.run("legacy_method_ids_still_resolve_after_backfill", group, old_ids_still_resolve_after_backfill)

    def graph_ids_equal_pre_backfill_ids():
        require(backfill_done and pre, "backfill step did not run")
        failures = []
        for dkey, info in pre.items():
            old_id = info["id"]
            spec = oracle.defs[dkey]
            s = resolve_symbol_at_def_line(g, spec["name"], spec["repo"], spec["path"], spec["line"])
            if not isinstance(s, dict):
                failures.append(f"{dkey}: selector symbol={spec['name']} line={spec['line']} unresolved after backfill")
                continue
            new_id = sym_id_of(s)
            if new_id != old_id:
                old_pc = info["symbol"].get("param_count")
                failures.append(f"{dkey}: id changed {old_id} (param_count={old_pc}) -> {new_id} (param_count={s.get('param_count')})")
        require(not failures, f"{len(failures)}/{len(pre)} IDs differ between legacy fallback and graph backfill: " + " | ".join(failures[:5]))
        return f"{len(pre)} graph-backed IDs equal legacy fallback IDs"

    rec.run("backfilled_graph_ids_equal_legacy_ids", group, graph_ids_equal_pre_backfill_ids)

    def captured_ids_usable_for_followups():
        require(backfill_done and pre.get("foo_run") and pre.get("bar_run"), "backfill prerequisites unavailable")
        failures = []
        for dkey, pos_keys, decoy_keys in (
            ("foo_run", oracle.foo_pos_same_repo, oracle.foo_decoys),
            ("bar_run", oracle.bar_pos_same_repo, oracle.bar_decoys),
        ):
            old_id = pre[dkey]["id"]
            r = g.refs({"id": old_id, "limit": 100})
            refs = r.get("references")
            if not isinstance(refs, list) or not refs:
                failures.append(f"find_references by pre-backfill {dkey} id returned no references: {str(r)[:200]}")
                continue
            if r.get("fallback_used") is True:
                failures.append(f"find_references by {dkey} id still reports fallback after full backfill")
            for pk in pos_keys[:2]:
                s = oracle.sites[pk]
                if not any(ref_at_site(x, s) for x in refs):
                    failures.append(f"{dkey} post-backfill refs missing expected caller {pk}")
                    break
            for dk in decoy_keys[:2]:
                s = oracle.sites[dk]
                if any(ref_at_site(x, s) for x in refs):
                    failures.append(f"{dkey} post-backfill refs leaked decoy {dk}")
                    break
            ok, span = mcp.tool_raw("read_span", {"id": old_id})
            if not ok or not isinstance(span, dict) or "pub fn " not in span.get("text", ""):
                failures.append(f"read_span by pre-backfill {dkey} id failed after backfill: {str(span)[:150]}")
        require(not failures, "follow-ups by pre-backfill IDs failed: " + " | ".join(failures[:5]))

    rec.run("captured_legacy_ids_usable_for_followups_after_backfill", group, captured_ids_usable_for_followups)


def run_mixed_scope_ref_checks(g, foo_id, foo_ref, legacy_site, rec, group="mixed_scope_legacy"):
    """Finding 5 regression: unqualified cross-repo legacy same-name ref excluded for scope=current and scope=all."""
    def check_scope(scope):
        def body():
            require(foo_id, "Foo::run id unavailable for mixed scope check")
            selectors = [{"id": foo_id}]
            if foo_ref:
                selectors.append({"ref": foo_ref})
            leaks = []
            for sel in selectors:
                r = g.refs({**sel, "scope": scope, "include_heuristic": False, "limit": 100})
                refs = r.get("references")
                require(isinstance(refs, list), f"find_references scope={scope} missing references list: {str(r)[:200]}")
                for x in refs:
                    same_loc = (
                        x.get("path") == legacy_site["path"]
                        and x.get("line") == legacy_site["line"]
                        and x.get("repo") in (None, legacy_site["repo"])
                    )
                    if same_loc:
                        leaks.append({"selector_kind": "id" if "id" in sel else "ref", "ref": x})
            require(not leaks,
                    f"scope={scope} admitted unqualified cross-repo legacy reference {legacy_site['repo']}:{legacy_site['path']}:{legacy_site['line']} "
                    f"to Foo::run: {json.dumps(leaks[:2])[:700]}")
            return f"scope={scope} excluded legacy {legacy_site['path']}:{legacy_site['line']} for both id and ref selectors"

        return body

    rec.run("mixed_scope_current_excludes_unqualified_legacy_cross_repo_ref", group, check_scope("current"))
    rec.run("mixed_scope_all_excludes_unqualified_legacy_cross_repo_ref", group, check_scope("all"))


def single_shard_sections(path):
    tot = {}
    with open(path, "rb") as fh:
        hdr = fh.read(64)
        if len(hdr) < 64 or hdr[:8] != b"CIDXSHD1":
            raise ValueError(f"invalid shard header: {path}")
        n = struct.unpack_from("<I", hdr, 12)[0]
        directory = fh.read(n * 24)
        for i in range(n):
            k, _, _, ln = struct.unpack_from("<IIQQ", directory, i * 24)
            name = ab_storage.KINDS.get(k, k)
            tot[name] = tot.get(name, 0) + ln
    return tot


def git_commit_all(repo_dir, message):
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Graph AB Fixture",
        GIT_AUTHOR_EMAIL="graph-ab@example.invalid",
        GIT_COMMITTER_NAME="Graph AB Fixture",
        GIT_COMMITTER_EMAIL="graph-ab@example.invalid",
        GIT_AUTHOR_DATE="2024-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2024-01-01T00:00:00Z",
    )
    if not os.path.isdir(os.path.join(repo_dir, ".git")):
        r = subprocess.run(["git", "-C", repo_dir, "init", "-q", "-b", "main"], env=env, capture_output=True, text=True)
        require(r.returncode == 0, f"git init failed: {r.stderr}")
    subprocess.run(["git", "-C", repo_dir, "add", "-A"], env=env, check=True, capture_output=True)
    r = subprocess.run(
        ["git", "-C", repo_dir, "-c", "user.name=Graph AB Fixture", "-c", "user.email=graph-ab@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-qm", message],
        env=env, capture_output=True, text=True,
    )
    require(r.returncode == 0, f"git commit failed: {r.stderr}")


def run_legacy_backfill_id_phase(old_exe, new_exe, work_root, template_root, oracle, rec):
    legacy_root = os.path.join(work_root, "id_stab_legacy_repos")
    legacy_data = os.path.join(work_root, "id_stab_legacy_data")
    clone_fixture_tree(template_root, legacy_root)
    index_fixture(old_exe, legacy_data, legacy_root)
    with McpClient(new_exe, legacy_data, cwd=work_root) as m:
        run_legacy_backfill_id_checks(m, oracle, rec)


def run_mixed_scope_live_phase(old_exe, new_exe, work_root, template_root, oracle, rec):
    group = "mixed_scope_legacy"
    mixed_root = os.path.join(work_root, "mixed_scope_repos")
    clone_fixture_tree(template_root, mixed_root)
    beta_dir = os.path.join(mixed_root, "beta")
    with open(os.path.join(beta_dir, "src", "lib.rs"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(MIXED_BETA_LIB)
    git_commit_all(beta_dir, "legacy caller fixture for mixed scope")

    mixed_data = os.path.join(work_root, "mixed_scope_data")
    if os.path.exists(mixed_data):
        shutil.rmtree(mixed_data)
    cli_run(new_exe, mixed_data, ["index", os.path.join(mixed_root, "alpha"), "--name", "alpha"])
    cli_run(old_exe, mixed_data, ["index", beta_dir, "--name", "beta"])
    legacy_line = find_line_no(MIXED_BETA_LIB, "b.run(5)")
    legacy_site = {"repo": "beta", "path": "src/lib.rs", "line": legacy_line}

    def mixed_shards_present():
        files = shard_files(mixed_data)
        require(len(files) >= 2, f"expected multiple shards in mixed data dir: {files}")
        has_graph = any(single_shard_sections(f).get("GRAPH_DOC", 0) > 0 for f in files)
        has_legacy_only = any(single_shard_sections(f).get("GRAPH_DOC", 0) == 0 for f in files)
        require(has_graph and has_legacy_only,
                f"expected coexisting graph shard and legacy-only shard: graph={has_graph}, legacy_only={has_legacy_only}")
        return f"{len(files)} shards (graph + legacy-only coexist)"

    rec.run("mixed_data_dir_has_graph_and_legacy_only_shards", group, mixed_shards_present)

    state = {}

    def live_setup_and_visibility():
        # Open once to verify preconditions, then keep client open for scope queries.
        m = McpClient(new_exe, mixed_data, cwd=beta_dir, extra_env={"INDEXIO_REPO": "beta"})
        state["m"] = m
        span = m.tool("read_span", {"repo": "beta", "path": "src/lib.rs", "start": legacy_line, "end": legacy_line})
        require("b.run(5)" in span.get("text", ""), f"legacy beta lib.rs line {legacy_line} not readable: {span}")
        wc = m.tool("who_calls", {"name": "run"})
        require(any(h.get("repo") == "beta" and h.get("path") == "src/lib.rs" and h.get("line") == legacy_line for h in wc),
                f"legacy name-based posting missing b.run(5) caller line (test would be vacuous): {wc}")
        g = GraphCaller(m, m.list_tools())
        foo = g.resolve({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": oracle.defs["foo_run"]["line"]})
        require(is_resolved(foo), f"Foo::run did not resolve in mixed data dir: {str(foo)[:300]}")
        if "graph_backed" in foo["symbol"]:
            require(foo["symbol"]["graph_backed"] is True, f"target Foo::run is not graph-backed: {foo['symbol']}")
        state["foo_id"] = sym_id_of(foo["symbol"])
        state["foo_ref"] = sym_ref_of(foo["symbol"])
        state["g"] = g

    rec.run("mixed_target_graph_backed_and_legacy_caller_indexed", group, live_setup_and_visibility)
    try:
        if state.get("m") is not None:
            run_mixed_scope_ref_checks(state["g"], state.get("foo_id"), state.get("foo_ref"), legacy_site, rec, group=group)
    finally:
        if state.get("m") is not None:
            state["m"].close()


def run_empty_repo_coverage_phase(new_exe, work_root, rec):
    group = "empty_graph_coverage"
    empty_repo = os.path.join(work_root, "empty_code_repo")
    os.makedirs(os.path.join(empty_repo, "src"), exist_ok=True)
    with open(os.path.join(empty_repo, "src", "empty.rs"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(ALPHA_EMPTY_MODULE)
    with open(os.path.join(empty_repo, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("empty code repo for coverage checks\n")
    git_commit_all(empty_repo, "empty code repo")
    empty_data = os.path.join(work_root, "empty_code_data")
    cli_run(new_exe, empty_data, ["index", empty_repo, "--name", "emptyrepo"])

    def section_present():
        tot, _ = ab_storage.sections(os.path.join(empty_data, "shards"))
        require("GRAPH_DOC" in tot and tot["GRAPH_DOC"] > 0,
                f"empty-code repo indexed by variant has no GRAPH_DOC bytes: {tot}")
        return f"GRAPH_DOC bytes={tot['GRAPH_DOC']}"

    rec.run("empty_code_repo_has_graph_section_coverage", group, section_present)

    def graph_queries_clean():
        with McpClient(new_exe, empty_data, cwd=work_root) as m:
            listed = m.tool("list_files", {"pattern": "**/*.rs", "repo": "emptyrepo"})
            require(any(f.get("path") == "src/empty.rs" for f in listed.get("files", [])),
                    f"empty code file was not indexed: {listed}")
            ok, res = m.tool_raw("resolve_symbol", {"symbol": "run", "repo": "emptyrepo"})
            require(not ok or (isinstance(res, dict) and not is_resolved(res) and not res.get("symbol")),
                    f"empty-code repo resolved phantom symbol: {res}")
            r = m.tool("find_references", {"symbol": "run", "repo": "emptyrepo", "limit": 50})
            require(isinstance(r.get("references"), list) and r["references"] == [],
                    f"empty-code repo returned non-empty references: {r}")
            require(r.get("fallback_used") is False and not r.get("ambiguous"),
                    f"empty-code repo reported fallback/ambiguity instead of clean empty graph: fallback_used={r.get('fallback_used')}, ambiguous={r.get('ambiguous')}")
            g = GraphCaller(m, m.list_tools())
            tr = g.traverse({"symbol": "run", "repo": "emptyrepo"}, extra={"depth": 1})
            check_traverse_envelope(tr, "empty-code-repo-trav")
            require(tr["fallback_used"] is False and len(tr["nodes"]) == 0 and len(tr["edges"]) == 0,
                    f"empty-code repo traverse returned non-empty nodes/edges or fallback: {str(tr)[:300]}")
        return "empty-code repo resolve/refs/traverse clean with fallback_used=False"

    rec.run("empty_code_repo_graph_queries_clean_empty", group, graph_queries_clean)


def run_legacy_fallback_phase(old_exe, new_exe, work_root, template_root, oracle, rec):
    group = "legacy_fallback_backfill"
    base_data = os.path.join(work_root, "legacy_base_data")
    legacy_repo_root = os.path.join(work_root, "legacy_repo")

    def build_legacy_index():
        clone_fixture_tree(template_root, legacy_repo_root)
        index_fixture(old_exe, base_data, legacy_repo_root)
        a_dir = os.path.join(work_root, "legacy_ctl_data")
        b_dir = os.path.join(work_root, "legacy_var_data")
        for d in (a_dir, b_dir):
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(base_data, d)
        return a_dir, b_dir

    paths = {}

    def setup():
        a_dir, b_dir = build_legacy_index()
        paths.update(a=a_dir, b=b_dir)
        return {"a_data": a_dir, "b_data": b_dir}

    rec.run("build_control_legacy_index_copies", group, setup)

    def legacy_equiv_on_unbackfilled():
        require(paths, "legacy index setup failed")
        with McpClient(old_exe, paths["a"], cwd=work_root) as ma, McpClient(new_exe, paths["b"], cwd=work_root) as mb:
            la = run_legacy_suite(ma, oracle)
            lb = run_legacy_suite(mb, oracle)
            legacy_oracle_checks(oracle, la)
            legacy_oracle_checks(oracle, lb)
            compare_legacy_maps(la, lb, [work_root])
            tools_b = mb.list_tools()
            check_variant_tools(ma.list_tools(), tools_b)

    rec.run("variant_reads_legacy_index_legacy_equivalence", group, legacy_equiv_on_unbackfilled)

    def variant_graph_calls_report_fallback():
        require(paths, "legacy index setup failed")
        with McpClient(new_exe, paths["b"], cwd=work_root) as mb:
            g = GraphCaller(mb, mb.list_tools())
            r = g.refs({"symbol": "parse_config", "repo": "alpha", "limit": 100})
            require(fallback_reported(r), f"find_references on legacy shards did not report fallback/coverage: {str(r)[:500]}")
            refs = r.get("references")
            require(isinstance(refs, list) and len(refs) > 0,
                    f"find_references on legacy index reported zero references (false empty): {str(r)[:500]}")
            for x in refs[:5]:
                require("repo" in x and "path" in x and "line" in x, f"fallback reference missing location: {x}")

            l1 = g.resolve({"symbol": "level_one", "repo": "alpha"})
            if is_resolved(l1):
                sel = {"id": sym_id_of(l1["symbol"])}
            else:
                sel = {"symbol": "level_one", "repo": "alpha"}
            tr = g.traverse(sel, direction="out", edge_kind="calls", extra={"depth": 2})
            check_traverse_envelope(tr, "legacy-fallback-traverse")
            require(fallback_reported(tr), f"graph_traverse on legacy index did not report fallback_used/coverage: {tr.get('fallback_used')}")

    rec.run("graph_calls_on_legacy_shards_report_fallback_not_zero", group, variant_graph_calls_report_fallback)

    def full_refresh_backfills_graph():
        require(paths, "legacy index setup failed")
        with McpClient(new_exe, paths["b"], cwd=work_root) as mb:
            refresh_via_mcp(mb)
            g = GraphCaller(mb, mb.list_tools())
            r = g.refs({"symbol": "parse_config", "repo": "alpha", "limit": 100})
            require(r.get("fallback_used") is False and not fallback_reported(r),
                    f"after full refresh_index variant still reports fallback on backfilled repo: {str(r)[:500]}")
            want = [oracle.sites[k] for k in ("beta_parse", "gamma_parse", "parse_in_chain")]
            rr, _ = refs_with_scope_fallback(
                g, {"symbol": "parse_config", "repo": "alpha", "limit": 100},
                lambda resp: all(any(ref_at_site(x, s) for x in resp["references"]) for s in want),
            )
            require(not fallback_reported(rr) and rr.get("fallback_used") is False,
                    f"backfilled cross-repo references still report fallback: {str(rr)[:400]}")
            locs = {(x.get("repo"), x.get("path"), x.get("line")) for x in rr.get("references", [])}
            for s in want:
                require((s["repo"], s["path"], s["line"]) in locs,
                        f"after backfill parse_config references lost {s}: got {sorted(locs)}")
        with McpClient(old_exe, paths["a"], cwd=work_root) as ma, McpClient(new_exe, paths["b"], cwd=work_root) as mb:
            la = run_legacy_suite(ma, oracle)
            lb = run_legacy_suite(mb, oracle)
            compare_legacy_maps(la, lb, [work_root])

    rec.run("full_refresh_backfills_unchanged_legacy_files", group, full_refresh_backfills_graph)


def run_cross_compat_phases(old_exe, new_exe, work_root, template_root, oracle, rec):
    # Build a clean variant index (pre-edit) so legacy coordinates match oracle.
    vrepos = os.path.join(work_root, "vbase_repos")
    vdata = os.path.join(work_root, "vbase_data")
    clone_fixture_tree(template_root, vrepos)
    index_fixture(new_exe, vdata, vrepos)
    rec.run("clean_variant_index_built_for_cross_compat", "cross_compat",
            lambda: check_graph_sections_present(vdata))

    def forward_compat():
        fwd = os.path.join(work_root, "fwd_control_on_variant")
        if os.path.exists(fwd):
            shutil.rmtree(fwd)
        shutil.copytree(vdata, fwd)
        with McpClient(old_exe, fwd, cwd=work_root) as ma:
            tools_a = ma.list_tools()
            check_control_tools(tools_a)
            la = run_legacy_suite(ma, oracle)
            legacy_oracle_checks(oracle, la)
        with McpClient(new_exe, vdata, cwd=work_root) as mb:
            lb = run_legacy_suite(mb, oracle)
            compare_legacy_maps(la, lb, [work_root, fwd, vdata])
        return "control served legacy tools on variant-written graph shards"

    rec.run("forward_compat_control_opens_variant_shards", "forward_compat", forward_compat)

    mixed = os.path.join(work_root, "mixed_stripped_data")

    def prepare_mixed():
        if os.path.exists(mixed):
            shutil.rmtree(mixed)
        shutil.copytree(vdata, mixed)
        compact_data(old_exe, mixed, 1)
        tot, _ = ab_storage.sections(os.path.join(mixed, "shards"))
        require(tot.get("GRAPH_DOC", 0) == 0,
                f"expected control compaction to strip GRAPH_DOC sections for this test, got {tot}")

    rec.run("control_compaction_strips_graph_sections_fixture", "mixed_version", prepare_mixed)

    def mixed_variant_reads():
        require(os.path.isdir(mixed), "mixed fixture dir missing")
        with McpClient(new_exe, mixed, cwd=work_root) as mb:
            lb = run_legacy_suite(mb, oracle)
            legacy_oracle_checks(oracle, lb)
            g = GraphCaller(mb, mb.list_tools())
            r = g.refs({"symbol": "parse_config", "repo": "alpha", "limit": 100})
            require(fallback_reported(r), f"graph-stripped shard find_references did not report fallback: {str(r)[:500]}")
            require(isinstance(r.get("references"), list) and len(r["references"]) > 0,
                    f"graph-stripped shard reported false zero references: {str(r)[:500]}")
            rf = g.refs({"symbol": "Foo::run", "repo": "alpha", "limit": 100})
            if not isinstance(rf.get("references"), list):
                rf = g.refs({"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": oracle.defs["foo_run"]["line"], "limit": 100})
            require(isinstance(rf.get("references"), list), "mixed shard find_references on run failed")

    rec.run("variant_reads_graph_stripped_shards_with_fallback", "mixed_version", mixed_variant_reads)


# ---------------------------------------------------------------------------
# Top-level modes
# ---------------------------------------------------------------------------


def build_paired_fixture_trees(work_root):
    template = os.path.join(work_root, "template")
    if os.path.exists(template):
        shutil.rmtree(template)
    oracle = write_fixture(template)
    repos_a = os.path.join(work_root, "a", "repos")
    repos_b = os.path.join(work_root, "b", "repos")
    for dest in (repos_a, repos_b):
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        clone_fixture_tree(template, dest)
    for repo in REPO_NAMES:
        ha = git_head(os.path.join(repos_a, repo))
        hb = git_head(os.path.join(repos_b, repo))
        ht = git_head(os.path.join(template, repo))
        require(ha == hb == ht, f"fixture commit hashes not deterministic for {repo}: {ha}, {hb}, {ht}")
    return template, oracle, repos_a, repos_b


def run_control_only(old_exe, work_root, rec):
    group = "control_live"
    oracle = None
    dirs = {}

    def setup():
        nonlocal oracle
        oracle = write_fixture(os.path.join(work_root, "template"))
        repos_a = os.path.join(work_root, "a", "repos")
        repos_a2 = os.path.join(work_root, "a2", "repos")
        for dest in (repos_a, repos_a2):
            clone_fixture_tree(os.path.join(work_root, "template"), dest)
        data_a = os.path.join(work_root, "a", "data")
        data_a2 = os.path.join(work_root, "a2", "data")
        index_fixture(old_exe, data_a, repos_a)
        index_fixture(old_exe, data_a2, repos_a2)
        dirs.update(repos_a=repos_a, repos_a2=repos_a2, data_a=data_a, data_a2=data_a2)
        return {"shard_counts": [len(shard_files(data_a)), len(shard_files(data_a2))]}

    rec.run("fixture_build_clone_and_index", group, setup)

    def schemas():
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma:
            tools = ma.list_tools()
        check_control_tools(tools)
        ok, payload = None, None
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma:
            ok, payload = ma.tool_raw("resolve_symbol", {})
        require(not ok and isinstance(payload, dict) and "rpc_error" in payload,
                f"control resolve_symbol should be unknown tool RPC error: {payload}")
        return f"{len(tools)} tools; graph tools absent; -32602 for resolve_symbol"

    rec.run("control_mcp_init_tools_and_absent_graph_tools", group, schemas)

    def legacy_initial():
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma, McpClient(old_exe, dirs["data_a2"], cwd=work_root) as mb:
            la = run_legacy_suite(ma, oracle)
            lb = run_legacy_suite(mb, oracle)
            legacy_oracle_checks(oracle, la)
            legacy_oracle_checks(oracle, lb)
            compare_legacy_maps(la, lb, [dirs["repos_a"], dirs["repos_a2"]])
            check_index_stats_parity(ma, mb)

    rec.run("control_legacy_results_deterministic_across_data_dirs", group, legacy_initial)

    edited = {}

    def edit_refresh():
        ea = apply_fixture_edits(dirs["repos_a"])
        eb = apply_fixture_edits(dirs["repos_a2"])
        require(ea == eb, "identical edits diverged between fixture copies")
        edited.update(ea)
        coords = edited_legacy_coords(edited)
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma, McpClient(old_exe, dirs["data_a2"], cwd=work_root) as mb:
            refresh_via_mcp(ma)
            refresh_via_mcp(mb)
            la = run_legacy_suite(ma, oracle, coords)
            lb = run_legacy_suite(mb, oracle, coords)
            legacy_oracle_checks(oracle, la, coords)
            legacy_oracle_checks(oracle, lb, coords)
            compare_legacy_maps(la, lb, [dirs["repos_a"], dirs["repos_a2"]])
        grow_shards(old_exe, dirs["data_a"], os.path.join(dirs["repos_a"], "alpha"), rounds=4)
        grow_shards(old_exe, dirs["data_a2"], os.path.join(dirs["repos_a2"], "alpha"), rounds=4)

    rec.run("control_worktree_edit_refresh_and_delta_shards", group, edit_refresh)

    def compact_and_compare():
        before_a = len(shard_files(dirs["data_a"]))
        before_b = len(shard_files(dirs["data_a2"]))
        require(before_a >= 4 and before_b >= 4, f"expected >=4 shards before compaction: {before_a}, {before_b}")
        coords = edited_legacy_coords(edited)
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma:
            pre = run_legacy_suite(ma, oracle, coords)
        compact_data(old_exe, dirs["data_a"], 1)
        after_a = len(shard_files(dirs["data_a"]))
        require(after_a < before_a, f"compaction did not reduce shard count: {before_a} -> {after_a}")
        with McpClient(old_exe, dirs["data_a"], cwd=work_root) as ma:
            post = run_legacy_suite(ma, oracle, coords)
            legacy_oracle_checks(oracle, post, coords)
        compare_legacy_maps(pre, post, [dirs["repos_a"]])
        tot, raw = ab_storage.sections(os.path.join(dirs["data_a"], "shards"))
        require("DOCS" in tot and "SYM_FST" in tot and raw > 0, f"unexpected section report after compaction: {tot}, raw={raw}")
        return f"shards {before_a}->{after_a}; raw_text={raw}; sections={len(tot)}"

    rec.run("control_compaction_preserves_legacy_and_storage_sections", group, compact_and_compare)


def run_full_ab(old_exe, new_exe, work_root, rec, args):
    group = "preflight"
    state = {}

    def preflight():
        require(os.path.isfile(old_exe), f"control binary not found: {old_exe}")
        require(os.path.isfile(new_exe), f"variant binary not found: {new_exe} (pass --new or build target/release)")
        template, oracle, repos_a, repos_b = build_paired_fixture_trees(work_root)
        data_a = os.path.join(work_root, "a", "data")
        data_b = os.path.join(work_root, "b", "data")
        index_fixture(old_exe, data_a, repos_a)
        index_fixture(new_exe, data_b, repos_b)
        state.update(template=template, oracle=oracle, repos_a=repos_a, repos_b=repos_b, data_a=data_a, data_b=data_b)
        return {"data_a": data_a, "data_b": data_b}

    if not rec.run("binaries_present_and_paired_indexes_built", group, preflight):
        return
    oracle = state["oracle"]
    data_a, data_b = state["data_a"], state["data_b"]
    repos_a, repos_b = state["repos_a"], state["repos_b"]
    tools_pair = {}

    def contract_a():
        with McpClient(old_exe, data_a, cwd=work_root) as ma:
            ta = ma.list_tools()
        check_control_tools(ta)
        tools_pair["a"] = ta
        return f"{len(ta)} tools"

    def contract_b():
        with McpClient(new_exe, data_b, cwd=work_root) as mb:
            tb = mb.list_tools()
        tools_pair["b"] = tb
        if tools_pair.get("a"):
            check_variant_tools(tools_pair["a"], tb)
        else:
            names = {t["name"] for t in tb}
            require(set(NEW_TOOLS) <= names, f"variant missing graph tools: {set(NEW_TOOLS) - names}")
        return f"{len(tb)} tools"

    rec.run("control_tools_and_six_always_loaded", "mcp_contract", contract_a)
    rec.run("variant_new_tools_and_additive_legacy_schemas", "mcp_contract", contract_b)

    def legacy_initial():
        with McpClient(old_exe, data_a, cwd=work_root) as ma, McpClient(new_exe, data_b, cwd=work_root) as mb:
            la = run_legacy_suite(ma, oracle)
            lb = run_legacy_suite(mb, oracle)
            legacy_oracle_checks(oracle, la)
            legacy_oracle_checks(oracle, lb)
            compare_legacy_maps(la, lb, [work_root, repos_a, repos_b])
            check_index_stats_parity(ma, mb)
            state["legacy_initial_a"] = la
        if args.capture_baseline and tools_pair.get("a"):
            with open(args.capture_baseline, "w", encoding="utf-8") as fh:
                json.dump({"tools": tools_pair["a"], "legacy": normalize_legacy(la, [work_root])}, fh, indent=2, sort_keys=True)

    rec.run("initial_legacy_behavior_normalized_equivalent", "legacy_compat", legacy_initial)

    def variant_graph_block():
        with McpClient(new_exe, data_b, cwd=work_root) as mb:
            g = GraphCaller(mb, mb.list_tools())
            ctx = run_resolve_checks(g, oracle, rec)
            run_reference_checks(g, oracle, ctx, rec)
            run_traverse_checks(g, oracle, ctx, rec)
            run_followup_tool_checks(g, oracle, ctx, rec)
            run_module_handle_checks(g, oracle, ctx, rec)
            run_island_empty_ref_checks(g, oracle, rec)
            state["ctx"] = ctx
            state["g_tools"] = mb.list_tools()

    rec.run("variant_graph_suite_session", "variant_graph", variant_graph_block)
    state.setdefault("ctx", {})

    # Keep edit/refresh in its own session; B's MCP process stays open across refresh calls.
    try:
        with McpClient(old_exe, data_a, cwd=os.path.dirname(data_a)) as ma, McpClient(new_exe, data_b, cwd=work_root) as mb:
            g_b = GraphCaller(mb, mb.list_tools())
            state["coords"] = run_edit_refresh_phase(ma, mb, g_b, oracle, state.get("ctx") or {}, repos_a, repos_b, rec)
    except Exception as e:  # noqa: BLE001
        rec.record("refresh_edit_session_error", "refresh_edit", False, f"{type(e).__name__}: {e}")
        with open(os.path.join(repos_b, "alpha", "src", "types.rs"), encoding="utf-8") as fh:
            ta = fh.read()
        with open(os.path.join(repos_b, "alpha", "src", "engine.rs"), encoding="utf-8") as fh:
            ea = fh.read()
        state["coords"] = edited_legacy_coords({
            "foo_line": find_line_no(ta, "pub fn run(", after_anchor="impl Foo {"),
            "bar_line": find_line_no(ta, "pub fn run(", after_anchor="impl Bar {"),
            "eng_foo_line": find_line_no(ea, "f.run(3)"),
            "both_bar_line": find_line_no(ea, "b.run(2)"),
            "l1_l2_line": find_line_no(ea, "level_two() + 1"),
        })

    run_compaction_phase(old_exe, new_exe, data_a, data_b, repos_a, repos_b, oracle, state["coords"], rec)

    # Cross-binary shard scenarios on clean fixture coordinates.
    run_legacy_fallback_phase(old_exe, new_exe, work_root, state["template"], oracle, rec)
    run_cross_compat_phases(old_exe, new_exe, work_root, state["template"], oracle, rec)

    # Validator regression scenarios (findings 3 and 5 on dedicated fixtures, empty-repo coverage).
    run_legacy_backfill_id_phase(old_exe, new_exe, work_root, state["template"], oracle, rec)
    run_mixed_scope_live_phase(old_exe, new_exe, work_root, state["template"], oracle, rec)
    run_empty_repo_coverage_phase(new_exe, work_root, rec)


# ---------------------------------------------------------------------------
# Self-test (unit-like validation without production graph tools)
# ---------------------------------------------------------------------------


def fake_tools(selector_style="object", ref_filter="ref_kind"):
    sp = lambda desc: {"type": "string", "description": desc}
    tools = []
    for name in LEGACY_TOOLS:
        tools.append({"name": name, "description": name, "inputSchema": {"type": "object", "properties": {}, "required": []}})
    selector_props = {
        "id": sp("symbol id"), "ref": sp("source ref"), "symbol": sp("name"), "repo": sp("repo"),
        "path": sp("path"), "line": {"type": "integer"},
        "kind": {"type": "string", "enum": ["fn", "struct", "trait"]},
        "limit": {"type": "integer"},
    }
    tools.append({
        "name": "resolve_symbol",
        "description": "resolve",
        "inputSchema": {
            "type": "object",
            "properties": dict(selector_props),
            "required": [],
        },
    })
    tools.append({
        "name": "find_references",
        "description": "refs",
        "inputSchema": {
            "type": "object",
            "properties": {
                **selector_props,
                "scope": {"type": "string", "enum": ["all", "repo"]},
                "ref_kind" if ref_filter == "ref_kind" else "ref_kinds": (
                    {"type": "string", "enum": ["call", "type", "value"]}
                    if ref_filter == "ref_kind"
                    else {"type": "array", "items": {"type": "string", "enum": ["call", "type", "value", "inherit", "implement", "import"]}}
                ),
                "include_heuristic": {"type": "boolean"},
                "offset": {"type": "integer"},
            },
            "required": [],
        },
    })
    sel_type = {"type": "string"} if selector_style == "string" else {"type": "object"}
    tools.append({
        "name": "graph_traverse",
        "description": "traverse",
        "inputSchema": {
            "type": "object",
            "properties": {
                "starts": {"type": "array", "items": sel_type},
                "start": sel_type,
                "edge_types": {"type": "array", "items": {"type": "string", "enum": ["calls", "references", "imports", "containment", "implements"]}},
                "direction": {"type": "string", "enum": ["in", "out"]},
                "depth": {"type": "integer"},
                "scope": {"type": "string"},
                "include_heuristic": {"type": "boolean"},
                "max_nodes": {"type": "integer"},
                "max_edges": {"type": "integer"},
                "max_fanout": {"type": "integer"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": [],
        },
    })
    for t in tools:
        if t["name"] in ALWAYS_LOAD:
            t["_meta"] = {"anthropic/alwaysLoad": True}
    # Patch impact_of_symbol and read_span additive props for realism.
    for t in tools:
        if t["name"] == "impact_of_symbol":
            t["inputSchema"]["properties"] = {"names": {"type": "array"}, "targets": {"type": "array"}, "symbol_ids": {"type": "array"}, "depth": {"type": "integer"}}
        if t["name"] == "read_span":
            t["inputSchema"]["properties"] = {"repo": sp("r"), "path": sp("p"), "start": {"type": "integer"}, "end": {"type": "integer"}, "id": sp("id"), "ref": sp("ref")}
    return tools


def block_end_line(lines, start_line):
    depth = 0
    seen = False
    for i in range(start_line - 1, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
        if seen and depth == 0:
            return i + 1
    return start_line


class FakeGraphBackend:
    """In-process stand-in for the variant MCP graph tools, driven by FixtureOracle."""

    def __init__(self, oracle, bug=None, selector_style="object", ref_filter="ref_kind",
                 legacy_pre_backfill=False, mixed_scope=False):
        self.oracle = oracle
        self.bug = bug
        self.selector_style = selector_style
        self.ref_filter = ref_filter
        self.initial_legacy = legacy_pre_backfill
        self.backfilled = False
        self.mixed_scope = mixed_scope
        self.tools = fake_tools(selector_style, ref_filter)
        self.syms = {}
        self.graph_ids = {}
        self.by_id = {}
        self.by_ref = {}
        for key, spec in oracle.defs.items():
            lines = oracle.files[(spec["repo"], spec["path"])].splitlines()
            end_line = block_end_line(lines, spec["line"])
            sid = f"graphsym_{key}"
            sref = f"{spec['repo']}:{spec['path']}:{spec['line']}-{end_line}"
            kind = "struct" if spec["name"] in ("Foo", "Bar") and key.endswith("struct") else ("trait" if spec["name"] == "Runner" else "fn")
            s = {
                "id": sid, "ref": sref, "name": spec["name"], "qualified_name": spec["qname"],
                "repo": spec["repo"], "path": spec["path"], "line": spec["line"],
                "start_line": spec["line"], "end_line": end_line, "kind": kind,
                "graph_backed": not legacy_pre_backfill,
                "param_count": 1 if key in BACKFILL_METHOD_KEYS else 0,
            }
            if legacy_pre_backfill and key in BACKFILL_METHOD_KEYS:
                lid = f"slegacy_{key}"
                s["id"] = lid
                self.by_id[lid] = key
            else:
                self.by_id[sid] = key
            self.syms[key] = s
            self.graph_ids[key] = sid
            self.by_ref[sref] = key

        self.module_syms = []
        for mid, key_s, path, label in (
            ("m" + "0123456789abcdef0123456789abcdef", "m_types", "src/types.rs", "types"),
            ("m" + "fedcba9876543210fedcba9876543210", "m_engine", "src/engine.rs", "engine"),
        ):
            lines = oracle.files[("alpha", path)].splitlines()
            self.module_syms.append({
                "id": mid, "ref": f"alpha:{path}:1-{len(lines)}", "repo": "alpha", "path": path,
                "name": label, "qualified_name": label, "kind": "module", "start_line": 1,
                "end_line": len(lines), "line": 1, "graph_backed": True,
            })
        self.mod_by_id = {m["id"]: m for m in self.module_syms}
        self.mod_by_ref = {m["ref"]: m for m in self.module_syms}

        # Outgoing typed edges: (src_key, dst_key, edge_type).
        self.out_edges = [(s, d, "calls") for s, d in oracle.call_edges]
        self.out_edges += [
            ("foo_struct", "foo_run", "containment"),
            ("foo_struct", "foo_new", "containment"),
            ("bar_struct", "bar_run", "containment"),
            ("call_aliased_util", "level_three", "imports"),
            ("cross_file_chain_entry", "parse_config", "imports"),
            ("cross_file_chain_entry", "level_three", "imports"),
            ("foo_struct", "runner_trait", "implements"),
            ("bar_struct", "runner_trait", "implements"),
        ]

    def list_tools(self):
        return copy.deepcopy(self.tools)

    def _select(self, args):
        if args.get("id"):
            k = self.by_id.get(args["id"])
            return [k] if k else []
        if args.get("ref"):
            k = self.by_ref.get(args["ref"])
            if not k and ":" in args["ref"]:
                m = re.match(r"^(.*?):(.*):(\d+)-(\d+)$", args["ref"])
                if m:
                    repo, path, st, en = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
                    return [k for k, s in self.syms.items() if s["repo"] == repo and s["path"] == path and st <= s["line"] <= en]
            return [k] if k else []
        sym = args.get("symbol")
        if not sym:
            return None  # invalid empty selector
        out = []
        for k, s in self.syms.items():
            if sym == s["qualified_name"] or sym == s["name"]:
                if args.get("repo") and s["repo"] != args["repo"]:
                    continue
                if args.get("path") and s["path"] != args["path"]:
                    continue
                if args.get("line") is not None:
                    ln = args["line"]
                    if self.bug == "line_prefix_filter":
                        if s["line"] > ln:
                            continue
                    elif not (s["start_line"] <= ln <= s["end_line"]):
                        continue
                if args.get("kind") and s["kind"] != args["kind"]:
                    continue
                out.append(k)
        out.sort(key=lambda k: (self.syms[k]["path"], self.syms[k]["line"]))
        return out

    def _ref_for_site(self, s):
        lines = self.oracle.files[(s["repo"], s["path"])].splitlines()
        line_text = lines[s["line"] - 1]
        col = line_text.find(s["token"])
        col = col if col > 0 else 1
        by = "import" if s["key"] in ("beta_alias_l3", "beta_parse", "gamma_parse", "beta_qual_l3") else "local"
        if s["repo"] != "alpha":
            by = "import"
        return {
            "repo": s["repo"], "path": s["path"], "line": s["line"], "col": col,
            "ref_kind": "call", "enclosing": s["enclosing"], "resolved_by": by,
            "snippet": line_text.strip(),
        }

    def _graph_refs(self, target_key, args):
        if target_key == "foo_run" and self.bug == "cross_wire_foo_refs":
            keys = list(self.oracle.callers_of_def["foo_run"]) + ["eng_bar", "both_bar"]
        elif target_key == "bar_run" and self.bug == "cross_wire_bar_refs":
            keys = list(self.oracle.callers_of_def["bar_run"]) + ["eng_foo", "both_foo"]
        else:
            keys = list(self.oracle.callers_of_def.get(target_key, []))
        refs = []
        for k in keys:
            s = self.oracle.sites.get(k)
            if not s:
                continue
            r = self._ref_for_site(s)
            if s["key"] == "beta_alias_l3" and self.bug == "alias_as_heuristic":
                r["resolved_by"] = "heuristic"
            if self.bug == "heuristic_by_default" and k in ("both_foo", "both_bar"):
                r["resolved_by"] = "heuristic"
            refs.append(r)
        if args.get("include_heuristic") and target_key == "foo_run":
            extra = dict(self._ref_for_site(self.oracle.sites["local_foo"]))
            extra["col"] = max(1, extra["col"] - 1)
            extra["resolved_by"] = "heuristic"
            refs.append(extra)
        if not args.get("include_heuristic"):
            refs = [r for r in refs if r["resolved_by"] != "heuristic"]
        if args.get("ref_kind"):
            want_rk = args["ref_kind"] if isinstance(args["ref_kind"], str) else args["ref_kind"][0]
            refs = [r for r in refs if r["ref_kind"] == want_rk]
        if args.get("ref_kinds"):
            rk_set = set(args["ref_kinds"])
            refs = [r for r in refs if r["ref_kind"] in rk_set]
        refs.sort(key=lambda r: (r["repo"], r["path"], r["line"], r["col"]))
        return refs

    def tool(self, name, args):
        ok, payload = self.tool_raw(name, args)
        if not ok:
            raise ToolFailure(f"{name} failed: {payload}")
        return payload

    def _pub_sym(self, key):
        return dict(self.syms[key])

    def _fake_legacy_ref(self):
        ln = find_line_no(MIXED_BETA_LIB, "b.run(5)")
        return {
            "repo": "beta", "path": "src/lib.rs", "line": ln, "col": 5,
            "ref_kind": "call", "enclosing": "call_bar", "resolved_by": "legacy",
            "snippet": "b.run(5)",
        }

    def tool_raw(self, name, args):
        if name == "refresh_index":
            self.backfilled = True
            if self.initial_legacy:
                for k, s in self.syms.items():
                    s["graph_backed"] = True
                    if k not in BACKFILL_METHOD_KEYS:
                        continue
                    old_id = s["id"]
                    if self.bug == "backfill_changes_method_ids":
                        new_id = self.graph_ids[k]
                        self.by_id.pop(old_id, None)
                        self.by_id[new_id] = k
                        s["id"] = new_id
                        s["param_count"] = s.get("param_count", 1) + 1
                    elif self.bug == "backfill_old_id_returns_new_symbol_id":
                        new_id = self.graph_ids[k]
                        self.by_id[new_id] = k
                        s["id"] = new_id
            return True, {"changed_repos": [], "failed": [], "reloaded": True, "repos": []}

        if name == "resolve_symbol":
            if self.bug != "module_handles_dead":
                if args.get("id") in self.mod_by_id:
                    m = self.mod_by_id[args["id"]]
                    return True, {"resolved": True, "ambiguous": False, "symbol": dict(m), "candidates": [],
                                  "fallback_used": False, "graph_backed": True}
                if args.get("ref") in self.mod_by_ref:
                    m = self.mod_by_ref[args["ref"]]
                    return True, {"resolved": True, "ambiguous": False, "symbol": dict(m), "candidates": [],
                                  "fallback_used": False, "graph_backed": True}
            keys = self._select(args)
            fb_used = bool(self.initial_legacy and not self.backfilled)
            if keys is None:
                return False, {"rpc_error": {"code": -32602, "message": "selector required"}}
            if keys and self.bug == "ambiguous_guesses" and len(keys) > 1:
                return True, {"resolved": True, "ambiguous": False, "symbol": self._pub_sym(keys[0]), "candidates": []}
            if len(keys) == 1:
                return True, {"resolved": True, "ambiguous": False, "symbol": self._pub_sym(keys[0]), "candidates": [],
                              "fallback_used": fb_used, "graph_backed": not fb_used}
            if not keys and not (args.get("id") or args.get("ref")) and not args.get("symbol"):
                return False, {"rpc_error": {"code": -32602, "message": "invalid selector"}}
            return True, {
                "resolved": False, "ambiguous": len(keys) > 1, "symbol": None,
                "candidates": [self._pub_sym(k) for k in keys],
                "fallback_used": fb_used, "graph_backed": not fb_used,
            }

        if name == "find_references":
            if self.mixed_scope:
                keys_m = self._select(args)
                if keys_m == ["foo_run"] and args.get("scope") in ("current", "all"):
                    sc = args["scope"]
                    leak = (sc == "current" and self.bug == "mixed_scope_current_leak") or (
                        sc == "all" and self.bug == "mixed_scope_all_leak"
                    )
                    refs = [self._fake_legacy_ref()] if leak else []
                    return True, {"references": refs, "fallback_used": bool(refs), "ambiguous": False, "candidates": []}
            keys = self._select(args)
            if keys is None or not keys:
                payload = {"references": [], "fallback_used": False, "ambiguous": False, "candidates": []}
                if self.bug == "missing_fallback_meta":
                    payload.pop("fallback_used", None)
                return True, payload
            if len(keys) > 1:
                if self.bug == "ambiguous_guesses":
                    return True, {
                        "references": self._graph_refs(keys[0], args), "fallback_used": False,
                        "ambiguous": False, "candidates": [],
                    }
                payload = {
                    "references": [], "fallback_used": False, "ambiguous": True,
                    "candidates": [self._pub_sym(k) for k in keys],
                }
                if self.bug == "missing_fallback_meta":
                    payload.pop("fallback_used", None)
                return True, payload
            refs = self._graph_refs(keys[0], args)
            offset = int(args.get("offset") or 0)
            limit = args.get("limit")
            page = refs[offset:offset + limit] if limit is not None else refs[offset:]
            fb_used = bool(self.initial_legacy and not self.backfilled)
            if self.bug == "empty_graph_marked_fallback" and not refs:
                fb_used = True
            payload = {
                "references": page, "ambiguous": False, "candidates": [], "fallback_used": fb_used, "coverage": 1.0,
                "symbol": self._pub_sym(keys[0]),
            }
            if self.bug == "missing_fallback_meta":
                payload.pop("fallback_used", None)
            return True, payload

        if name == "graph_traverse":
            raw_starts = []
            if "starts" in args and args["starts"] is not None:
                raw_starts = args["starts"] if isinstance(args["starts"], list) else [args["starts"]]
            elif "start" in args and args["start"] is not None:
                raw_starts = [args["start"]]
            else:
                return False, {"rpc_error": {"code": -32602, "message": "start or starts required"}}
            for item in raw_starts:
                if self.selector_style == "string" and not isinstance(item, str):
                    return False, {"rpc_error": {"code": -32602, "message": "start selector must be string"}}
                if self.selector_style == "object" and isinstance(item, str):
                    return False, {"rpc_error": {"code": -32602, "message": "start selector must be object"}}
            start_keys = []
            for item in raw_starts:
                sel = {"id": item} if isinstance(item, str) else item
                if isinstance(item, str) and item not in self.by_id and ":" in item:
                    sel = {"ref": item}
                ks = self._select(sel if isinstance(sel, dict) else {})
                if ks:
                    start_keys.extend(ks)
            if not start_keys:
                return True, {"starts": [], "nodes": [], "edges": [], "truncated": False, "fallback_used": False}

            direction = args.get("direction") or "out"
            raw_et = args.get("edge_types")
            et_filter = None
            if raw_et:
                vals = raw_et if isinstance(raw_et, list) else [raw_et]
                et_filter = set()
                for v in vals:
                    vl = str(v).lower()
                    if vl in ("calls", "call"):
                        et_filter.add("calls")
                    elif vl in ("containment", "contains"):
                        et_filter.add("containment")
                    elif vl in ("imports", "import"):
                        et_filter.add("imports")
                    elif vl in ("implements", "implement", "inherit", "inherits"):
                        et_filter.add("implements")
                    elif vl in ("references", "reference", "refs"):
                        et_filter.add("calls")

            max_depth = int(args.get("depth") or 2)
            max_nodes = args.get("max_nodes")
            max_edges = args.get("max_edges")
            max_fanout = args.get("max_fanout")
            truncated = False

            adj = {}
            for s, d, kind in self.out_edges:
                if et_filter and kind not in et_filter:
                    continue
                if direction == "in":
                    adj.setdefault(d, []).append((s, kind))
                else:
                    adj.setdefault(s, []).append((d, kind))

            visited = set(start_keys)
            queue_items = [(k, 0) for k in start_keys]
            node_depth = {}
            for k in start_keys:
                node_depth[k] = 0
            edges_out = []
            seen_edges = set()
            frontier_idx = 0
            queue_items = []
            depth_of_item = []
            for k in start_keys:
                queue_items.append(k)
                depth_of_item.append(0)
            while frontier_idx < len(queue_items):
                cur = queue_items[frontier_idx]
                dcur = depth_of_item[frontier_idx]
                frontier_idx += 1
                if dcur >= max_depth:
                    continue
                nbrs = adj.get(cur, [])
                if max_fanout is not None and len(nbrs) > max_fanout:
                    nbrs = nbrs[:max_fanout]
                    truncated = True
                for nxt, kind in nbrs:
                    ekey = (cur, nxt, kind)
                    if ekey not in seen_edges:
                        if max_edges is not None and len(edges_out) >= max_edges and self.bug != "ignore_budget":
                            truncated = True
                            continue
                        seen_edges.add(ekey)
                        edges_out.append({
                            "from": self.syms[cur]["id"] if cur in self.syms else cur,
                            "to": self.syms[nxt]["id"] if nxt in self.syms else nxt,
                            "source": self.syms[cur]["id"] if cur in self.syms else cur,
                            "target": self.syms[nxt]["id"] if nxt in self.syms else nxt,
                            "edge_type": kind, "type": kind, "depth": dcur + 1,
                        })
                    if nxt not in visited or (self.bug == "no_cycle_guard" and dcur + 1 <= max_depth):
                        if max_nodes is not None and len(visited) >= max_nodes and nxt not in visited and self.bug != "ignore_budget":
                            truncated = True
                            continue
                        if nxt not in visited or self.bug == "no_cycle_guard":
                            visited.add(nxt)
                            queue_items.append(nxt)
                            depth_of_item.append(dcur + 1)
                            node_depth[nxt] = min(node_depth.get(nxt, 10**9), dcur + 1)

            if self.bug == "caller_name_collapse" and start_keys == ["foo_run"] and direction == "in":
                extra_s = self.syms["calls_bar_run"]
                visited.add("__fake_bar_caller__")
                node_depth["__fake_bar_caller__"] = 1

            if self.bug == "no_cycle_guard":
                node_keys = queue_items
            else:
                node_keys = sorted(visited, key=lambda k: (0 if k in start_keys else 1, k))
            nodes = []
            for k in node_keys:
                if k == "__fake_bar_caller__":
                    s = dict(self.syms["calls_bar_run"])
                else:
                    s = self.syms.get(k)
                    if not s:
                        continue
                nd = dict(s)
                nd["depth"] = node_depth.get(k, 0) if self.bug != "no_cycle_guard" else min(queue_items.index(k), 3)
                nodes.append(nd)

            limit = args.get("limit")
            offset = int(args.get("offset") or 0)
            if limit is not None and self.bug != "ignore_budget":
                if offset + limit < len(edges_out):
                    truncated = True
                edges_out = edges_out[offset:offset + limit]

            if et_filter and "imports" in et_filter:
                for m in self.module_syms:
                    if not any(node_blob(x).get("id") == m["id"] for x in nodes):
                        mn = dict(m)
                        mn["depth"] = 1
                        nodes.append(mn)
                m0, m1 = self.module_syms[0]["id"], self.module_syms[1]["id"]
                edges_out.append({
                    "from": m0, "to": m1, "src": m0, "dst": m1,
                    "edge_type": "imports", "type": "imports", "depth": 1,
                })

            starts_list = [dict(self.syms[k], depth=0) for k in start_keys if k in self.syms]
            payload = {
                "starts": starts_list, "nodes": nodes, "edges": edges_out,
                "truncated": bool(truncated), "fallback_used": False,
            }
            return True, payload

        if name == "read_span":
            if self.bug != "module_handles_dead":
                mod = None
                if args.get("id") in self.mod_by_id:
                    mod = self.mod_by_id[args["id"]]
                elif args.get("ref") in self.mod_by_ref:
                    mod = self.mod_by_ref[args["ref"]]
                if mod is not None:
                    mlines = self.oracle.files[(mod["repo"], mod["path"])].splitlines()
                    en = mod["end_line"]
                    return True, {
                        "repo": mod["repo"], "path": mod["path"], "start": 1, "end": en,
                        "text": "\n".join(mlines[:en]) + "\n",
                    }
            key = None
            if args.get("id"):
                key = self.by_id.get(args["id"])
            elif args.get("ref"):
                key = self.by_ref.get(args["ref"])
            if not key:
                return False, {"rpc_error": {"code": -32602, "message": "unknown span selector"}}
            spec = self.oracle.defs[key]
            text_full = self.oracle.files[(spec["repo"], spec["path"])]
            lines = text_full.splitlines()
            st = spec["line"]
            en = block_end_line(lines, st)
            if self.bug == "unbounded_span":
                st, en = 1, len(lines)
            body = "\n".join(lines[st - 1:en]) + "\n"
            return True, {"repo": spec["repo"], "path": spec["path"], "start": st, "end": en, "text": body}

        if name == "impact_of_symbol":
            sites = []
            if args.get("symbol_ids") or args.get("targets"):
                keys = []
                for sid in args.get("symbol_ids") or []:
                    if sid in self.by_id:
                        keys.append(self.by_id[sid])
                for trg in args.get("targets") or []:
                    if isinstance(trg, str):
                        if trg in self.by_ref:
                            keys.append(self.by_ref[trg])
                        elif trg in self.by_id:
                            keys.append(self.by_id[trg])
                    elif isinstance(trg, dict) and trg.get("id") in self.by_id:
                        keys.append(self.by_id[trg["id"]])
                for k in keys:
                    if self.bug == "impact_names_leak" and k == "foo_run":
                        use_keys = oracle_keys_foo_and_bar(self.oracle)
                    else:
                        use_keys = self.oracle.callers_of_def.get(k, [])
                    for sk in use_keys:
                        s = self.oracle.sites[sk]
                        sites.append({
                            "repo": s["repo"], "path": s["path"], "line": s["line"],
                            "caller": s["enclosing"], "depth": 1, "symbol": self.syms[k]["name"],
                            "snippet": s["token"], "lang": "Rust",
                        })
            elif args.get("names"):
                names = args["names"] if isinstance(args["names"], list) else [args["names"]]
                use_keys = []
                if "run" in names:
                    use_keys = oracle_keys_foo_and_bar(self.oracle)
                for k in keys_by_name(self.oracle, names):
                    use_keys.extend(self.oracle.callers_of_def.get(k, []))
                seen = set()
                for sk in use_keys:
                    if sk in seen:
                        continue
                    seen.add(sk)
                    s = self.oracle.sites[sk]
                    sites.append({
                        "repo": s["repo"], "path": s["path"], "line": s["line"],
                        "caller": s["enclosing"], "depth": 1, "symbol": "run", "snippet": s["token"], "lang": "Rust",
                    })
            else:
                return False, {"rpc_error": {"code": -32602, "message": "names, targets or symbol_ids required"}}
            return True, {
                "roots": [], "definitions": [], "sites": sites, "files": [], "importers": [],
                "truncated": False, "took_ms": 0,
            }

        return False, {"rpc_error": {"code": -32602, "message": f"unknown tool: {name}"}}


def oracle_keys_foo_and_bar(oracle):
    out = []
    for k in oracle.callers_of_def["foo_run"] + oracle.callers_of_def["bar_run"]:
        if k not in out:
            out.append(k)
    return out


def keys_by_name(oracle, names):
    return [k for k, spec in oracle.defs.items() if spec["name"] in names]


def write_synthetic_cidx(path, section_payloads):
    """Write a minimal valid .cidx header+directory layout with arbitrary section kinds."""
    n = len(section_payloads)
    hdr = bytearray(64)
    hdr[0:8] = b"CIDXSHD1"
    struct.pack_into("<I", hdr, 8, 1)
    struct.pack_into("<I", hdr, 12, n)
    dir_len = n * 24
    off = 64 + dir_len
    placed = []
    body = bytearray()
    for kind, payload in section_payloads:
        while off % 8:
            off += 1
            body.append(0)
        placed.append((kind, off, len(payload)))
        body.extend(payload)
        off += len(payload)
    directory = bytearray()
    for kind, koff, ln in placed:
        directory.extend(struct.pack("<IIQQ", kind, 0, koff, ln))
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(directory)
        fh.write(body)


def make_doc_section(raw_lens):
    out = bytearray()
    for rl in raw_lens:
        rec = bytearray(48)
        struct.pack_into("<I", rec, 44, rl)
        out.extend(rec)
    return bytes(out)


def run_self_test(work_root, rec):
    group = "selftest_fixture"
    oracle = None

    def fixture_determinism():
        nonlocal oracle
        t1 = os.path.join(work_root, "st_tpl1")
        t2 = os.path.join(work_root, "st_tpl2")
        oracle = write_fixture(t1)
        write_fixture(t2)
        validate_oracle_static(oracle, t1)
        for repo in REPO_NAMES:
            h1 = git_head(os.path.join(t1, repo))
            h2 = git_head(os.path.join(t2, repo))
            require(h1 == h2, f"non-deterministic git commit hash for {repo}: {h1} vs {h2}")
        clone = os.path.join(work_root, "st_clone")
        clone_fixture_tree(t1, clone)
        require(open(os.path.join(clone, "alpha", "src", "types.rs"), encoding="utf-8").read() == ALPHA_TYPES, "clone content mismatch")
        # Oracle must reject corrupted fixture text (both body text and call-site lines).
        for repo_key, rel, old, new in (
            ("alpha", "src/types.rs", "self.base + n", "self.other + n"),
            ("alpha", "src/engine.rs", "f.run(3)", "f.other(3)"),
        ):
            bad = FixtureOracle()
            bad.files[(repo_key, rel)] = bad.files[(repo_key, rel)].replace(old, new, 1)
            raised = False
            try:
                validate_oracle_static(bad, None)
            except Exception:  # noqa: BLE001
                raised = True
            require(raised, f"validate_oracle_static failed to catch corrupted fixture text ({old})")
        return {repo: git_head(os.path.join(t1, repo))[:10] for repo in REPO_NAMES}

    rec.run("fixture_written_deterministic_and_self_consistent", group, fixture_determinism)

    def normalization_unit():
        a = {"took_ms": 12, "hits": [{"path": "b", "score": 1.00001}, {"path": "a"}], "p": r"C:\tmp\foo"}
        b = {"took_ms": 99, "hits": [{"path": "a"}, {"path": "b", "score": 1.0}], "p": "C:/tmp/foo"}
        require(normalize_legacy(a, [r"C:\tmp\foo"]) == normalize_legacy(b, ["C:/tmp/foo"]), "normalize_legacy mismatch")

    rec.run("legacy_normalization_strips_timings_roots_and_order", group, normalization_unit)

    def storage_sections_unit():
        for k, name in ((12, "GRAPH_DOC"), (13, "REF_FST"), (14, "REF_POST"), (15, "IMPORT_FST"), (16, "IMPORT_POST")):
            require(ab_storage.KINDS.get(k) == name, f"ab_storage KINDS[{k}] != {name}: {ab_storage.KINDS.get(k)}")

        shards = os.path.join(work_root, "synthetic_shards")
        os.makedirs(shards, exist_ok=True)
        payloads1 = []
        for k in range(1, 17):
            if k == 1:
                payloads1.append((k, make_doc_section([120, 230])))
            elif k == 12:
                payloads1.append((k, b"G" * 4321))
            else:
                payloads1.append((k, bytes([k]) * (100 + k)))
        payloads1.append((99, b"U" * 77))
        payloads1.reverse()  # put GRAPH_DOC/DOCS late in the directory, beyond entry index 12
        write_synthetic_cidx(os.path.join(shards, "s1.cidx"), payloads1)

        payloads2 = [
            (16, b"i" * 300),
            (14, b"p" * 200),
            (1, make_doc_section([50])),
            (11, b"m" * 40),
        ]
        write_synthetic_cidx(os.path.join(shards, "s2.cidx"), payloads2)

        tot, raw = ab_storage.sections(shards)
        expected = {}
        for k, payload in payloads1 + payloads2:
            name = ab_storage.KINDS.get(k, k)
            expected[name] = expected.get(name, 0) + len(payload)
        require(tot == expected, f"sections() mismatch: {tot} != {expected}")
        require(raw == 120 + 230 + 50, f"raw DOCS byte sum wrong: {raw}")
        require(tot["GRAPH_DOC"] == 4321, f"late GRAPH_DOC directory entry truncated: {tot['GRAPH_DOC']}")

        bad_dir = os.path.join(work_root, "bad_shards")
        os.makedirs(bad_dir, exist_ok=True)
        with open(os.path.join(bad_dir, "bad.cidx"), "wb") as fh:
            fh.write(b"NOTSHARD" + b"\0" * 56)
        err = False
        try:
            ab_storage.sections(bad_dir)
        except ValueError:
            err = True
        require(err, "sections() accepted bad shard magic")

    rec.run("ab_storage_sections_17_plus_and_4_sections", group, storage_sections_unit)

    # Schema checker against a mock variant schema list.
    def schema_check_on_mock():
        t = fake_tools()
        check_control_tools([x for x in t if x["name"] not in NEW_TOOLS])
        check_variant_tools(fake_tools(), t)
        # Negative checks: variant missing new tools or changed legacy schema must fail.
        broken1 = [x for x in t if x["name"] != "graph_traverse"]
        caught = False
        try:
            check_variant_tools(t, broken1)
        except Exception:  # noqa: BLE001
            caught = True
        require(caught, "check_variant_tools missed missing graph_traverse tool")

        broken2 = copy.deepcopy(t)
        for x in broken2:
            if x["name"] == "code_grep":
                x["inputSchema"]["properties"]["injected"] = {"type": "boolean"}
        caught2 = False
        try:
            check_variant_tools(t, broken2)
        except Exception:  # noqa: BLE001
            caught2 = True
        require(caught2, "check_variant_tools missed non-additive legacy schema change")

    rec.run("tool_schema_checker_positive_and_negative", group, schema_check_on_mock)

    def legacy_cs_schema():
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search query"},
                "limit": {"type": "integer", "description": "max results (default 50)", "minimum": 1},
                "lines": {"type": "integer", "description": "lexical lines", "minimum": 1},
                "mode": {"type": "string", "enum": ["lexical", "semantic", "hybrid"]},
                "rerank": {"type": "boolean", "description": "hybrid only"},
                "fusion": {"type": "string", "enum": ["rrf", "combmnz"], "description": "hybrid only (default rrf)"},
            },
            "required": [],
        }

    def graph_cs_schema():
        s = copy.deepcopy(legacy_cs_schema())
        s["properties"]["mode"]["enum"].append("graph")
        s["properties"]["fusion"]["description"] = "hybrid and graph (default rrf)"
        s["properties"].update({
            "depth": {"type": "integer", "minimum": 0},
            "fanout": {"type": "integer", "minimum": 1},
            "graph_weight": {"type": "number", "minimum": 0},
            "scope": {"type": "string", "enum": ["start_repos", "current", "all"]},
        })
        return s

    def tools_with_cs(cs_schema, include_graph):
        out = [copy.deepcopy(t) for t in fake_tools() if include_graph or t["name"] not in NEW_TOOLS]
        for t in out:
            if t["name"] == "code_search":
                t["inputSchema"] = copy.deepcopy(cs_schema)
        return out

    def additive_code_search_graph_schema():
        old_t = tools_with_cs(legacy_cs_schema(), False)
        check_control_tools(old_t)
        check_variant_tools(old_t, tools_with_cs(graph_cs_schema(), True))
        require("compiler" in RESOLVED_BY_LABELS, "compiler missing from RESOLVED_BY_LABELS")
        return "mode=graph enum and depth/fanout/graph_weight/scope accepted; fusion description update accepted"

    rec.run("code_search_additive_graph_schema_accepted", group, additive_code_search_graph_schema)

    def destructive_code_search_schema_changes():
        old_t = tools_with_cs(legacy_cs_schema(), False)
        named = []

        def add(label, fn):
            s = graph_cs_schema()
            fn(s)
            named.append((label, s))

        add("removed_query", lambda s: s["properties"].pop("query"))
        add("removed_lines", lambda s: s["properties"].pop("lines"))
        add("removed_mode_prop", lambda s: s["properties"].pop("mode"))
        add("changed_mode_type", lambda s: s["properties"]["mode"].__setitem__("type", "integer"))
        add("dropped_mode_enum_value", lambda s: s["properties"]["mode"].__setitem__("enum", ["lexical", "graph"]))
        add("non_graph_mode_enum_value", lambda s: s["properties"]["mode"].__setitem__("enum", ["lexical", "semantic", "hybrid", "graph", "bogus"]))
        add("changed_fusion_enum", lambda s: s["properties"]["fusion"].__setitem__("enum", ["rrf"]))
        add("changed_limit_minimum", lambda s: s["properties"]["limit"].__setitem__("minimum", 5))
        add("changed_limit_type", lambda s: s["properties"]["limit"].__setitem__("type", "string"))
        add("graph_option_made_required", lambda s: s.__setitem__("required", ["depth"]))
        add("legacy_prop_made_required", lambda s: s.__setitem__("required", ["query"]))
        add("schema_type_changed", lambda s: s.__setitem__("type", "array"))

        errs = []
        for label, schema in named:
            try:
                check_variant_tools(old_t, tools_with_cs(schema, True))
            except CheckFailure as e:
                if "code_search" not in str(e):
                    errs.append(f"{label}: rejected for unexpected reason: {e}")
            else:
                errs.append(f"{label}: destructive change NOT rejected")
        require(not errs, "; ".join(errs))
        return f"{len(named)} destructive code_search schema changes all rejected with code_search error"

    rec.run("code_search_destructive_schema_changes_rejected", group, destructive_code_search_schema_changes)

    def legacy_diff_schema():
        return {
            "type": "object",
            "properties": {
                "base": {"type": "string", "description": "git ref to diff against (default HEAD)"},
                "depth": {"type": "integer", "minimum": 1, "description": "reverse-call hops (default 2)"},
                "diff": {"type": "string", "description": "unified diff text"},
                "max_sites": {"type": "integer", "minimum": 1, "description": "stop after this many call sites (default 500)"},
                "repo": {"type": "string", "description": "registered repo name"},
            },
            "required": ["repo"],
        }

    def ceiling_diff_schema():
        s = copy.deepcopy(legacy_diff_schema())
        s["properties"]["depth"]["maximum"] = 12
        s["properties"]["depth"]["description"] = "reverse-call hops (default 2, clamped to max 12)"
        s["properties"]["max_sites"]["maximum"] = 50000
        s["properties"]["max_fanout"] = {"type": "integer", "minimum": 1, "maximum": 1000}
        return s

    def tools_with_impact_diff(diff_schema, include_graph):
        out = [copy.deepcopy(t) for t in fake_tools() if include_graph or t["name"] not in NEW_TOOLS]
        for t in out:
            if t["name"] == "impact_of_diff":
                t["inputSchema"] = copy.deepcopy(diff_schema)
        return out

    def additive_impact_diff_maximums():
        check_variant_tools(
            tools_with_impact_diff(legacy_diff_schema(), False),
            tools_with_impact_diff(ceiling_diff_schema(), True),
        )
        return "optional maximum ceilings on depth/max_sites, optional max_fanout and descriptions accepted"

    rec.run("impact_of_diff_additive_maximum_schema_accepted", group, additive_impact_diff_maximums)

    def destructive_impact_diff_schema_changes():
        named = []

        def add(label, fn, with_ceiling=False):
            old_s = legacy_diff_schema()
            s = ceiling_diff_schema()
            if with_ceiling:
                old_s["properties"]["depth"]["maximum"] = 12
            fn(s)
            named.append((label, old_s, s))

        add("removed_depth", lambda s: s["properties"].pop("depth"))
        add("removed_max_sites", lambda s: s["properties"].pop("max_sites"))
        add("removed_repo", lambda s: s["properties"].pop("repo"))
        add("changed_depth_type", lambda s: s["properties"]["depth"].__setitem__("type", "string"))
        add("changed_depth_minimum", lambda s: s["properties"]["depth"].__setitem__("minimum", 0))
        add("added_base_minimum", lambda s: s["properties"]["base"].__setitem__("minimum", 1))
        add("added_depth_enum", lambda s: s["properties"]["depth"].__setitem__("enum", [1, 2]))
        add("removed_repo_required", lambda s: s.__setitem__("required", []))
        add("added_depth_required", lambda s: s.__setitem__("required", ["repo", "depth"]))
        add("maximum_loosened_existing", lambda s: s["properties"]["depth"].__setitem__("maximum", 99), True)
        add("maximum_removed_existing", lambda s: s["properties"]["depth"].pop("maximum"), True)
        add("schema_type_changed", lambda s: s.__setitem__("type", "array"))

        errs = []
        for label, old_s, new_s in named:
            try:
                check_variant_tools(
                    tools_with_impact_diff(old_s, False),
                    tools_with_impact_diff(new_s, True),
                )
            except CheckFailure as e:
                if "impact_of_diff" not in str(e):
                    errs.append(f"{label}: rejected for unexpected reason: {e}")
            else:
                errs.append(f"{label}: destructive change NOT rejected")

        other = fake_tools()
        next(t for t in other if t["name"] == "code_grep")["inputSchema"]["properties"]["limit"] = {"type": "integer"}
        other_new = copy.deepcopy(other)
        grep_tool = next(t for t in other_new if t["name"] == "code_grep")
        grep_tool["inputSchema"]["properties"]["limit"]["maximum"] = 50
        try:
            check_variant_tools(other, other_new)
        except CheckFailure as e:
            if "code_grep" not in str(e):
                errs.append(f"other legacy tool maximum rejected for wrong reason: {e}")
        else:
            errs.append("non-allowlisted legacy tool accepted unexpected maximum schema change")

        require(not errs, "; ".join(errs))
        return f"{len(named)} destructive impact_of_diff mutations plus strict other-legacy maximum change all rejected"

    rec.run("impact_of_diff_destructive_schema_changes_rejected", group, destructive_impact_diff_schema_changes)

    # Run the real variant suites against a clean mock variant backend.
    def run_suite_against(backend):
        sub = CheckBook(verbose=False)
        g = GraphCaller(backend, backend.list_tools())
        ctx = run_resolve_checks(g, oracle, sub)
        run_reference_checks(g, oracle, ctx, sub)
        run_traverse_checks(g, oracle, ctx, sub)
        run_followup_tool_checks(g, oracle, ctx, sub)
        run_module_handle_checks(g, oracle, ctx, sub)
        run_island_empty_ref_checks(g, oracle, sub)
        fp_ok = True
        try:
            fp_ctx = {"foo_id": backend.syms["foo_run"]["id"], "level_one_id": backend.syms["level_one"]["id"]}
            fp1 = graph_fingerprint(g, oracle, fp_ctx)
            fp2 = graph_fingerprint(g, oracle, fp_ctx)
            if fp1 != fp2 or fp1["fallback_used"]:
                fp_ok = False
        except Exception:  # noqa: BLE001
            fp_ok = False
        return sub, fp_ok

    def clean_mock_object_style():
        sub, fp_ok = run_suite_against(FakeGraphBackend(oracle, bug=None, selector_style="object"))
        failed = [c["name"] for c in sub.checks if not c["ok"]]
        require(not failed and fp_ok, f"clean mock backend failed its own variant oracles: {failed} fp_ok={fp_ok}")
        return f"{len(sub.checks)} variant checks passed on mock"

    rec.run("variant_oracles_pass_on_contract_faithful_mock", "selftest_oracles", clean_mock_object_style)

    def clean_mock_string_style():
        sub, fp_ok = run_suite_against(FakeGraphBackend(oracle, bug=None, selector_style="string"))
        failed = [c["name"] for c in sub.checks if not c["ok"]]
        require(not failed and fp_ok, f"string-selector mock failed GraphCaller adaptation: {failed} fp_ok={fp_ok}")

    rec.run("graph_caller_adapts_to_string_selectors", "selftest_oracles", clean_mock_string_style)

    def ref_kinds_array_schema_branch():
        backend = FakeGraphBackend(oracle, selector_style="object", ref_filter="ref_kinds")
        sub = CheckBook(verbose=False)
        run_reference_checks(GraphCaller(backend, backend.list_tools()), oracle, {
            "foo_id": backend.syms["foo_run"]["id"],
            "bar_id": backend.syms["bar_run"]["id"],
            "foo_ref": backend.syms["foo_run"]["ref"],
            "level_three_id": backend.syms["level_three"]["id"],
            "parse_config_id": backend.syms["parse_config"]["id"],
        }, sub)
        failed = [c["name"] for c in sub.checks if not c["ok"]]
        require(not failed, f"find_references with ref_kinds array schema failed: {failed}")

    rec.run("graph_caller_handles_ref_kinds_array_filter", "selftest_oracles", ref_kinds_array_schema_branch)

    def backfill_clean_mock():
        sub = CheckBook(verbose=False)
        run_legacy_backfill_id_checks(FakeGraphBackend(oracle, legacy_pre_backfill=True), oracle, sub)
        failed = [f"{c['name']}: {str(c['detail'])[:160]}" for c in sub.checks if not c["ok"]]
        require(not failed, f"clean legacy-backfill mock failed ID stability checks: {failed}")
        return f"{len(sub.checks)} backfill ID checks passed on mock"

    rec.run("backfill_id_oracles_pass_on_clean_mock", "selftest_oracles", backfill_clean_mock)

    def mixed_scope_clean_mock():
        backend = FakeGraphBackend(oracle, mixed_scope=True)
        sub = CheckBook(verbose=False)
        foo = backend.syms["foo_run"]
        legacy_site = {"repo": "beta", "path": "src/lib.rs", "line": find_line_no(MIXED_BETA_LIB, "b.run(5)")}
        run_mixed_scope_ref_checks(GraphCaller(backend, backend.list_tools()), foo["id"], foo["ref"], legacy_site, sub)
        failed = [c["name"] for c in sub.checks if not c["ok"]]
        require(not failed, f"clean mixed-scope mock failed scope checks: {failed}")

    rec.run("mixed_scope_oracles_pass_on_clean_mock", "selftest_oracles", mixed_scope_clean_mock)

    # Mutation matrix: each injected bug must trip its targeted oracle check(s).
    mutations = [
        ("cross_wire_foo_refs", ["find_references_foo_exact_precision"]),
        ("cross_wire_bar_refs", ["find_references_bar_exact_precision"]),
        ("ambiguous_guesses", ["ambiguous_bare_run_returns_candidates", "ambiguous_target_returns_empty_references"]),
        ("heuristic_by_default", ["find_references_foo_exact_precision"]),
        ("missing_fallback_meta", ["find_references_foo_exact_precision"]),
        ("alias_as_heuristic", ["import_aliases_and_module_paths_resolve"]),
        ("ignore_budget", ["max_edges_budget_truthful_truncation", "max_nodes_budget_truthful_truncation"]),
        ("no_cycle_guard", ["traverse_cycle_prevention"]),
        ("caller_name_collapse", ["traverse_incoming_calls_excludes_sibling_method"]),
        ("unbounded_span", ["read_span_by_id_exact_span", "read_span_by_ref_exact_span"]),
        ("impact_names_leak", ["impact_of_symbol_symbol_ids_precise", "impact_of_symbol_targets_precise"]),
        ("line_prefix_filter", [
            "resolve_line_exact_start_selects_only_containing_def",
            "resolve_line_body_line_selects_only_containing_def",
            "resolve_line_outside_definition_does_not_match",
        ]),
        ("module_handles_dead", [
            "module_ids_resolve_via_resolve_symbol",
            "module_refs_resolve_via_resolve_symbol",
            "module_ids_work_with_read_span",
        ]),
        ("empty_graph_marked_fallback", ["empty_graph_zero_refs_fallback_used_false"]),
    ]

    for bug_name, expected_checks in mutations:
        def run_mutation(bn=bug_name, exp=expected_checks):
            sub, _ = run_suite_against(FakeGraphBackend(oracle, bug=bn))
            failed_names = {c["name"] for c in sub.checks if not c["ok"]}
            missing = [e for e in exp if e not in failed_names]
            require(not missing, f"mutation '{bn}' was NOT caught by expected checks {missing} (failed instead: {sorted(failed_names)})")
            return f"caught by {exp}"

        rec.run(f"mutation_detected::{bug_name}", "selftest_mutations", run_mutation)

    def run_backfill_mutation(bug_name, expected_checks):
        sub = CheckBook(verbose=False)
        backend = FakeGraphBackend(oracle, bug=bug_name, legacy_pre_backfill=True)
        run_legacy_backfill_id_checks(backend, oracle, sub)
        failed_names = {c["name"] for c in sub.checks if not c["ok"]}
        missing = [e for e in expected_checks if e not in failed_names]
        require(not missing, f"backfill mutation '{bug_name}' not caught by {missing}; failed={sorted(failed_names)}")
        return f"caught by {expected_checks}"

    rec.run("backfill_mutation_detected::backfill_changes_method_ids", "selftest_mutations",
            lambda: run_backfill_mutation("backfill_changes_method_ids", [
                "legacy_method_ids_still_resolve_after_backfill",
                "backfilled_graph_ids_equal_legacy_ids",
                "captured_legacy_ids_usable_for_followups_after_backfill",
            ]))
    rec.run("backfill_mutation_detected::backfill_old_id_returns_new_symbol_id", "selftest_mutations",
            lambda: run_backfill_mutation("backfill_old_id_returns_new_symbol_id", [
                "legacy_method_ids_still_resolve_after_backfill",
                "backfilled_graph_ids_equal_legacy_ids",
            ]))

    def run_mixed_scope_mutation(bug_name, fail_name, pass_name):
        backend = FakeGraphBackend(oracle, bug=bug_name, mixed_scope=True)
        sub = CheckBook(verbose=False)
        foo = backend.syms["foo_run"]
        legacy_site = {"repo": "beta", "path": "src/lib.rs", "line": find_line_no(MIXED_BETA_LIB, "b.run(5)")}
        run_mixed_scope_ref_checks(GraphCaller(backend, backend.list_tools()), foo["id"], foo["ref"], legacy_site, sub)
        by_name = {c["name"]: c["ok"] for c in sub.checks}
        require(by_name.get(fail_name) is False, f"{bug_name} was not caught by {fail_name}: {by_name}")
        require(by_name.get(pass_name) is True, f"{bug_name} unexpectedly tripped non-target scope check {pass_name}: {by_name}")
        return f"{fail_name} failed as expected; {pass_name} unaffected"

    rec.run("mixed_scope_mutation_detected::current_leak_only", "selftest_mutations",
            lambda: run_mixed_scope_mutation(
                "mixed_scope_current_leak",
                "mixed_scope_current_excludes_unqualified_legacy_cross_repo_ref",
                "mixed_scope_all_excludes_unqualified_legacy_cross_repo_ref",
            ))
    rec.run("mixed_scope_mutation_detected::all_leak_only", "selftest_mutations",
            lambda: run_mixed_scope_mutation(
                "mixed_scope_all_leak",
                "mixed_scope_all_excludes_unqualified_legacy_cross_repo_ref",
                "mixed_scope_current_excludes_unqualified_legacy_cross_repo_ref",
            ))


def main():
    ap = argparse.ArgumentParser(description="Functional A/B harness for indexio persistent code property graph")
    ap.add_argument("--old", "--control", dest="old", default=DEFAULT_OLD, help="control (pristine HEAD) binary path")
    ap.add_argument("--new", "--variant", dest="new", default=DEFAULT_NEW, help="variant graph binary path")
    ap.add_argument("--self-test", action="store_true", help="run unit-like fixture/oracle/storage checks only (no binaries needed)")
    ap.add_argument("--control-only", action="store_true", help="run live control-binary fixture/setup/legacy/compaction checks only")
    ap.add_argument("--work-dir", default=None, help="working directory for fixture copies and data dirs (default: auto temp dir)")
    ap.add_argument("--keep-work", action="store_true", help="keep auto-created temp working directory for inspection")
    ap.add_argument("--json-out", default=None, help="write machine-readable pass/fail summary JSON to this path")
    ap.add_argument("--capture-baseline", default=None, help="save control tool schemas and normalized legacy outputs to JSON")
    args = ap.parse_args()

    own_temp = args.work_dir is None
    work_root = args.work_dir or tempfile.mkdtemp(prefix="indexio-graph-ab-")
    os.makedirs(work_root, exist_ok=True)

    rec = CheckBook()
    mode = "self-test" if args.self_test else ("control-only" if args.control_only else "ab")
    started = time.time()
    try:
        if args.self_test:
            run_self_test(work_root, rec)
        elif args.control_only:
            run_control_only(os.path.abspath(args.old), work_root, rec)
        else:
            run_full_ab(os.path.abspath(args.old), os.path.abspath(args.new), work_root, rec, args)
    except Exception as e:  # noqa: BLE001
        rec.record("unhandled_harness_error", "harness", False, f"{type(e).__name__}: {e}")
    finally:
        summary = rec.summary()
        summary["mode"] = mode
        summary["duration_s"] = round(time.time() - started, 3)
        summary["work_dir"] = work_root if (args.keep_work or not own_temp) else "<cleaned temp dir>"
        summary["checks_detail"] = rec.checks
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
        failed = [c for c in rec.checks if not c["ok"]]
        print("\n=== Graph A/B summary ===")
        print(f"mode={mode} passed={summary['passed']} failed={summary['failed']} total={summary['total']} duration={summary['duration_s']}s")
        for g, st in sorted(summary["groups"].items()):
            print(f"  {g}: {st['passed']} passed, {st['failed']} failed")
        if failed:
            print("Failed checks:")
            for c in failed:
                print(f"  - {c['group']}/{c['name']}: {str(c['detail'])[:600]}")
        if own_temp and not args.keep_work:
            shutil.rmtree(work_root, ignore_errors=True)
        print(json.dumps({"ok": summary["ok"], "passed": summary["passed"], "failed": summary["failed"], "mode": mode}))
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
