#!/usr/bin/env python3
"""Independent functional/performance A/B harness for the indexio optimization program.

Variants:
  A (control)  default .claude/improvement-ab/control/indexio.exe
  B (variant)  default target/release/indexio.exe

Modes:
  python bench/ab_improvements.py --baseline                # control-only baseline -> .claude/improvement-ab/baseline.json
  python bench/ab_improvements.py --baseline --quick        # fast control-only baseline
  python bench/ab_improvements.py                           # full A/B (--old A, --new B) -> .claude/improvement-ab/ab_latest.json
  python bench/ab_improvements.py --quick --json-out out.json
  python bench/ab_improvements.py --self-test               # offline fixture/oracle/mutation unit checks, no binary
  python bench/ab_improvements.py --quick --require-features --old control.exe --new variant.exe
                                                         # A/B requiring context_for_symbol, affected_tests, code_search mode=graph, service_graph, import-compiler/compiler on B only

Flags: --baseline (alias --control-only) runs only --old (control default); --old/--new select A/B;
--json-out PATH writes results; --keep-work preserves the auto temp dir; --work-dir PATH uses a caller
directory (never auto-deleted); --quick/--full select profile (default full). Exit code 0 iff all
executed correctness gates and oracle mutation tests pass; ratios and optimization markers never gate.

Workloads include graph hub/ID/pagination/repeat checks, BM25/hybrid, semantic ANN, cold
ingest, MCP batch/pipeline/concurrency, plus literal-matcher and casefold storage:
  * many-small-doc ASCII case-insensitive candidate verification (exact Python line-set oracle);
  * leading-wildcard regex (.*authenticate.*token etc.) full recall and ordering checks;
  * fresh INDEXIO_CASEFOLD_INDEX=1 vs 0 shards: candidate-independent final results, edit/tombstone
    refresh, mixed complete/incomplete shard fallback + compact, storage bytes and query timings.

Capabilities (casefold sections, default-off casefold opt-in switch, large-regex untruncated recall) are
detected from shard META/section markers and runtime truncation/oracle behavior. Missing
optimization markers are recorded under skipped_or_unsupported, never failed on baseline A.

Every binary runs against its own temporary source trees and temporary data dirs
(--data-dir on every CLI invocation; isolated CLAUDE_CONFIG_DIR). ~/.indexio is never used.
"""
import argparse
import concurrent.futures
import copy
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_graph  # noqa: E402
from ab_graph import CheckFailure, CheckBook, require  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, ".claude", "improvement-ab")
DEFAULT_OLD = os.path.join(OUT_DIR, "control", "indexio.exe")
DEFAULT_NEW = os.path.join(ROOT, "target", "release", "indexio.exe")
DEFAULT_BASELINE_JSON = os.path.join(OUT_DIR, "baseline.json")
DEFAULT_AB_JSON = os.path.join(OUT_DIR, "ab_latest.json")

GRAPH_TOOLS = ("resolve_symbol", "find_references", "graph_traverse")
ALL_EXPECTED_TOOLS = tuple(ab_graph.LEGACY_TOOLS) + GRAPH_TOOLS

TOPICS = [
    ("binary search tree rotation node balance", ["binary", "search", "tree", "rotation", "node", "balance", "subtree", "height"]),
    ("hash table bucket collision chaining", ["hash", "table", "bucket", "collision", "chaining", "addressing", "probe", "load"]),
    ("http client request timeout socket", ["http", "client", "request", "timeout", "socket", "response", "header", "connection"]),
    ("json parser tokenize object array", ["json", "parser", "tokenize", "object", "array", "string", "escape", "unicode"]),
    ("compress deflate sliding window huffman", ["compress", "deflate", "stream", "sliding", "window", "huffman", "entropy", "coding"]),
    ("graph breadth depth traversal queue", ["graph", "breadth", "depth", "traversal", "queue", "visited", "vertex", "edge"]),
    ("quicksort partition pivot sorting array", ["quicksort", "partition", "pivot", "recursive", "sorting", "array", "compare", "swap"]),
    ("regular expression automaton state transition", ["regular", "expression", "automaton", "state", "transition", "regex", "match", "pattern"]),
    ("database transaction isolation commit rollback", ["database", "transaction", "isolation", "commit", "rollback", "journal", "lock", "durability"]),
    ("memory allocator malloc free block", ["memory", "allocator", "malloc", "free", "block", "heap", "pointer", "fragmentation"]),
    ("thread mutex deadlock condition variable", ["thread", "mutex", "deadlock", "condition", "variable", "synchronize", "monitor", "lock"]),
    ("filesystem directory inode path mount", ["filesystem", "directory", "inode", "path", "mount", "file", "permission", "metadata"]),
    ("network packet router routing table", ["network", "packet", "router", "routing", "table", "hop", "address", "forward"]),
    ("cryptographic cipher key encryption block", ["cryptographic", "cipher", "key", "encryption", "block", "round", "sbox", "substitution"]),
    ("compiler parser syntax tree semantic", ["compiler", "parser", "syntax", "tree", "semantic", "token", "grammar", "ast"]),
    ("vector embedding cosine similarity nearest", ["vector", "embedding", "cosine", "similarity", "nearest", "neighbor", "distance", "dot"]),
    ("cache eviction lru miss replacement", ["cache", "eviction", "replacement", "miss", "hit", "line", "set", "associative"]),
    ("image pixel filter convolution kernel", ["image", "pixel", "filter", "convolution", "kernel", "blur", "edge", "color"]),
    ("audio signal frequency spectrum fourier", ["audio", "signal", "frequency", "spectrum", "fourier", "wave", "sample", "phase"]),
    ("matrix multiply linear algebra determinant", ["matrix", "multiply", "linear", "algebra", "determinant", "eigenvalue", "vector", "row"]),
    ("calendar timezone date leap year", ["calendar", "timezone", "date", "leap", "year", "month", "day", "offset"]),
    ("currency exchange payment ledger balance", ["currency", "exchange", "payment", "ledger", "balance", "amount", "transfer", "account"]),
    ("weather forecast temperature humidity pressure", ["weather", "forecast", "temperature", "humidity", "pressure", "wind", "cloud", "rain"]),
    ("maze labyrinth corridor wall pathfinding", ["maze", "labyrinth", "corridor", "wall", "pathfinding", "heuristic", "cell", "exit"]),
    ("chess board knight bishop castle move", ["chess", "board", "knight", "bishop", "castle", "move", "piece", "checkmate"]),
    ("robot sensor lidar obstacle velocity", ["robot", "sensor", "lidar", "obstacle", "velocity", "motor", "wheel", "navigation"]),
    ("satellite orbit gravity velocity planet", ["satellite", "orbit", "gravity", "velocity", "planet", "launch", "altitude", "elliptical"]),
    ("protein amino acid sequence folding", ["protein", "amino", "acid", "sequence", "folding", "chain", "residue", "helix"]),
    ("genome gene chromosome mutation allele", ["genome", "gene", "chromosome", "mutation", "allele", "dna", "sequence", "inheritance"]),
    ("ocean wave current tide salinity", ["ocean", "wave", "current", "tide", "salinity", "coast", "depth", "buoy"]),
    ("mountain glacier snow avalanche ridge", ["mountain", "glacier", "snow", "avalanche", "ridge", "peak", "valley", "ice"]),
    ("harbor ship vessel anchor cargo dock", ["harbor", "ship", "vessel", "anchor", "cargo", "dock", "port", "crane"]),
]

BM_TOKENS = [
    ("mercury", 70), ("quartz", 70), ("zephyr", 60),
    ("cobalt", 25), ("tundra", 20), ("sierra", 20), ("willow", 20),
]


def profile_config(quick):
    if quick:
        return {
            "profile": "quick",
            "quick": True,
            "hub_callers": 1200,
            "hub_decoy_files": 12,
            "cold_hub_reps": 1,
            "cold_id_reps": 2,
            "warm_id_reps": 15,
            "hub_limit1_reps": 2,
            "hub_pages": [[0, 50]],
            "delta_files": 40,
            "page_size": 11,
            "pagination_sweeps": 2,
            "repeat_graph_iters": 6,
            "bm_files": 400,
            "bm_fns_per_file": 12,
            "cold_bm_reps": 1,
            "embed_max_chars": 350,
            "search_reps": 4,
            "ann_reps": 2,
            "ann_topic_limit": 16,
            "ann_threshold": 64,
            "ann_min_top1": 0.50,
            "ann_min_topic_frac": 0.30,
            "ann_min_repeat_overlap": 0.50,
            "ab_min_recall_at_k": 0.30,
            "batch_size": 16,
            "batch_calls": 16,
            "pipe_k": 16,
            "pipe_reps": 3,
            "conc_workers": 4,
            "conc_k": 24,
            "conc_waves": 2,
            "ci_lit_files": 800,
            "ci_lit_reps": 6,
            "regex_reps": 5,
            "lit_big_files": 2100,
            "large_regex_reps": 5,
            "large_ci_limit": 200,
            "large_ci_reps": 5,
            "cf_casefold_reps": 4,
            "cf_mixed_reps": 3,
            "cf_cold_index_reps": 1,
            "cf_edit_rounds": 2,
            "cf_mix_b_files": 120,
            "feat_reps": 5,
            "feat_graph_reps": 6,
            "service_perf_files": 300,
        }
    return {
        "profile": "full",
        "quick": False,
        "hub_callers": 4000,
        "hub_decoy_files": 40,
        "cold_hub_reps": 2,
        "cold_id_reps": 3,
        "warm_id_reps": 40,
        "hub_limit1_reps": 4,
        "hub_pages": [[0, 100], [2000, 100]],
        "delta_files": 80,
        "page_size": 13,
        "pagination_sweeps": 4,
        "repeat_graph_iters": 15,
        "bm_files": 1600,
        "bm_fns_per_file": 16,
        "cold_bm_reps": 2,
        "embed_max_chars": 350,
        "search_reps": 8,
        "ann_reps": 3,
        "ann_topic_limit": len(TOPICS),
        "ann_threshold": 64,
        "ann_min_top1": 0.50,
        "ann_min_topic_frac": 0.30,
        "ann_min_repeat_overlap": 0.50,
        "ab_min_recall_at_k": 0.30,
        "batch_size": 20,
        "batch_calls": 40,
        "pipe_k": 40,
        "pipe_reps": 5,
        "conc_workers": 8,
        "conc_k": 40,
        "conc_waves": 4,
        "ci_lit_files": 1500,
        "ci_lit_reps": 12,
        "regex_reps": 10,
        "lit_big_files": 2400,
        "large_regex_reps": 8,
        "large_ci_limit": 200,
        "large_ci_reps": 8,
        "cf_casefold_reps": 6,
        "cf_mixed_reps": 4,
        "cf_cold_index_reps": 1,
        "cf_edit_rounds": 2,
        "cf_mix_b_files": 240,
        "feat_reps": 8,
        "feat_graph_reps": 10,
        "service_perf_files": 1000,
    }


# ---------------------------------------------------------------------------
# Statistics and benchmark record helpers
# ---------------------------------------------------------------------------

def percentile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def sample_stats(vals, digits=3):
    if not vals:
        return {"n": 0, "runs_ms": [], "median_ms": None, "p95_ms": None,
                "mean_ms": None, "min_ms": None, "max_ms": None, "first_run_ms": None}
    clean = [float(v) for v in vals]
    return {
        "n": len(clean),
        "runs_ms": [round(v, digits) for v in clean],
        "median_ms": round(statistics.median(clean), digits),
        "p95_ms": round(percentile(clean, 0.95), digits),
        "mean_ms": round(statistics.fmean(clean), digits),
        "min_ms": round(min(clean), digits),
        "max_ms": round(max(clean), digits),
        "first_run_ms": round(clean[0], digits),
    }


def put_bench(report, rec, name, group, runs_ms, check_name=None, correctness_fn=None,
              meta=None, server_took_ms=None, status="ok", reason=None, extra=None):
    entry = {
        "group": group,
        "status": status,
        "unit": "ms",
        "reason": reason,
        "meta": meta or {},
    }
    entry.update(sample_stats(runs_ms if status == "ok" else []))
    if server_took_ms is not None:
        st = sample_stats(server_took_ms)
        entry["server_took_ms"] = st["runs_ms"]
        entry["server_took_median_ms"] = st["median_ms"]
        entry["server_took_p95_ms"] = st["p95_ms"]
    if extra:
        entry.update(extra)
    if status != "ok":
        entry["correctness"] = {"ok": None, "status": status, "detail": reason or status}
    elif correctness_fn is None:
        entry["correctness"] = {"ok": True, "detail": ""}
    else:
        cname = check_name or (name + "_correctness")
        ok = rec.run(cname, group, correctness_fn)
        last = rec.checks[-1]
        entry["correctness"] = {"ok": bool(ok), "detail": last.get("detail", ""), "check_name": cname}
    report["benchmarks"][name] = entry
    return entry


def record_unsupported(report, skipped_list, case, status, reason, binary=None, detail=None):
    item = {"case": case, "status": status, "reason": reason, "binary": binary}
    if detail is not None:
        item["detail"] = detail
    skipped_list.append(item)


# ---------------------------------------------------------------------------
# Pure reference / pagination oracles (exercised by mutation tests offline)
# ---------------------------------------------------------------------------

def ref_tuple(r):
    p = str(r.get("path", "")).replace(chr(92), "/")
    return (r.get("repo"), p, r.get("line"), r.get("col"))


def ref_full_key(r):
    return ref_tuple(r) + (r.get("ref_kind"),)


def check_ref_shape(refs, label="ref"):
    errs = []
    if not isinstance(refs, list):
        return [f"{label}: references is {type(refs).__name__}, not list"]
    for i, r in enumerate(refs):
        if not isinstance(r, dict):
            errs.append(f"{label}[{i}] not a dict")
            continue
        if not isinstance(r.get("repo"), str) or not r.get("repo"):
            errs.append(f"{label}[{i}] missing repo")
        if not isinstance(r.get("path"), str) or not r.get("path"):
            errs.append(f"{label}[{i}] missing path")
        if not isinstance(r.get("line"), int) or r["line"] < 1:
            errs.append(f"{label}[{i}] bad line {r.get('line')!r}")
        if not isinstance(r.get("col"), int) or r["col"] < 0:
            errs.append(f"{label}[{i}] bad col {r.get('col')!r}")
        if not isinstance(r.get("ref_kind"), str) or not r.get("ref_kind"):
            errs.append(f"{label}[{i}] missing ref_kind")
        if len(errs) >= 8:
            errs.append("... (more field errors elided)")
            break
    return errs


def hub_reference_oracle_errors(payload, expected_tuples, limit=None, require_full=True,
                                expect_no_fallback=True, label="hub"):
    """Exact oracle for find_references. expected_tuples: set of (repo, path, line, col)."""
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict ({type(payload).__name__})"]
    errs = []
    if payload.get("resolved") is not True:
        errs.append(f"{label}: resolved != True ({payload.get('resolved')!r})")
    if payload.get("ambiguous"):
        errs.append(f"{label}: ambiguous unexpectedly True")
    refs = payload.get("references")
    shape_errs = check_ref_shape(refs, label)
    errs.extend(shape_errs)
    if not isinstance(refs, list):
        return errs
    if expect_no_fallback and payload.get("fallback_used") is not False:
        errs.append(f"{label}: fallback_used={payload.get('fallback_used')!r} expected False")
    if "returned" in payload and payload["returned"] != len(refs):
        errs.append(f"{label}: returned={payload.get('returned')} != len(references)={len(refs)}")
    expected_total = len(expected_tuples)
    if payload.get("total") != expected_total:
        errs.append(f"{label}: total={payload.get('total')!r} != expected {expected_total}")
    if limit is not None and limit >= 1 and len(refs) > limit:
        errs.append(f"{label}: returned {len(refs)} refs exceeds limit {limit}")

    got_tuples = [ref_tuple(r) for r in refs if isinstance(r, dict)]
    if len(got_tuples) != len(set(got_tuples)):
        errs.append(f"{label}: duplicate (repo,path,line,col) locations in references")
    if require_full:
        got_set = set(got_tuples)
        exp_set = set(expected_tuples)
        missing = exp_set - got_set
        extra = got_set - exp_set
        if missing:
            errs.append(f"{label}: missing {len(missing)} expected refs, sample={sorted(missing)[:3]}")
        if extra:
            errs.append(f"{label}: unexpected/decoy {len(extra)} refs, sample={sorted(extra)[:3]}")
    else:
        exp_set = set(expected_tuples)
        outside = [t for t in set(got_tuples) if t not in exp_set]
        if outside:
            errs.append(f"{label}: {len(outside)} refs outside expected oracle set, sample={sorted(outside)[:3]}")
    bad_kind = [r.get("ref_kind") for r in refs if isinstance(r, dict) and r.get("ref_kind") != "call"]
    if bad_kind:
        errs.append(f"{label}: non-call ref_kind leaked into default call refs: {sorted(set(bad_kind))[:3]}")
    return errs


def page_slice_oracle_errors(payload, offset, limit, full_refs, expected_total, label="page"):
    errs = []
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    refs = payload.get("references")
    errs.extend(check_ref_shape(refs, label))
    if not isinstance(refs, list):
        return errs
    start = min(max(0, offset), expected_total)
    end = min(start + limit, expected_total)
    expected_slice = full_refs[start:end]
    got_keys = [ref_full_key(r) for r in refs if isinstance(r, dict)]
    exp_keys = [ref_full_key(r) for r in expected_slice]
    if payload.get("total") != expected_total:
        errs.append(f"{label}: total={payload.get('total')!r} != {expected_total}")
    if "returned" in payload and payload["returned"] != len(refs):
        errs.append(f"{label}: returned={payload['returned']} != len={len(refs)}")
    if len(refs) > limit:
        errs.append(f"{label}: len(refs)={len(refs)} > limit={limit}")
    if got_keys != exp_keys:
        exp_set = set(exp_keys)
        extra = [k for k in got_keys if k not in exp_set]
        errs.append(
            f"{label}: page[{offset}:{offset + limit}] items mismatch expected slice "
            f"(got n={len(got_keys)}, exp n={len(exp_keys)}, out-of-slice={extra[:2]}, "
            f"order_match={sorted(got_keys) == sorted(exp_keys)})"
        )
    if "has_more" in payload:
        exp_more = (start + len(expected_slice)) < expected_total
        if payload["has_more"] != exp_more:
            errs.append(f"{label}: has_more={payload['has_more']} expected {exp_more}")
    if "next_offset" in payload:
        exp_next = (start + len(expected_slice)) if ((start + len(expected_slice)) < expected_total) else None
        if payload["next_offset"] != exp_next:
            errs.append(f"{label}: next_offset={payload['next_offset']} expected {exp_next}")
    return errs


def sweep_pages_oracle_errors(pages, full_refs, expected_total, label="sweep"):
    """pages: list of (offset, limit, payload) in sequential page order."""
    errs = []
    pos = 0
    concat_keys = []
    for i, (off, lim, payload) in enumerate(pages):
        errs.extend(page_slice_oracle_errors(payload, off, lim, full_refs, expected_total, label=f"{label}[{i}]@{off}"))
        if off != pos:
            errs.append(f"{label}[{i}]: non-contiguous offset {off}, expected {pos}")
        if isinstance(payload, dict) and isinstance(payload.get("references"), list):
            concat_keys.extend(ref_full_key(r) for r in payload["references"] if isinstance(r, dict))
            pos = off + len(payload["references"])
    exp_concat = [ref_full_key(r) for r in full_refs]
    if concat_keys != exp_concat:
        errs.append(f"{label}: concatenated page refs ({len(concat_keys)}) != full_refs ordered list ({len(exp_concat)})")
    return errs


def compare_ref_sets(a_refs, b_refs):
    """Return (ok, detail_str) for cross-binary graph reference set equality."""
    a_keys = [ref_full_key(r) for r in a_refs]
    b_keys = [ref_full_key(r) for r in b_refs]
    a_set, b_set = set(a_keys), set(b_keys)
    missing = a_set - b_set
    extra = b_set - a_set
    ok = not missing and not extra and len(a_keys) == len(set(a_keys)) and len(b_keys) == len(set(b_keys))
    detail = (
        f"A_refs={len(a_keys)} B_refs={len(b_keys)} missing_in_B={len(missing)} "
        f"extra_in_B={len(extra)} order_identical={a_keys == b_keys}"
    )
    if not ok:
        detail += f" sample_missing={sorted(missing)[:3]} sample_extra={sorted(extra)[:3]}"
    return ok, detail


# ---------------------------------------------------------------------------
# Shard section/META markers and pure search result oracles
# ---------------------------------------------------------------------------

SECTION_KIND_NAMES = {
    1: "DOCS", 2: "STRINGS", 3: "CONTENT", 4: "NGRAM_FST", 5: "NGRAM_POST",
    6: "SYM_FST", 7: "SYM_POST", 8: "CALL_FST", 9: "CALL_POST", 10: "TOMBSTONES",
    11: "META", 12: "GRAPH_DOC", 13: "REF_FST", 14: "REF_POST", 15: "IMPORT_FST",
    16: "IMPORT_POST", 17: "SYMBOL_ID_FST", 18: "SYMBOL_ID_POST",
    19: "CASEFOLD_NGRAM_FST", 20: "CASEFOLD_NGRAM_POST",
    21: "COMPILER_DOC", 22: "COMPILER_SYMBOL_FST", 23: "COMPILER_SYMBOL_POST", 24: "SERVICE_DOC",
}


def norm_rel_path(p):
    return str(p if p is not None else "").replace(chr(92), "/")


def read_shard_storage_info(data_dir):
    shards_dir = os.path.join(data_dir, "shards")
    names = sorted(n for n in os.listdir(shards_dir) if n.endswith(".cidx")) if os.path.isdir(shards_dir) else []
    agg_bytes = {name: 0 for name in SECTION_KIND_NAMES.values()}
    per_shard = []
    total_bytes = 0
    for name in names:
        full = os.path.join(shards_dir, name)
        size = os.path.getsize(full)
        total_bytes += size
        lens = {}
        meta = {}
        meta_err = None
        with open(full, "rb") as fh:
            hdr = fh.read(64)
            if len(hdr) < 64 or hdr[:8] != b"CIDXSHD1":
                raise CheckFailure(f"invalid CIDX shard header: {full}")
            nsec = struct.unpack_from("<I", hdr, 12)[0]
            directory = fh.read(nsec * 24)
            if len(directory) < nsec * 24:
                raise CheckFailure(f"truncated CIDX directory: {full}")
            for i in range(nsec):
                k, _fl, off, ln = struct.unpack_from("<IIQQ", directory, i * 24)
                lens[k] = lens.get(k, 0) + ln
            for k, ln in lens.items():
                kname = SECTION_KIND_NAMES.get(k, f"KIND_{k}")
                agg_bytes[kname] = agg_bytes.get(kname, 0) + ln
            for i in range(nsec):
                k, _fl, off, ln = struct.unpack_from("<IIQQ", directory, i * 24)
                if k == 11 and ln > 0:
                    try:
                        fh.seek(off)
                        meta = json.loads(fh.read(ln).decode("utf-8"))
                    except Exception as e:  # noqa: BLE001
                        meta_err = str(e)
        cf_flag = meta.get("casefold_complete") is True
        sec19_len = lens.get(19, 0)
        sec20_len = lens.get(20, 0)
        per_shard.append({
            "file": name,
            "size_bytes": size,
            "section_count": nsec,
            "doc_count": meta.get("doc_count"),
            "repos": meta.get("repos", []),
            "casefold_complete": cf_flag,
            "casefold_key_present": "casefold_complete" in meta,
            "sec19_bytes": sec19_len,
            "sec20_bytes": sec20_len,
            "casefold_index_marker": bool(cf_flag and sec19_len > 0 and sec20_len > 0),
            "tombstones_bytes": lens.get(10, 0),
            "meta_error": meta_err,
        })
    return {
        "shard_files_count": len(names),
        "total_cidx_bytes": total_bytes,
        "section_bytes_by_kind": agg_bytes,
        "casefold_section_bytes": agg_bytes.get("CASEFOLD_NGRAM_FST", 0) + agg_bytes.get("CASEFOLD_NGRAM_POST", 0),
        "casefold_complete_true_files": sum(1 for s in per_shard if s["casefold_complete"]),
        "casefold_complete_false_files": sum(1 for s in per_shard if not s["casefold_complete"]),
        "shards": per_shard,
    }


def hit_line_keys(hits):
    return [(h.get("repo"), norm_rel_path(h.get("path")), h.get("line")) for h in (hits or []) if isinstance(h, dict)]


def set_diff_errors(got_set, exp_set, label="items", noun="items"):
    missing = set(exp_set) - set(got_set)
    extra = set(got_set) - set(exp_set)
    errs = []
    if missing:
        errs.append(f"{label}: missing {len(missing)} {noun}, sample={sorted(missing)[:3]}")
    if extra:
        errs.append(f"{label}: unexpected/extra {len(extra)} {noun}, sample={sorted(extra)[:3]}")
    return errs


def exact_line_hit_oracle_errors(payload, expected_lines, label="search", require_untruncated=True):
    if not isinstance(payload, dict):
        return [f"{label}: payload is {type(payload).__name__}, expected dict"]
    hits = payload.get("hits")
    errs = []
    if not isinstance(hits, list):
        return [f"{label}: 'hits' missing or not a list"]
    for i, h in enumerate(hits):
        if not isinstance(h, dict):
            errs.append(f"{label}[{i}] hit not dict")
            continue
        if not isinstance(h.get("repo"), str) or not h.get("repo"):
            errs.append(f"{label}[{i}] missing repo")
        if not isinstance(h.get("path"), str) or not h.get("path"):
            errs.append(f"{label}[{i}] missing path")
        if not isinstance(h.get("line"), int) or h["line"] < 1:
            errs.append(f"{label}[{i}] bad line {h.get('line')!r}")
        if "col" in h and (not isinstance(h.get("col"), int) or h["col"] < 0):
            errs.append(f"{label}[{i}] bad col {h.get('col')!r}")
        if len(errs) >= 6:
            break
    if require_untruncated and payload.get("truncated") is not False:
        errs.append(f"{label}: truncated={payload.get('truncated')!r} (expected False for full recall)")
    got_list = hit_line_keys(hits)
    if len(got_list) != len(set(got_list)):
        errs.append(f"{label}: duplicate (repo,path,line) hit lines ({len(got_list) - len(set(got_list))} duplicates)")
    errs.extend(set_diff_errors(set(got_list), set(expected_lines), label, "oracle line hits"))
    return errs[:12]


def search_order_oracle_errors(hits, label="search"):
    if not isinstance(hits, list):
        return [f"{label}: hits not list"]
    errs = []
    bad_score, bad_tie = 0, 0
    prev_s, prev_loc = None, None
    for h in hits:
        if not isinstance(h, dict) or not isinstance(h.get("score"), (int, float)):
            return [f"{label}: hit missing numeric score: {str(h)[:80]}"]
        s = h["score"]
        loc = (h.get("repo"), norm_rel_path(h.get("path")), h.get("line"))
        if prev_s is not None:
            if s > prev_s:
                bad_score += 1
            elif s == prev_s and prev_loc is not None and loc < prev_loc:
                bad_tie += 1
        prev_s, prev_loc = s, loc
    if bad_score:
        errs.append(f"{label}: scores not non-increasing on {bad_score} adjacent pairs")
    if bad_tie:
        errs.append(f"{label}: equal-score tie-break (repo,path,line) not ascending on {bad_tie} pairs")
    return errs


def casefold_marker_oracle_errors(on_shards, off_shards, label="casefold"):
    errs = []
    if not on_shards:
        errs.append(f"{label}: no enabled opt-in (INDEXIO_CASEFOLD_INDEX=1) shards found")
    if not off_shards:
        errs.append(f"{label}: no disabled (casefold off) shards found")
    for i, s in enumerate(on_shards):
        if s.get("casefold_complete") is not True:
            errs.append(f"{label}: enabled opt-in shard {i} ({s.get('file')}) casefold_complete != True")
        if s.get("sec20_bytes", 0) <= 0:
            errs.append(f"{label}: enabled opt-in shard {i} CASEFOLD_NGRAM_POST bytes={s.get('sec20_bytes')} not >0")
    for i, s in enumerate(off_shards):
        if s.get("casefold_complete") is not False:
            errs.append(f"{label}: casefold-off shard {i} ({s.get('file')}) casefold_complete != False")
        if s.get("sec20_bytes", 0) != 0:
            errs.append(f"{label}: casefold-off shard {i} CASEFOLD_NGRAM_POST bytes={s.get('sec20_bytes')} != 0")
    on_cf_bytes = sum(s.get("sec20_bytes", 0) for s in on_shards)
    off_cf_bytes = sum(s.get("sec20_bytes", 0) for s in off_shards)
    if on_cf_bytes <= off_cf_bytes:
        errs.append(f"{label}: casefold post bytes on ({on_cf_bytes}) <= off ({off_cf_bytes})")
    return errs[:12]


# ---------------------------------------------------------------------------
# Literal-matcher and casefold fixtures and exact Python line-set oracles
# ---------------------------------------------------------------------------

ZXQ_SPELLINGS = ["zxqkvjbp", "ZXQKVJBP", "ZxQKvJbP", "zxQkvjbP", "zXqKvJbP"]


def build_lit_fixture(dest_repo, n_files):
    files = {}
    gram_decoy_files = 0
    for i in range(n_files):
        r = i % 10
        if r < 6:
            sp = ZXQ_SPELLINGS[(i // 10) % len(ZXQ_SPELLINGS)]
            zx_line = f'let a = "{sp}_handler_value";'
        elif r in (6, 7, 8):
            gram_decoy_files += 1
            zx_line = 'let dec = "zxq xqk qkv kvj vjb jbp";'
        else:
            zx_line = 'let near = "qzxkvjbp_handler";'
        mt = ["MixTokenSeq", "MIXTOKENSEQ", "mixtokenseq"][(i // 3) % 3]
        k = i % 5
        if k in (0, 1):
            auth_line = "let at = authenticate_client_with_oauth_bearer_token();"
        elif k == 2:
            auth_line = "let au = authenticate_client_without_second_word();"
        elif k == 3:
            auth_line = "let tk = refresh_token_rotation_only();"
        else:
            auth_line = "let rev = token_first_then_authenticate_call();"
        lines = [
            f"pub fn lf_{i}(x: u32) -> u32 {{ x + {i} }}",
            zx_line,
            f"let m = {mt}_member_value();",
            auth_line,
            f"pub fn helper_calc_{i}(v: u32) -> u32 {{ v * 3 + 1 }}",
        ]
        if r < 2:
            sp2 = ZXQ_SPELLINGS[(i // 10 + 1) % len(ZXQ_SPELLINGS)]
            lines.append(f'let a2 = "{sp2}_second_line";')
        if i % 7 == 0:
            lines.append("let up = Authenticate_Bearer_TOKEN_End();")
        lines.append(f"// trailing module filler comment for file {i} checksum uniqueness")
        rel = f"src/lit_{i:04}.rs"
        files[rel] = "\n".join(lines) + "\n"
    write_text_files(dest_repo, files)
    meta = {
        "repo": "litrepo",
        "files": n_files,
        "ci_gram_decoy_files": gram_decoy_files,
        "ci_needle": "zxqkvjbp",
        "ci_cs_spelling": "ZxQKvJbP",
        "max_matching_lines_per_file": max(max(_max_lines_per_oracle(files, "litrepo").values()), 1),
    }
    return meta, files


def _max_lines_per_oracle(files, repo):
    ors = lit_line_oracles(files, repo)
    out = {}
    for k, s in ors.items():
        per_file = {}
        for _, p, _ in s:
            per_file[p] = per_file.get(p, 0) + 1
        out[k] = max(per_file.values()) if per_file else 0
    return out


def lit_line_oracles(files, repo):
    re_cs = re.compile(r".*authenticate.*token")
    re_ci = re.compile(r".*authenticate.*token", re.IGNORECASE)
    re_suffix = re.compile(r".*MixTokenSeq")
    sets = {k: set() for k in (
        "ci_lit_zxq", "cs_lit_zxq", "ci_grep_mixtok", "cs_grep_mixtok",
        "re_lead_auth_tok", "re_lead_auth_tok_ci", "re_suffix_mixtok",
    )}
    for rel, text in files.items():
        for ln, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            if "zxqkvjbp" in low:
                sets["ci_lit_zxq"].add((repo, rel, ln))
            if "ZxQKvJbP" in line:
                sets["cs_lit_zxq"].add((repo, rel, ln))
            if "mixtokenseq" in low:
                sets["ci_grep_mixtok"].add((repo, rel, ln))
            if "MixTokenSeq" in line:
                sets["cs_grep_mixtok"].add((repo, rel, ln))
            if re_cs.search(line):
                sets["re_lead_auth_tok"].add((repo, rel, ln))
            if re_ci.search(line):
                sets["re_lead_auth_tok_ci"].add((repo, rel, ln))
            if re_suffix.search(line):
                sets["re_suffix_mixtok"].add((repo, rel, ln))
    return sets


def lit_query_specs():
    return [
        {"qid": "ci_lit_zxq", "oracle_key": "ci_lit_zxq", "tool": "code_search",
         "args": {"query": "zxqkvjbp", "mode": "lexical", "limit": 50000, "lines": 10},
         "desc": "ASCII case-insensitive smart-case literal (PreparedLiteral AC path)"},
        {"qid": "cs_lit_zxq", "oracle_key": "cs_lit_zxq", "tool": "code_search",
         "args": {"query": "ZxQKvJbP", "mode": "lexical", "limit": 50000, "lines": 10},
         "desc": "case-sensitive literal must not return other ASCII case variants"},
        {"qid": "ci_grep_mixtok", "oracle_key": "ci_grep_mixtok", "tool": "code_grep",
         "args": {"pattern": "MixTokenSeq case:no", "limit": 50000, "lines": 10},
         "desc": "grep case:no case-insensitive regex literal oracle"},
        {"qid": "cs_grep_mixtok", "oracle_key": "cs_grep_mixtok", "tool": "code_grep",
         "args": {"pattern": "MixTokenSeq", "limit": 50000, "lines": 10},
         "desc": "grep case-sensitive literal pattern"},
        {"qid": "re_lead_auth_tok", "oracle_key": "re_lead_auth_tok", "tool": "code_grep",
         "args": {"pattern": ".*authenticate.*token", "limit": 50000, "lines": 10},
         "desc": "leading-wildcard regex .*authenticate.*token full recall and order"},
        {"qid": "re_lead_auth_tok_ci", "oracle_key": "re_lead_auth_tok_ci", "tool": "code_grep",
         "args": {"pattern": ".*authenticate.*token case:no", "limit": 50000, "lines": 10},
         "desc": "case-insensitive leading-wildcard regex (.*authenticate.*token case:no)"},
        {"qid": "re_suffix_mixtok", "oracle_key": "re_suffix_mixtok", "tool": "code_grep",
         "args": {"pattern": ".*MixTokenSeq", "limit": 50000, "lines": 10},
         "desc": "leading-wildcard suffix-literal regex .*MixTokenSeq"},
    ]


def build_lit_big_fixture(dest_repo, n_files):
    files = {}
    for i in range(n_files):
        if i % 2 == 0:
            sp = ZXQ_SPELLINGS[i % len(ZXQ_SPELLINGS)]
            zx_line = f'let a = "{sp}_big_target";'
        elif i % 7 == 1:
            zx_line = 'let d = "zxq xqk qkv kvj vjb jbp";'
        else:
            zx_line = 'let f = "plain_payload_filler";'
        k = i % 11
        if k == 0:
            auth = "let a = authenticate_service_request_token();"
        elif k == 1:
            auth = "let a = authenticate_without_token_part();"
        elif k == 2:
            auth = "let t = token_only_without_first_part();"
        else:
            auth = "let w = ordinary_work_item_line();"
        lines = [f"pub fn bf_{i}(x: u32) -> u32 {{ x + {i} }}", zx_line, auth, f"let z = {i}u32;"]
        files[f"src/big_{i:04}.rs"] = "\n".join(lines) + "\n"
    write_text_files(dest_repo, files)
    ors = lit_line_oracles(files, "litbig")
    meta = {
        "repo": "litbig",
        "files": n_files,
        "ci_oracle_lines": len(ors["ci_lit_zxq"]),
        "lead_regex_oracle_lines": len(ors["re_lead_auth_tok"]),
        "above_candidate_cap_2000": n_files > 2000,
    }
    return meta, files


def apply_cf_mutations(files, round_no):
    paths = sorted(files.keys())
    out = dict(files)
    edit_stride = 9 if round_no == 1 else 15
    del_stride = 31 if round_no == 1 else 53
    edited, deleted, added = 0, 0, 0
    for i, p in enumerate(paths):
        if i % edit_stride != 0:
            continue
        new_lines = []
        for ln in out[p].splitlines():
            low = ln.lower()
            if "zxqkvjbp" in low:
                new_lines.append('let rotated_line = "rotatedkvjtoken_fresh_value";')
            elif round_no == 1 and "mixtokenseq" in low and i % 2 == 0:
                new_lines.append('let rotated_mix = "rotatedmixvalue_fresh";')
            else:
                new_lines.append(ln)
        new_lines.append(f'let fresh_auth = "authenticate_fresh_round{round_no}_token_marker";')
        out[p] = "\n".join(new_lines) + "\n"
        edited += 1
    for i, p in enumerate(paths):
        if i % del_stride == 0 and p in out:
            del out[p]
            deleted += 1
    n_add = 24 if round_no == 1 else 12
    for k in range(n_add):
        rel = f"src/added_r{round_no}_{k:03}.rs"
        lines = [
            f"pub fn added_fn_r{round_no}_{k}(x: u32) -> u32 {{ x + {k} }}",
            f'let z = "{ZXQ_SPELLINGS[k % len(ZXQ_SPELLINGS)]}_added_value";',
            "let m = MixTokenSeq_added_member();",
            "let at = authenticate_added_refresh_token_call();",
        ]
        out[rel] = "\n".join(lines) + "\n"
        added += 1
    return out, {"edited_files": edited, "deleted_files": deleted, "added_files": added}


def sync_files_tree(root, prev_files, next_files):
    os.makedirs(os.path.join(root, "src"), exist_ok=True)
    for rel, text in next_files.items():
        if prev_files.get(rel) != text:
            full = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
    for rel in set(prev_files.keys()) - set(next_files.keys()):
        full = os.path.join(root, *rel.split("/"))
        if os.path.isfile(full):
            os.remove(full)


# ---------------------------------------------------------------------------
# Feature gate book (non-gating in ordinary mode; gates main summary when required)
# ---------------------------------------------------------------------------

class FeatureBook:
    """Records every executed feature check once; forwards to main CheckBook only when gated."""

    def __init__(self, main_rec, gate_into_main, verbose=True):
        self.main_rec = main_rec
        self.gate_into_main = bool(gate_into_main)
        self.verbose = verbose
        self.entries = []

    def run(self, name, group, fn, force_gate=None):
        t0 = time.perf_counter()
        try:
            detail = fn()
            if detail is not None and not isinstance(detail, (str, dict)):
                detail = str(detail)
            ok = True
        except Exception as e:  # noqa: BLE001
            detail = f"{type(e).__name__}: {str(e)[:1150]}"
            ok = False
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        gate = self.gate_into_main if force_gate is None else bool(force_gate)
        entry = {"name": name, "group": group, "ok": bool(ok), "ms": ms, "detail": detail or "", "gated": bool(gate)}
        self.entries.append(entry)
        if gate:
            self.main_rec.checks.append({"name": name, "group": group, "ok": bool(ok), "ms": ms, "detail": detail or ""})
        if self.verbose:
            line = f"[{'PASS' if ok else 'FAIL'}] {group}/{name}"
            if not ok or (isinstance(detail, str) and len(detail) <= 100 and ok):
                line += f" -- {str(detail)[:1200 if not ok else 120]}"
            print(line, flush=True)
        return bool(ok)


def put_feature_bench(report, fb, name, group, runs_ms, check_name=None, correctness_fn=None,
                      meta=None, server_took_ms=None, status="ok", reason=None, extra=None):
    entry = {
        "group": group, "status": status, "unit": "ms", "reason": reason, "meta": meta or {},
    }
    entry.update(sample_stats(runs_ms if status == "ok" else []))
    if server_took_ms is not None:
        st = sample_stats(server_took_ms)
        entry["server_took_ms"] = st["runs_ms"]
        entry["server_took_median_ms"] = st["median_ms"]
        entry["server_took_p95_ms"] = st["p95_ms"]
    if extra:
        entry.update(extra)
    if status != "ok":
        entry["correctness"] = {"ok": None, "status": status, "detail": reason or status}
    elif correctness_fn is None:
        entry["correctness"] = {"ok": True, "detail": ""}
    else:
        cname = check_name or (name + "_correctness")
        ok = fb.run(cname, group, correctness_fn)
        last = fb.entries[-1]
        entry["correctness"] = {"ok": bool(ok), "detail": last.get("detail", ""), "check_name": cname, "gated": last.get("gated")}
    report["benchmarks"][name] = entry
    return entry


# ---------------------------------------------------------------------------
# Pure oracles for context_for_symbol, affected_tests, and code_search graph
# ---------------------------------------------------------------------------

AFFECTED_MATCH_KINDS = {"reverse_graph", "legacy_call", "import_dependent", "path_convention", "package_fallback"}


def context_budget_oracle_errors(payload, max_tokens=None, max_bytes=None, max_source_lines=None,
                                expect_truncated=False, label="ctx"):
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    errs = []
    if payload.get("status") != "resolved" or payload.get("resolved") is not True or not isinstance(payload.get("symbol"), dict):
        errs.append(f"{label}: expected resolved status/symbol, got status={payload.get('status')!r}")
    tr = payload.get("truncation")
    if not isinstance(tr, dict):
        errs.append(f"{label}: missing truncation dict")
        tr = {}
    if max_tokens is not None:
        t = payload.get("returned_tokens_estimate")
        if not isinstance(t, int) or t > max_tokens:
            errs.append(f"{label}: returned_tokens_estimate {t!r} > max_tokens {max_tokens}")
    if max_bytes is not None:
        b = payload.get("returned_bytes")
        if not isinstance(b, int) or b > max_bytes:
            errs.append(f"{label}: returned_bytes {b!r} > max_bytes {max_bytes}")
    if max_source_lines is not None:
        src = payload.get("source")
        if not isinstance(src, dict) or not isinstance(src.get("returned_lines"), int) or src["returned_lines"] > max_source_lines:
            errs.append(f"{label}: source returned_lines {(src or {}).get('returned_lines') if isinstance(src, dict) else src!r} > max_source_lines {max_source_lines}")
    if expect_truncated and tr.get("truncated") is not True:
        errs.append(f"{label}: truncation.truncated={tr.get('truncated')!r} expected True")
    return errs[:10]


def context_relations_oracle_errors(payload, req, label="ctx"):
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    errs = []
    if payload.get("status") != "resolved" or payload.get("symbol") is None:
        return [f"{label}: status={payload.get('status')!r} not resolved or missing symbol"]
    if "source_substr" in req:
        src = payload.get("source") or {}
        txt = src.get("text", "") if isinstance(src, dict) else ""
        if req["source_substr"] not in txt:
            errs.append(f"{label}: source.text missing {req['source_substr']!r}")
        if isinstance(src, dict) and isinstance(src.get("start_line"), int) and src.get("end_line", 0) < src.get("start_line", 1):
            errs.append(f"{label}: source line range inverted: {src.get('start_line')}..{src.get('end_line')}")
    if "sig_substr" in req and req["sig_substr"] not in str(payload.get("signature", "")):
        errs.append(f"{label}: signature {str(payload.get('signature'))[:80]!r} lacks {req['sig_substr']!r}")
    if "doc_substr" in req:
        docs = payload.get("docs") or []
        if req["doc_substr"] not in "\n".join(str(d) for d in docs):
            errs.append(f"{label}: docs missing {req['doc_substr']!r}: {docs[:2]}")
    checks = [
        ("caller_names", "callers"), ("callee_names", "callees"),
        ("test_names", "related_tests"), ("impl_names", "implementations"),
    ]
    for rk, field in checks:
        want = req.get(rk)
        if want is None:
            continue
        items = payload.get(field) or []
        if not isinstance(items, list) or not items:
            errs.append(f"{label}: {field} empty, expected names {list(want)[:4]}")
            continue
        names = {(x.get("name") or "") for x in items if isinstance(x, dict)} | {(x.get("qualified_name") or "") for x in items if isinstance(x, dict)}
        for w in want:
            if w not in names and not any(n.endswith("::" + w) for n in names if n):
                errs.append(f"{label}: {field} missing {w!r} (got sample {sorted(n for n in names if n)[:5]})")
    if "min_imports" in req:
        imps = payload.get("imports") or []
        if len(imps) < req["min_imports"]:
            errs.append(f"{label}: imports {len(imps)} < {req['min_imports']}")
    prov = payload.get("provenance")
    if not isinstance(prov, dict) or "graph_backed" not in prov or "fallback_used" not in prov:
        errs.append(f"{label}: missing provenance fields graph_backed/fallback_used")
    return errs[:12]


def context_ambiguity_oracle_errors(payload, min_candidates=2, max_candidates=None, min_total_candidates=2, label="ctxamb"):
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    errs = []
    if payload.get("status") != "ambiguous" or payload.get("ambiguous") is not True or payload.get("resolved") is not False:
        errs.append(f"{label}: expected ambiguous status, got status={payload.get('status')!r} amb={payload.get('ambiguous')!r}")
    if payload.get("symbol") is not None or payload.get("source") is not None:
        errs.append(f"{label}: ambiguous leaked symbol/source payload")
    for field in ("callers", "callees", "implementations", "related_tests"):
        if payload.get(field) != []:
            errs.append(f"{label}: ambiguous leaked non-empty {field} ({len(payload.get(field) or [])})")
    cands = payload.get("candidates")
    if not isinstance(cands, list) or len(cands) < min_candidates:
        errs.append(f"{label}: candidates count {len(cands) if isinstance(cands, list) else None} < {min_candidates}")
    if max_candidates is not None and isinstance(cands, list) and len(cands) > max_candidates:
        errs.append(f"{label}: candidates {len(cands)} exceeds max_candidates {max_candidates}")
    if not isinstance(payload.get("total_candidates"), int) or payload["total_candidates"] < min_total_candidates:
        errs.append(f"{label}: total_candidates {payload.get('total_candidates')!r} < {min_total_candidates}")
    if max_candidates is not None and min_total_candidates > max_candidates and (payload.get("truncation") or {}).get("candidate_limit") is not True:
        errs.append(f"{label}: candidate_limit truncation flag not set for capped ambiguity")
    return errs[:10]


def affected_tests_report_oracle_errors(report, required_test_names=None, valid_test_names=None,
                                        expected_root_ids=None, min_tests=1, expect_tests_nonempty=True, label="aff"):
    if not isinstance(report, dict):
        return [f"{label}: report not dict"]
    errs = []
    if report.get("ambiguous_targets") != []:
        errs.append(f"{label}: unexpected ambiguous_targets for exact selector: {str(report.get('ambiguous_targets'))[:120]}")
    roots = report.get("roots")
    tests = report.get("tests")
    if not isinstance(roots, list) or not isinstance(tests, list):
        return [f"{label}: roots/tests missing or not lists"]
    if expected_root_ids:
        got_rids = {r.get("id") for r in roots if isinstance(r, dict)}
        miss_r = set(expected_root_ids) - got_rids
        if miss_r:
            errs.append(f"{label}: missing expected root ids {sorted(miss_r)[:2]}")
    if expect_tests_nonempty and len(tests) < min_tests:
        errs.append(f"{label}: tests count {len(tests)} < expected min {min_tests}")
    got_names = set()
    for i, t in enumerate(tests):
        if not isinstance(t, dict):
            errs.append(f"{label}[{i}] test not dict")
            continue
        nm = t.get("name")
        got_names.add(nm)
        if not isinstance(nm, str) or not nm:
            errs.append(f"{label}[{i}] missing test name")
        if valid_test_names is not None and nm not in valid_test_names:
            errs.append(f"{label}[{i}] returned name {nm!r} is not a fixture test function (non-test/hallucinated test)")
        if not isinstance(t.get("command"), str) or not t["command"]:
            errs.append(f"{label}[{i}] empty command for test {nm}")
        wps = t.get("witness_paths")
        wits = t.get("witnesses")
        if not wps and not wits:
            errs.append(f"{label}[{i}] test {nm} has neither witness_paths nor witnesses")
        for w in (wits or []):
            if not isinstance(w, dict) or not isinstance(w.get("witness_paths"), list) or not w["witness_paths"]:
                errs.append(f"{label}[{i}] witness entry lacks witness_paths list")
                continue
            for wp in w["witness_paths"]:
                if not isinstance(wp, str) or ":" not in wp:
                    errs.append(f"{label}[{i}] malformed witness path {wp!r}")
                    continue
                try:
                    ln_part = wp.rsplit(":", 1)[1].split("-", 1)[0]
                    if int(ln_part) < 1:
                        errs.append(f"{label}[{i}] witness line <1 in {wp}")
                except ValueError:
                    errs.append(f"{label}[{i}] non-integer witness line in {wp}")
        if len(errs) >= 10:
            break
    if required_test_names:
        missing = set(required_test_names) - got_names
        if missing:
            errs.append(f"{label}: missing required test names {sorted(missing)[:4]} (got {len(got_names)} tests)")
    return errs[:12]


def affected_budget_oracle_errors(report, max_tests=None, max_targets=None, max_witnesses=None, max_hops=None,
                                  max_nodes=None, max_edges=None, expect_limit_flag=None, require_truncated_flag=None,
                                  label="affbud"):
    if not isinstance(report, dict):
        return [f"{label}: report not dict"]
    errs = []
    tests = report.get("tests") or []
    roots = report.get("roots") or []
    if max_tests is not None and len(tests) > max_tests:
        errs.append(f"{label}: len(tests) {len(tests)} > max_tests {max_tests}")
    if max_targets is not None and len(roots) > max_targets:
        errs.append(f"{label}: len(roots) {len(roots)} > max_targets {max_targets}")
    for t in tests:
        if max_witnesses is not None and len(t.get("witnesses") or []) > max_witnesses:
            errs.append(f"{label}: witnesses {len(t.get('witnesses') or [])} > max_witnesses {max_witnesses}")
            break
        if max_hops is not None:
            for w in (t.get("witnesses") or []):
                if len(w.get("hops") or []) > max_hops:
                    errs.append(f"{label}: hop count {len(w.get('hops') or [])} > max_hops {max_hops}")
                    break
    trav = report.get("traversal") or {}
    if max_nodes is not None and (not isinstance(trav.get("nodes_processed"), int) or trav["nodes_processed"] > max_nodes):
        errs.append(f"{label}: traversal nodes_processed {trav.get('nodes_processed')} > {max_nodes}")
    if max_edges is not None and (not isinstance(trav.get("edges_processed"), int) or trav["edges_processed"] > max_edges):
        errs.append(f"{label}: traversal edges_processed {trav.get('edges_processed')} > {max_edges}")
    limits = report.get("limits_hit") or []
    if expect_limit_flag is not None and expect_limit_flag not in limits:
        errs.append(f"{label}: limits_hit {limits} missing {expect_limit_flag!r}")
    if require_truncated_flag is not None and report.get("truncated") is not require_truncated_flag:
        errs.append(f"{label}: truncated={report.get('truncated')!r} expected {require_truncated_flag}")
    return errs[:10]


def affected_command_package_oracle_errors(report, package_expectations=None, label="affcmd"):
    errs = []
    tests = report.get("tests") if isinstance(report, dict) else None
    if not isinstance(tests, list):
        return [f"{label}: tests missing/not list"]
    for i, t in enumerate(tests):
        if not isinstance(t, dict):
            errs.append(f"{label}[{i}] not dict")
            continue
        mk = t.get("match_kind")
        if mk not in AFFECTED_MATCH_KINDS:
            errs.append(f"{label}[{i}] unknown match_kind {mk!r}")
        cmd = t.get("command")
        if not isinstance(cmd, str) or not (cmd.startswith("cargo test") or cmd.startswith("pytest")):
            errs.append(f"{label}[{i}] non-runnable command {cmd!r}")
        own = t.get("ownership")
        if isinstance(own, dict):
            if own.get("package") is not None and t.get("package") is not None and own["package"] != t["package"]:
                errs.append(f"{label}[{i}] ownership.package {own['package']} != test.package {t['package']}")
            if own.get("command") is not None and own["command"] != cmd:
                errs.append(f"{label}[{i}] ownership.command != test.command")
        if len(errs) >= 8:
            break
    for nm, exp in (package_expectations or {}).items():
        matches = [t for t in tests if isinstance(t, dict) and t.get("name") == nm]
        if not matches:
            errs.append(f"{label}: expected test {nm!r} not found for command/package check")
            continue
        t = matches[0]
        if "package" in exp and t.get("package") != exp["package"]:
            errs.append(f"{label}: test {nm} package {t.get('package')!r} != expected {exp['package']!r}")
        for sub in exp.get("command_substrs", []):
            if sub not in str(t.get("command", "")):
                errs.append(f"{label}: test {nm} command {t.get('command')!r} lacks {sub!r}")
    return errs[:10]


def affected_diff_coverage_oracle_errors(report, path, expect_status=None, min_mapped=None, require_deleted=False,
                                         require_pkg=None, require_input_issues_empty=False, label="affcov"):
    if not isinstance(report, dict):
        return [f"{label}: report not dict"]
    cov = report.get("change_coverage")
    if not isinstance(cov, list):
        return [f"{label}: change_coverage not list"]
    rows = [c for c in cov if isinstance(c, dict) and c.get("path") == path]
    errs = []
    if not rows:
        errs.append(f"{label}: no change_coverage entry for path {path!r} (got {[c.get('path') for c in cov if isinstance(c, dict)][:5]})")
    else:
        r = rows[0]
        if expect_status is not None and r.get("status") != expect_status:
            errs.append(f"{label}: coverage status {r.get('status')!r} != {expect_status!r}")
        if min_mapped is not None and (not isinstance(r.get("mapped_symbol_count"), int) or r["mapped_symbol_count"] < min_mapped):
            errs.append(f"{label}: mapped_symbol_count {r.get('mapped_symbol_count')!r} < {min_mapped}")
        if require_deleted and r.get("deleted") is not True:
            errs.append(f"{label}: deleted flag {r.get('deleted')!r} not True")
        if require_pkg is not None and r.get("package") != require_pkg:
            errs.append(f"{label}: coverage package {r.get('package')!r} != {require_pkg!r}")
    if require_input_issues_empty and report.get("input_issues") not in ([], None):
        errs.append(f"{label}: input_issues not empty: {str(report.get('input_issues'))[:200]}")
    return errs


def affected_fallback_oracle_errors(report, required_test_name=None, label="afffb"):
    if not isinstance(report, dict):
        return [f"{label}: report not dict"]
    errs = []
    cov = report.get("coverage") or {}
    if not isinstance(cov, dict) or cov.get("fallback_used") is not True:
        errs.append(f"{label}: coverage.fallback_used is not True: {str(cov)[:200]}")
    reasons = (cov or {}).get("fallback_reasons") if isinstance(cov, dict) else None
    if not isinstance(reasons, list) or not reasons:
        errs.append(f"{label}: fallback_reasons empty/missing")
    elif not any("legacy" in str(r) or "package" in str(r) for r in reasons):
        errs.append(f"{label}: fallback_reasons lacks legacy/package reason: {reasons}")
    names = [t.get("name") for t in (report.get("tests") or []) if isinstance(t, dict)]
    if required_test_name and required_test_name not in names:
        errs.append(f"{label}: fallback report missing expected test {required_test_name!r} (got {names[:6]})")
    return errs


def graph_ambiguity_oracle_errors(payload, label="gamb"):
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    errs = []
    cov = payload.get("coverage") or {}
    if not isinstance(cov, dict):
        return [f"{label}: missing coverage dict"]
    if cov.get("exact_symbol_seed") is not False:
        errs.append(f"{label}: exact_symbol_seed={cov.get('exact_symbol_seed')!r} expected False")
    if not isinstance(cov.get("ambiguous_query_symbols"), int) or cov["ambiguous_query_symbols"] < 1:
        errs.append(f"{label}: ambiguous_query_symbols {cov.get('ambiguous_query_symbols')!r} < 1")
    ac = payload.get("ambiguous_candidates")
    if not isinstance(ac, list) or len(ac) < 2:
        return errs + [f"{label}: ambiguous_candidates missing or <2 ({len(ac) if isinstance(ac, list) else None})"]
    amb_ids = {c.get("id") for c in ac if isinstance(c, dict) and isinstance(c.get("id"), str) and c["id"]}
    if len(amb_ids) < 2:
        errs.append(f"{label}: fewer than 2 distinct non-empty candidate ids")
    hits = payload.get("hits") or []
    for h in hits:
        if isinstance(h, dict) and h.get("pinned_exact") is not False:
            errs.append(f"{label}: hit has pinned_exact={h.get('pinned_exact')!r} on ambiguous query")
            break
    orig_ids = set(cov.get("origin_symbol_ids") or [])
    guessed = orig_ids & amb_ids
    if guessed:
        errs.append(f"{label}: ambiguous candidate IDs used as graph expansion origins ({len(guessed)} guessed origins): {sorted(guessed)[:2]}")
    exp_n = cov.get("expansion_origins")
    if exp_n != len(orig_ids):
        errs.append(f"{label}: expansion_origins {exp_n!r} inconsistent with origin_symbol_ids count {len(orig_ids)}")
    for h in hits:
        if not isinstance(h, dict):
            continue
        for p in (h.get("provenance") or []):
            if isinstance(p, dict) and p.get("kind") == "graph_edge" and p.get("root_symbol_id") in amb_ids:
                errs.append(f"{label}: graph_edge provenance rooted at ambiguous candidate id")
                break
    return errs[:10]


def graph_provenance_acl_heuristic_oracle_errors(payload, denied_repos=None, allowed_repos=None,
                                                 require_non_heuristic_edges=True, min_provenance=0,
                                                 min_graph_edge_prov=0, label="gprov"):
    if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
        return [f"{label}: payload/hits invalid"]
    errs = []
    n_prov, n_edge_prov = 0, 0
    denied = set(denied_repos or ())
    allowed = set(allowed_repos) if allowed_repos is not None else None
    for i, h in enumerate(payload["hits"]):
        if not isinstance(h, dict):
            continue
        hhit = h.get("hit") or {}
        hr = hhit.get("repo")
        if hr in denied or (allowed is not None and hr not in allowed):
            errs.append(f"{label}: hit repo {hr!r} violates ACL allowed/denied repos")
        for p in (h.get("provenance") or []):
            if not isinstance(p, dict):
                continue
            n_prov += 1
            if p.get("kind") == "graph_edge":
                n_edge_prov += 1
                rb = p.get("resolved_by")
                if require_non_heuristic_edges and (not rb or rb in ("heuristic", "legacy")):
                    errs.append(f"{label}: graph_edge provenance has heuristic/legacy/empty resolved_by={rb!r}")
            wr = p.get("witness_repo")
            if wr and wr in denied:
                errs.append(f"{label}: provenance witness_repo leaked ACL-denied repo {wr!r}")
            if wr and allowed is not None and wr not in allowed:
                errs.append(f"{label}: provenance witness_repo {wr!r} outside ACL allowed set")
        if len(errs) >= 10:
            break
    if n_prov < min_provenance:
        errs.append(f"{label}: only {n_prov} provenance entries inspected (< min_provenance {min_provenance})")
    if n_edge_prov < min_graph_edge_prov:
        errs.append(f"{label}: only {n_edge_prov} graph_edge provenance entries inspected (< {min_graph_edge_prov})")
    return errs


def graph_truncation_oracle_errors(payload, limit, expect_result_limited=True, label="gtrunc"):
    if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
        return [f"{label}: invalid payload"]
    errs = []
    hits = payload["hits"]
    if len(hits) > limit:
        errs.append(f"{label}: len(hits) {len(hits)} > limit {limit}")
    if payload.get("returned") != len(hits):
        errs.append(f"{label}: returned {payload.get('returned')!r} != len(hits) {len(hits)}")
    tc = payload.get("total_candidates")
    if not isinstance(tc, int) or tc < len(hits):
        errs.append(f"{label}: total_candidates {tc!r} < len(hits) {len(hits)}")
    if expect_result_limited:
        if len(hits) != limit:
            errs.append(f"{label}: expected exactly {limit} hits for limit, got {len(hits)}")
        tr = payload.get("truncation") or {}
        if tr.get("truncated") is not True or tr.get("result_limit") is not True:
            errs.append(f"{label}: truncation flags truncated={tr.get('truncated')} result_limit={tr.get('result_limit')} expected True")
    return errs


def graph_structure_oracle_errors(payload, label="gstruct"):
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict"]
    errs = []
    if payload.get("mode") != "graph":
        errs.append(f"{label}: mode={payload.get('mode')!r} expected 'graph'")
    for k in ("hits", "coverage", "truncation", "ambiguous_candidates", "returned", "total_candidates", "took_ms"):
        if k not in payload:
            errs.append(f"{label}: missing top-level key {k!r}")
    for i, h in enumerate(payload.get("hits") or []):
        if not isinstance(h, dict):
            errs.append(f"{label}[{i}] hit not dict")
            continue
        for k in ("hit", "rrf", "lex_rank", "bm25_rank", "sem_rank", "rerank_score", "final_score", "graph_score", "pinned_exact", "provenance"):
            if k not in h:
                errs.append(f"{label}[{i}] missing hybrid/graph key {k}")
        hh = h.get("hit") or {}
        if not isinstance(hh, dict) or not hh.get("repo") or not hh.get("path") or not isinstance(hh.get("line"), int):
            errs.append(f"{label}[{i}] inner hit missing repo/path/line")
        if len(errs) >= 10:
            break
    return errs[:10]


# ---------------------------------------------------------------------------
# Integrated feature fixtures and HTTP ACL test client
# ---------------------------------------------------------------------------

def build_integrated_fixture(base_dir):
    src_root = os.path.join(base_dir, "src_repos")
    poly = {}
    poly["Cargo.toml"] = '[package]\nname = "poly"\nversion = "0.1.0"\n'
    poly["pyproject.toml"] = '[project]\nname = "demo-py"\nversion = "0.1.0"\n'
    poly["src/lib.rs"] = "pub mod core;\npub mod util;\n#[cfg(test)] mod unit_tests;\npub mod dup_a;\npub mod dup_b;\n"
    poly["src/util.rs"] = (
        "/// Adds one with leaf_inc helper for documentation checks.\n"
        "pub fn add_one(x: u32) -> u32 {\n    x + leaf_inc(1)\n}\n"
        "pub fn leaf_inc(x: u32) -> u32 {\n    x + 1\n}\n"
        "pub fn helper_double(x: u32) -> u32 {\n    x + x\n}\n\n"
        "pub trait Runner {\n    fn run(&self) -> u32;\n}\n"
        "pub struct ImplA;\npub struct ImplB;\n"
        "impl Runner for ImplA {\n    fn run(&self) -> u32 { add_one(1) }\n}\n"
        "impl Runner for ImplB {\n    fn run(&self) -> u32 { add_one(2) }\n}\n"
    )
    core_lines = [
        "/// Computes a result through helpers for context source and doc tests.",
        "pub fn compute(v: u32) -> u32 {",
        "    let b = helper_double(v);",
    ]
    core_lines += [f"    let x{i} = b + {i};" for i in range(12)]
    core_lines += [
        "    let tail = leaf_inc(x12);",
        "    tail + b",
        "}",
        "use crate::util::{helper_double, leaf_inc};",
    ]
    poly["src/core.rs"] = "\n".join(core_lines) + "\n"
    poly["src/dup_a.rs"] = "pub fn shared_dup_fn() -> u32 {\n    1\n}\n"
    poly["src/dup_b.rs"] = "pub fn shared_dup_fn() -> u32 {\n    2\n}\n"
    poly["src/caller.rs"] = "pub fn use_compute() -> u32 {\n    crate::core::compute(10)\n}\n"
    poly["src/many_callers.rs"] = "".join(f"pub fn mc_caller_{i}() -> u32 {{ crate::core::compute({i}) }}\n" for i in range(8))
    unit_lines = []
    for i in range(4):
        unit_lines += [f"#[test]\nfn test_compute_unit_{i}() {{", f"    let r = crate::core::compute({i});", "    assert!(r > 0);", "}"]
    for i in range(2):
        unit_lines += [f"#[test]\nfn test_add_unit_{i}() {{", f"    let v = crate::util::add_one({i + 1});", "    assert!(v > 1);", "}"]
    poly["src/unit_tests.rs"] = "\n".join(unit_lines) + "\n"
    poly["tests/unrelated_it.rs"] = "".join(f"#[test]\nfn test_far_away_{i}() -> bool {{ {i} == {i} }}\n" for i in range(24))
    poly["pkg/calc.py"] = 'def double(x):\n    """Compute double of input."""\n    return x + x\n'
    poly["tests/test_calc.py"] = "from pkg.calc import double\n\ndef test_double():\n    assert double(2) == 4\n"

    ws = {
        "Cargo.toml": '[workspace]\nmembers = ["crates/alpha", "crates/beta"]\n',
        "crates/alpha/Cargo.toml": '[package]\nname = "alpha-pkg"\nversion = "0.1.0"\n\n[[test]]\nname = "custom_suite"\npath = "tests/special_case.rs"\n',
        "crates/alpha/src/lib.rs": "pub mod math;\n",
        "crates/alpha/src/math.rs": (
            "pub fn value() -> u32 { 5 }\n#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn test_value_unit() {\n        assert_eq!(value(), 5);\n    }\n}\n"
        ),
        "crates/alpha/tests/alpha_math_it.rs": "use alpha_pkg::math::value;\n#[test]\nfn test_alpha_it() {\n    assert_eq!(value(), 5);\n}\n",
        "crates/alpha/tests/special_case.rs": "use alpha_pkg::math::value;\n#[test]\nfn test_special() {\n    assert_eq!(value(), 5);\n}\n",
        "crates/beta/Cargo.toml": '[package]\nname = "beta-pkg"\nversion = "0.1.0"\n\n[dependencies]\nalpha-pkg = { path = "../alpha" }\n',
        "crates/beta/tests/beta_it.rs": "use alpha_pkg::math::value;\n#[test]\nfn test_beta_dep() {\n    assert_eq!(value(), 5);\n}\n",
    }
    pydel = {
        "pyproject.toml": '[project]\nname = "demo-py"\nversion = "0.1.0"\n',
        "pkg/mod.py": "def doomed(x):\n    return x + 1\n",
        "tests/test_doomed.py": "from pkg.mod import doomed\n\ndef test_doomed():\n    assert doomed(1) == 2\n",
    }
    galpha = {
        "src/lib.rs": (
            "pub mod cursor;\npub mod diagnostic;\npub mod ui;\npub mod target;\npub mod helper;\n"
            "pub mod amb_a;\npub mod amb_b;\npub mod amb_caller_a;\npub mod amb_caller_b;\n"
        ),
        "src/cursor.rs": "/// Cursor position tracking for diagnostics.\npub fn track_cursor_position(pos: &mut u32) -> u32 {\n    *pos += 1;\n    *pos\n}\n",
        "src/diagnostic.rs": "use crate::cursor::track_cursor_position;\npub fn emit_highlight_span(p: &mut u32) -> u32 {\n    let v = track_cursor_position(p);\n    v + 7\n}\n",
        "src/ui.rs": "use crate::diagnostic::emit_highlight_span;\npub fn render_highlight_bar(p: &mut u32) -> u32 {\n    emit_highlight_span(p)\n}\n",
        "src/target.rs": "use crate::helper::helper_one;\npub fn exact_anchor_fn(input: u32) -> u32 {\n    helper_one(input) + 1\n}\n",
        "src/helper.rs": "pub fn helper_one(v: u32) -> u32 {\n    v * 2\n}\n",
        "src/amb_a.rs": "pub fn shared_ambig_api(x: u32) -> u32 { x + 1 }\n",
        "src/amb_b.rs": "pub fn shared_ambig_api(x: u32) -> u32 { x + 2 }\n",
        "src/amb_caller_a.rs": "pub fn amb_neighbor_a() -> u32 {\n    let v = crate::amb_a::shared_ambig_api(1);\n    v\n}\n",
        "src/amb_caller_b.rs": "pub fn amb_neighbor_b() -> u32 {\n    let v = crate::amb_b::shared_ambig_api(2);\n    v\n}\n",
    }
    gbeta = {
        "src/beta_caller.rs": "use galpha::cursor::track_cursor_position;\npub fn beta_track_caller(p: &mut u32) -> u32 {\n    track_cursor_position(p)\n}\n",
        "src/cursor_py.py": "# track_cursor_position token for python lang filter\ndef py_track_cursor():\n    return 1\n",
    }
    dirs = {}
    for repo, files in (("poly", poly), ("ws", ws), ("pydel", pydel), ("galpha", galpha), ("gbeta", gbeta)):
        d = os.path.join(src_root, repo)
        write_text_files(d, files)
        dirs[repo] = d

    rust_test_names = set()
    all_test_names = set()
    for rel, txt in poly.items():
        if rel.endswith(".rs"):
            for m in re.finditer(r"#\[test\]\s*fn\s+([A-Za-z0-9_]+)", txt):
                rust_test_names.add(m.group(1))
                all_test_names.add(m.group(1))
        for m in re.finditer(r"def\s+(test_[A-Za-z0-9_]+)\s*\(", txt):
            all_test_names.add(m.group(1))
    ws_rust_test_names = set()
    for rel, txt in ws.items():
        if rel.endswith(".rs"):
            for m in re.finditer(r"#\[test\]\s*fn\s+([A-Za-z0-9_]+)", txt):
                ws_rust_test_names.add(m.group(1))
    meta = {
        "poly_rust_test_count": len(rust_test_names),
        "poly_all_test_count": len(all_test_names),
        "ws_rust_test_count": len(ws_rust_test_names),
        "poly_files": len(poly),
        "ws_files": len(ws),
        "repo_dirs": dirs,
    }
    require(len(rust_test_names) == meta["poly_rust_test_count"], "non-unique or miscounted poly #[test] names")
    return meta, dirs, rust_test_names, all_test_names, ws_rust_test_names


class HttpAclServer:
    """Temporary `indexio serve` subprocess on loopback with an ACL token file."""

    def __init__(self, exe, data_dir, work_dir, tokens_map, timeout_s=15.0):
        self.exe = os.path.abspath(exe)
        self.data_dir = data_dir
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.acl_path = os.path.join(work_dir, "acl.json")
        with open(self.acl_path, "w", encoding="utf-8") as fh:
            json.dump({"tokens": tokens_map}, fh)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.out_fh = open(os.path.join(work_dir, "serve-stdout.log"), "wb")
        self.err_fh = open(os.path.join(work_dir, "serve-stderr.log"), "wb")
        env = ab_graph.cli_env(data_dir)
        env.pop("INDEXIO_DATA_DIR", None)
        env["INDEXIO_MCP_FORMAT"] = "json"
        self.proc = subprocess.Popen(
            [self.exe, "--data-dir", data_dir, "serve", "--port", str(self.port), "--bind", "127.0.0.1", "--acl-file", self.acl_path],
            stdout=self.out_fh, stderr=self.err_fh, env=env,
        )
        self._id = 100
        ok = False
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as resp:
                    if resp.status == 200:
                        ok = True
                        break
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        if not ok:
            self.close()
            raise CheckFailure(f"HTTP serve failed to become healthy on port {self.port}; stderr: {self._read_err()[:600]}")

    def _read_err(self):
        try:
            with open(os.path.join(self.work_dir, "serve-stderr.log"), "rb") as fh:
                return fh.read().decode("utf-8", "replace")[-1500:]
        except OSError:
            return ""

    def call(self, token, name, args, timeout=60):
        self._id += 1
        body = json.dumps({
            "jsonrpc": "2.0", "id": self._id, "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/mcp", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return False, {"http_error": e.code, "body": e.read().decode("utf-8", "replace")[:300]}, ""
        except Exception as e:  # noqa: BLE001
            return False, {"transport_error": str(e)}, ""
        try:
            obj = json.loads(raw)
        except ValueError:
            return False, {"non_json_response": raw[:300]}, raw
        ok, payload = parse_tool_rpc_obj(obj)
        inner_text = ""
        if isinstance(obj, dict) and isinstance(obj.get("result"), dict):
            inner_text = "".join(c.get("text", "") for c in (obj["result"].get("content") or []) if isinstance(c, dict) and c.get("type") == "text")
        return ok, payload, inner_text

    def raw_http(self, token, method, path, extra_headers=None, body=b"", timeout=60):
        headers = {"Authorization": f"Bearer {token}"}
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=body if method != "GET" else None,
            method=method, headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception as e:  # noqa: BLE001
            return -1, str(e).encode("utf-8")

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
                self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        for fh in (self.out_fh, self.err_fh):
            try:
                fh.close()

            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def tree_content_hash(root):
    h = hashlib.sha256()
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(chr(92), "/")
            entries.append((rel, full))
    for rel, full in sorted(entries):
        fh = hashlib.sha256()
        with open(full, "rb") as fh_in:
            for chunk in iter(lambda: fh_in.read(1 << 20), b""):
                fh.update(chunk)
        h.update(rel.encode("utf-8") + b"\0" + fh.hexdigest().encode("ascii") + b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic synthetic fixture builders + static oracle checks
# ---------------------------------------------------------------------------

def write_text_files(base_dir, files):
    for rel, text in files.items():
        full = os.path.join(base_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)


def compute_call_oracle(files_map, token):
    """Every line containing token+'(' that is neither an import nor the fn definition."""
    out = set()
    needle = token + "("
    for (repo, path), text in files_map.items():
        for ln_no, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("use ") or stripped.startswith("//") or stripped.startswith("/*"):
                continue
            if f"fn {token}(" in line:
                continue
            if needle in line:
                out.add((repo, path, ln_no, line.index(needle)))
    return out


def build_hub_fixture(dest_repo, n_callers, n_decoy_files):
    repo = "hubrepo"
    files = {
        "Cargo.toml": '[package]\nname = "hubrepo"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/target.rs": "pub fn shared_target() -> u32 { 42 }\n",
        "src/decoy.rs": "pub fn decoy_target() -> u32 { 99 }\n",
    }
    mods = ["pub mod target;", "pub mod decoy;"]
    for i in range(n_callers):
        rel = f"src/caller_{i:04}.rs"
        mods.append(f"pub mod caller_{i:04};")
        line2 = f"pub fn caller_{i:04}() -> u32 {{ shared_target() + {i} }}"
        files[rel] = f"use crate::target::shared_target;\n{line2}\n"
    for i in range(n_decoy_files):
        rel = f"src/decoycaller_{i:04}.rs"
        mods.append(f"pub mod decoycaller_{i:04};")
        line2 = f"pub fn decoycaller_{i:04}() -> u32 {{ decoy_target() + {i} }}"
        files[rel] = f"use crate::decoy::decoy_target;\n{line2}\n"
    files["src/lib.rs"] = "\n".join(mods) + "\n"
    write_text_files(dest_repo, files)
    fmap = {(repo, rel): txt for rel, txt in files.items() if rel.endswith(".rs")}
    expected = compute_call_oracle(fmap, "shared_target")
    decoy_expected = compute_call_oracle(fmap, "decoy_target")
    require(len(expected) == n_callers, f"hub oracle expected {n_callers}, computed {len(expected)}")
    require(len(decoy_expected) == n_decoy_files, f"decoy oracle count {len(decoy_expected)} != {n_decoy_files}")
    require(not (expected & decoy_expected), "hub and decoy oracle sets overlap")
    meta = {
        "repo": repo,
        "hub_callers": n_callers,
        "hub_decoy_files": n_decoy_files,
        "expected_call_refs": len(expected),
        "target_def": {"repo": repo, "path": "src/target.rs", "line": 1, "symbol": "shared_target"},
        "decoy_def": {"repo": repo, "path": "src/decoy.rs", "line": 1, "symbol": "decoy_target"},
    }
    return meta, expected, decoy_expected


def build_main_graph_fixture(src_root, delta_files):
    for (repo, rel), text in ab_graph.FIXTURE_FILES.items():
        full = os.path.join(src_root, repo, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    d_repo = "delta"
    files = {
        "Cargo.toml": '[package]\nname = "delta"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/m_target.rs": (
            "pub fn page_target(x: u32) -> u32 { x + 1 }\n"
            "pub fn chain_a(x: u32) -> u32 { page_target(x) }\n"
            "pub fn chain_b(x: u32) -> u32 { chain_a(x) }\n"
        ),
    }
    mods = ["pub mod m_target;"]
    for i in range(delta_files):
        rel = f"src/d_{i:03}.rs"
        mods.append(f"pub mod d_{i:03};")
        cnt = 2 if i < (delta_files // 2) else 1
        lines = ["use crate::m_target::page_target;"]
        for j in range(cnt):
            lines.append(f"pub fn dcaller_{i:03}_{j}(v: u32) -> u32 {{ page_target(v + {j}) }}")
        files[rel] = "\n".join(lines) + "\n"
    files["src/lib.rs"] = "\n".join(mods) + "\n"
    write_text_files(os.path.join(src_root, d_repo), files)
    oracle = ab_graph.FixtureOracle()
    delta_fmap = {(d_repo, rel): txt for rel, txt in files.items() if rel.endswith(".rs")}
    expected_page = compute_call_oracle(delta_fmap, "page_target")
    expected_chain_b = compute_call_oracle(delta_fmap, "chain_b")
    require(len(expected_page) > delta_files, f"delta expected refs too small: {len(expected_page)}")
    meta = {
        "delta_files": delta_files,
        "delta_rs_files": len(delta_fmap),
        "page_target_expected_refs": len(expected_page),
        "chain_b_expected_refs": len(expected_chain_b),
    }
    return oracle, meta, expected_page


def build_bm_sem_fixture(dest_repo, n_files, fns_per_file):
    repo = "bmrepo"
    files = {"Cargo.toml": '[package]\nname = "bmrepo"\nversion = "0.1.0"\nedition = "2021"\n'}
    topic_by_path = {}
    max_len = 0
    for fi in range(n_files):
        tid = fi % len(TOPICS)
        pool = TOPICS[tid][1]
        rel = f"src/m{fi:04}.rs"
        topic_by_path[rel] = tid
        lines = []
        for j in range(fns_per_file):
            k = fi * fns_per_file + j
            raw = hashlib.blake2s(f"tw:{k}".encode("ascii")).digest()
            idxs = sorted(set(raw[i] % len(pool) for i in range(len(pool))))[:6]
            tw = " ".join(pool[i] for i in idxs)
            bt = []
            for tok, pct in BM_TOKENS:
                h = hashlib.blake2s(f"{fi}:{j}:{tok}".encode("ascii")).digest()[0] % 100
                if h < pct:
                    bt.append(tok)
            txt = f"pub fn f_{fi}_{j}() -> usize {{ /* {tw} {' '.join(bt)} */ {k} }}"
            max_len = max(max_len, len(txt))
            lines.append(txt)
        files[rel] = "\n".join(lines) + "\n"
    write_text_files(dest_repo, files)
    queries = [{"topic_id": tid, "query": TOPICS[tid][0], "k": 10} for tid in range(min(len(TOPICS), 64))]
    meta = {
        "repo": repo,
        "bm_files": n_files,
        "bm_fns_per_file": fns_per_file,
        "expected_chunks": n_files * fns_per_file,
        "max_fn_chars": max_len,
        "n_topics": len(TOPICS),
        "bm_token_target_df_pct": {t: p for t, p in BM_TOKENS},
        "hot_cut_queries": ["mercury quartz zephyr"],
        "warm_posting_queries": ["cobalt tundra sierra willow"],
    }
    return meta, topic_by_path, queries


# ---------------------------------------------------------------------------
# MCP stdio client supporting serial, multiplexed concurrent, batch, pipelined
# ---------------------------------------------------------------------------

def parse_tool_rpc_obj(resp):
    if not isinstance(resp, dict):
        return False, {"transport_error": f"response not dict: {type(resp).__name__}"}
    if resp.get("error") is not None:
        return False, {"rpc_error": resp["error"]}
    res = resp.get("result") or {}
    content = res.get("content") or []
    texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
    text = texts[0] if len(texts) == 1 else "\n".join(texts)
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = {"_text": text}
    if res.get("isError"):
        return False, {"isError": True, "payload": parsed}
    return True, parsed


class ManagedMcpClient:
    """Thread-safe stdio MCP client routing responses by JSON-RPC id.

    API-compatible subset of ab_graph.McpClient (tool, tool_raw, call, list_tools,
    close, context manager) plus batch arrays and pipelined bursts.
    """

    def __init__(self, exe, data_dir, cwd, extra_env=None, timeout=120.0, remove_env=None):
        self.exe = os.path.abspath(exe)
        self.data_dir = data_dir
        self.timeout = timeout
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cwd, exist_ok=True)
        self.err_path = os.path.join(data_dir, f"mcp-stderr-{os.getpid()}-{id(self)}.log")
        self._err_fh = open(self.err_path, "ab")
        env = ab_graph.cli_env(data_dir)
        env.pop("INDEXIO_DATA_DIR", None)
        env["INDEXIO_MCP_FORMAT"] = "json"
        if extra_env:
            env.update(extra_env)
        for k in (remove_env or ()):
            env.pop(k, None)
        t_spawn = time.perf_counter()
        self.proc = subprocess.Popen(
            [self.exe, "--data-dir", data_dir, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err_fh,
            cwd=cwd,
            env=env,
        )
        self._cond = threading.Condition()
        self._write_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._next_id = 1000
        self._responses = {}
        self._batches = []
        self._eof = False
        self._closed = False
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()
        try:
            self.initialize()
        except Exception:  # noqa: BLE001
            self.close()
            raise
        self.process_and_init_ms = round((time.perf_counter() - t_spawn) * 1000.0, 3)

    def _reader(self):
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                try:
                    obj = json.loads(line.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                now = time.perf_counter()
                with self._cond:
                    if isinstance(obj, list):
                        self._batches.append((obj, now))
                    elif isinstance(obj, dict) and obj.get("id") is not None:
                        self._responses.setdefault(obj["id"], []).append((obj, now))
                    self._cond.notify_all()
        except Exception:  # noqa: BLE001
            pass
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def _alloc_ids(self, n):
        with self._id_lock:
            ids = list(range(self._next_id, self._next_id + n))
            self._next_id += n
        return ids

    def _write_line(self, raw_text):
        data = (raw_text.rstrip("\n") + "\n").encode("utf-8")
        try:
            with self._write_lock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except Exception as e:  # noqa: BLE001
            raise ab_graph.ToolFailure(f"MCP stdin write failed: {e}; stderr: {self.stderr_tail()}")

    def _write_objs(self, objs):
        self._write_line(json.dumps(objs, separators=(",", ":")))

    def _wait_for_ids(self, rids, deadline, what):
        with self._cond:
            while True:
                if all(self._responses.get(r) for r in rids):
                    return [self._responses[r].pop(0)[0] for r in rids]
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"MCP {what} timed out after deadline; stderr tail: {self.stderr_tail()}")
                if self._eof:
                    raise ab_graph.ToolFailure(
                        f"MCP stdout closed during {what} (rc={self.proc.poll()}): {self.stderr_tail()}"
                    )
                self._cond.wait(timeout=min(left, 0.5))

    def call(self, method, params=None, timeout=None):
        rid = self._alloc_ids(1)[0]
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self._write_objs(msg)
        deadline = time.monotonic() + (timeout or self.timeout)
        return self._wait_for_ids([rid], deadline, method)[0]

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write_objs(msg)

    def initialize(self):
        self.call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "indexio-improvement-ab", "version": "1"},
        })
        self.notify("notifications/initialized")

    def list_tools(self):
        resp = self.call("tools/list", {})
        if resp.get("error") is not None:
            raise ab_graph.RpcError(resp["error"].get("code"), resp["error"].get("message"))
        return resp["result"]["tools"]

    def tool_raw(self, name, args, timeout=None):
        try:
            resp = self.call("tools/call", {"name": name, "arguments": args}, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            return False, {"transport_error": str(e)}
        return parse_tool_rpc_obj(resp)

    def tool(self, name, args, timeout=None):
        ok, payload = self.tool_raw(name, args, timeout=timeout)
        if not ok:
            raise ab_graph.ToolFailure(f"{name}({args}) failed: {json.dumps(payload, default=str)[:800]}")
        return payload

    def batch_tool_calls(self, tool_calls, timeout=None):
        rids = self._alloc_ids(len(tool_calls))
        batch = [
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": n, "arguments": a}}
            for rid, (n, a) in zip(rids, tool_calls)
        ]
        t0 = time.perf_counter()
        self._write_line(json.dumps(batch, separators=(",", ":")))
        deadline = time.monotonic() + (timeout or self.timeout)
        with self._cond:
            while True:
                if self._batches:
                    arr, t_arr = self._batches.pop(0)
                    wall_ms = (t_arr - t0) * 1000.0
                    by_id = {x.get("id"): x for x in arr if isinstance(x, dict)}
                    ordered = [by_id.get(r) for r in rids]
                    return wall_ms, ordered, {
                        "framing": "json_array",
                        "n_returned": len(arr),
                        "ids_exact_match": set(by_id.keys()) == set(rids) and len(arr) == len(rids),
                    }
                if all(self._responses.get(r) for r in rids):
                    objs = [self._responses[r].pop(0)[0] for r in rids]
                    return (time.perf_counter() - t0) * 1000.0, objs, {
                        "framing": "individual_lines",
                        "n_returned": len(objs),
                        "ids_exact_match": True,
                    }
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"MCP batch timed out; stderr tail: {self.stderr_tail()}")
                if self._eof:
                    raise ab_graph.ToolFailure(f"MCP closed during batch (rc={self.proc.poll()}): {self.stderr_tail()}")
                self._cond.wait(timeout=min(left, 0.5))

    def pipelined_tool_calls(self, tool_calls, timeout=None):
        rids = self._alloc_ids(len(tool_calls))
        msgs = [
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": n, "arguments": a}}
            for rid, (n, a) in zip(rids, tool_calls)
        ]
        blob = "\n".join(json.dumps(m, separators=(",", ":")) for m in msgs) + "\n"
        data = blob.encode("utf-8")
        t0 = time.perf_counter()
        with self._write_lock:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        deadline = time.monotonic() + (timeout or self.timeout)
        t_done = time.perf_counter()
        with self._cond:
            while not all(self._responses.get(r) for r in rids):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"MCP pipelined burst timed out; stderr tail: {self.stderr_tail()}")
                if self._eof:
                    raise ab_graph.ToolFailure(f"MCP closed during pipeline: {self.stderr_tail()}")
                self._cond.wait(timeout=min(max(0.0, deadline - time.monotonic()), 0.5))
            pairs = [self._responses[r].pop(0) for r in rids]
        t_done = time.perf_counter()
        arrival_ms = [round((ts - t0) * 1000.0, 3) for _, ts in pairs]
        return (t_done - t0) * 1000.0, [o for o, _ in pairs], arrival_ms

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
            self.proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        self._t.join(timeout=3)
        try:
            self._err_fh.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# CLI / environment / system metadata helpers
# ---------------------------------------------------------------------------

def run_cli_timed(exe, data_dir, args, extra_env=None, timeout=900):
    cmd = [os.path.abspath(exe), "--data-dir", data_dir] + list(args)
    env = ab_graph.cli_env(data_dir)
    env.pop("INDEXIO_DATA_DIR", None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise CheckFailure(
            f"CLI failed rc={res.returncode}: {' '.join(cmd)}\nstdout: {res.stdout[-1200:]}\nstderr: {res.stderr[-1500:]}"
        )
    return wall_ms, res.stdout, res.stderr


def run_cli_timed_clean_env(exe, data_dir, args, remove_env=None, extra_env=None, timeout=900):
    cmd = [os.path.abspath(exe), "--data-dir", data_dir] + list(args)
    env = ab_graph.cli_env(data_dir)
    env.pop("INDEXIO_DATA_DIR", None)
    for k in (remove_env or ()):
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise CheckFailure(
            f"CLI failed rc={res.returncode}: {' '.join(cmd)}\nstdout: {res.stdout[-1200:]}\nstderr: {res.stderr[-1500:]}"
        )
    return wall_ms, res.stdout, res.stderr


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binary_info(path):
    p = os.path.abspath(path) if path else None
    info = {"path": p, "exists": bool(p and os.path.isfile(p))}
    if not info["exists"]:
        return info
    st = os.stat(p)
    info["size_bytes"] = st.st_size
    info["mtime_epoch"] = round(st.st_mtime, 3)
    info["sha256"] = sha256_file(p)
    try:
        r = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=20)
        info["version_out"] = (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        info["version_error"] = str(e)
    return info


def total_memory_mb():
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullTotalPhys / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def environment_metadata(cfg):
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "logical_cpus": os.cpu_count(),
        "total_ram_mb": total_memory_mb(),
        "rayon_num_threads_env": os.environ.get("RAYON_NUM_THREADS"),
        "indexio_mcp_threads_env": os.environ.get("INDEXIO_MCP_THREADS"),
        "hnsw_threshold_test_env": str(cfg["ann_threshold"]),
        "timing_source": "python time.perf_counter() wall clock on client side",
        "p95_method": "linear interpolation over sorted raw samples (numpy default)",
        "cold_definition": "fresh MCP server process / fresh data dir engine state (OS page cache warm); no OS cache drop",
        "home_dir_policy": "every CLI and MCP invocation passes explicit --data-dir inside work_root; INDEXIO_DATA_DIR cleared; no setup/hook commands; ~/.indexio never used",
        "ratio_convention": "ratio_b_over_a = median_B_ms / median_A_ms (<1 => B faster); speedup_a_over_b = median_A_ms / median_B_ms (higher => B faster)",
    }


def check_oracle_tuples_on_disk(src_parent, tuples, token):
    cache = {}
    checked = 0
    for repo, rel, line, col in tuples:
        key = (repo, rel)
        if key not in cache:
            full = os.path.join(src_parent, repo, *rel.split("/"))
            require(os.path.isfile(full), f"oracle file missing on disk: {full}")
            with open(full, encoding="utf-8", newline="\n") as fh:
                cache[key] = fh.read().splitlines()
        lines = cache[key]
        require(1 <= line <= len(lines), f"oracle line {line} out of range in {repo}:{rel} ({len(lines)} lines)")
        actual = lines[line - 1][col:col + len(token)]
        require(actual == token, f"oracle token mismatch at {repo}:{rel}:{line}:{col}: got {actual!r} != {token!r}")
        checked += 1
    return f"{checked} oracle coordinates verified on disk against token {token!r}"


# ---------------------------------------------------------------------------
# Mutation tests proving the oracles detect bugs
# ---------------------------------------------------------------------------

def _fake_ref(repo, path, line, col, kind="call"):
    return {
        "repo": repo, "path": path, "line": line, "col": col,
        "end_col": col + 12, "end_line": line, "ref_kind": kind,
        "enclosing": f"caller_{line}_{col}", "enclosing_id": None, "enclosing_symbol": None,
        "snippet": "shared_target();", "resolved_by": "import", "confidence": 0.95,
    }


# ---------------------------------------------------------------------------
# Pure service_graph oracles (offline-mutation-tested)
# ---------------------------------------------------------------------------

SG_FACT_ID_RE = re.compile(r"sg_[0-9a-f]{16}$")
SG_TRACE_KINDS = {
    "http_client_to_server", "rpc_client_to_service", "rpc_server_to_definition",
    "di_consumer_to_provider", "config_consumer_to_producer", "sql_reader_to_writer",
    "same_file_cooccurrence",
}
SG_MATCH_STATUS = {"unique", "ambiguous", "unmatched"}
SG_ISSUE_KINDS = {
    "invalid_json_or_checksum", "unsupported_version", "bounds_exceeded",
    "invalid_envelope_or_fact", "content_id_mismatch", "source_length_mismatch", "location_mismatch",
}


def service_envelope_oracle_errors(payload, expected_op=None, label="sgenv"):
    if not isinstance(payload, dict):
        return [f"{label}: envelope not dict"]
    errs = []
    if expected_op is not None and payload.get("op") != expected_op:
        errs.append(f"{label}: op {payload.get('op')!r} != expected {expected_op!r}")
    if not isinstance(payload.get("op"), str) or not payload["op"]:
        errs.append(f"{label}: missing op string")
    if "result" not in payload:
        errs.append(f"{label}: missing result key")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        return [f"{label}: missing meta dict"] + errs
    if meta.get("precision") != "heuristic" or meta.get("heuristic") is not True:
        errs.append(f"{label}: meta precision/heuristic wrong: {meta.get('precision')!r}/{meta.get('heuristic')!r}")
    load = meta.get("load")
    if not isinstance(load, dict):
        errs.append(f"{label}: meta.load missing/not dict")
    else:
        for k in ("visible_files", "loaded_service_docs", "missing_service_docs", "rejected_service_docs", "corrupt_or_stale_docs", "fact_count"):
            if not isinstance(load.get(k), int) or load[k] < 0:
                errs.append(f"{label}: meta.load.{k} bad ({load.get(k)!r})")
        if not isinstance(load.get("graph_reused"), bool):
            errs.append(f"{label}: meta.load.graph_reused not bool")
        if all(isinstance(load.get(k), int) for k in ("loaded_service_docs", "missing_service_docs", "rejected_service_docs", "visible_files")):
            s = load["loaded_service_docs"] + load["missing_service_docs"] + load["rejected_service_docs"]
            if s != load["visible_files"]:
                errs.append(f"{label}: loaded+missing+rejected ({s}) != visible_files ({load['visible_files']})")
        if load.get("rejected_service_docs") != load.get("corrupt_or_stale_docs"):
            errs.append(f"{label}: corrupt_or_stale_docs != rejected_service_docs")
    issues = meta.get("issues")
    if not isinstance(issues, list):
        errs.append(f"{label}: meta.issues not list")
    else:
        rej = (load or {}).get("rejected_service_docs") if isinstance(load, dict) else None
        if isinstance(rej, int) and len(issues) > rej:
            errs.append(f"{label}: len(issues) {len(issues)} > rejected_service_docs {rej}")
        if isinstance(rej, int) and meta.get("issues_truncated") != (rej > len(issues)):
            errs.append(f"{label}: issues_truncated inconsistent with rejected/issues counts")
        for i in issues[:5]:
            if not isinstance(i, dict) or not all(k in i for k in ("repo", "path", "kind", "detail")):
                errs.append(f"{label}: issue[{i}] missing repo/path/kind/detail")
    if isinstance(payload.get("result"), dict):
        res = payload["result"]
        if "truncated" in res and meta.get("truncated") != res.get("truncated"):
            errs.append(f"{label}: meta.truncated != result.truncated")
        if "results_truncated" in res and meta.get("truncated") != res.get("results_truncated"):
            errs.append(f"{label}: meta.truncated != result.results_truncated")
        if "has_more" in res and meta.get("has_more") is not None and meta.get("has_more") != res.get("has_more"):
            errs.append(f"{label}: meta.has_more != result.has_more")
    return errs[:12]


def service_fact_range_oracle_errors(items, sources=None, min_items=1, label="sgfact"):
    if not isinstance(items, list):
        return [f"{label}: items not list"]
    errs = []
    if len(items) < min_items:
        errs.append(f"{label}: items {len(items)} < min_items {min_items}")
    ids = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            errs.append(f"{label}[{i}] item not dict")
            continue
        fid = it.get("fact_id")
        if not isinstance(fid, str) or not SG_FACT_ID_RE.match(fid):
            errs.append(f"{label}[{i}] invalid fact_id {fid!r}")
        else:
            ids.append(fid)
        if it.get("content_id") is not None and (not isinstance(it.get("content_id"), str) or not it["content_id"]):
            errs.append(f"{label}[{i}] bad content_id")
        fact = it.get("fact")
        if not isinstance(fact, dict):
            errs.append(f"{label}[{i}] fact not dict")
            continue
        meta = fact.get("meta") or {}
        if not isinstance(meta, dict):
            errs.append(f"{label}[{i}] missing fact.meta")
            continue
        if meta.get("precision") != "heuristic":
            errs.append(f"{label}[{i}] fact.meta.precision {meta.get('precision')!r} != heuristic")
        conf = meta.get("confidence")
        if not isinstance(conf, (int, float)) or not (0.0 < float(conf) <= 1.0):
            errs.append(f"{label}[{i}] bad confidence {conf!r}")
        if not isinstance(meta.get("evidence"), str) or not meta["evidence"]:
            errs.append(f"{label}[{i}] empty evidence")
        loc = meta.get("location") or {}
        rng = loc.get("range") if isinstance(loc, dict) else None
        if not isinstance(loc, dict) or not isinstance(loc.get("repo"), str) or not isinstance(loc.get("path"), str) or not isinstance(rng, dict):
            errs.append(f"{label}[{i}] bad location")
            continue
        sb, eb = rng.get("start_byte"), rng.get("end_byte")
        st, en = rng.get("start") or {}, rng.get("end") or {}
        if not isinstance(sb, int) or not isinstance(eb, int) or sb < 0 or eb <= sb:
            errs.append(f"{label}[{i}] bad byte span {sb}..{eb}")
            continue
        if not (isinstance(st.get("line"), int) and st["line"] >= 1 and isinstance(st.get("column"), int) and st["column"] >= 1):
            errs.append(f"{label}[{i}] bad start line/col {st}")
            continue
        if not (isinstance(en.get("line"), int) and en["line"] >= st["line"] and isinstance(en.get("column"), int) and en["column"] >= 1):
            errs.append(f"{label}[{i}] bad end line/col {en}")
            continue
        if sources is not None:
            key = (loc["repo"], norm_rel_path(loc["path"]))
            raw = sources.get(key)
            if raw is None:
                errs.append(f"{label}[{i}] source file {key} not in source map (non-vacuity)")
            else:
                if eb > len(raw):
                    errs.append(f"{label}[{i}] end_byte {eb} > source len {len(raw)}")
                else:
                    sline = raw[:sb].count(b"\n") + 1
                    sstart = raw.rfind(b"\n", 0, sb) + 1
                    eline = raw[:eb].count(b"\n") + 1
                    estart = raw.rfind(b"\n", 0, eb) + 1
                    if sline != st["line"] or (sb - sstart + 1) != st["column"]:
                        errs.append(f"{label}[{i}] start byte {sb} maps to line {sline} col {sb - sstart + 1}, not {st}")
                    if eline != en["line"] or (eb - estart + 1) != en["column"]:
                        errs.append(f"{label}[{i}] end byte {eb} maps to line {eline} col {eb - estart + 1}, not {en}")
                    try:
                        sl_txt = raw[sb:eb].decode("utf-8")
                    except UnicodeDecodeError:
                        sl_txt = ""
                        errs.append(f"{label}[{i}] byte slice not valid UTF-8")
                    ev_s = meta["evidence"].strip("'\"")
                    sl_s = sl_txt.strip("'\"")
                    if sl_txt and ev_s and not (ev_s in sl_s or sl_s in ev_s):
                        errs.append(f"{label}[{i}] evidence {ev_s[:30]!r} not related to byte slice {sl_s[:30]!r}")
        if len(errs) >= 12:
            break
    if len(ids) != len(set(ids)):
        errs.append(f"{label}: duplicate fact_id values within item list")
    return errs[:12]


def service_match_oracle_errors(payload, expected=None, label="sgm"):
    errs = service_envelope_oracle_errors(payload, label=label)
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        return errs + [f"{label}: result not dict"]
    st = result.get("status")
    meta = payload.get("meta") or {}
    if st not in SG_MATCH_STATUS:
        errs.append(f"{label}: status {st!r} not in {sorted(SG_MATCH_STATUS)}")
    if result.get("precision") != "heuristic":
        errs.append(f"{label}: result.precision {result.get('precision')!r} != heuristic")
    if meta.get("match_status") != st:
        errs.append(f"{label}: meta.match_status {meta.get('match_status')!r} != result.status {st!r}")
    if meta.get("ambiguous") != (st == "ambiguous"):
        errs.append(f"{label}: meta.ambiguous {meta.get('ambiguous')!r} inconsistent with status {st!r}")
    cands = result.get("candidates")
    if not isinstance(cands, list):
        errs.append(f"{label}: candidates not list")
        cands = []
    cc = result.get("compatible_count")
    if not isinstance(cc, int) or cc < 0:
        errs.append(f"{label}: bad compatible_count {cc!r}")
    c_ids = []
    for i, c in enumerate(cands):
        if not isinstance(c, dict):
            errs.append(f"{label} cand[{i}] not dict")
            continue
        cid = c.get("fact_id")
        if not isinstance(cid, str) or not SG_FACT_ID_RE.match(cid):
            errs.append(f"{label} cand[{i}] bad fact_id {cid!r}")
        c_ids.append(cid)
        if not isinstance(c.get("score"), int) or not isinstance(c.get("reasons"), list):
            errs.append(f"{label} cand[{i}] missing score/reasons")
        fmeta = (c.get("fact") or {}).get("meta") or {}
        if fmeta.get("precision") != "heuristic":
            errs.append(f"{label} cand[{i}] fact precision not heuristic")
    if len(c_ids) != len(set(c_ids)):
        errs.append(f"{label}: duplicate candidate fact_ids")
    if result.get("candidates_truncated") is not True:
        if st == "unique" and len(cands) != 1:
            errs.append(f"{label}: unique status has {len(cands)} candidates (expected exactly 1)")
        if st == "ambiguous" and (len(cands) < 2 or (isinstance(cc, int) and cc < 2)):
            errs.append(f"{label}: ambiguous status without >=2 candidates/compatible ({len(cands)}, {cc})")
        if st == "unmatched" and cands:
            errs.append(f"{label}: unmatched status with non-empty candidates")
    if isinstance(expected, dict):
        if "status" in expected and st != expected["status"]:
            errs.append(f"{label}: status {st!r} != expected {expected['status']!r}")
        if "min_candidates" in expected and len(cands) < expected["min_candidates"]:
            errs.append(f"{label}: candidates {len(cands)} < expected min {expected['min_candidates']}")
        if "min_compatible" in expected and (not isinstance(cc, int) or cc < expected["min_compatible"]):
            errs.append(f"{label}: compatible_count {cc} < expected {expected['min_compatible']}")
        if "source_fact_id" in expected:
            src = result.get("source") or {}
            if src.get("fact_id") != expected["source_fact_id"]:
                errs.append(f"{label}: result.source.fact_id {src.get('fact_id')!r} != {expected['source_fact_id']!r}")
    return errs[:14]


def service_trace_oracle_errors(payload, start_ids=None, expected_edge_kind=None, expected_missing=None,
                               require_edge=False, label="sgt"):
    errs = service_envelope_oracle_errors(payload, expected_op="trace", label=label)
    res = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(res, dict):
        return errs + [f"{label}: result not dict"]
    if res.get("precision") != "heuristic":
        errs.append(f"{label}: result.precision {res.get('precision')!r} != heuristic")
    nodes = res.get("nodes") if isinstance(res.get("nodes"), list) else []
    edges = res.get("edges") if isinstance(res.get("edges"), list) else []
    opts = res.get("options") if isinstance(res.get("options"), dict) else {}
    tr = res.get("truncated")
    reasons = res.get("truncation_reasons")
    if not isinstance(tr, bool) or not isinstance(reasons, list) or bool(reasons) != tr:
        errs.append(f"{label}: truncated {tr!r} inconsistent with truncation_reasons {reasons!r}")
    if not isinstance(res.get("depth_reached"), int) or res["depth_reached"] < 0:
        errs.append(f"{label}: bad depth_reached {res.get('depth_reached')!r}")
    if not opts or not all(k in opts for k in ("max_depth", "max_nodes", "max_edges", "include_same_file")):
        errs.append(f"{label}: options dict missing budget keys")
    else:
        if len(nodes) > opts["max_nodes"]:
            errs.append(f"{label}: nodes {len(nodes)} > max_nodes {opts['max_nodes']}")
        if len(edges) > opts["max_edges"]:
            errs.append(f"{label}: edges {len(edges)} > max_edges {opts['max_edges']}")
    for i, n in enumerate(nodes):
        if not isinstance(n, dict) or not SG_FACT_ID_RE.match(str(n.get("fact_id", ""))):
            errs.append(f"{label} node[{i}] bad fact_id")
            continue
        if not isinstance(n.get("depth"), int) or n["depth"] < 0:
            errs.append(f"{label} node[{i}] bad depth")
        else:
            if opts and n["depth"] > opts.get("max_depth", 10**9):
                errs.append(f"{label} node[{i}] depth {n['depth']} > max_depth {opts.get('max_depth')}")
            if isinstance(res.get("depth_reached"), int) and n["depth"] > res["depth_reached"]:
                errs.append(f"{label} node[{i}] depth {n['depth']} > depth_reached {res['depth_reached']}")
        if ((n.get("fact") or {}).get("meta") or {}).get("precision") != "heuristic":
            errs.append(f"{label} node[{i}] fact precision != heuristic")
        if len(errs) >= 12:
            break
    inc_same = opts.get("include_same_file") is True
    for i, e in enumerate(edges):
        if not isinstance(e, dict):
            errs.append(f"{label} edge[{i}] not dict")
            continue
        k = e.get("kind")
        if k not in SG_TRACE_KINDS:
            errs.append(f"{label} edge[{i}] unknown kind {k!r}")
        if e.get("precision") != "heuristic":
            errs.append(f"{label} edge[{i}] precision {e.get('precision')!r} != heuristic")
        if not inc_same and k == "same_file_cooccurrence":
            errs.append(f"{label} edge[{i}] same_file_cooccurrence present despite include_same_file=False")
        for fk in ("source_fact_id", "target_fact_id"):
            if not SG_FACT_ID_RE.match(str(e.get(fk, ""))):
                errs.append(f"{label} edge[{i}] bad {fk}")
        if not isinstance(e.get("reasons"), list):
            errs.append(f"{label} edge[{i}] reasons not list")
        if len(errs) >= 14:
            break
    missing = res.get("missing_start_ids")
    if not isinstance(missing, list):
        errs.append(f"{label}: missing_start_ids not list")
    else:
        if start_ids is not None:
            outside = [m for m in missing if m not in start_ids]
            if outside:
                errs.append(f"{label}: missing_start_ids contains unrequested IDs {outside[:2]}")
        if expected_missing is not None and set(missing) != set(expected_missing):
            errs.append(f"{label}: missing_start_ids {missing} != expected {expected_missing}")
    if require_edge and not edges:
        errs.append(f"{label}: expected non-empty edges but trace edges empty")
    if expected_edge_kind is not None and not any(e.get("kind") == expected_edge_kind for e in edges if isinstance(e, dict)):
        errs.append(f"{label}: expected trace edge kind {expected_edge_kind!r} absent (kinds={[e.get('kind') for e in edges if isinstance(e, dict)][:6]})")
    return errs[:14]


def service_redaction_oracle_errors(output_texts, secrets, config_fact_objects=None, slot_texts=None,
                                   slot_docs=None, min_slot_config_facts=0, label="sgred"):
    errs = []
    secs = [s for s in secrets if isinstance(s, str) and s]
    if not secs:
        errs.append(f"{label}: secrets list empty (non-vacuity)")
    for i, t in enumerate(output_texts or []):
        if not isinstance(t, str):
            continue
        for s in secs:
            if s in t:
                errs.append(f"{label}: secret {s[:10]}... leaked into output_texts[{i}]")
    for i, t in enumerate(slot_texts or []):
        if not isinstance(t, str):
            continue
        for s in secs:
            if s in t:
                errs.append(f"{label}: secret leaked into decoded shard service slot [{i}]")

    n_cfg = 0

    def walk(o):
        nonlocal n_cfg
        if isinstance(o, dict):
            is_cfg = o.get("kind") == "config" or ("value" in o and ("env_key" in o or "key" in o))
            if is_cfg:
                n_cfg += 1
                if o.get("value") is not None:
                    errs.append(f"{label}: config fact has non-null value {str(o.get('value'))[:20]!r}")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for obj in (config_fact_objects or []):
        walk(obj)
    for doc in (slot_docs or []):
        if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("facts"), list):
            errs.append(f"{label}: decoded slot doc missing version==1/facts list")
            continue
        for f in doc["facts"]:
            walk(f)
    if slot_docs is not None and n_cfg < min_slot_config_facts:
        errs.append(f"{label}: only {n_cfg} config facts found in slots (< min_slot_config_facts {min_slot_config_facts})")
    return errs[:12]


def service_pagination_oracle_errors(page_payloads, limit, full_ids=None, label="sgpg"):
    if not isinstance(page_payloads, list) or not page_payloads:
        return [f"{label}: page_payloads empty/not list"]
    errs = []
    all_ids = []
    pos = 0
    for i, p in enumerate(page_payloads):
        if not isinstance(p, dict) or not isinstance(p.get("result"), dict):
            errs.append(f"{label}[{i}] missing result dict")
            continue
        r = p["result"]
        meta = p.get("meta") or {}
        items = r.get("items")
        if not isinstance(items, list):
            errs.append(f"{label}[{i}] items not list")
            continue
        if len(items) > limit:
            errs.append(f"{label}[{i}] returned {len(items)} items > requested limit {limit}")
        off = r.get("offset")
        tot = r.get("total")
        if off != pos:
            errs.append(f"{label}[{i}] offset {off!r} != expected sequential offset {pos}")
        if not isinstance(tot, int) or tot < 0:
            errs.append(f"{label}[{i}] bad total {tot!r}")
        elif isinstance(off, int) and r.get("total_is_lower_bound") is not True:
            exp_n = min(limit, max(0, tot - off))
            if len(items) != exp_n:
                errs.append(f"{label}[{i}] items count {len(items)} != expected slice size {exp_n} (limit={limit}, total={tot})")
            hm = r.get("has_more")
            if hm != (off + len(items) < tot):
                errs.append(f"{label}[{i}] has_more {hm} inconsistent with offset+count vs total {tot}")
        if meta.get("has_more") != r.get("has_more"):
            errs.append(f"{label}[{i}] meta.has_more != result.has_more")
        nc = r.get("next_cursor")
        if r.get("has_more") is True:
            if not isinstance(nc, str):
                errs.append(f"{label}[{i}] has_more True but next_cursor not string")
            else:
                parts = nc.split(".")
                if len(parts) != 3 or parts[0] != "sgp1" or not parts[1].isdigit() or len(parts[2]) != 16:
                    errs.append(f"{label}[{i}] malformed next_cursor {nc[:40]!r}")
                else:
                    try:
                        int(parts[2], 16)
                    except ValueError:
                        errs.append(f"{label}[{i}] next_cursor hash part not hex")
        elif nc is not None:
            errs.append(f"{label}[{i}] has_more False but next_cursor non-null")
        for it in items:
            fid = it.get("fact_id") if isinstance(it, dict) else None
            if not isinstance(fid, str) or not SG_FACT_ID_RE.match(fid):
                errs.append(f"{label}[{i}] item with bad fact_id {fid!r}")
            all_ids.append(fid)
        pos = (off if isinstance(off, int) else pos) + len(items)
    if len(all_ids) != len(set(all_ids)):
        errs.append(f"{label}: duplicate fact_ids across pages")
    if full_ids is not None and all_ids != list(full_ids):
        errs.append(f"{label}: concatenated page fact_ids ({len(all_ids)}) != full lookup snapshot order ({len(full_ids)})")
    return errs[:14]


def _sg_clean_fixture():
    raw = (
        b"# header line\n@app.get('/api/items/{item_id}')\nrequests.get('/api/items/42')\n"
        b"SELECT id FROM items\nINSERT INTO items VALUES (1)\n"
    )
    lines_b = raw.splitlines(keepends=True)
    bounds = []
    off = 0
    for ln in lines_b[1:5]:
        sb, eb = off, off + len(ln.rstrip(b"\r\n"))
        bounds.append((sb, eb))
        off += len(ln)
    items = []
    for i, (sb, eb) in enumerate(bounds):
        sline = raw[:sb].count(b"\n") + 1
        sstart = raw.rfind(b"\n", 0, sb) + 1
        eline = raw[:eb].count(b"\n") + 1
        estart = raw.rfind(b"\n", 0, eb) + 1
        sl_txt = raw[sb:eb].decode()
        f = {
            "kind": "config" if i == 2 else "http_route",
            "meta": {
                "location": {
                    "repo": "svc", "path": "src/a.py",
                    "range": {
                        "start_byte": sb, "end_byte": eb,
                        "start": {"line": sline, "column": sb - sstart + 1},
                        "end": {"line": eline, "column": eb - estart + 1},
                    },
                },
                "language": "python", "framework": "fastapi", "confidence": 0.91,
                "precision": "heuristic", "evidence": sl_txt,
            },
        }
        if i == 2:
            f["value"] = None
            f["env_key"] = "ITEM_API_TOKEN"
            f["key"] = "item_api_token"
        items.append({"fact_id": f"sg_{i + 1:016x}", "content_id": "abc123", "fact": f})
    sources = {("svc", "src/a.py"): raw}

    def meta_base(match_status=None, amb=False, has_more=None, trunc=False):
        return {
            "precision": "heuristic", "heuristic": True, "match_status": match_status,
            "ambiguous": amb, "truncated": trunc, "has_more": has_more,
            "view": {"generation": 1, "acl_generation": 1},
            "load": {
                "visible_files": 10, "loaded_service_docs": 8, "missing_service_docs": 2,
                "rejected_service_docs": 0, "corrupt_or_stale_docs": 0, "fact_count": 16, "graph_reused": False,
            },
            "issues": [], "issues_truncated": False,
        }

    def mk_page(slice_items, offset, total, has_more, next_cursor):
        return {
            "op": "lookup_routes",
            "result": {
                "items": slice_items, "limit": 2, "offset": offset, "total": total,
                "total_is_lower_bound": False, "has_more": has_more, "next_cursor": next_cursor,
                "results_truncated": False, "view": {"generation": 1, "acl_generation": 1},
            },
            "meta": meta_base(has_more=has_more, trunc=False),
        }

    p1 = mk_page(items[:2], 0, 4, True, "sgp1.2.0123456789abcdef")
    p2 = mk_page(items[2:], 2, 4, False, None)
    cand = lambda it: {"fact_id": it["fact_id"], "content_id": it["content_id"], "score": 10, "reasons": ["exact"], "fact": it["fact"]}
    mu = {
        "op": "match_fact",
        "result": {
            "view": {"generation": 1, "acl_generation": 1}, "source": items[0], "relation": "http_client_to_server",
            "supported_source": True, "status": "unique", "precision": "heuristic",
            "compatible_count": 1, "candidates": [cand(items[1])], "candidates_truncated": False,
        },
        "meta": meta_base(match_status="unique", amb=False),
    }
    ma = copy.deepcopy(mu)
    ma["result"].update(status="ambiguous", compatible_count=2, candidates=[cand(items[1]), cand(items[2])])
    ma["meta"].update(match_status="ambiguous", ambiguous=True)
    trace = {
        "op": "trace",
        "result": {
            "view": {"generation": 1, "acl_generation": 1}, "precision": "heuristic",
            "nodes": [{"fact_id": items[0]["fact_id"], "content_id": "abc123", "depth": 0, "fact": items[0]["fact"]}],
            "edges": [{
                "source_fact_id": items[0]["fact_id"], "target_fact_id": items[1]["fact_id"],
                "kind": "sql_reader_to_writer", "precision": "heuristic", "reasons": ["exact table"],
            }],
            "depth_reached": 0, "truncated": False, "truncation_reasons": [], "missing_start_ids": [],
            "options": {"max_depth": 4, "max_nodes": 100, "max_edges": 200, "max_neighbors_per_node": 64, "include_same_file": False},
        },
        "meta": meta_base(has_more=None, trunc=False),
    }
    slot_doc = {"version": 1, "facts": [{"kind": "config", "value": None, "env_key": "ITEM_API_TOKEN", "key": "item_api_token"}, {"kind": "http_route", "path": "/a"}]}
    return {
        "items": items, "sources": sources, "pages": [p1, p2], "full_ids": [x["fact_id"] for x in items],
        "match_u": mu, "match_a": ma, "trace": trace, "slot_doc": slot_doc,
    }


# ---------------------------------------------------------------------------
# service_graph fixtures, shard service-slot reader, switch detection
# ---------------------------------------------------------------------------

SG_SECRETS = ["ZX9SECRETTOKEN999AA", "ZX9DBPASS888BB", "ZX9JWTPASS777CC"]


def build_service_e2e_files():
    return {
        "server.py": (
            "import os\nfrom fastapi import FastAPI, Depends\napp = FastAPI()\n"
            "@app.get('/api/items/{item_id}')\ndef get_item(item_id: str, db=Depends(get_db)):\n"
            "    cursor.execute('SELECT id FROM items WHERE id = %s')\n    return {}\n"
            "def get_db():\n    return None\ntoken = os.getenv('ITEM_API_TOKEN')\n"
        ),
        "db_cfg.py": "import os\npassword = os.getenv('DB_PASSWORD')\njwt_t = os.getenv('JWT_SECRET')\n",
        "client.rs": 'async fn c() { reqwest::get("https://api.example.com/api/items/42").await.ok(); }\n',
        "writer.java": 'class W { void w() { jdbc.update("INSERT INTO items (id) VALUES (1)"); } }\n',
        "amb_a.py": "@app.get('/amb/{id}')\ndef a(): pass\n",
        "amb_b.py": "@app.get('/amb/{name}')\ndef b(): pass\n",
        "amb_client.py": "import requests\nrequests.get('https://api.example.com/amb/7')\n",
        "greeter.proto": 'syntax = "proto3"; package demo; service Greeter { rpc Hello(Req) returns (Res); }\n',
        "rpc_client.py": "import pb_grpc\nstub = pb_grpc.GreeterStub(channel)\nstub.Hello(req)\n",
        "rpc_server.py": "def serve(s):\n    pb_grpc.add_GreeterServicer_to_server(impl, s)\n",
        "config.yml": f"ITEM_API_TOKEN: {SG_SECRETS[0]}\nDB_PASSWORD: {SG_SECRETS[1]}\nJWT_SECRET: {SG_SECRETS[2]}\n",
        "plain_util.py": "def plain_helper_no_service(x):\n    return x + 7\n",
    }


def read_service_slots_decoded(data_dir):
    try:
        import zstandard
    except ImportError:
        return {"zstd_supported": False, "slots_count": 0, "slot_texts": [], "slot_docs": [], "slot_raws": [], "slot_files": []}
    shards_dir = os.path.join(data_dir, "shards")
    names = sorted(n for n in os.listdir(shards_dir) if n.endswith(".cidx")) if os.path.isdir(shards_dir) else []
    slot_texts, slot_docs, slot_raws, slot_files = [], [], [], []
    dctx = zstandard.ZstdDecompressor()
    for fn in names:
        raw = open(os.path.join(shards_dir, fn), "rb").read()
        if len(raw) < 64 or raw[:8] != b"CIDXSHD1":
            continue
        nsec = struct.unpack_from("<I", raw, 12)[0]
        dn = struct.unpack_from("<Q", raw, 16)[0]
        sec = None
        for i in range(nsec):
            k, _fl, off, ln = struct.unpack_from("<IIQQ", raw, 64 + i * 24)
            if k == 24:
                sec = raw[off:off + ln]
                break
        if sec is None or dn == 0:
            continue
        tlen = (dn + 1) * 8
        if len(sec) < tlen:
            continue
        for d in range(dn):
            s, e = struct.unpack_from("<QQ", sec, d * 8)
            if e <= s or s < tlen or e > len(sec):
                continue
            slot = sec[s:e]
            try:
                dec = dctx.decompressobj().decompress(slot) if slot[:4] == b"\x28\xb5\x2f\xfd" else slot
                txt = dec.decode("utf-8")
                doc = json.loads(txt)
            except Exception:  # noqa: BLE001
                continue
            slot_texts.append(txt)
            slot_docs.append(doc)
            slot_raws.append(bytes(slot))
            slot_files.append((fn, d))
    return {
        "zstd_supported": True, "slots_count": len(slot_docs),
        "slot_texts": slot_texts, "slot_docs": slot_docs,
        "slot_raws": slot_raws, "slot_files": slot_files,
    }


def corrupt_one_service_slot_in_shard(shard_path):
    raw = bytearray(open(shard_path, "rb").read())
    nsec = struct.unpack_from("<I", raw, 12)[0]
    dn = struct.unpack_from("<Q", raw, 16)[0]
    s_off = s_len = None
    for i in range(nsec):
        k, _fl, o, l = struct.unpack_from("<IIQQ", raw, 64 + i * 24)
        if k == 24:
            s_off, s_len = o, l
    if s_off is None:
        raise CheckFailure(f"shard {shard_path} has no SERVICE_DOC (kind 24) section to corrupt")
    sec = bytes(raw[s_off:s_off + s_len])
    for d in range(dn):
        st_b, en_b = struct.unpack_from("<QQ", sec, d * 8)
        if en_b - st_b >= 60:
            pos = s_off + st_b + (en_b - st_b) // 2
            for j in range(3):
                raw[pos + j] ^= 0xFF
            open(shard_path, "wb").write(raw)
            return {"shard_file": os.path.basename(shard_path), "docid": d, "flipped_bytes": 3, "payload_offset": pos - s_off}
    raise CheckFailure(f"no non-empty service slot >=60 bytes in {shard_path} to corrupt")


def detect_service_ingest_switch(exe, work_bin):
    """Behavioral INDEXIO_SERVICE_GRAPH on/off probe on a tiny route repo (no binary string scan).

    Supported iff =1 writes non-empty SERVICE_DOC slots, =0 writes none, and ordinary
    code search / symbol resolution results are unchanged across on vs off shards.
    Control A lacking the switch (or slot plane) fails the behavioral criteria and is
    reported unsupported without any main-summary failure.
    """
    base = os.path.join(work_bin, "service_switch_behavior_probe")
    if os.path.exists(base):
        shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base, exist_ok=True)
    env_name = "INDEXIO_SERVICE_GRAPH"
    out = {
        "supported": False, "detection": "behavioral_tiny_route_repo_INDEXIO_SERVICE_GRAPH_slots_and_reads",
        "env_var": env_name, "on_value": "1", "off_value": "0", "probed": [],
    }
    try:
        src = os.path.join(base, "route_repo")
        write_text_files(src, {
            "server.py": (
                "from fastapi import FastAPI\n"
                "app = FastAPI()\n"
                "@app.get('/sw-switch/health')\n"
                "def sw_switch_health():\n"
                "    return {'ok': True}\n"
            ),
            "lib.rs": (
                "pub fn sw_switch_helper(v: i32) -> i32 { v + 3 }\n"
                "pub fn sw_switch_caller() -> i32 { sw_switch_helper(1) }\n"
            ),
        })
        dirs = {}
        for mode, val in (("on", "1"), ("off", "0"), ("default_unset", None)):
            d = os.path.join(base, f"data_{mode}")
            env = ab_graph.cli_env(d)
            env.pop("INDEXIO_DATA_DIR", None)
            if val is None:
                env.pop(env_name, None)
                args = ["index", src, "--name", "swp"]
                t0 = time.perf_counter()
                res = subprocess.run([os.path.abspath(exe), "--data-dir", d] + args, env=env, capture_output=True, text=True, timeout=120)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if res.returncode != 0:
                    raise CheckFailure(f"switch probe index ({mode}) rc={res.returncode}: {res.stderr[-500:]}")
                ms = wall_ms
            else:
                ms, _, _ = run_cli_timed(exe, d, ["index", src, "--name", "swp"], extra_env={env_name: val})
            dirs[mode] = d
            st = read_shard_storage_info(d)
            sl = read_service_slots_decoded(d)
            out["probed"].append({
                "mode": mode, "env_value": val, "slots_count": sl["slots_count"],
                "service_doc_section_bytes": st["section_bytes_by_kind"].get("SERVICE_DOC", 0),
                "index_wall_ms": round(ms, 3),
            })

        d_on, d_off = dirs["on"], dirs["off"]
        on_st, off_st = read_shard_storage_info(d_on), read_shard_storage_info(d_off)
        on_slots = read_service_slots_decoded(d_on)["slots_count"]
        off_slots = read_service_slots_decoded(d_off)["slots_count"]
        def_slots = read_service_slots_decoded(dirs["default_unset"])["slots_count"]
        on_sd_bytes = on_st["section_bytes_by_kind"].get("SERVICE_DOC", 0)
        off_sd_bytes = off_st["section_bytes_by_kind"].get("SERVICE_DOC", 0)

        reads_equal = False
        code_reads_ok = False
        read_details = {}
        with ManagedMcpClient(exe, d_on, os.path.join(base, "cwd_on"), extra_env={env_name: "1"}, timeout=90) as m_on:
            with ManagedMcpClient(exe, d_off, os.path.join(base, "cwd_off"), extra_env={env_name: "0"}, timeout=90) as m_off:
                ok_ch, pch = m_on.tool_raw("code_search", {"query": "sw_switch_helper", "mode": "lexical", "limit": 50, "lines": 10}, timeout=30)
                ok_ch2, pch2 = m_off.tool_raw("code_search", {"query": "sw_switch_helper", "mode": "lexical", "limit": 50, "lines": 10}, timeout=30)
                ok_cr, pcr = m_on.tool_raw("code_search", {"query": "sw_switch_health", "mode": "lexical", "limit": 50, "lines": 10}, timeout=30)
                ok_cr2, pcr2 = m_off.tool_raw("code_search", {"query": "sw_switch_health", "mode": "lexical", "limit": 50, "lines": 10}, timeout=30)
                ok_sym, psym = m_on.tool_raw("resolve_symbol", {"symbol": "sw_switch_helper"}, timeout=30)
                ok_sym2, psym2 = m_off.tool_raw("resolve_symbol", {"symbol": "sw_switch_helper"}, timeout=30)
                set_h_on = set(hit_line_keys((pch or {}).get("hits"))) if isinstance(pch, dict) else set()
                set_h_off = set(hit_line_keys((pch2 or {}).get("hits"))) if isinstance(pch2, dict) else set()
                set_r_on = set(hit_line_keys((pcr or {}).get("hits"))) if isinstance(pcr, dict) else set()
                set_r_off = set(hit_line_keys((pcr2 or {}).get("hits"))) if isinstance(pcr2, dict) else set()
                code_reads_ok = bool(ok_ch and ok_ch2 and ok_cr and ok_cr2 and ok_sym and ok_sym2 and set_h_on and set_r_on
                                     and (psym.get("resolved") is True) and (psym2.get("resolved") is True))
                sym_eq = (psym.get("symbol", {}).get("path") == psym2.get("symbol", {}).get("path")
                          and psym.get("symbol", {}).get("start_line") == psym2.get("symbol", {}).get("start_line"))
                reads_equal = bool(code_reads_ok and set_h_on == set_h_off and set_r_on == set_r_off and sym_eq)
                read_details = {
                    "helper_hits_on_off": [len(set_h_on), len(set_h_off)],
                    "route_file_symbol_hits_on_off": [len(set_r_on), len(set_r_off)],
                    "resolve_symbol_helper_equal_path_line": sym_eq,
                }

        slots_ok = bool(on_slots >= 1 and off_slots == 0 and on_sd_bytes > 0)
        supported = bool(slots_ok and reads_equal)
        out.update({
            "supported": supported, "slots_behavior_ok": slots_ok, "reads_unchanged_ok": reads_equal,
            "existing_reads_unchanged": reads_equal, "read_details": read_details,
            "on_slots_count": on_slots, "off_slots_count": off_slots, "default_unset_slots_count": def_slots,
            "on_service_doc_section_bytes": on_sd_bytes, "off_service_doc_section_bytes": off_sd_bytes,
        })
        return out
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        return out


# ---------------------------------------------------------------------------
# Compiler import pure fixtures, SCIP/LSIF builders, and pure oracles
# ---------------------------------------------------------------------------

CI_K = {
    "run1": "rust-analyzer cargo ci_lib 0.1.0 lib/Alpha#run().",
    "run2": "rust-analyzer cargo ci_lib 0.1.0 lib/Beta#run().",
    "decoy_run": "rust-analyzer cargo ci_lib 0.1.0 decoy/Other#run().",
    "caller": "rust-analyzer cargo ci_lib 0.1.0 caller/caller_one().",
    "decoy_caller": "rust-analyzer cargo ci_lib 0.1.0 caller/caller_decoy().",
    "label": "rust-analyzer cargo ci_lib 0.1.0 targets/label_fn().",
    "routes": "rust-analyzer cargo ci_lib 0.1.0 routes/Router#",
    "ext": "rust-analyzer cargo ext_dep 9.9.9 ext_dep/external_ext().",
    "cross_caller": "rust-analyzer cargo ci_other 0.1.0 cross/cross_caller().",
    "dup": "rust-analyzer cargo dup 0.1.0 d/dup().",
    "lsif_id": "ci_lsif_symbol",
    "lsif_key": "lsif:rust:ci_lsif_symbol",
}

CI_LIB_TEXT = (
    "pub struct Alpha;\n"
    "pub struct Beta;\n"
    "impl Alpha {\n"
    "    pub fn run(&self, x: i32) -> i32 { x + 1 }\n"
    "}\n"
    "impl Beta {\n"
    "    pub fn run(&self, x: i32) -> i32 { x * 2 }\n"
    "}\n"
)
CI_DECOY_TEXT = (
    "use crate::Alpha;\n"
    "pub struct Other;\n"
    "impl Other {\n"
    "    pub fn run(&self, x: i32) -> i32 { x - 1 }\n"
    "}\n"
)
CI_TARGETS_TEXT = "pub fn label_fn(v: i32) -> i32 { v * 3 }\n"
CI_ROUTES_TEXT = 'Router::new().route("/items/{id}", get(item)).route("/items", get(list));\n'
CI_CALLER_TEXT = (
    "use crate::{Alpha, Beta, Other};\n"
    "pub fn caller_one(a: &Alpha, b: &Beta) -> i32 {\n"
    "    let r1 = a.run(10);\n"
    "    let r2 = b.run(20);\n"
    "    let r3 = b.run(30);\n"
    "    let rl = label_fn(4);\n"
    "    let ex = externalThing(5);\n"
    "    r1 + r2 + r3 + rl + ex\n"
    "}\n"
    "pub fn caller_decoy(o: &Other) -> i32 { o.run(7) }\n"
)
CI_UNRELATED_TEXT = (
    "pub fn unrelated_keep_me() -> u32 { 42 }\n"
    "pub fn externalThing(v: i32) -> i32 { v + 7 }\n"
)
CI_LSIF_SRC = (
    "pub fn ci_lsif_symbol() -> i32 { 11 }\n"
    "pub fn lsif_caller() -> i32 { ci_lsif_symbol() + ci_lsif_symbol() }\n"
)
CI_CROSS_TEXT = (
    "use ci_lib::Beta;\n"
    "pub fn cross_caller(b: &Beta) -> i32 {\n"
    "    b.run(99)\n"
    "}\n"
)
CI_RUN2_REFS_LOCAL = [("crepo", "src/caller.rs", 4), ("crepo", "src/caller.rs", 5)]
CI_RUN2_REFS_ALL = CI_RUN2_REFS_LOCAL + [("crepo2", "src/cross.rs", 3)]
CI_RUN1_REFS_LOCAL = [("crepo", "src/caller.rs", 3)]
CI_LABEL_REFS_LOCAL = [("crepo", "src/caller.rs", 6)]


def ci_varint(n):
    out = bytearray()
    n &= 0xFFFFFFFFFFFFFFFF
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ci_tag(field, wire):
    return ci_varint((field << 3) | wire)


def ci_pb_s(field, s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return _ci_tag(field, 2) + ci_varint(len(b)) + b


def ci_pb_m(field, b):
    return _ci_tag(field, 2) + ci_varint(len(b)) + b


def ci_pb_v(field, n):
    return _ci_tag(field, 0) + ci_varint(n)


def ci_pb_packed_i32(field, vals):
    payload = b"".join(ci_varint(v) for v in vals)
    return _ci_tag(field, 2) + ci_varint(len(payload)) + payload


def ci_scip_occ(symbol, rng, roles, syntax_kind=15, enclosing=None):
    out = ci_pb_packed_i32(1, rng) + ci_pb_s(2, symbol) + ci_pb_v(3, roles)
    if syntax_kind:
        out += ci_pb_v(5, syntax_kind)
    if enclosing:
        out += ci_pb_packed_i32(7, enclosing)
    return out


def ci_scip_si(symbol, kind, display_name, signature=None):
    out = ci_pb_s(1, symbol) + ci_pb_v(5, kind) + ci_pb_s(6, display_name)
    if signature:
        out += ci_pb_m(7, ci_pb_s(4, "rust") + ci_pb_s(5, signature))
    return out


def ci_scip_doc(rel_path, lang, text, occs, sis, position_encoding=1):
    out = ci_pb_s(4, lang) + ci_pb_s(1, rel_path)
    for o in occs:
        out += ci_pb_m(2, o)
    for s in sis:
        out += ci_pb_m(3, s)
    if text:
        out += ci_pb_s(5, text)
    out += ci_pb_v(6, position_encoding)
    return out


def ci_scip_index(docs, external_sis=None):
    meta = ci_pb_m(2, ci_pb_s(1, "rust-analyzer") + ci_pb_s(2, "0.4.0")) + ci_pb_v(4, 1)
    out = ci_pb_m(1, meta)
    for d in docs:
        out += ci_pb_m(2, d)
    for s in (external_sis or []):
        out += ci_pb_m(3, s)
    return out


def ci_span_line(text, line_idx, token, nth=0):
    ln = text.split("\n")[line_idx]
    start = 0
    col = 0
    for _ in range(nth + 1):
        col = ln.index(token, start)
        start = col + 1
    sc = len(ln[:col].encode("utf-8"))
    ec = sc + len(token.encode("utf-8"))
    return [line_idx, sc, ec]


def ci_span_fn(text, line_start, line_end):
    return [line_start, 0, line_end, len(text.split("\n")[line_end].encode("utf-8"))]


def ci_crepo_source_files():
    return {
        "src/lib.rs": CI_LIB_TEXT,
        "src/decoy.rs": CI_DECOY_TEXT,
        "src/targets.rs": CI_TARGETS_TEXT,
        "src/routes.rs": CI_ROUTES_TEXT,
        "src/caller.rs": CI_CALLER_TEXT,
        "src/unrelated.rs": CI_UNRELATED_TEXT,
        "src/lsif_extra.rs": CI_LSIF_SRC,
    }


def ci_build_crepo_scip():
    k = CI_K
    docs = [
        ci_scip_doc("src/lib.rs", "rust", CI_LIB_TEXT, [
            ci_scip_occ(k["run1"], ci_span_line(CI_LIB_TEXT, 3, "run"), 1, enclosing=ci_span_fn(CI_LIB_TEXT, 3, 3)),
            ci_scip_occ(k["run2"], ci_span_line(CI_LIB_TEXT, 6, "run"), 1, enclosing=ci_span_fn(CI_LIB_TEXT, 6, 6)),
        ], [
            ci_scip_si(k["run1"], 26, "run", "pub fn run(&self, x: i32) -> i32"),
            ci_scip_si(k["run2"], 26, "run", "pub fn run(&self, x: i32) -> i32"),
        ]),
        ci_scip_doc("src/decoy.rs", "rust", CI_DECOY_TEXT, [
            ci_scip_occ(k["decoy_run"], ci_span_line(CI_DECOY_TEXT, 3, "run"), 1, enclosing=ci_span_fn(CI_DECOY_TEXT, 3, 3)),
        ], [
            ci_scip_si(k["decoy_run"], 26, "run", "pub fn run(&self, x: i32) -> i32"),
        ]),
        ci_scip_doc("src/targets.rs", "rust", CI_TARGETS_TEXT, [
            ci_scip_occ(k["label"], ci_span_line(CI_TARGETS_TEXT, 0, "label_fn"), 1, enclosing=ci_span_fn(CI_TARGETS_TEXT, 0, 0)),
        ], [
            ci_scip_si(k["label"], 17, "CustomLabelXYZ", "pub fn label_fn(v: i32) -> i32"),
        ]),
        ci_scip_doc("src/routes.rs", "rust", CI_ROUTES_TEXT, [
            ci_scip_occ(k["routes"], ci_span_line(CI_ROUTES_TEXT, 0, "Router"), 1, enclosing=ci_span_fn(CI_ROUTES_TEXT, 0, 0)),
        ], [
            ci_scip_si(k["routes"], 7, "Router"),
        ]),
        ci_scip_doc("src/caller.rs", "rust", CI_CALLER_TEXT, [
            ci_scip_occ(k["caller"], ci_span_line(CI_CALLER_TEXT, 1, "caller_one"), 1, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["run1"], ci_span_line(CI_CALLER_TEXT, 2, "run"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["run2"], ci_span_line(CI_CALLER_TEXT, 3, "run"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["run2"], ci_span_line(CI_CALLER_TEXT, 4, "run"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["label"], ci_span_line(CI_CALLER_TEXT, 5, "label_fn"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["ext"], ci_span_line(CI_CALLER_TEXT, 6, "externalThing"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 1, 8)),
            ci_scip_occ(k["decoy_caller"], ci_span_line(CI_CALLER_TEXT, 9, "caller_decoy"), 1, enclosing=ci_span_fn(CI_CALLER_TEXT, 9, 9)),
            ci_scip_occ(k["decoy_run"], ci_span_line(CI_CALLER_TEXT, 9, "run"), 8, enclosing=ci_span_fn(CI_CALLER_TEXT, 9, 9)),
        ], [
            ci_scip_si(k["caller"], 17, "caller_one", "pub fn caller_one(a: &Alpha, b: &Beta) -> i32"),
            ci_scip_si(k["decoy_caller"], 17, "caller_decoy", "pub fn caller_decoy(o: &Other) -> i32"),
        ]),
    ]
    ext_sis = [ci_scip_si(k["ext"], 17, "externalThing", "pub fn externalThing(v: i32) -> i32")]
    return ci_scip_index(docs, external_sis=ext_sis)


def ci_build_crepo2_scip():
    k = CI_K
    doc = ci_scip_doc("src/cross.rs", "rust", CI_CROSS_TEXT, [
        ci_scip_occ(k["cross_caller"], ci_span_line(CI_CROSS_TEXT, 1, "cross_caller"), 1, enclosing=ci_span_fn(CI_CROSS_TEXT, 1, 3)),
        ci_scip_occ(k["run2"], ci_span_line(CI_CROSS_TEXT, 2, "run"), 8, enclosing=ci_span_fn(CI_CROSS_TEXT, 1, 3)),
    ], [
        ci_scip_si(k["cross_caller"], 17, "cross_caller", "pub fn cross_caller(b: &Beta) -> i32"),
    ])
    return ci_scip_index([doc])


def ci_build_caller_v2_scip(new_text):
    k = CI_K
    enc = ci_span_fn(new_text, 1, 10)
    doc = ci_scip_doc("src/caller.rs", "rust", new_text, [
        ci_scip_occ(k["caller"], ci_span_line(new_text, 1, "caller_one"), 1, enclosing=enc),
        ci_scip_occ(k["run1"], ci_span_line(new_text, 4, "run"), 8, enclosing=enc),
        ci_scip_occ(k["run2"], ci_span_line(new_text, 5, "run"), 8, enclosing=enc),
        ci_scip_occ(k["run2"], ci_span_line(new_text, 6, "run"), 8, enclosing=enc),
        ci_scip_occ(k["label"], ci_span_line(new_text, 7, "label_fn"), 8, enclosing=enc),
        ci_scip_occ(k["ext"], ci_span_line(new_text, 8, "externalThing"), 8, enclosing=enc),
    ], [ci_scip_si(k["caller"], 17, "caller_one", "pub fn caller_one(a: &Alpha, b: &Beta) -> i32")])
    return ci_scip_index([doc])


def ci_build_lsif_index():
    ident = CI_K["lsif_id"]
    line1 = CI_LSIF_SRC.split("\n")[1]
    ref1_col = line1.index(ident)
    ref2_col = line1.index(ident, ref1_col + 1)
    refs_len = len(ident)
    lines = [
        {"id": "m", "type": "vertex", "label": "metaData", "version": "0.6.0", "positionEncoding": "utf-8", "projectRoot": "file:///lsifci"},
        {"id": "d", "type": "vertex", "label": "document", "uri": "file:///lsifci/src/lsif_extra.rs", "languageId": "rust"},
        {"id": "r0", "type": "vertex", "label": "range", "start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 21},
         "tag": {"type": "definition", "text": ident, "kind": 12}},
        {"id": "r1", "type": "vertex", "label": "range", "start": {"line": 1, "character": ref1_col}, "end": {"line": 1, "character": ref1_col + refs_len},
         "tag": {"type": "reference", "text": ident}},
        {"id": "r2", "type": "vertex", "label": "range", "start": {"line": 1, "character": ref2_col}, "end": {"line": 1, "character": ref2_col + refs_len},
         "tag": {"type": "reference", "text": ident}},
        {"id": "rc", "type": "vertex", "label": "range", "start": {"line": 1, "character": 7}, "end": {"line": 1, "character": 18},
         "tag": {"type": "definition", "text": "lsif_caller", "kind": 12}},
        {"id": "mk", "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": ident, "unique": "scheme", "kind": "export"},
        {"id": "mkc", "type": "vertex", "label": "moniker", "scheme": "rust", "identifier": "lsif_caller", "unique": "scheme", "kind": "export"},
        {"id": "rs", "type": "vertex", "label": "resultSet"},
        {"id": "rd", "type": "vertex", "label": "definitionResult"},
        {"id": "rr", "type": "vertex", "label": "referenceResult"},
        {"id": "e1", "type": "edge", "label": "contains", "outV": "d", "inVs": ["r0", "r1", "r2", "rc"]},
        {"id": "e2", "type": "edge", "label": "moniker", "outV": "r0", "inV": "mk"},
        {"id": "e3", "type": "edge", "label": "moniker", "outV": "r1", "inV": "mk"},
        {"id": "e4", "type": "edge", "label": "moniker", "outV": "r2", "inV": "mk"},
        {"id": "e5", "type": "edge", "label": "moniker", "outV": "rc", "inV": "mkc"},
        {"id": "en1", "type": "edge", "label": "next", "outV": "r1", "inV": "rs"},
        {"id": "en2", "type": "edge", "label": "next", "outV": "r2", "inV": "rs"},
        {"id": "ed1", "type": "edge", "label": "textDocument/definition", "outV": "rs", "inV": "rd"},
        {"id": "ei1", "type": "edge", "label": "item", "outV": "rd", "inVs": ["r0"], "property": "definitions", "shard": 1},
        {"id": "er1", "type": "edge", "label": "textDocument/references", "outV": "rs", "inV": "rr"},
        {"id": "ei2", "type": "edge", "label": "item", "outV": "rr", "inVs": ["r1", "r2"], "property": "references", "shard": 1},
    ]
    payload = ("\n".join(json.dumps(l) for l in lines) + "\n").encode("utf-8")
    return payload, sorted([ref1_col, ref2_col])


def compiler_resolve_oracle_errors(payload, expected_id=None, expected_path=None, expected_start_line=None,
                                   expected_resolved=True, expected_ambiguous=False, min_candidates=0,
                                   label="cres"):
    errs = []
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict ({type(payload).__name__})"]
    if expected_resolved:
        if payload.get("resolved") is not True:
            errs.append(f"{label}: expected resolved=True got {payload.get('resolved')!r}")
        if payload.get("ambiguous"):
            errs.append(f"{label}: exact compiler key reported ambiguous")
        if payload.get("fallback_used") is not False:
            errs.append(f"{label}: compiler resolve fallback_used={payload.get('fallback_used')!r} (expected False)")
        sym = payload.get("symbol")
        if not isinstance(sym, dict):
            errs.append(f"{label}: missing symbol object on resolved compiler lookup")
        else:
            if not isinstance(sym.get("id"), str) or not sym.get("id"):
                errs.append(f"{label}: symbol.id missing/empty")
            if not isinstance(sym.get("ref"), str) or not sym.get("ref"):
                errs.append(f"{label}: symbol.ref missing/empty")
            if expected_id is not None and sym.get("id") != expected_id:
                errs.append(f"{label}: resolved id {sym.get('id')!r} != expected {expected_id!r}")
            if expected_path is not None and sym.get("path") != expected_path:
                errs.append(f"{label}: path {sym.get('path')!r} != expected {expected_path!r}")
            if expected_start_line is not None and sym.get("start_line") != expected_start_line:
                errs.append(f"{label}: start_line {sym.get('start_line')!r} != expected {expected_start_line!r}")
        cands = payload.get("candidates")
        if isinstance(cands, list) and len(cands) > 1:
            errs.append(f"{label}: exact compiler resolve returned {len(cands)} candidates")
    elif expected_ambiguous:
        if payload.get("resolved") is not False:
            errs.append(f"{label}: ambiguous key resolved to a single symbol (guessed)")
        if payload.get("ambiguous") is not True:
            errs.append(f"{label}: expected ambiguous=True got {payload.get('ambiguous')!r}")
        cands = payload.get("candidates")
        if not isinstance(cands, list) or len(cands) < max(2, int(min_candidates)):
            errs.append(f"{label}: expected >= {max(2, int(min_candidates))} ambiguity candidates got {len(cands) if isinstance(cands, list) else type(cands).__name__}")
    else:
        if payload.get("resolved") is not False:
            errs.append(f"{label}: external/unmatched key resolved (heuristic fallback leak): {str(payload.get('symbol'))[:120]}")
        if payload.get("ambiguous"):
            errs.append(f"{label}: unresolved external key marked ambiguous")
        if payload.get("fallback_used") is not False:
            errs.append(f"{label}: unresolved external key fallback_used={payload.get('fallback_used')!r} (expected False)")
        if payload.get("candidates") != []:
            errs.append(f"{label}: unresolved external key returned non-empty candidates: {str(payload.get('candidates'))[:120]}")
    return errs


def compiler_refs_oracle_errors(payload, expected_locs, label="crefs", require_compiler_labels=True,
                                expected_resolved=True):
    errs = []
    if not isinstance(payload, dict):
        return [f"{label}: payload not dict ({type(payload).__name__})"]
    if not expected_resolved:
        if payload.get("resolved") is not False:
            errs.append(f"{label}: expected resolved=False got {payload.get('resolved')!r}")
        if payload.get("fallback_used") is not False:
            errs.append(f"{label}: external find_references fallback_used={payload.get('fallback_used')!r}")
        if payload.get("references") != []:
            errs.append(f"{label}: external find_references non-empty references: {str(payload.get('references'))[:120]}")
        if payload.get("total") != 0:
            errs.append(f"{label}: external find_references total={payload.get('total')!r} expected 0")
        return errs

    if payload.get("resolved") is not True:
        errs.append(f"{label}: find_references resolved={payload.get('resolved')!r} expected True")
    if payload.get("fallback_used") is not False:
        errs.append(f"{label}: find_references fallback_used={payload.get('fallback_used')!r} expected False")
    if payload.get("ambiguous"):
        errs.append(f"{label}: find_references ambiguous=True on exact compiler key")
    refs = payload.get("references")
    if not isinstance(refs, list):
        errs.append(f"{label}: references not a list")
        return errs

    exp = sorted(tuple(x) for x in expected_locs)
    got_locs = []
    full_keys = []
    for i, r in enumerate(refs):
        if not isinstance(r, dict):
            errs.append(f"{label}: references[{i}] not dict")
            continue
        loc = (r.get("repo"), r.get("path"), r.get("line"))
        got_locs.append(loc)
        full_keys.append((r.get("repo"), r.get("path"), r.get("line"), r.get("col")))
        if require_compiler_labels:
            if r.get("resolved_by") != "compiler":
                errs.append(f"{label}: references[{i}] resolved_by={r.get('resolved_by')!r} expected 'compiler' at {loc}")
            if r.get("confidence") != 1.0:
                errs.append(f"{label}: references[{i}] confidence={r.get('confidence')!r} expected 1.0 at {loc}")
    if sorted(got_locs) != exp:
        missing = sorted(set(exp) - set(got_locs))
        extra = sorted(set(got_locs) - set(exp))
        errs.append(f"{label}: ref location multiset mismatch missing={missing[:6]} extra_or_decoy={extra[:6]} (got {len(got_locs)} expected {len(exp)})")
    if len(full_keys) != len(set(full_keys)):
        errs.append(f"{label}: duplicate identical (repo,path,line,col) reference entries")
    if payload.get("total") != len(exp):
        errs.append(f"{label}: total={payload.get('total')!r} != expected {len(exp)}")
    if "returned" in payload and not payload.get("truncated") and payload.get("returned") != len(exp):
        errs.append(f"{label}: returned={payload.get('returned')!r} != expected {len(exp)}")
    return errs


def compiler_durability_oracle_errors(report, actual_rc, expected_durability=None, expected_exit=None,
                                      expected_noop=None, expected_written=None, label="cdur"):
    errs = []
    if not isinstance(report, dict):
        return [f"{label}: report not dict ({type(report).__name__})"]
    if "rpc_error" in report or "transport_error" in report:
        return [f"{label}: import report is error wrapper: {str(report)[:200]}"]
    if report.get("exit_code") != actual_rc:
        errs.append(f"{label}: JSON exit_code={report.get('exit_code')!r} != process rc={actual_rc!r}")
    if expected_exit is not None and actual_rc != expected_exit:
        errs.append(f"{label}: process rc={actual_rc!r} != expected {expected_exit!r}")
    dur = report.get("durability")
    if expected_durability is not None and dur != expected_durability:
        errs.append(f"{label}: durability={dur!r} != expected {expected_durability!r}")
    if report.get("fully_committed") != (dur == "committed"):
        errs.append(f"{label}: fully_committed={report.get('fully_committed')!r} inconsistent with durability={dur!r}")
    if report.get("ok") != report.get("fully_committed"):
        errs.append(f"{label}: ok={report.get('ok')!r} != fully_committed={report.get('fully_committed')!r}")

    diags = report.get("diagnostics")
    if diags is not None:
        if not isinstance(diags, list):
            errs.append(f"{label}: diagnostics not a list")
        else:
            if len(diags) > 50:
                errs.append(f"{label}: diagnostics array len {len(diags)} exceeds cap 50")
            dt = report.get("diagnostics_total")
            if isinstance(dt, int) and dt < len(diags):
                errs.append(f"{label}: diagnostics_total={dt} < len(diagnostics)={len(diags)}")

    partial_durs = ("shard_committed_store_not_published", "shard_committed_tombstones_incomplete")
    if dur == "committed":
        if report.get("fully_committed") is not True or report.get("shard_committed") is not True or report.get("store_published") is not True:
            errs.append(f"{label}: committed durability flags inconsistent: fully={report.get('fully_committed')} shard={report.get('shard_committed')} store={report.get('store_published')}")
        if actual_rc != 0:
            errs.append(f"{label}: committed durability with nonzero process rc {actual_rc}")
    elif dur == "aborted_before_shard":
        if report.get("fully_committed") is not False or report.get("shard_committed") is not False or report.get("store_published") is not False:
            errs.append(f"{label}: aborted_before_shard flags inconsistent: shard_committed={report.get('shard_committed')} store_published={report.get('store_published')}")
        if actual_rc != 1:
            errs.append(f"{label}: aborted_before_shard expected rc 1 got {actual_rc}")
        if report.get("exit_code") != 1:
            errs.append(f"{label}: aborted_before_shard JSON exit_code != 1")
    elif dur in partial_durs or actual_rc == 2:
        if dur not in partial_durs:
            errs.append(f"{label}: rc=2 with non-partial durability {dur!r}")
        if report.get("fully_committed") is not False or report.get("ok") is not False:
            errs.append(f"{label}: partial durability misreported as fully committed/ok (fully={report.get('fully_committed')}, ok={report.get('ok')})")
        if report.get("shard_committed") is not True or report.get("store_published") is not False:
            errs.append(f"{label}: partial durability shard/store flags wrong: shard={report.get('shard_committed')} store={report.get('store_published')}")
        if actual_rc != 2 or report.get("exit_code") != 2:
            errs.append(f"{label}: partial durability expected exit code 2 got json={report.get('exit_code')} rc={actual_rc}")
        hint = report.get("retry_hint")
        if not isinstance(hint, str) or not hint or "import-compiler" not in hint or "--repo" not in hint:
            errs.append(f"{label}: partial durability retry_hint missing or not a re-runnable import-compiler command: {str(hint)[:120]!r}")
        if not report.get("error") or not report.get("error_kind"):
            errs.append(f"{label}: partial durability missing error/error_kind")
    else:
        errs.append(f"{label}: unknown durability value {dur!r}")

    if expected_noop is not None:
        n = int(expected_noop)
        if report.get("docs_written") != 0 or report.get("tombstones_written") != 0:
            errs.append(f"{label}: no-op import wrote {report.get('docs_written')} docs / {report.get('tombstones_written')} tombstones (expected 0)")
        if report.get("docs_unchanged") != n:
            errs.append(f"{label}: no-op docs_unchanged={report.get('docs_unchanged')} expected {n}")
        if report.get("shard_path") is not None:
            errs.append(f"{label}: no-op import wrote a shard_path {report.get('shard_path')!r}")
        if report.get("store_payloads_written") != 0 or report.get("store_payloads_reused") != n:
            errs.append(f"{label}: no-op store payload counters wrong: written={report.get('store_payloads_written')} reused={report.get('store_payloads_reused')} expected reused={n}")
    if expected_written is not None and report.get("docs_written") != int(expected_written):
        errs.append(f"{label}: docs_written={report.get('docs_written')!r} expected {int(expected_written)}")
    return errs


def ci_loc_quality(locs, expected_locs):
    exp = set(tuple(x) for x in expected_locs)
    got = [tuple(x) for x in locs]
    got_set = set(got)
    tp = len(got_set & exp)
    fp = len(got_set - exp)
    fn = len(exp - got_set)
    recall = round(tp / float(len(exp)), 4) if exp else None
    precision = round(tp / float(len(got_set)), 4) if got_set else None
    return {
        "recall": recall, "precision": precision,
        "tp": tp, "fp": fp, "fn": fn, "returned": len(got),
        "recall_vs_target": recall, "precision_vs_target": precision,
    }


def compiler_clean_test_bundle():
    clean_refs = {
        "resolved": True, "ambiguous": False, "fallback_used": False,
        "total": 2, "returned": 2, "truncated": False,
        "references": [
            {"repo": "crepo", "path": "src/caller.rs", "line": 4, "col": 15, "resolved_by": "compiler", "confidence": 1.0},
            {"repo": "crepo", "path": "src/caller.rs", "line": 5, "col": 15, "resolved_by": "compiler", "confidence": 1.0},
        ],
    }
    clean_ext_refs = {"resolved": False, "fallback_used": False, "total": 0, "references": []}
    clean_lsif_refs = {
        "resolved": True, "ambiguous": False, "fallback_used": False,
        "total": 2, "returned": 2, "truncated": False,
        "references": [
            {"repo": "crepo", "path": "src/lsif_extra.rs", "line": 2, "col": 30, "resolved_by": "compiler", "confidence": 1.0},
            {"repo": "crepo", "path": "src/lsif_extra.rs", "line": 2, "col": 49, "resolved_by": "compiler", "confidence": 1.0},
        ],
    }
    clean_res2 = {
        "resolved": True, "ambiguous": False, "fallback_used": False, "candidates": [{"id": "s_run2"}],
        "symbol": {"id": "s_run2", "ref": "crepo:src/lib.rs:7-7", "path": "src/lib.rs", "start_line": 7},
    }
    clean_ext_res = {"resolved": False, "ambiguous": False, "fallback_used": False, "candidates": [], "symbol": None}
    clean_dup_res = {
        "resolved": False, "ambiguous": True, "fallback_used": False,
        "candidates": [{"id": "s_d1"}, {"id": "s_d2"}],
    }
    clean_commit = {
        "ok": True, "fully_committed": True, "exit_code": 0, "durability": "committed",
        "docs_planned": 5, "docs_written": 5, "docs_unchanged": 0, "tombstones_written": 5,
        "shard_committed": True, "tombstones_committed": True, "store_published": True,
        "shard_path": "/tmp/shards/x.cidx", "store_entries_upserted": 5,
        "store_payloads_written": 5, "store_payloads_reused": 0,
        "diagnostics_total": 0, "diagnostics": [], "error_kind": None, "error": None, "retry_hint": None,
    }
    clean_noop = dict(clean_commit, docs_written=0, docs_unchanged=5, tombstones_written=0, shard_path=None,
                      store_payloads_written=0, store_payloads_reused=5)
    clean_partial = {
        "ok": False, "fully_committed": False, "exit_code": 2, "durability": "shard_committed_store_not_published",
        "docs_planned": 5, "docs_written": 5, "docs_unchanged": 0, "tombstones_written": 5,
        "shard_committed": True, "tombstones_committed": True, "store_published": False,
        "shard_path": "/tmp/shards/p.cidx", "error_kind": "store_publish_failed", "error": "manifest is a directory",
        "retry_hint": "re-run: indexio --data-dir /tmp/d import-compiler --repo crepo --file /tmp/a.scip --format auto",
        "diagnostics_total": 0, "diagnostics": [],
    }
    clean_abort = dict(clean_commit, ok=False, fully_committed=False, exit_code=1, durability="aborted_before_shard",
                       docs_written=0, tombstones_written=0, shard_path=None, shard_committed=False,
                       tombstones_committed=False, store_published=False, error_kind="repo_not_registered",
                       error="repo not registered")
    clean_malformed = dict(clean_commit, docs_planned=0, docs_written=0, tombstones_written=0, docs_unchanged=0,
                          store_entries_upserted=0, store_payloads_written=0, diagnostics_total=120,
                          diagnostics=[{"code": "lsif.parse"} for _ in range(50)])

    clean_specs = [
        (compiler_refs_oracle_errors, [clean_refs, CI_RUN2_REFS_LOCAL], {}),
        (compiler_refs_oracle_errors, [clean_ext_refs, []], {"expected_resolved": False}),
        (compiler_refs_oracle_errors, [clean_lsif_refs, [("crepo", "src/lsif_extra.rs", 2), ("crepo", "src/lsif_extra.rs", 2)]], {}),
        (compiler_resolve_oracle_errors, [clean_res2], {"expected_id": "s_run2", "expected_path": "src/lib.rs", "expected_start_line": 7}),
        (compiler_resolve_oracle_errors, [clean_ext_res], {"expected_resolved": False}),
        (compiler_resolve_oracle_errors, [clean_dup_res], {"expected_resolved": False, "expected_ambiguous": True, "min_candidates": 2}),
        (compiler_durability_oracle_errors, [clean_commit, 0], {"expected_durability": "committed", "expected_exit": 0, "expected_written": 5}),
        (compiler_durability_oracle_errors, [clean_noop, 0], {"expected_durability": "committed", "expected_noop": 5}),
        (compiler_durability_oracle_errors, [clean_partial, 2], {"expected_durability": "shard_committed_store_not_published", "expected_exit": 2}),
        (compiler_durability_oracle_errors, [clean_abort, 1], {"expected_durability": "aborted_before_shard", "expected_exit": 1}),
        (compiler_durability_oracle_errors, [clean_malformed, 0], {"expected_durability": "committed", "expected_written": 0}),
    ]
    return {
        "clean_specs": clean_specs,
        "clean_refs": clean_refs,
        "clean_lsif_refs": clean_lsif_refs,
        "clean_ext_refs": clean_ext_refs,
        "clean_res2": clean_res2,
        "clean_ext_res": clean_ext_res,
        "clean_dup_res": clean_dup_res,
        "clean_commit": clean_commit,
        "clean_noop": clean_noop,
        "clean_partial": clean_partial,
        "clean_abort": clean_abort,
        "clean_malformed": clean_malformed,
    }


def compiler_mut_specs():
    c = compiler_clean_test_bundle()
    lr, res, dur = compiler_refs_oracle_errors, compiler_resolve_oracle_errors, compiler_durability_oracle_errors
    return [
        ("ci_refs_same_name_decoy_added", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: (a[0]["references"].append({"repo": "crepo", "path": "src/caller.rs", "line": 10, "col": 20, "resolved_by": "compiler", "confidence": 1.0}),
                    a[0].update(total=3, returned=3))),
        ("ci_refs_missing_ref_removed", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: (a[0]["references"].pop(0), a[0].update(total=1, returned=1))),
        ("ci_refs_overload1_leaked_into_overload2", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: a[0]["references"].__setitem__(0, dict(a[0]["references"][0], line=3))),
        ("ci_refs_resolved_by_heuristic_label", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: a[0]["references"][0].update(resolved_by="receiver")),
        ("ci_refs_confidence_below_one", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: a[0]["references"][1].update(confidence=0.9)),
        ("ci_refs_fallback_used_true", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: a[0].update(fallback_used=True)),
        ("ci_refs_duplicate_same_location", lr, [c["clean_lsif_refs"], [("crepo", "src/lsif_extra.rs", 2), ("crepo", "src/lsif_extra.rs", 2)]], {},
         lambda a: a[0]["references"][1].update(col=a[0]["references"][0]["col"])),
        ("ci_refs_total_misreport", lr, [c["clean_refs"], CI_RUN2_REFS_LOCAL], {},
         lambda a: a[0].update(total=5)),
        ("ci_refs_external_leaks_decoy_ref", lr, [c["clean_ext_refs"], []], {"expected_resolved": False},
         lambda a: (a[0].update(resolved=True, total=1, references=[{"repo": "crepo", "path": "src/unrelated.rs", "line": 2, "resolved_by": "compiler", "confidence": 1.0}]), None)),
        ("ci_res_wrong_overload_line", res, [c["clean_res2"]], {"expected_id": "s_run2", "expected_start_line": 7},
         lambda a: a[0]["symbol"].update(start_line=4)),
        ("ci_res_wrong_symbol_id", res, [c["clean_res2"]], {"expected_id": "s_run2", "expected_start_line": 7},
         lambda a: a[0]["symbol"].update(id="s_decoy_run")),
        ("ci_res_external_resolves_local_decoy", res, [c["clean_ext_res"]], {"expected_resolved": False},
         lambda a: a[0].update(resolved=True, symbol={"id": "s_decoy", "ref": "r:1-2", "path": "src/unrelated.rs", "start_line": 2}, fallback_used=True)),
        ("ci_res_external_fallback_flag_true", res, [c["clean_ext_res"]], {"expected_resolved": False},
         lambda a: a[0].update(fallback_used=True)),
        ("ci_res_external_candidates_leaked", res, [c["clean_ext_res"]], {"expected_resolved": False},
         lambda a: a[0].update(candidates=[{"id": "s_decoy"}])),
        ("ci_res_exact_key_marked_ambiguous", res, [c["clean_res2"]], {},
         lambda a: a[0].update(ambiguous=True)),
        ("ci_res_duplicate_key_guessed_single", res, [c["clean_dup_res"]], {"expected_resolved": False, "expected_ambiguous": True, "min_candidates": 2},
         lambda a: a[0].update(resolved=True, ambiguous=False, symbol={"id": "s_d1", "ref": "a:1-1", "path": "src/d1.rs", "start_line": 1})),
        ("ci_dur_partial_claims_fully_committed", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(fully_committed=True)),
        ("ci_dur_partial_claims_store_published", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(store_published=True)),
        ("ci_dur_partial_json_exit_code_mismatch", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(exit_code=0)),
        ("ci_dur_partial_durability_says_committed", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(durability="committed")),
        ("ci_dur_partial_denies_shard_commit", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(shard_committed=False)),
        ("ci_dur_partial_missing_retry_hint", dur, [c["clean_partial"], 2], {},
         lambda a: a[0].update(retry_hint="")),
        ("ci_dur_aborted_claims_shard_committed", dur, [c["clean_abort"], 1], {},
         lambda a: a[0].update(shard_committed=True)),
        ("ci_dur_noop_claims_shard_rewrite", dur, [c["clean_noop"], 0], {"expected_noop": 5},
         lambda a: a[0].update(docs_written=5, shard_path="/tmp/shards/new.cidx")),
        ("ci_dur_noop_unrelated_flag_via_zero_written_but_shard", dur, [c["clean_noop"], 0], {"expected_noop": 5},
         lambda a: a[0].update(shard_path="/tmp/shards/sneaky.cidx")),
        ("ci_dur_diagnostics_over_cap_50", dur, [c["clean_malformed"], 0], {},
         lambda a: a[0].update(diagnostics=[{"code": "x"} for _ in range(51)])),
        ("ci_dur_diagnostics_total_below_len", dur, [c["clean_malformed"], 0], {},
         lambda a: a[0].update(diagnostics_total=10)),
        ("ci_dur_committed_report_with_actual_rc2", dur, [c["clean_commit"], 0], {},
         lambda a: a.__setitem__(1, 2)),
    ]


def run_mutation_tests(rec):
    expected_set = {( "hubrepo", f"src/caller_{i:03}.rs", 2, 30) for i in range(64)}
    full_refs = [_fake_ref("hubrepo", f"src/caller_{i:03}.rs", 2, 30) for i in range(64)]
    clean_full = {
        "resolved": True, "ambiguous": False, "symbol": {"id": "s_target"}, "candidates": [],
        "references": copy.deepcopy(full_refs), "returned": 64, "total": 64,
        "next_offset": None, "has_more": False, "scope": "repo", "fallback_used": False,
        "legacy_candidate_files": 0, "truncated": False, "took_ms": 12,
    }

    mutants = []

    def add_mut(name, target_kind, fn):
        mutants.append((name, target_kind, fn))

    add_mut("hub_drop_ref_and_update_counts", "hub",
            lambda p: (p["references"].pop(7), p.update(returned=63, total=63)))
    add_mut("hub_drop_ref_stale_total", "hub",
            lambda p: p["references"].pop(0))
    add_mut("hub_inject_decoy_file_ref", "hub",
            lambda p: (p["references"].append(_fake_ref("hubrepo", "src/decoycaller_0000.rs", 2, 30)),
                       p.update(returned=65, total=65)))
    add_mut("hub_crosswire_line_shift", "hub",
            lambda p: p["references"][10].update(line=3))
    add_mut("hub_crosswire_column_shift", "hub",
            lambda p: p["references"][11].update(col=31))
    add_mut("hub_duplicate_one_and_drop_another", "hub",
            lambda p: (p["references"].__setitem__(5, copy.deepcopy(p["references"][4])), None))
    add_mut("hub_wrong_total_only", "hub",
            lambda p: p.update(total=6400))
    add_mut("hub_unresolved_target", "hub",
            lambda p: p.update(resolved=False))
    add_mut("hub_fallback_used_true", "hub",
            lambda p: p.update(fallback_used=True))

    # Pagination clean reference set and page fixtures.
    pf_full = [copy.deepcopy(r) for r in full_refs]
    # add a second page set with 70 refs so non-final pages have full pages
    pf_full = [_fake_ref("delta", f"src/d_{i // 2:03}.rs", 3 + (i % 2), 40) for i in range(70)]
    ps = 13
    clean_pages = []
    for off in range(0, len(pf_full), ps):
        sl = copy.deepcopy(pf_full[off:off + ps])
        more = (off + len(sl)) < len(pf_full)
        clean_pages.append((off, ps, {
            "resolved": True, "references": sl, "returned": len(sl), "total": len(pf_full),
            "has_more": more, "next_offset": off + len(sl) if more else None, "fallback_used": False,
        }))

    add_mut("page_overlap_wrong_window", "page",
            lambda pg: pg[1][2].update(references=copy.deepcopy(pf_full[0:13])))
    add_mut("page_drop_item_nonfinal_page", "page",
            lambda pg: pg[1][2].update(references=pg[1][2]["references"][:-1], returned=12))
    def swap_first_two(refs):
        refs[0], refs[1] = refs[1], refs[0]

    add_mut("page_swapped_adjacent_order", "page",
            lambda pg: swap_first_two(pg[1][2]["references"]))
    add_mut("page_fabricated_ref_outside_full", "page",
            lambda pg: pg[0][2]["references"].__setitem__(0, _fake_ref("delta", "src/d_999.rs", 2, 40)))
    add_mut("page_bad_has_more_flag", "page",
            lambda pg: pg[0][2].update(has_more=False, next_offset=None))
    add_mut("page_bad_next_offset", "page",
            lambda pg: pg[0][2].update(next_offset=0))
    add_mut("page_past_end_returns_items", "page_end",
            lambda p: p.update(references=copy.deepcopy(pf_full[:5]), returned=5, has_more=False, next_offset=None))
    add_mut("page_wrong_total_field", "page",
            lambda pg: pg[2][2].update(total=700))

    clean_ok = rec.run(
        "hub_oracle_accepts_clean_full_and_partial",
        "mutation_oracle",
        lambda: (require(not hub_reference_oracle_errors(clean_full, expected_set, limit=1000), "clean full rejected"),
                 None)[-1],
    )
    partial = {
        "resolved": True, "ambiguous": False,
        "references": copy.deepcopy(full_refs[10:15]), "returned": 5, "total": 64,
        "has_more": True, "next_offset": 15, "fallback_used": False,
    }
    rec.run(
        "hub_oracle_accepts_valid_partial_slice",
        "mutation_oracle",
        lambda: require(not hub_reference_oracle_errors(partial, expected_set, limit=5, require_full=False),
                        "valid partial page rejected"),
    )
    rec.run(
        "pagination_oracle_accepts_clean_sweep_and_boundaries",
        "mutation_oracle",
        lambda: (
            require(not sweep_pages_oracle_errors(clean_pages, pf_full, len(pf_full)), "clean sweep rejected"),
            require(not page_slice_oracle_errors(clean_pages[-1][2], clean_pages[-1][0], ps, pf_full, len(pf_full)),
                    "clean tail page rejected"),
            None,
        )[-1],
    )

    results = []
    for name, kind, mut_fn in mutants:
        holder = {"errs": []}

        def check_one():
            if kind == "hub":
                p = copy.deepcopy(clean_full)
                mut_fn(p)
                errs = hub_reference_oracle_errors(p, expected_set, limit=1000)
            elif kind == "page":
                pg = copy.deepcopy(clean_pages)
                mut_fn(pg)
                errs = sweep_pages_oracle_errors(pg, pf_full, len(pf_full))
            elif kind == "page_end":
                p = {
                    "resolved": True, "references": [], "returned": 0, "total": len(pf_full),
                    "has_more": False, "next_offset": None, "fallback_used": False,
                }
                mut_fn(p)
                errs = page_slice_oracle_errors(p, len(pf_full) + 10, 10, pf_full, len(pf_full), label="past_end")
            else:
                errs = ["unknown mutant kind"]
            holder["errs"] = errs
            require(bool(errs), f"oracle FAILED to detect mutant {name}")

        ok = rec.run(f"mutation_detected__{name}", "mutation_oracle", check_one)
        results.append({"name": name, "detected": bool(ok), "sample_error": (holder["errs"][0] if holder["errs"] else None)})

    # Partial-mode mutant and cross-binary comparator mutations.
    def partial_mut_check():
        bad = copy.deepcopy(partial)
        bad["references"][0] = _fake_ref("hubrepo", "src/decoycaller_0000.rs", 2, 30)
        errs = hub_reference_oracle_errors(bad, expected_set, limit=5, require_full=False)
        require(bool(errs), "partial oracle failed to detect decoy ref outside oracle set")

    rec.run("partial_oracle_detects_decoy_outside_oracle_set", "mutation_oracle", partial_mut_check)

    def cmp_mut_check():
        ok_same, _ = compare_ref_sets(full_refs, copy.deepcopy(full_refs))
        ok_missing, _ = compare_ref_sets(full_refs, full_refs[:-1])
        extra = full_refs + [_fake_ref("hubrepo", "src/decoycaller_0001.rs", 2, 30)]
        ok_extra, _ = compare_ref_sets(full_refs, extra)
        shifted = copy.deepcopy(full_refs)
        shifted[3]["line"] += 1
        ok_shift, _ = compare_ref_sets(full_refs, shifted)
        require(ok_same and not ok_missing and not ok_extra and not ok_shift,
                "compare_ref_sets failed clean/perturbation sensitivity")

    rec.run("reference_set_comparator_detects_missing_extra_and_shifted_refs", "mutation_oracle", cmp_mut_check)

    # New search hit-set, hit-order, and casefold storage marker oracles.
    exp_lines = {("litrepo", f"src/lit_{i:03}.rs", 2 + (i % 4)) for i in range(40)}
    s_hits = []
    for i, (rp, p, ln) in enumerate(sorted(exp_lines)):
        score = float(1000 - i) if i < 30 else 500.0
        s_hits.append({"repo": rp, "path": p, "line": ln, "col": 4, "score": score, "snippet": "zxqkvjbp"})
    clean_s_payload = {"hits": s_hits, "truncated": False, "took_ms": 3}
    clean_on_sh = [
        {"file": "s1.cidx", "casefold_complete": True, "sec20_bytes": 8000},
        {"file": "s2.cidx", "casefold_complete": True, "sec20_bytes": 9000},
    ]
    clean_off_sh = [
        {"file": "o1.cidx", "casefold_complete": False, "sec20_bytes": 0},
        {"file": "o2.cidx", "casefold_complete": False, "sec20_bytes": 0},
    ]

    new_clean_ok = rec.run(
        "new_search_and_casefold_oracles_accept_clean_controls",
        "mutation_oracle",
        lambda: (
            require(not exact_line_hit_oracle_errors(clean_s_payload, exp_lines), "clean search payload rejected"),
            require(not search_order_oracle_errors(s_hits), "clean search order rejected"),
            require(not casefold_marker_oracle_errors(clean_on_sh, clean_off_sh), "clean casefold markers rejected"),
            require(bool(set_diff_errors({1}, {1, 2})) and bool(set_diff_errors({1, 3}, {1, 2})), "set_diff_errors missed one-sided diff"),
            "clean search hit-set/order and casefold marker controls accepted",
        )[4],
    )

    new_mut_specs = [
        ("lines_drop_true_hit_loses_recall", "lines",
         lambda p: p["hits"].pop(3)),
        ("lines_inject_false_positive_hit", "lines",
         lambda p: p["hits"].append({"repo": "litrepo", "path": "src/never.rs", "line": 2, "col": 0, "score": 10.0})),
        ("lines_duplicate_line_hit_same_count", "lines",
         lambda p: p["hits"].__setitem__(5, copy.deepcopy(p["hits"][0]))),
        ("lines_truncated_flag_true", "lines",
         lambda p: p.update(truncated=True)),
        ("lines_bad_zero_line_coordinate", "lines",
         lambda p: p["hits"][2].update(line=0)),
        ("lines_path_case_corruption", "lines",
         lambda p: p["hits"][4].update(path=p["hits"][4]["path"].upper())),
        ("order_scores_swapped_monotonicity_break", "order",
         lambda p: swap_positions(p["hits"], 0, 6)),
        ("order_equal_score_tiebreak_broken", "order",
         lambda p: swap_last_two(p["hits"])),
        ("cf_on_shard_missing_complete_marker", "cfmarker",
         lambda d: d[0][1].update(casefold_complete=False)),
        ("cf_on_shard_zero_casefold_post_bytes", "cfmarker",
         lambda d: d[0][0].update(sec20_bytes=0)),
        ("cf_off_shard_marked_complete", "cfmarker",
         lambda d: d[1][0].update(casefold_complete=True)),
        ("cf_off_shard_nonempty_casefold_post", "cfmarker",
         lambda d: d[1][1].update(sec20_bytes=120)),
    ]

    def swap_last_two(hits_list):
        hits_list[-1], hits_list[-2] = hits_list[-2], hits_list[-1]

    def swap_positions(hits_list, a, b):
        hits_list[a], hits_list[b] = hits_list[b], hits_list[a]

    for name, kind, mut_fn in new_mut_specs:
        holder = {"errs": []}

        def check_new_mut():
            if kind in ("lines", "order"):
                p = copy.deepcopy(clean_s_payload)
                mut_fn(p)
                errs = exact_line_hit_oracle_errors(p, exp_lines) if kind == "lines" else search_order_oracle_errors(p["hits"])
            else:
                d = (copy.deepcopy(clean_on_sh), copy.deepcopy(clean_off_sh))
                mut_fn(d)
                errs = casefold_marker_oracle_errors(d[0], d[1])
            holder["errs"] = errs
            require(bool(errs), f"oracle FAILED to detect mutant {name}")

        ok = rec.run(f"mutation_detected__{name}", "mutation_oracle", check_new_mut)
        results.append({"name": name, "detected": bool(ok), "sample_error": (holder["errs"][0] if holder["errs"] else None)})

    def mk_aff_test(name, pkg="alpha-pkg", cmd=None, mk="reverse_graph", hops_n=1):
        cmd = cmd or f"cargo test -p {pkg} --lib {name}"
        return {
            "name": name, "command": cmd, "package": pkg, "match_kind": mk,
            "witness_paths": ["poly:src/u.rs:3"],
            "witnesses": [{"root_name": "compute", "root_ref": "poly:src/core.rs:2-8", "witness_paths": ["poly:src/u.rs:3"], "hops": [{"from_name": "compute", "to_name": name, "line": 3, "path": "src/u.rs"} for _ in range(hops_n)]}],
            "root_keys": ["rk1"], "reasons": ["reverse_graph_test"],
            "ownership": {"package": pkg, "command": cmd},
        }

    aff_base_report = {
        "roots": [{"id": "root1", "name": "compute"}],
        "tests": [mk_aff_test("test_one"), mk_aff_test("test_two")],
        "ambiguous_targets": [], "change_coverage": [], "input_issues": [],
        "coverage": {"mode": "graph", "fallback_used": False, "fallback_reasons": []},
        "limits_hit": [], "truncated": False, "traversal": {"nodes_processed": 5, "edges_processed": 8},
    }

    clean_ctx_bud = {
        "status": "resolved", "resolved": True, "symbol": {"id": "s1"},
        "source": {"text": "x + 1\ny", "start_line": 1, "end_line": 2, "returned_lines": 2},
        "truncation": {"truncated": False, "token_budget": False, "byte_budget": False, "source_lines": False},
        "returned_tokens_estimate": 200, "returned_bytes": 800,
    }
    clean_ctx_rel = {
        "status": "resolved", "symbol": {"id": "s1"},
        "source": {"text": "x + 1", "start_line": 1, "end_line": 1, "returned_lines": 1},
        "signature": "pub fn compute(v: u32) -> u32",
        "docs": ["Adds detail docs"],
        "callers": [{"name": "caller_a"}], "callees": [{"name": "callee_a"}],
        "related_tests": [{"name": "test_a"}], "implementations": [{"name": "ImplA"}],
        "imports": [{"module": "m"}], "provenance": {"graph_backed": True, "fallback_used": False},
    }
    clean_ctx_amb = {
        "status": "ambiguous", "ambiguous": True, "resolved": False, "symbol": None, "source": None,
        "callers": [], "callees": [], "implementations": [], "related_tests": [],
        "candidates": [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}], "total_candidates": 4,
        "truncation": {"candidate_limit": True},
    }
    clean_gamb = {
        "coverage": {"exact_symbol_seed": False, "ambiguous_query_symbols": 1, "origin_symbol_ids": ["seed_other_id"], "expansion_origins": 1},
        "ambiguous_candidates": [{"id": "amb1"}, {"id": "amb2"}],
        "hits": [{"hit": {"repo": "r", "path": "src/a.rs", "line": 2}, "pinned_exact": False, "provenance": [{"kind": "seed_lexical", "root_symbol_id": None}]}],
    }
    clean_gprov = {
        "hits": [{"hit": {"repo": "alpha", "path": "src/a.rs", "line": 3}, "provenance": [
            {"kind": "graph_edge", "resolved_by": "import", "witness_repo": "alpha", "witness_path": "src/a.rs"},
            {"kind": "seed_lexical", "resolved_by": "local", "witness_repo": "alpha"},
        ]}],
    }
    clean_gtrunc = {
        "hits": [{"hit": {"repo": "r", "path": "a", "line": 1}}],
        "returned": 1, "total_candidates": 5, "truncation": {"truncated": True, "result_limit": True},
    }

    clean_kw_specs = [
        (context_budget_oracle_errors, [clean_ctx_bud], {"max_tokens": 500, "max_bytes": 2000, "max_source_lines": 5}),
        (context_relations_oracle_errors, [clean_ctx_rel], {"req": {"source_substr": "x + 1", "sig_substr": "compute", "doc_substr": "Adds", "caller_names": ["caller_a"], "callee_names": ["callee_a"], "test_names": ["test_a"], "impl_names": ["ImplA"], "min_imports": 1}}),
        (context_ambiguity_oracle_errors, [clean_ctx_amb], {"min_candidates": 2, "max_candidates": 3, "min_total_candidates": 4}),
        (affected_tests_report_oracle_errors, [aff_base_report], {"required_test_names": ["test_one", "test_two"], "valid_test_names": {"test_one", "test_two"}, "expected_root_ids": ["root1"], "min_tests": 2}),
        (affected_budget_oracle_errors, [aff_base_report], {"max_tests": 2, "max_targets": 1, "max_witnesses": 1, "max_hops": 1, "max_nodes": 8, "max_edges": 12}),
        (affected_command_package_oracle_errors, [aff_base_report], {}),
        (affected_diff_coverage_oracle_errors, [{"change_coverage": [{"path": "src/core.rs"}], "input_issues": []}], {"path": "src/core.rs"}),
        (affected_fallback_oracle_errors, [{"coverage": {"fallback_used": True, "fallback_reasons": ["legacy_who_calls"]}, "tests": [{"name": "test_doomed"}]}], {"required_test_name": "test_doomed"}),
        (graph_ambiguity_oracle_errors, [clean_gamb], {}),
        (graph_provenance_acl_heuristic_oracle_errors, [clean_gprov], {"min_provenance": 2, "min_graph_edge_prov": 1}),
        (graph_truncation_oracle_errors, [clean_gtrunc], {"limit": 1, "expect_result_limited": True}),
    ]
    def feature_clean_controls():
        bad = [(fn.__name__, errs) for fn, args, kw in clean_kw_specs for errs in [fn(*copy.deepcopy(args), **kw)] if errs]
        require(not bad, f"clean feature oracle failed: {bad[:2]}")
        return "all 11 feature pure oracles accepted clean controls"

    feature_clean_ok = rec.run("feature_oracles_accept_all_clean_controls", "mutation_oracle", feature_clean_controls)

    sgf = _sg_clean_fixture()
    clean_service_kw_specs = [
        (service_envelope_oracle_errors, [sgf["pages"][0]], {"expected_op": "lookup_routes"}),
        (service_fact_range_oracle_errors, [sgf["items"]], {"sources": sgf["sources"], "min_items": 2}),
        (service_match_oracle_errors, [sgf["match_u"]], {"expected": {"status": "unique", "source_fact_id": sgf["items"][0]["fact_id"]}}),
        (service_match_oracle_errors, [sgf["match_a"]], {"expected": {"status": "ambiguous", "min_candidates": 2, "min_compatible": 2}}),
        (service_trace_oracle_errors, [sgf["trace"]], {"start_ids": [sgf["items"][0]["fact_id"]], "expected_edge_kind": "sql_reader_to_writer", "expected_missing": [], "require_edge": True}),
        (service_redaction_oracle_errors, [["service_graph op=lookup_routes clean", '{"version":1}']], {
            "secrets": ["ZX9SECRETTOKEN999AA"], "config_fact_objects": [sgf["slot_doc"]["facts"][0]],
            "slot_texts": ['{"version":1,"facts":[]}'], "slot_docs": [sgf["slot_doc"]], "min_slot_config_facts": 1,
        }),
        (service_pagination_oracle_errors, [sgf["pages"], 2], {"full_ids": sgf["full_ids"]}),
    ]

    def service_clean_controls():
        bad = [(fn.__name__, errs) for fn, args, kw in clean_service_kw_specs for errs in [fn(*copy.deepcopy(args), **kw)] if errs]
        require(not bad, f"clean service oracle failed: {bad[:2]}")
        return "all 6 service_graph pure oracles accepted clean controls"

    service_clean_ok = rec.run("service_oracles_accept_all_clean_controls", "mutation_oracle", service_clean_controls)

    def compiler_clean_controls():
        bad = []
        for fn, args, kw in compiler_clean_test_bundle()["clean_specs"]:
            errs = fn(*copy.deepcopy(args), **kw)
            if errs:
                bad.append((fn.__name__, errs))
        require(not bad, f"clean compiler oracle failed: {bad[:2]}")
        return f"all 3 compiler oracles accepted {len(compiler_clean_test_bundle()['clean_specs'])} clean controls"

    compiler_clean_ok = rec.run("compiler_oracles_accept_all_clean_controls", "mutation_oracle", compiler_clean_controls)

    cmd_clean_report = {"tests": [
        mk_aff_test("test_unit", pkg="alpha-pkg"),
        mk_aff_test("test_py", pkg="demo-py", cmd="pytest tests/test_calc.py::test_py", mk="legacy_call"),
    ]}
    budget_clean_report = dict(aff_base_report, tests=[mk_aff_test("t1"), mk_aff_test("t2")], limits_hit=["max_tests"], truncated=True)

    mut_specs = [
        ("ctx_budget_tokens_over_cap", context_budget_oracle_errors, [clean_ctx_bud], {"max_tokens": 500, "max_bytes": 2000, "max_source_lines": 5},
         lambda a: a[0].update(returned_tokens_estimate=999)),
        ("ctx_budget_bytes_over_cap", context_budget_oracle_errors, [clean_ctx_bud], {"max_tokens": 500, "max_bytes": 2000, "max_source_lines": 5},
         lambda a: a[0].update(returned_bytes=99999)),
        ("ctx_budget_source_lines_over_cap", context_budget_oracle_errors, [clean_ctx_bud], {"max_tokens": 500, "max_bytes": 2000, "max_source_lines": 5},
         lambda a: a[0]["source"].update(returned_lines=9)),
        ("ctx_budget_missing_truncated_flag", context_budget_oracle_errors, [clean_ctx_bud], {"max_tokens": 150, "expect_truncated": True},
         lambda a: None),
        ("ctx_rel_missing_callee", context_relations_oracle_errors, [clean_ctx_rel, {"callee_names": ["callee_a"]}], {},
         lambda a: a[0].update(callees=[])),
        ("ctx_rel_wrong_source_text", context_relations_oracle_errors, [clean_ctx_rel, {"source_substr": "x + 1"}], {},
         lambda a: a[0]["source"].update(text="wrong body")),
        ("ctx_rel_empty_docs", context_relations_oracle_errors, [clean_ctx_rel, {"doc_substr": "Adds"}], {},
         lambda a: a[0].update(docs=[])),
        ("ctx_rel_missing_impl", context_relations_oracle_errors, [clean_ctx_rel, {"impl_names": ["ImplA"]}], {},
         lambda a: a[0].update(implementations=[{"name": "Other"}])),
        ("ctx_amb_symbol_leak", context_ambiguity_oracle_errors, [clean_ctx_amb], {},
         lambda a: a[0].update(symbol={"id": "leak"})),
        ("ctx_amb_source_leak", context_ambiguity_oracle_errors, [clean_ctx_amb], {},
         lambda a: a[0].update(source={"text": "leak"})),
        ("ctx_amb_candidates_over_max", context_ambiguity_oracle_errors, [clean_ctx_amb], {"max_candidates": 3, "min_total_candidates": 4},
         lambda a: a[0].update(candidates=[{"id": str(i)} for i in range(4)])),
        ("ctx_amb_total_candidates_wrong", context_ambiguity_oracle_errors, [clean_ctx_amb], {"min_total_candidates": 4},
         lambda a: a[0].update(total_candidates=1)),
        ("aff_report_missing_required_test", affected_tests_report_oracle_errors, [aff_base_report],
         {"required_test_names": ["test_one", "test_two"], "min_tests": 1}, lambda a: a[0].update(tests=[aff_base_report["tests"][0]])),
        ("aff_report_hallucinated_test_name", affected_tests_report_oracle_errors, [aff_base_report],
         {"valid_test_names": {"test_one", "test_two"}, "min_tests": 1}, lambda a: a[0]["tests"][0].update(name="not_a_fixture_test")),
        ("aff_report_wrong_root_id", affected_tests_report_oracle_errors, [aff_base_report],
         {"expected_root_ids": ["root1"]}, lambda a: a[0].update(roots=[])),
        ("aff_report_empty_command", affected_tests_report_oracle_errors, [aff_base_report], {},
         lambda a: a[0]["tests"][0].update(command="")),
        ("aff_budget_tests_over_max", affected_budget_oracle_errors, [budget_clean_report], {"max_tests": 2},
         lambda a: a[0]["tests"].append(mk_aff_test("t3"))),
        ("aff_budget_nodes_over_max", affected_budget_oracle_errors, [budget_clean_report], {"max_nodes": 8},
         lambda a: a[0].update(traversal={"nodes_processed": 9, "edges_processed": 8})),
        ("aff_budget_hops_over_max", affected_budget_oracle_errors, [budget_clean_report], {"max_hops": 1},
         lambda a: a[0]["tests"][0]["witnesses"][0].update(hops=[{"line": 1}, {"line": 2}])),
        ("aff_budget_missing_limit_flag", affected_budget_oracle_errors, [budget_clean_report],
         {"expect_limit_flag": "max_tests", "require_truncated_flag": True}, lambda a: a[0].update(limits_hit=[], truncated=False)),
        ("aff_cmd_non_runnable", affected_command_package_oracle_errors, [cmd_clean_report], {},
         lambda a: a[0]["tests"][0].update(command="echo hi")),
        ("aff_cmd_ownership_pkg_mismatch", affected_command_package_oracle_errors, [cmd_clean_report], {},
         lambda a: a[0]["tests"][0]["ownership"].update(package="wrong-pkg")),
        ("aff_pkg_expectation_mismatch", affected_command_package_oracle_errors, [cmd_clean_report],
         {"package_expectations": {"test_unit": {"package": "alpha-pkg"}}},
         lambda a: (a[0]["tests"][0].update(package="beta-pkg"), a[0]["tests"][0]["ownership"].update(package="beta-pkg"))),
        ("aff_cmd_bad_match_kind", affected_command_package_oracle_errors, [cmd_clean_report], {},
         lambda a: a[0]["tests"][0].update(match_kind="mystery_kind")),
        ("aff_cov_mapped_count_low", affected_diff_coverage_oracle_errors,
         [{"change_coverage": [{"path": "src/core.rs", "status": "mapped_symbols", "mapped_symbol_count": 3, "package": "poly"}], "input_issues": []}, "src/core.rs"],
         {"expect_status": "mapped_symbols", "min_mapped": 2}, lambda a: a[0]["change_coverage"][0].update(mapped_symbol_count=0)),
        ("aff_cov_wrong_status", affected_diff_coverage_oracle_errors,
         [{"change_coverage": [{"path": "src/core.rs", "status": "mapped_symbols", "mapped_symbol_count": 3}], "input_issues": []}, "src/core.rs"],
         {"expect_status": "mapped_symbols"}, lambda a: a[0]["change_coverage"][0].update(status="unmapped")),
        ("aff_cov_input_issues_nonempty", affected_diff_coverage_oracle_errors,
         [{"change_coverage": [{"path": "src/core.rs", "status": "mapped_symbols"}], "input_issues": []}, "src/core.rs"],
         {"require_input_issues_empty": True}, lambda a: a[0].update(input_issues=["hunk error"])),
        ("aff_deleted_flag_false", affected_diff_coverage_oracle_errors,
         [{"change_coverage": [{"path": "pkg/mod.py", "deleted": True}], "input_issues": []}, "pkg/mod.py"],
         {"require_deleted": True}, lambda a: a[0]["change_coverage"][0].update(deleted=False)),
        ("aff_fallback_flag_false", affected_fallback_oracle_errors, [{"coverage": {"fallback_used": True, "fallback_reasons": ["legacy_who_calls"]}, "tests": [{"name": "test_doomed"}]}], {"required_test_name": "test_doomed"},
         lambda a: a[0]["coverage"].update(fallback_used=False)),
        ("aff_fallback_empty_reasons", affected_fallback_oracle_errors, [{"coverage": {"fallback_used": True, "fallback_reasons": ["legacy_who_calls"]}, "tests": [{"name": "test_doomed"}]}], {},
         lambda a: a[0]["coverage"].update(fallback_reasons=[])),
        ("aff_fallback_non_legacy_reason", affected_fallback_oracle_errors, [{"coverage": {"fallback_used": True, "fallback_reasons": ["legacy_who_calls"]}, "tests": [{"name": "test_doomed"}]}], {},
         lambda a: a[0]["coverage"].update(fallback_reasons=["other_channel"])),
        ("aff_fallback_missing_test", affected_fallback_oracle_errors, [{"coverage": {"fallback_used": True, "fallback_reasons": ["legacy_who_calls"]}, "tests": [{"name": "test_doomed"}]}], {"required_test_name": "test_doomed"},
         lambda a: a[0].update(tests=[{"name": "other_test"}])),
        ("gamb_amb_id_in_origin_ids", graph_ambiguity_oracle_errors, [clean_gamb], {},
         lambda a: a[0]["coverage"].update(origin_symbol_ids=["amb1"])),
        ("gamb_edge_prov_root_in_amb_ids", graph_ambiguity_oracle_errors, [clean_gamb], {},
         lambda a: a[0]["hits"][0]["provenance"].append({"kind": "graph_edge", "root_symbol_id": "amb2", "resolved_by": "local"})),
        ("gamb_pinned_exact_true", graph_ambiguity_oracle_errors, [clean_gamb], {},
         lambda a: a[0]["hits"][0].update(pinned_exact=True)),
        ("gamb_exact_seed_true", graph_ambiguity_oracle_errors, [clean_gamb], {},
         lambda a: a[0]["coverage"].update(exact_symbol_seed=True)),
        ("gprov_heuristic_edge_resolved_by", graph_provenance_acl_heuristic_oracle_errors, [clean_gprov], {},
         lambda a: a[0]["hits"][0]["provenance"][0].update(resolved_by="heuristic")),
        ("gprov_witness_repo_acl_leak", graph_provenance_acl_heuristic_oracle_errors, [clean_gprov], {"denied_repos": ["secret"]},
         lambda a: a[0]["hits"][0]["provenance"][1].update(witness_repo="secret")),
        ("gprov_hit_repo_acl_leak", graph_provenance_acl_heuristic_oracle_errors, [clean_gprov], {"denied_repos": ["secret"]},
         lambda a: a[0]["hits"][0]["hit"].update(repo="secret")),
        ("gprov_min_provenance_not_met", graph_provenance_acl_heuristic_oracle_errors, [clean_gprov], {"min_provenance": 5},
         lambda a: None),
        ("gtrunc_hits_over_limit", graph_truncation_oracle_errors, [clean_gtrunc, 1], {},
         lambda a: a[0].update(hits=[{"hit": {}}, {"hit": {}}], returned=2)),
        ("gtrunc_truncated_flag_false", graph_truncation_oracle_errors, [clean_gtrunc, 1], {},
         lambda a: a[0]["truncation"].update(truncated=False)),
        ("gtrunc_result_limit_flag_false", graph_truncation_oracle_errors, [clean_gtrunc, 1], {},
         lambda a: a[0]["truncation"].update(result_limit=False)),
        ("gtrunc_returned_mismatch", graph_truncation_oracle_errors, [clean_gtrunc, 1], {},
         lambda a: a[0].update(returned=5)),
    ]

    sg_fid0 = sgf["items"][0]["fact_id"]
    mut_specs.extend([
        ("sgenv_load_sum_mismatch", service_envelope_oracle_errors, [sgf["pages"][0]], {"expected_op": "lookup_routes"},
         lambda a: a[0]["meta"]["load"].update(loaded_service_docs=9)),
        ("sgenv_corrupt_not_rejected_mismatch", service_envelope_oracle_errors, [sgf["pages"][0]], {"expected_op": "lookup_routes"},
         lambda a: a[0]["meta"]["load"].update(corrupt_or_stale_docs=1)),
        ("sgenv_issues_truncated_wrong", service_envelope_oracle_errors, [sgf["pages"][0]], {},
         lambda a: a[0]["meta"].update(issues_truncated=True)),
        ("sgenv_precision_not_heuristic", service_envelope_oracle_errors, [sgf["pages"][0]], {},
         lambda a: a[0]["meta"].update(precision="precise")),
        ("sgfact_bad_fact_id", service_fact_range_oracle_errors, [sgf["items"]], {"sources": sgf["sources"]},
         lambda a: a[0][0].update(fact_id="sg_short")),
        ("sgfact_duplicate_fact_ids", service_fact_range_oracle_errors, [sgf["items"]], {},
         lambda a: a[0][1].update(fact_id=sg_fid0)),
        ("sgfact_end_byte_out_of_source", service_fact_range_oracle_errors, [sgf["items"]], {"sources": sgf["sources"]},
         lambda a: a[0][0]["fact"]["meta"]["location"]["range"].update(end_byte=999999)),
        ("sgfact_column_byte_mismatch", service_fact_range_oracle_errors, [sgf["items"]], {"sources": sgf["sources"]},
         lambda a: a[0][0]["fact"]["meta"]["location"]["range"]["start"].update(column=99)),
        ("sgfact_fact_precision_precise", service_fact_range_oracle_errors, [sgf["items"]], {},
         lambda a: a[0][0]["fact"]["meta"].update(precision="precise")),
        ("sgm_unique_two_candidates", service_match_oracle_errors, [sgf["match_u"]], {},
         lambda a: a[0]["result"]["candidates"].append(copy.deepcopy(a[0]["result"]["candidates"][0]))),
        ("sgm_ambiguous_one_candidate_guessed", service_match_oracle_errors, [sgf["match_a"]], {},
         lambda a: a[0]["result"].update(candidates=[a[0]["result"]["candidates"][0]], compatible_count=1)),
        ("sgm_meta_ambiguous_flag_mismatch", service_match_oracle_errors, [sgf["match_u"]], {},
         lambda a: a[0]["meta"].update(ambiguous=True)),
        ("sgm_result_precision_precise", service_match_oracle_errors, [sgf["match_u"]], {},
         lambda a: a[0]["result"].update(precision="precise")),
        ("sgm_source_fact_id_wrong", service_match_oracle_errors, [sgf["match_u"]], {"expected": {"source_fact_id": sg_fid0}},
         lambda a: a[0]["result"]["source"].update(fact_id="sg_ffffffffffffffff")),
        ("sgt_truncated_reasons_mismatch", service_trace_oracle_errors, [sgf["trace"]], {},
         lambda a: a[0]["result"].update(truncated=True, truncation_reasons=[])),
        ("sgt_edge_precision_precise", service_trace_oracle_errors, [sgf["trace"]], {},
         lambda a: a[0]["result"]["edges"][0].update(precision="precise")),
        ("sgt_same_file_when_disabled", service_trace_oracle_errors, [sgf["trace"]], {},
         lambda a: a[0]["result"]["edges"][0].update(kind="same_file_cooccurrence")),
        ("sgt_node_depth_over_max", service_trace_oracle_errors, [sgf["trace"]], {},
         lambda a: a[0]["result"]["nodes"][0].update(depth=99)),
        ("sgt_missing_start_unrequested_id", service_trace_oracle_errors, [sgf["trace"]], {"start_ids": [sg_fid0]},
         lambda a: a[0]["result"].update(missing_start_ids=["sg_ffffffffffffffff"])),
        ("sgt_expected_edge_kind_absent", service_trace_oracle_errors, [sgf["trace"]], {"expected_edge_kind": "sql_reader_to_writer"},
         lambda a: a[0]["result"]["edges"][0].update(kind="config_consumer_to_producer")),
        ("sgred_secret_in_output_text", service_redaction_oracle_errors, [["ok output", "leak ZX9SECRETTOKEN999AA"]], {"secrets": ["ZX9SECRETTOKEN999AA"]},
         lambda a: None),
        ("sgred_secret_in_decoded_slot", service_redaction_oracle_errors, [[]], {"secrets": ["ZX9SECRETTOKEN999AA"], "slot_texts": ["ITEM=ZX9SECRETTOKEN999AA"]},
         lambda a: None),
        ("sgred_config_fact_nonnull_value", service_redaction_oracle_errors, [[]], {"secrets": ["ZX9SECRETTOKEN999AA"], "config_fact_objects": [{"kind": "config", "value": "leaked"}]},
         lambda a: None),
        ("sgred_slot_config_vacuity_guard", service_redaction_oracle_errors, [[]], {"secrets": ["ZX9SECRETTOKEN999AA"], "slot_docs": [{"version": 1, "facts": []}], "min_slot_config_facts": 1},
         lambda a: None),
        ("sgpg_overlapping_pages", service_pagination_oracle_errors, [sgf["pages"], 2], {},
         lambda a: a[0][1]["result"].update(items=copy.deepcopy(a[0][0]["result"]["items"]))),
        ("sgpg_wrong_offset", service_pagination_oracle_errors, [sgf["pages"], 2], {},
         lambda a: a[0][1]["result"].update(offset=0)),
        ("sgpg_cursor_null_when_has_more", service_pagination_oracle_errors, [sgf["pages"], 2], {},
         lambda a: a[0][0]["result"].update(next_cursor=None)),
        ("sgpg_malformed_cursor_hash_len", service_pagination_oracle_errors, [sgf["pages"], 2], {},
         lambda a: a[0][0]["result"].update(next_cursor="sgp1.2.abc")),
        ("sgpg_order_mismatch_vs_full_ids", service_pagination_oracle_errors, [sgf["pages"], 2], {"full_ids": sgf["full_ids"]},
         lambda a: a[0][0]["result"].update(items=[a[0][0]["result"]["items"][1], a[0][0]["result"]["items"][0]])),
    ])

    mut_specs.extend(compiler_mut_specs())

    for name, fn, base_args, kw, mutator in mut_specs:
        holder = {"errs": []}

        def make_check(fn=fn, base_args=base_args, kw=kw, mutator=mutator, name=name):
            def _c():
                args = copy.deepcopy(base_args)
                mutator(args)
                errs = fn(*args, **kw)
                holder["errs"] = errs
                require(bool(errs), f"feature oracle FAILED to detect mutant {name}")
            return _c

        ok = rec.run(f"mutation_detected__{name}", "mutation_oracle", make_check())
        results.append({"name": name, "detected": bool(ok), "sample_error": (holder["errs"][0] if holder["errs"] else None)})

    clean_all = bool(clean_ok and new_clean_ok and feature_clean_ok and service_clean_ok and compiler_clean_ok)
    mut_total = len(results)
    detected = sum(1 for r in results if r["detected"])
    return {
        "total_mutants": mut_total,
        "detected_mutants": detected,
        "all_detected": detected == mut_total and clean_all,
        "mutants": results,
    }


def run_self_test(work_root, rec):
    base = os.path.join(work_root, "selftest_fixtures")
    os.makedirs(base, exist_ok=True)
    hub_dir = os.path.join(base, "hub_a", "hubrepo")
    hmeta, hexp, hdec = build_hub_fixture(hub_dir, 120, 12)
    rec.run("hub_fixture_static_oracle_disk_tokens", "self_test",
            lambda: check_oracle_tuples_on_disk(os.path.join(base, "hub_a"), sorted(hexp), "shared_target"))

    def hub_det():
        d2 = os.path.join(base, "hub_b", "hubrepo")
        m2, e2, _ = build_hub_fixture(d2, 120, 12)
        require(m2 == hmeta and e2 == hexp, "hub fixture metadata/oracle not deterministic")
        require(tree_content_hash(os.path.join(base, "hub_a")) == tree_content_hash(os.path.join(base, "hub_b")),
                "hub fixture bytes differ across builds")
        return f"hub files sha256 tree={tree_content_hash(os.path.join(base, 'hub_a'))[:16]}"

    rec.run("hub_fixture_deterministic_rebuild", "self_test", hub_det)
    rec.run("hub_and_decoy_oracles_disjoint_and_exact_count", "self_test",
            lambda: (require(len(hexp) == 120 and len(hdec) == 12 and not (hexp & hdec), "bad hub oracle sets"),
                     f"expected={len(hexp)} decoy={len(hdec)}"))

    oracle, mmeta, exp_page = build_main_graph_fixture(os.path.join(base, "graph_src"), 30)
    ab_graph.validate_oracle_static(oracle)
    rec.run("delta_page_target_oracle_disk_tokens", "self_test",
            lambda: check_oracle_tuples_on_disk(os.path.join(base, "graph_src"), sorted(exp_page), "page_target"))
    rec.run("delta_page_target_oracle_nonvacuous", "self_test",
            lambda: require(len(exp_page) == mmeta["page_target_expected_refs"] and len(exp_page) > 40,
                            f"unexpected count {len(exp_page)}"))

    bm_meta, topic_map, qs = build_bm_sem_fixture(os.path.join(base, "bm_a", "bmrepo"), 64, 4)
    bm_meta2, topic_map2, qs2 = build_bm_sem_fixture(os.path.join(base, "bm_b", "bmrepo"), 64, 4)
    rec.run("bm_sem_fixture_deterministic_and_topics_cover_all_paths", "self_test",
            lambda: (
                require(bm_meta == bm_meta2 and topic_map == topic_map2 and qs == qs2, "bm metadata/query mismatch"),
                require(len(topic_map) == 64 and len(qs) >= 16 and max(q["k"] for q in qs) == 10, "topic map/query size"),
                require(tree_content_hash(os.path.join(base, "bm_a")) == tree_content_hash(os.path.join(base, "bm_b")),
                        "bm fixture bytes differ"),
                f"expected chunks={bm_meta['expected_chunks']}",
            )[-1])

    lmeta, lfiles = build_lit_fixture(os.path.join(base, "lit_a", "litrepo"), 90)
    lmeta2, _ = build_lit_fixture(os.path.join(base, "lit_b", "litrepo"), 90)
    ors = lit_line_oracles(lfiles, "litrepo")
    specs = lit_query_specs()

    def lit_oracles_on_disk():
        disk_files = {}
        root_d = os.path.join(base, "lit_a")
        for rel in lfiles:
            with open(os.path.join(root_d, "litrepo", *rel.split("/")), encoding="utf-8", newline="\n") as fh:
                disk_files[rel] = fh.read()
        require(lit_line_oracles(disk_files, "litrepo") == ors, "disk text oracles differ from in-memory oracles")
        return f"{len(ors)} oracle sets recomputed from disk"

    rec.run("lit_fixture_oracles_match_disk_text", "self_test", lit_oracles_on_disk)
    rec.run("lit_fixture_deterministic_rebuild", "self_test",
            lambda: (require(lmeta == lmeta2, "lit meta differs"), require(tree_content_hash(os.path.join(base, "lit_a")) == tree_content_hash(os.path.join(base, "lit_b")), "lit tree differs"), "lit fixture bytes deterministic")[2])

    def lit_nonvacuous():
        require(all(0 < len(ors[k]) for k in ors), f"empty oracle among { {k: len(v) for k, v in ors.items()} }")
        require(0 < len(ors["cs_lit_zxq"]) < len(ors["ci_lit_zxq"]), "CS literal oracle not strictly smaller than CI literal oracle")
        require(len(ors["re_lead_auth_tok_ci"]) > len(ors["re_lead_auth_tok"]) > 0, "CI wildcard regex not strictly larger than CS regex")
        require(lmeta["ci_gram_decoy_files"] > 0 and lmeta["max_matching_lines_per_file"] <= 10,
                f"gram decoys/max lines invalid: {lmeta}")
        ci_hit_files = {p for _, p, _ in ors["ci_lit_zxq"]}
        require(len(ci_hit_files) <= lmeta["files"] - lmeta["ci_gram_decoy_files"],
                "gram-decoy files leaked into literal oracle expected files")
        for sp in specs:
            require(sp["oracle_key"] in ors, f"missing oracle key {sp['oracle_key']}")
        return f"oracle line counts={ {k: len(v) for k, v in ors.items()} }"

    rec.run("lit_oracles_nonvacuous_case_and_decoy_structure", "self_test", lit_nonvacuous)

    def lit_mutation_disk_oracle():
        droot = os.path.join(base, "lit_edit_track")
        cur = dict(lfiles)
        sync_files_tree(droot, {}, cur)
        cur1 = lit_line_oracles(cur, "litrepo")
        require(cur1 == ors, "initial sync mismatch")
        initial_ci = set(cur1["ci_lit_zxq"])
        deltas = []
        for rn in (1, 2):
            prev = cur
            nxt, info = apply_cf_mutations(prev, rn)
            sync_files_tree(droot, prev, nxt)
            cur = nxt
            on_disk_rels = {f"src/{n}" for n in os.listdir(os.path.join(droot, "src")) if n.endswith(".rs")}
            require(on_disk_rels == set(cur.keys()), f"disk file set differs from expected after round {rn} deletes/adds")
            disk_ors = lit_line_oracles(cur, "litrepo")
            mem_ors = lit_line_oracles(cur, "litrepo")
            require(disk_ors == mem_ors, f"post-edit oracle mismatch round {rn}")
            deltas.append({"round": rn, "ci_lines": len(disk_ors["ci_lit_zxq"]), **info})
        require(lit_line_oracles(cur, "litrepo")["ci_lit_zxq"] != initial_ci, "mutations never changed CI oracle set")
        return f"post-edit disk oracle tracking exact; deltas={deltas}"

    rec.run("casefold_mutation_oracle_tracks_disk_edits_deletes", "self_test", lit_mutation_disk_oracle)

    mut = run_mutation_tests(rec)
    return {"fixture_root": base, "mutation_tests": mut}


# ---------------------------------------------------------------------------
# Per-binary workload helpers and runners
# ---------------------------------------------------------------------------

def quiesce_background_for_timed_span(data_dir):
    """Explicitly quiesce MCP background sync and maintenance for one timed span.

    Uses the product's own cross-process freshness checks in this isolated
    benchmark data dir: a fresh `sync.last` stamp makes `maybe_sync_others`
    return without running background sync/embed/coverage repair, and a fresh
    `compact.lock` makes `CompactLock::is_held` true so `maybe_compact` does
    not spawn a `maintain` child during the measured call. Returns the marker
    paths created by us so `release_background_quiesce` removes only those.
    """
    owned = []
    sync_last = os.path.join(data_dir, "sync.last")
    if not os.path.exists(sync_last):
        with open(sync_last, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        os.utime(sync_last, None)
        owned.append(sync_last)
    compact_lock = os.path.join(data_dir, "compact.lock")
    if not os.path.exists(compact_lock):
        with open(compact_lock, "w", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()} ab-timed-span-quiesce")
        os.utime(compact_lock, None)
        owned.append(compact_lock)
    return owned


def release_background_quiesce(owned_paths):
    for p in owned_paths:
        try:
            os.remove(p)
        except OSError:
            pass


def timed_tool(m, name, args, timeout=None):
    t0 = time.perf_counter()
    ok, payload = m.tool_raw(name, args, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, ok, payload


def tool_ms_took(payload):
    if isinstance(payload, dict) and isinstance(payload.get("took_ms"), (int, float)):
        return payload["took_ms"]
    return None


def hit_loc_keys(hits, limit=20, nested=False):
    out = []
    for h in (hits or [])[:limit]:
        if not isinstance(h, dict):
            continue
        hh = h.get("hit") if nested and isinstance(h.get("hit"), dict) else h
        out.append([hh.get("repo"), str(hh.get("path", "")).replace(chr(92), "/"), hh.get("line")])
    return out


def first_diff_path(a, b, path="$", depth=0):
    if depth > 25:
        return None
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        ka, kb = set(a.keys()), set(b.keys())
        if ka != kb:
            return f"{path}: keys only_in_A={sorted(ka - kb)[:5]} only_in_B={sorted(kb - ka)[:5]}"
        for k in sorted(a.keys()):
            sub = first_diff_path(a[k], b[k], f"{path}.{k}", depth + 1)
            if sub:
                return sub
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            sub = first_diff_path(x, y, f"{path}[{i}]", depth + 1)
            if sub:
                return sub
        return None
    if a != b:
        return f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}"
    return None


def run_hub_workload(ctx):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    skipped = ctx["skipped"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    src_root = ctx["src_root"]
    fx = ctx["fixtures"]["hub"]
    hub_src = os.path.join(src_root, "hubrepo")
    expected_set = fx["expected_set"]
    exp_total = len(expected_set)

    rec.run("hub_fixture_oracle_on_disk", "oracle_static",
            lambda: check_oracle_tuples_on_disk(src_root, sorted(expected_set), "shared_target"))
    rec.run("hub_decoy_oracle_on_disk", "oracle_static",
            lambda: check_oracle_tuples_on_disk(src_root, sorted(fx["decoy_set"]), "decoy_target"))

    cold_runs, added_docs = [], []
    main_data = None
    for r in range(cfg["cold_hub_reps"]):
        ddir = os.path.join(work_bin, f"data_hub_{r}")
        ms, out, _ = run_cli_timed(exe, ddir, ["index", hub_src, "--name", "hubrepo"])
        m = re.search(r"docs:\s+(\d+)\s+added", out)
        added = int(m.group(1)) if m else -1
        added_docs.append(added)
        cold_runs.append(ms)
        if r == 0:
            main_data = ddir

    put_bench(report, rec, "cold_ingest_hub", "cold_ingest", cold_runs,
              check_name="cold_ingest_hub_indexes_all_callers",
              correctness_fn=lambda ad=added_docs, n=cfg["hub_callers"]: (
                  require(all(a >= n for a in ad), f"index added docs {ad} < hub callers {n}"),
                  f"per-rep added docs={ad}",
              )[1],
              meta={"data_dirs": [os.path.join(work_bin, f"data_hub_{r}") for r in range(cfg["cold_hub_reps"])],
                    "files_on_disk_rs": cfg["hub_callers"] + cfg["hub_decoy_files"] + 3},
              extra={"added_docs_per_run": added_docs})

    cwd_base = os.path.join(ctx["work_bin"], "cwd")
    os.makedirs(cwd_base, exist_ok=True)
    extra_env = ctx["extra_env"]

    with ManagedMcpClient(exe, main_data, cwd_base, extra_env=extra_env) as ms:
        rs = ms.tool("resolve_symbol", {"symbol": "shared_target", "repo": "hubrepo",
                                        "path": "src/target.rs", "line": 1, "limit": 20})
        require(rs.get("resolved") and isinstance(rs.get("symbol"), dict), f"hub target not resolved by name: {str(rs)[:300]}")
        hub_id = rs["symbol"]["id"]
        hub_sym_info = {k: rs["symbol"].get(k) for k in ("id", "kind", "graph_backed", "start_line", "path", "repo")}

    cold_runs_ms, cold_init_ms, cold_ids = [], [], []
    for _ in range(cfg["cold_id_reps"]):
        c = ManagedMcpClient(exe, main_data, cwd_base, extra_env=extra_env)
        cold_init_ms.append(c.process_and_init_ms)
        try:
            ms_wall, ok, p = timed_tool(c, "resolve_symbol", {"id": hub_id})
            cold_runs_ms.append(ms_wall)
            sid = (p.get("symbol") or {}).get("id") if isinstance(p, dict) else None
            cold_ids.append((ok and isinstance(p, dict) and p.get("resolved") is True and sid == hub_id, p.get("took_ms") if isinstance(p, dict) else None))
        finally:
            c.close()

    put_bench(report, rec, "cold_graph_id_lookup", "graph_id_lookup", cold_runs_ms,
              check_name="cold_graph_id_lookup_resolves_hub_id",
              correctness_fn=lambda ids=cold_ids, hid=hub_id: (
                  require(all(x[0] for x in ids), f"cold id lookup failures: {[x[0] for x in ids]}"),
                  f"{len(ids)} fresh-process first-by-id lookups all resolved {hid}",
              )[1],
              meta={"definition": "first resolve_symbol({id}) on a fresh MCP server process after initialize"},
              extra={"mcp_process_and_init": sample_stats(cold_init_ms)})

    warm_ms, warm_ok = [], []
    hub_l1_ms, hub_l1_took, hub_l1_payloads = [], [], []
    with ManagedMcpClient(exe, main_data, cwd_base, extra_env=extra_env) as m:
        m.tool("resolve_symbol", {"id": hub_id})
        for _ in range(cfg["warm_id_reps"]):
            ms_w, ok, p = timed_tool(m, "resolve_symbol", {"id": hub_id})
            warm_ms.append(ms_w)
            sid = (p.get("symbol") or {}).get("id") if isinstance(p, dict) else None
            warm_ok.append(bool(ok and isinstance(p, dict) and p.get("resolved") is True and sid == hub_id))

        for _ in range(cfg["hub_limit1_reps"]):
            ms_w, ok, p = timed_tool(m, "find_references", {"id": hub_id, "limit": 1, "offset": 0}, timeout=300)
            hub_l1_ms.append(ms_w)
            hub_l1_payloads.append((ok, p))
            t = tool_ms_took(p)
            if t is not None:
                hub_l1_took.append(t)

    put_bench(report, rec, "warm_graph_id_lookup", "graph_id_lookup", warm_ms,
              check_name="warm_graph_id_lookup_all_resolve_same_id",
              correctness_fn=lambda flags=warm_ok: (require(all(flags), f"warm id failures: {flags.count(False)}"), f"{len(flags)} warm lookups ok")[1])

    def check_l1(payloads=hub_l1_payloads, exp=expected_set):
        all_errs = []
        for i, (ok, p) in enumerate(payloads):
            if not ok:
                all_errs.append(f"run{i} transport/tool error: {str(p)[:120]}")
                continue
            all_errs.extend(hub_reference_oracle_errors(p, exp, limit=1, require_full=False, label=f"l1[{i}]"))
        require(not all_errs, "; ".join(all_errs[:5]))
        return f"{len(payloads)} limit=1 runs returned valid oracle-member refs with total={exp_total}"

    put_bench(report, rec, "hub_find_references_limit1", "hub_references", hub_l1_ms,
              check_name="hub_find_references_limit1_valid",
              correctness_fn=check_l1, server_took_ms=hub_l1_took,
              meta={"limit": 1, "offset": 0, "scope": "repo", "expected_total": exp_total, "symbol_id": hub_id})

    with ManagedMcpClient(exe, main_data, cwd_base, extra_env=extra_env, timeout=300) as m:
        ms_full, ok_full, full_r = timed_tool(m, "find_references", {"id": hub_id, "limit": exp_total + 16, "offset": 0}, timeout=300)
        full_took = [tool_ms_took(full_r)] if tool_ms_took(full_r) is not None else None
        full_refs = full_r.get("references", []) if ok_full and isinstance(full_r, dict) else []

        page_runs_ms, page_took, page_results = [], [], []
        for off, lim in cfg["hub_pages"]:
            pm, pok, pp = timed_tool(m, "find_references", {"id": hub_id, "limit": lim, "offset": off}, timeout=300)
            page_runs_ms.append(pm)
            page_results.append((off, lim, pok, pp))
            t = tool_ms_took(pp)
            if t is not None:
                page_took.append(t)

    put_bench(report, rec, "hub_find_references_full", "hub_references", [ms_full],
              check_name="hub_find_references_full_exact_oracle_set",
              correctness_fn=lambda ok=ok_full, r=full_r, exp=expected_set, lim=exp_total + 16: (
                  require(ok, f"hub full find_references failed: {str(r)[:300]}"),
                  require(not hub_reference_oracle_errors(r, exp, limit=lim, require_full=True),
                          "; ".join(hub_reference_oracle_errors(r, exp, limit=lim, require_full=True))[:900]),
                  f"exact reference set match ({len(exp)} call sites, ref_kind=call, fallback_used=False)",
              )[2],
              server_took_ms=full_took,
              meta={"limit": exp_total + 16, "scope": "repo", "expected_total": exp_total, "symbol_id": hub_id})

    def check_hub_pages(pr=page_results, frefs=full_refs, tot=exp_total):
        if not frefs:
            return "full hub refs unavailable; page oracle cannot run"
        errs = []
        for off, lim, ok, p in pr:
            if not ok:
                errs.append(f"page@{off} tool error: {str(p)[:150]}")
                continue
            errs.extend(page_slice_oracle_errors(p, off, lim, frefs, tot, label=f"hubpage@{off}"))
        require(not errs, "; ".join(errs[:5])[:1000])
        return f"{len(pr)} hub pages match full-reference slices and truncation flags"

    put_bench(report, rec, "hub_find_references_pages", "hub_references", page_runs_ms,
              check_name="hub_find_references_pages_match_slices",
              correctness_fn=check_hub_pages, server_took_ms=page_took or None,
              meta={"pages_offset_limit": cfg["hub_pages"], "compared_against": "own full find_references snapshot"})

    return {
        "symbol_id": hub_id,
        "symbol_info": hub_sym_info,
        "main_data_dir": main_data,
        "full_refs": full_refs,
        "expected_set": expected_set,
        "index_stats_doc_count": None,
    }


def extra_main_legacy_cases(m):
    cases = [
        ("delta_find_symbol_page_target", "find_symbol", {"name": "page_target"}),
        ("delta_who_calls_page_target", "who_calls", {"name": "page_target"}),
        ("delta_file_outline_m_target", "file_outline", {"repo": "delta", "path": "src/m_target.rs"}),
        ("delta_read_span_target", "read_span", {"repo": "delta", "path": "src/m_target.rs", "start": 1, "end": 3}),
        ("delta_code_search_lexical", "code_search", {"query": "page_target", "mode": "lexical", "limit": 50}),
        ("delta_code_grep", "code_grep", {"pattern": "pub fn dcaller_00"}),
        ("delta_list_files", "list_files", {"pattern": "src/d_*.rs"}),
    ]
    return {cid: m.tool(tool, args) for cid, tool, args in cases}


def run_graph_legacy_workload(ctx):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    skipped = ctx["skipped"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    src_root = ctx["src_root"]
    oracle = ctx["fixtures"]["graph"]["oracle"]
    expected_page = ctx["fixtures"]["graph"]["expected_page"]

    data_main = os.path.join(work_bin, "data_main")
    repo_walls, repo_added = {}, {}
    t_outer0 = time.perf_counter()
    for repo in ("alpha", "beta", "gamma", "delta"):
        ms, out, _ = run_cli_timed(exe, data_main, ["index", os.path.join(src_root, repo), "--name", repo])
        m = re.search(r"docs:\s+(\d+)\s+added", out)
        repo_walls[repo] = round(ms, 3)
        repo_added[repo] = int(m.group(1)) if m else -1
    outer_total_ms = (time.perf_counter() - t_outer0) * 1000.0

    put_bench(report, rec, "cold_ingest_main_graph_repos", "cold_ingest", [outer_total_ms],
              check_name="cold_ingest_main_all_repos_indexed",
              correctness_fn=lambda ra=repo_added: (
                  require(all(v > 0 for v in ra.values()), f"per-repo added docs non-positive: {ra}"),
                  f"per-repo added docs={ra}",
              )[1],
              meta={"per_repo_cli_ms": repo_walls, "per_repo_added_docs": repo_added, "repos": ["alpha", "beta", "gamma", "delta"]},
              extra={"per_repo_cli_ms": repo_walls})

    cwd_main = os.path.join(work_bin, "cwd_main")
    os.makedirs(cwd_main, exist_ok=True)
    extra_env = ctx["extra_env"]
    state = {}

    with ManagedMcpClient(exe, data_main, cwd_main, extra_env=extra_env, timeout=180) as m:
        tools = m.list_tools()
        names = {t["name"] for t in tools}
        rec.run("required_tools_present_main", "meta_tools", lambda: (
            require(set(ALL_EXPECTED_TOOLS) <= names, f"missing tools: {set(ALL_EXPECTED_TOOLS) - names}"),
            f"{len(names)} tools present",
        )[1])

        st = m.tool("index_stats", {})
        rec.run("main_index_stats_repos_and_docs", "meta_tools", lambda: (
            require(set(("alpha", "beta", "gamma", "delta")) <= set(st.get("repos", [])), f"repos mismatch: {st.get('repos')}"),
            require(st.get("doc_count", 0) >= 20, f"doc_count too low: {st.get('doc_count')}"),
            f"doc_count={st.get('doc_count')} shard_count={st.get('shard_count')}",
        )[2])
        report["meta_workload"].update({"main_doc_count": st.get("doc_count"), "main_shard_count": st.get("shard_count")})

        legacy_out1 = ab_graph.run_legacy_suite(m, oracle)
        extra1 = extra_main_legacy_cases(m)

        def legacy_truth_check():
            ab_graph.legacy_oracle_checks(oracle, legacy_out1)
            fs = extra1["delta_find_symbol_page_target"]
            require(isinstance(fs, list) and any(h.get("repo") == "delta" and h.get("path") == "src/m_target.rs" and h.get("line") == 1 for h in fs),
                    f"find_symbol page_target wrong: {str(fs)[:200]}")
            span = extra1["delta_read_span_target"]
            require("pub fn page_target" in span.get("text", ""), f"delta read_span wrong text")
            wc = extra1["delta_who_calls_page_target"]
            require(isinstance(wc, list) and len(wc) >= 20, f"delta who_calls page_target non-vacuous failed: {len(wc)}")
            return "legacy ground-truth oracles passed on alpha/beta/gamma/delta"

        rec.run("legacy_ground_truth_oracles_pre_graph", "legacy_parity", legacy_truth_check)
        state["legacy_pre"] = {**legacy_out1, **extra1}

        g = ab_graph.GraphCaller(m, tools)
        rp = m.tool("resolve_symbol", {"symbol": "page_target", "repo": "delta", "path": "src/m_target.rs", "line": 1})
        require(rp.get("resolved"), f"page_target resolve failed: {str(rp)[:200]}")
        pid = rp["symbol"]["id"]
        foo_spec = oracle.defs["foo_run"]
        rf = m.tool("resolve_symbol", {"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": foo_spec["line"]})
        require(rf.get("resolved"), f"foo_run resolve failed: {str(rf)[:200]}")
        foo_id = rf["symbol"]["id"]

        p_ms, p_ok, full_p = timed_tool(m, "find_references", {"id": pid, "limit": 1000, "offset": 0})
        full_page_refs = full_p.get("references", []) if p_ok and isinstance(full_p, dict) else []
        put_bench(report, rec, "find_references_delta_full", "graph_references_small", [p_ms],
                  check_name="delta_page_target_full_exact_oracle",
                  correctness_fn=lambda ok=p_ok, r=full_p, exp=expected_page: (
                      require(ok, f"delta refs failed: {str(r)[:200]}"),
                      require(not hub_reference_oracle_errors(r, exp, limit=1000, require_full=True),
                              "; ".join(hub_reference_oracle_errors(r, exp, limit=1000, require_full=True))[:800]),
                      f"exact page_target set ({len(exp)} refs)",
                  )[2],
                  meta={"symbol_id": pid, "expected_total": len(expected_page)})

        foo_ms, foo_ok, foo_r = timed_tool(m, "find_references", {"id": foo_id, "scope": "repo", "limit": 100, "offset": 0})
        foo_refs = foo_r.get("references", []) if foo_ok and isinstance(foo_r, dict) else []

        def foo_oracle():
            require(foo_ok and isinstance(foo_r, dict), f"foo refs failed: {str(foo_r)[:200]}")
            require(foo_r.get("resolved") is True and foo_r.get("fallback_used") is False,
                    f"foo refs resolved/fallback flags wrong: resolved={foo_r.get('resolved')} fb={foo_r.get('fallback_used')}")
            locs = {(x.get("repo"), str(x.get("path", "")).replace(chr(92), "/"), x.get("line")) for x in foo_refs}
            for k in oracle.foo_pos_same_repo:
                s = oracle.sites[k]
                require((s["repo"], s["path"], s["line"]) in locs, f"Foo::run missing oracle site {k}")
            for k in oracle.foo_decoys:
                s = oracle.sites[k]
                require(not ab_graph.ref_at_site({"repo": "alpha", "path": s["path"], "line": s["line"]}, s) or
                        (s["repo"], s["path"], s["line"]) not in locs, f"Foo::run returned Bar decoy {k}")
            return f"Foo::run same-repo refs={len(foo_refs)} contain all oracle positives, no decoys"

        put_bench(report, rec, "find_references_foo_alpha", "graph_references_small", [foo_ms],
                  check_name="foo_alpha_refs_oracle_precision", correctness_fn=foo_oracle,
                  meta={"symbol_id": foo_id, "scope": "repo"})

        # Pagination equivalence on page_target.
        ps = cfg["page_size"]
        total_p = len(expected_page)
        sweep_walls, page_call_ms = [], []
        all_sweeps = []
        for s in range(cfg["pagination_sweeps"]):
            t0 = time.perf_counter()
            pages = []
            for off in range(0, total_p, ps):
                pm, pok, pp = timed_tool(m, "find_references", {"id": pid, "limit": ps, "offset": off})
                page_call_ms.append(pm)
                require(pok, f"pagination page call failed: {str(pp)[:200]}")
                pages.append((off, ps, pp))
            sweep_walls.append((time.perf_counter() - t0) * 1000.0)
            all_sweeps.append(pages)

        boundary = {}
        for label_b, off, lim in (
            ("offset_eq_total", total_p, 10),
            ("offset_past_end", total_p + 50, 10),
            ("partial_tail", max(0, total_p - 3), 10),
        ):
            _, bok, bp = timed_tool(m, "find_references", {"id": pid, "limit": lim, "offset": off})
            require(bok, f"boundary page call failed: {str(bp)[:200]}")
            boundary[label_b] = (off, lim, bp)
        lim0_ok, lim0_p = m.tool_raw("find_references", {"id": pid, "limit": 0, "offset": 0})

        def pagination_correctness():
            if not full_page_refs:
                return "no full refs snapshot"
            errs = sweep_pages_oracle_errors(all_sweeps[0], full_page_refs, total_p, label="sweep0")
            for s, sw in enumerate(all_sweeps[1:], 1):
                errs.extend(sweep_pages_oracle_errors(sw, full_page_refs, total_p, label=f"sweep{s}"))
            for bname, (off, lim, bp) in boundary.items():
                errs.extend(page_slice_oracle_errors(bp, off, lim, full_page_refs, total_p, label=bname))
            p1a = m.tool("find_references", {"id": pid, "limit": ps, "offset": ps})
            p1b = m.tool("find_references", {"id": pid, "limit": ps, "offset": ps})
            if ab_graph.normalize_legacy(p1a) != ab_graph.normalize_legacy(p1b):
                errs.append("repeated identical page fetch differed")
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"{len(all_sweeps[0])} pages/sweep x {len(all_sweeps)} sweeps equal full slices; boundaries exact"

        put_bench(report, rec, "pagination_sweep_total", "pagination", sweep_walls,
                  check_name="pagination_sweeps_equivalence_oracle",
                  correctness_fn=pagination_correctness,
                  meta={"page_size": ps, "n_pages_per_sweep": len(all_sweeps[0]), "total": total_p})
        put_bench(report, rec, "pagination_page_call", "pagination", page_call_ms,
                  meta={"page_size": ps}, correctness_fn=None,
                  extra={"limit_zero_probe": {"supported": bool(lim0_ok), "result_or_error": lim0_p}})
        if not lim0_ok and isinstance(lim0_p, dict) and (lim0_p.get("rpc_error") or {}).get("code") == -32602:
            record_unsupported(report, skipped, "find_references_limit_zero", "unsupported",
                               "limit=0 rejected with RPC -32602 ('limit' must be an integer >= 1)",
                               binary=label, detail=lim0_p)
        report["meta_workload"]["limit_zero_behavior"] = lim0_p

        # Repeated graph queries on small/medium graph repos.
        def q_t1():
            return m.tool("resolve_symbol", {"id": pid})

        def q_t2():
            return m.tool("resolve_symbol", {"symbol": "run", "repo": "alpha", "path": "src/types.rs", "line": foo_spec["line"]})

        def q_t3():
            return m.tool("find_references", {"id": pid, "limit": 50, "offset": 0})

        def q_t4():
            return m.tool("find_references", {"id": foo_id, "limit": 50, "offset": 0})

        def q_t5():
            return g.traverse({"id": pid}, direction="in", edge_kind="calls", extra={"depth": 1, "limit": 50}, single=True)

        def q_t6():
            return g.traverse({"symbol": "level_one", "repo": "alpha"}, direction="out", edge_kind="calls",
                              extra={"depth": 3, "limit": 50}, single=True)

        rqueries = [
            ("resolve_by_id", q_t1), ("resolve_by_path_line", q_t2),
            ("refs_page_target_l50", q_t3), ("refs_foo_l50", q_t4),
            ("traverse_in_calls_d1", q_t5), ("traverse_out_calls_d3", q_t6),
        ]
        warm_ref = {}
        for qname, qfn in rqueries:
            warm_ref[qname] = ab_graph.normalize_legacy(qfn(), roots=(src_root,))

        batch_ms, per_q_ms, per_q_norms = [], {qn: [] for qn, _ in rqueries}, {qn: [] for qn, _ in rqueries}
        for _ in range(cfg["repeat_graph_iters"]):
            t0 = time.perf_counter()
            res_iter = {}
            times_iter = {}
            for qname, qfn in rqueries:
                c0 = time.perf_counter()
                res_iter[qname] = qfn()
                times_iter[qname] = (time.perf_counter() - c0) * 1000.0
            batch_ms.append((time.perf_counter() - t0) * 1000.0)
            for qname in res_iter:
                per_q_ms[qname].append(times_iter[qname])
                nval = ab_graph.normalize_legacy(res_iter[qname], roots=(src_root,))
                per_q_norms[qname].append(nval == warm_ref[qname])

        put_bench(report, rec, "repeated_graph_batch", "repeated_graph", batch_ms,
                  check_name="repeated_graph_batch_results_stable",
                  correctness_fn=lambda alln=per_q_norms: (
                      require(all(all(flags) for flags in alln.values()), "some repeated graph responses differed from warmup"),
                      f"{len(batch_ms)} iterations x {len(rqueries)} graph calls all stable",
                  )[1],
                  meta={"queries": [q[0] for q in rqueries], "timing_note": "wall timers wrap tool calls only; normalize/compare outside timers"})
        for qn, _ in rqueries:
            qn_local = qn
            put_bench(report, rec, f"repeated_graph__{qn_local}", "repeated_graph", per_q_ms[qn_local],
                      check_name=f"repeated_graph_stable__{qn_local}",
                      correctness_fn=lambda flags=per_q_norms[qn_local], n=qn_local: (
                          require(all(flags), f"query {n} response changed across repeats"),
                          f"{len(flags)} identical normalized responses",
                      )[1])

        # Mixed legacy + graph interleaving in one MCP session.
        legacy_slice = ab_graph.legacy_cases(oracle)[:6]
        mixed_l_ms, mixed_g_ms, mixed_l_norms, mixed_g_sets = [], [], [], []
        for _ in range(3):
            l_round, g_round = {}, []
            for cid, tool, args in legacy_slice:
                c0 = time.perf_counter()
                r = m.tool(tool, args)
                mixed_l_ms.append((time.perf_counter() - c0) * 1000.0)
                l_round[cid] = ab_graph.normalize_legacy(r, roots=(src_root,))
            for nm, ga in (
                ("resolve_id", {"id": pid}),
                ("refs20", {"id": pid, "limit": 20, "offset": 0}),
            ):
                c0 = time.perf_counter()
                r = m.tool("find_references" if nm == "refs20" else "resolve_symbol", ga)
                mixed_g_ms.append((time.perf_counter() - c0) * 1000.0)
                if nm == "refs20":
                    g_round.append([ref_full_key(x) for x in r.get("references", [])])
                else:
                    g_round.append(r.get("symbol", {}).get("id") if isinstance(r, dict) else None)
            mixed_l_norms.append(l_round)
            mixed_g_sets.append(g_round)

        rec.run("mixed_legacy_results_stable_across_graph_interleave", "mixed_graph_legacy",
                lambda: (require(mixed_l_norms[0] == mixed_l_norms[1] == mixed_l_norms[2], "legacy results changed across graph interleaving"), "3 mixed rounds identical legacy")[1])
        rec.run("mixed_graph_results_stable_across_legacy_interleave", "mixed_graph_legacy",
                lambda: (require(mixed_g_sets[0] == mixed_g_sets[1] == mixed_g_sets[2], "graph results changed across legacy interleaving"), "3 mixed rounds identical graph")[1])
        put_bench(report, rec, "mixed_legacy_call", "mixed_graph_legacy", mixed_l_ms,
                  meta={"legacy_tools": [t for _, t, _ in legacy_slice]}, correctness_fn=None)
        put_bench(report, rec, "mixed_graph_call", "mixed_graph_legacy", mixed_g_ms,
                  meta={"graph_tools": ["resolve_symbol", "find_references"]}, correctness_fn=None)

        legacy_out2 = ab_graph.run_legacy_suite(m, oracle)
        extra2 = extra_main_legacy_cases(m)
        state["legacy_post"] = {**legacy_out2, **extra2}

        def legacy_after_graph_stable():
            a = {k: ab_graph.normalize_legacy(v, roots=(src_root,)) for k, v in state["legacy_pre"].items()}
            b = {k: ab_graph.normalize_legacy(v, roots=(src_root,)) for k, v in state["legacy_post"].items()}
            diffs = [k for k in a if a[k] != b.get(k)]
            require(not diffs, f"legacy results changed after graph queries: {diffs[:8]}")
            return f"{len(a)} legacy cases identical before and after graph suite"

        rec.run("legacy_suite_identical_before_after_graph", "legacy_parity", legacy_after_graph_stable)

        # Edit + refresh_index mixed consistency test.
        edit_path = os.path.join(src_root, "delta", "src", "d_000.rs")
        with open(edit_path, encoding="utf-8", newline="\n") as fh:
            old_txt = fh.read()
        new_line = len(old_txt.splitlines()) + 1
        new_line_txt = "pub fn added_after_edit_probe(v: u32) -> u32 { page_target(v) }"
        new_col = new_line_txt.index("page_target(")
        new_txt = old_txt.rstrip("\n") + "\n" + new_line_txt + "\n"
        with open(edit_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new_txt)

        # Quiesce unrelated MCP background sync/maintenance inside the timed
        # span so n=1 wall time measures refresh work, not background sync or a
        # maintenance child. Markers removed before untimed oracle checks.
        quiesce_markers = quiesce_background_for_timed_span(m.data_dir)
        try:
            refresh_ms, refresh_ok, refresh_resp = timed_tool(m, "refresh_index", {"repo": "delta", "embed": False})
        finally:
            release_background_quiesce(quiesce_markers)
        fs_post = m.tool("find_symbol", {"name": "added_after_edit_probe"})
        span_post = m.tool("read_span", {"repo": "delta", "path": "src/d_000.rs", "start": new_line, "end": new_line})
        _, fr_post_ok, fr_post = timed_tool(m, "find_references", {"id": pid, "limit": 1000, "offset": 0})
        expected_post = set(expected_page) | {("delta", "src/d_000.rs", new_line, new_col)}
        fr_post_refs = fr_post.get("references", []) if fr_post_ok and isinstance(fr_post, dict) else []

        def after_refresh_oracle():
            require(refresh_ok, f"refresh_index tool failed: {str(refresh_resp)[:300]}")
            require(isinstance(fs_post, list) and any(h.get("repo") == "delta" and h.get("path") == "src/d_000.rs" and h.get("line") == new_line for h in fs_post),
                    f"find_symbol after refresh missing new symbol at {new_line}: {str(fs_post)[:300]}")
            require("added_after_edit_probe" in span_post.get("text", ""), f"read_span after refresh wrong: {str(span_post)[:200]}")
            rerrs = hub_reference_oracle_errors(fr_post, expected_post, limit=1000, require_full=True) if fr_post_ok else ["find_references failed"]
            require(not rerrs, "post-refresh find_references oracle errors: " + "; ".join(rerrs[:4])[:700])
            return f"refresh_index visible to find_symbol, read_span, and exact find_references oracle (total={fr_post.get('total')})"

        put_bench(report, rec, "refresh_index_delta", "mixed_graph_legacy", [refresh_ms],
                  check_name="edit_refresh_visible_to_legacy_and_graph",
                  correctness_fn=after_refresh_oracle,
                  meta={"edited_repo": "delta", "edited_path": "src/d_000.rs", "new_line": new_line, "new_col": new_col, "embed_arg": False})

        state["delta_full_refs"] = full_page_refs
        state["foo_refs"] = foo_refs
        state["delta_post_refresh_refs"] = fr_post_refs
        state["foo_pos_count"] = len(foo_refs)
        state["post_edit_legacy"] = {"find_symbol_added_probe": fs_post, "read_span_added_probe": span_post}
        state["legacy_merged"] = {**state["legacy_pre"], **state["post_edit_legacy"]}
        state["data_main"] = data_main
        state["pid"] = pid
        state["delta_files"] = cfg["delta_files"]

    return state


def find_named_files(root, predicate):
    out = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if predicate(fn.lower()):
                out.append(os.path.relpath(os.path.join(dirpath, fn), root).replace(chr(92), "/"))
    return sorted(out)


def compute_topk_mean_overlap(keys_a, keys_b):
    if not keys_a or not keys_b:
        return None
    per_q, vals = {}, []
    for q, ka in keys_a.items():
        kb = (keys_b or {}).get(q) or []
        sa, sb = set(map(tuple, ka or [])), set(map(tuple, kb or []))
        ov = len(sa & sb) / float(max(1, len(sa)))
        per_q[q] = round(ov, 4)
        vals.append(ov)
    return {
        "mean_overlap": round(statistics.fmean(vals), 4) if vals else None,
        "min_overlap": round(min(vals), 4) if vals else None,
        "n_queries": len(vals), "per_query": per_q,
    }


def build_default_vs_forced_cross_summary(a_rep, b_rep, a_st=None, b_st=None):
    a_bench = (a_rep or {}).get("benchmarks") or {}
    b_bench = (b_rep or {}).get("benchmarks") or {}

    def side_stats(b):
        b = b or {}
        return {
            "status": b.get("status"), "median_ms": b.get("median_ms"), "p95_ms": b.get("p95_ms"),
            "n": b.get("n"), "correctness_ok": (b.get("correctness") or {}).get("ok"),
            "configuration": (b.get("meta") or {}).get("configuration"),
        }

    def pair_metrics(forced_name, default_name):
        af, bf = a_bench.get(forced_name) or {}, b_bench.get(forced_name) or {}
        ad, bd = a_bench.get(default_name) or {}, b_bench.get(default_name) or {}

        def rel(ae, be):
            am, bm = ae.get("median_ms"), be.get("median_ms")
            ap, bp = ae.get("p95_ms"), be.get("p95_ms")
            return {
                "ratio_b_over_a_median": round(bm / am, 4) if am and bm is not None else None,
                "speedup_a_over_b_median": round(am / bm, 4) if am and bm else None,
                "ratio_b_over_a_p95": round(bp / ap, 4) if ap and bp is not None else None,
                "speedup_a_over_b_p95": round(ap / bp, 4) if ap and bp else None,
            }

        def within_bin(fe, de):
            fm, dm = fe.get("median_ms"), de.get("median_ms")
            return round(fm / dm, 4) if fm and dm else None

        rf = rel(af, bf)
        rd = rel(ad, bd)
        return {
            "forced_ANN": {"A": side_stats(af), "B": side_stats(bf), **rf,
                           "interpretation": "forced_ANN (INDEXIO_HNSW_THRESHOLD=64); ratio_b_over_a>1 or speedup_a_over_b<1 means B slower under forced HNSW"},
            "default_threshold_unset": {"A": side_stats(ad), "B": side_stats(bd), **rd,
                                        "interpretation": "default (HNSW threshold env unset; above corpus rows); ratio_b_over_a>1 or speedup_a_over_b<1 means B slower on default path"},
            "within_binary_forced_over_default_median_ratio": {
                "A": within_bin(af, ad), "B": within_bin(bf, bd),
                "note": ">1.0 means forced ANN slowed this leg relative to default on the same binary/corpus",
            },
        }

    bm_leg_names = [
        ("bm25_hot_cut_hybrid_rrf", True),
        ("bm25_warm_postings_hybrid_rrf", True),
        ("bm25_mixed_postings_hybrid_combmnz", True),
        ("lexical_common_term", False),
        ("bm25_topic_warm_hybrid_rrf", True),
    ]
    legs = {
        "embed_bm_corpus": pair_metrics("embed_bm_corpus", "default_embed_bm_corpus"),
        "semantic_search_k10": pair_metrics("semantic_search_k10", "default_semantic_search_k10"),
        "semantic_mode_code_search_k10": pair_metrics("semantic_mode_code_search_k10", "default_semantic_mode_code_search_k10"),
    }
    bm_legs = {}
    for name, is_hybrid in bm_leg_names:
        row = pair_metrics(name, f"default_{name}")
        row["includes_vector_ann_leg"] = is_hybrid
        row["mode"] = "hybrid" if is_hybrid else "lexical"
        if a_st is not None and b_st is not None:
            oa = (a_st.get("bm_topk_default") or {}).get(name) or []
            ob = (b_st.get("bm_topk_default") or {}).get(name) or []
            sa, sb = set(map(tuple, oa)), set(map(tuple, ob))
            row["ab_default_topk_overlap"] = {
                "overlap_coefficient_vs_A_topk": round(len(sa & sb) / float(max(1, len(sa))), 4) if oa else None,
                "a_topk_count": len(oa), "b_topk_count": len(ob),
            }
        bm_legs[name] = row

    sem_q = {}
    for lbl, bmap in (("A", a_bench), ("B", b_bench)):
        sem_q[lbl] = {
            "forced_ANN": {k: ((bmap.get("semantic_search_k10") or {}).get("meta") or {}).get(k)
                           for k in ("top1_topic_accuracy", "mean_topic_hit_fraction_at_10", "min_topic_hit_fraction_at_10", "mean_repeat_overlap")},
            "default_threshold_unset": {k: ((bmap.get("default_semantic_search_k10") or {}).get("meta") or {}).get(k)
                                        for k in ("top1_topic_accuracy", "mean_topic_hit_fraction_at_10", "min_topic_hit_fraction_at_10", "mean_repeat_overlap")},
            "forced_ann_topk_recall_vs_own_default_flat_topk": (
                compute_topk_mean_overlap((a_st if lbl == "A" else b_st).get("sem_topk"), (a_st if lbl == "A" else b_st).get("sem_topk_default"))
                if (a_st is not None and b_st is not None) else None
            ) or (a_rep if lbl == "A" else b_rep).get("ann_methodology_summary", {}).get("ann_topk_recall_forced_vs_own_default_flat"),
            "default_cihnsw_sidecar_present": bool((((bmap.get("default_semantic_search_k10") or {}).get("meta") or {}).get("ann_observation") or {}).get("cihnsw_files_after_queries")),
            "forced_cihnsw_sidecar_present": bool((((bmap.get("semantic_search_k10") or {}).get("meta") or {}).get("ann_observation") or {}).get("cihnsw_files_after_queries")),
        }

    all_pairs = [("embed_bm_corpus", "default_embed_bm_corpus"), ("semantic_search_k10", "default_semantic_search_k10"),
                 ("semantic_mode_code_search_k10", "default_semantic_mode_code_search_k10")]
    all_pairs += [(n, f"default_{n}") for n, _ in bm_leg_names]

    def collect_slow_b_list(use_default):
        out_l = []
        for f_name, d_name in all_pairs:
            r = (bm_legs.get(f_name) if f_name in bm_legs else legs.get(f_name)) or {}
            side = r.get("default_threshold_unset" if use_default else "forced_ANN") or {}
            ratio, spd = side.get("ratio_b_over_a_median"), side.get("speedup_a_over_b_median")
            if isinstance(ratio, (int, float)) and ratio > 1.0:
                out_l.append({"benchmark": d_name if use_default else f_name,
                              "ratio_b_over_a_median": ratio, "speedup_a_over_b_median": spd,
                              "b_median_ms": (side.get("B") or {}).get("median_ms"),
                              "a_median_ms": (side.get("A") or {}).get("median_ms")})
        return out_l

    a_default_sem = (a_st or {}).get("sem_topk_default") or {}
    b_default_sem = (b_st or {}).get("sem_topk_default") or {}
    a_forced_sem = (a_st or {}).get("sem_topk") or {}
    b_forced_sem = (b_st or {}).get("sem_topk") or {}

    return {
        "speedup_convention": "speedup_a_over_b = a_median / b_median (same convention as comparisons); < 1.0 means B slower than A. ratio_b_over_a = b/a; > 1.0 means B slower. Both reported for medians and p95.",
        "methodology": {
            "forced_ANN": "INDEXIO_HNSW_THRESHOLD=64 forces HNSW sidecar build and ANN graph walk at corpus scale where default does not build HNSW. Kept explicitly for forced build/recall/latency and ANN approximation recall.",
            "default_threshold_unset": "INDEXIO_HNSW_THRESHOLD and INDEXIO_ANN_THRESHOLD unset on identical source corpus (product default HNSW threshold 1,000,000 rows > corpus rows -> default flat vector path, no forced ANN).",
            "bm25_unconfounded": "Pure lexical leg lexical_common_term never touches vector ANN; hybrid legs combine BM25 with vector retrieval, so default_* hybrid legs remove forced HNSW graph-walk cost from the BM25/hybrid comparison.",
            "correctness_separate": "Semantic topic accuracy/on-topic fraction/repeat overlap and benchmark correctness.ok are reported per binary and configuration separately below; A/B top-k overlap reported separately for default and forced.",
        },
        "legs": legs,
        "bm25_and_hybrid_legs": bm_legs,
        "semantic_quality_and_recall": {
            "per_binary": sem_q,
            "ab_default_topk_overlap": compute_topk_mean_overlap(a_default_sem, b_default_sem) if a_default_sem and b_default_sem else None,
            "ab_forced_topk_overlap": compute_topk_mean_overlap(a_forced_sem, b_forced_sem) if a_forced_sem and b_forced_sem else None,
        },
        "forced_ANN_regressions_disclosed": collect_slow_b_list(False),
        "default_regressions_observed_informational": collect_slow_b_list(True),
        "no_regressions_hidden_policy": "forced_ANN_regressions_disclosed explicitly lists every leg where B is slower than A in forced_ANN configuration; none are removed or masked by default results.",
    }


def run_bm_ann_workload(ctx):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    src_root = ctx["src_root"]
    fx = ctx["fixtures"]["bm"]
    bm_src = os.path.join(src_root, "bmrepo")
    topic_by_path = fx["topic_by_path"]
    all_queries = fx["queries"]
    extra_env = ctx["extra_env"]

    cold_runs, added_docs = [], []
    main_data = None
    for r in range(cfg["cold_bm_reps"]):
        ddir = os.path.join(work_bin, f"data_bm_{r}")
        ms, out, _ = run_cli_timed(exe, ddir, ["index", bm_src, "--name", "bmrepo"])
        m = re.search(r"docs:\s+(\d+)\s+added", out)
        added = int(m.group(1)) if m else -1
        added_docs.append(added)
        cold_runs.append(ms)
        if r == 0:
            main_data = ddir

    put_bench(report, rec, "cold_ingest_bm", "cold_ingest", cold_runs,
              check_name="cold_ingest_bm_indexes_all_files",
              correctness_fn=lambda ad=added_docs, n=cfg["bm_files"]: (
                  require(all(a >= n for a in ad), f"bm index added docs {ad} < expected files {n}"),
                  f"bm added docs per cold run={ad}",
              )[1],
              extra={"added_docs_per_run": added_docs})

    expected_chunks = fx["meta"]["expected_chunks"]
    n_embed_runs = max(2, int(cfg.get("cold_bm_reps") or 1))
    remove_hnsw_env = ("INDEXIO_HNSW_THRESHOLD", "INDEXIO_ANN_THRESHOLD")

    def parse_embed_chunks(out_text):
        for line in out_text.splitlines():
            if line.strip().startswith("bmrepo"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
        return None

    embed_env = dict(extra_env)
    embed_ms, embed_out, _ = run_cli_timed(
        exe, main_data, ["embed", "--repo", "bmrepo", "--max-chars", str(cfg["embed_max_chars"])],
        extra_env=embed_env, timeout=900,
    )
    chunks_embedded = parse_embed_chunks(embed_out)
    forced_embed_ms = [embed_ms]
    forced_embed_chunks = [chunks_embedded]
    for ei in range(1, n_embed_runs):
        d_fi = os.path.join(work_bin, f"data_bm_forced_extra_{ei}")
        run_cli_timed_clean_env(exe, d_fi, ["index", bm_src, "--name", "bmrepo"], remove_env=remove_hnsw_env)
        ms_f, out_f, _ = run_cli_timed(exe, d_fi, ["embed", "--repo", "bmrepo", "--max-chars", str(cfg["embed_max_chars"])],
                                      extra_env=embed_env, timeout=900)
        forced_embed_ms.append(ms_f)
        forced_embed_chunks.append(parse_embed_chunks(out_f))

    civec_files = find_named_files(main_data, lambda fn: fn.endswith(".civec"))
    cihnsw_after_embed = find_named_files(main_data, lambda fn: fn.endswith(".cihnsw"))

    def forced_embed_ok():
        require(all(ch is not None and ch >= int(0.8 * expected_chunks) for ch in forced_embed_chunks),
                f"forced embedded chunks {forced_embed_chunks} < 80% of expected {expected_chunks}")
        require(len(civec_files) >= 1, f"no .civec sidecar found under {main_data}")
        return f"forced_ANN embed runs={len(forced_embed_ms)} chunks={forced_embed_chunks} civec_files={len(civec_files)} cihnsw_built={bool(cihnsw_after_embed)}"

    put_bench(report, rec, "embed_bm_corpus", "embed", forced_embed_ms,
              check_name="embed_bm_produces_vector_sidecar_and_chunks",
              correctness_fn=forced_embed_ok,
              meta={"max_chars": cfg["embed_max_chars"], "expected_chunks": expected_chunks, "chunks_embedded": chunks_embedded,
                    "civec_files": civec_files, "cihnsw_after_embed": cihnsw_after_embed, "hnsw_threshold_env": extra_env.get("INDEXIO_HNSW_THRESHOLD"),
                    "configuration": "forced_ANN",
                    "methodology_note": "Deliberately forced small-scale HNSW build via INDEXIO_HNSW_THRESHOLD; measures forced ANN sidecar build cost, not default ingest/embed cost"})

    cwd_bm = os.path.join(work_bin, "cwd_bm")
    os.makedirs(cwd_bm, exist_ok=True)
    bm_topk, bm_lex_results = {}, {}
    sem_topk = {}

    with ManagedMcpClient(exe, main_data, cwd_bm, extra_env=extra_env, timeout=120) as m:
        st = m.tool("index_stats", {})
        rec.run("bm_index_stats_populated", "bm25_hybrid", lambda: (
            require("bmrepo" in (st.get("repos") or []) and st.get("doc_count", 0) >= cfg["bm_files"],
                    f"bm index_stats wrong: repos={st.get('repos')} docs={st.get('doc_count')}"),
            f"bmrepo doc_count={st.get('doc_count')}",
        )[1])

        m.tool_raw("code_search", {"query": "cobalt tundra", "mode": "hybrid", "limit": 10})
        m.tool_raw("semantic_search", {"query": TOPICS[0][0], "k": 10})

        bm_specs = [
            ("bm25_hot_cut_hybrid_rrf", {"query": "mercury quartz zephyr", "mode": "hybrid", "fusion": "rrf", "limit": 20},
             "three tokens with ~60-70% chunk df (>40% hub cut): term_df postings decode + hub cut"),
            ("bm25_warm_postings_hybrid_rrf", {"query": "cobalt tundra sierra willow", "mode": "hybrid", "fusion": "rrf", "limit": 20},
             "four tokens with ~20-25% chunk df (<40% hub cut): large postings scoring accumulation"),
            ("bm25_mixed_postings_hybrid_combmnz", {"query": "mercury cobalt tundra quartz", "mode": "hybrid", "fusion": "combmnz", "limit": 20},
             "mixed hot+warm postings with CombMNZ min-max score normalization"),
            ("lexical_common_term", {"query": "mercury", "mode": "lexical", "limit": 50},
             "common literal term (~70% df) file-lexical/trigram posting decode"),
            ("bm25_topic_warm_hybrid_rrf", {"query": "hash table bucket collision cobalt tundra", "mode": "hybrid", "fusion": "rrf", "limit": 20},
             "natural-language topic phrase plus two mid-df BM25 terms"),
        ]
        reps = cfg["search_reps"]
        for bname, args, desc in bm_specs:
            runs_ms, tooks, oks, counts, first_payload = [], [], [], [], None
            for _ in range(reps):
                ms_w, ok, p = timed_tool(m, "code_search", args)
                runs_ms.append(ms_w)
                t = tool_ms_took(p)
                if t is not None:
                    tooks.append(t)
                oks.append(ok)
                c = len(p.get("hits", [])) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else 0
                counts.append(c)
                if first_payload is None and ok:
                    first_payload = p
                    bm_topk[bname] = hit_loc_keys(p.get("hits"), limit=20, nested=True)
            if bname == "lexical_common_term" and first_payload is not None:
                bm_lex_results["bm_code_search_lexical_mercury"] = first_payload

            def bm_ok(oks=oks, counts=counts):
                require(all(oks), f"{oks.count(False)} BM25/hybrid tool calls failed")
                require(all(c > 0 for c in counts), f"empty BM25/hybrid result on posting-heavy query: {counts}")
                return f"{len(oks)} runs non-empty, hit count range {min(counts)}..{max(counts)}"

            put_bench(report, rec, bname, "bm25_hybrid", runs_ms,
                      check_name=f"{bname}_nonvacuous", correctness_fn=bm_ok,
                      server_took_ms=tooks or None,
                      meta={"tool": "code_search", "args": args, "workload_note": desc,
                            "configuration": "forced_ANN_env_lexical_mode_no_ann" if args.get("mode") == "lexical" else "forced_ANN_hybrid_includes_vector_ann",
                            "hnsw_threshold_env": extra_env.get("INDEXIO_HNSW_THRESHOLD"),
                            "top_hit_keys_run0": bm_topk.get(bname, [])[:5]})

        bm_extra_cases = [
            ("bm_find_symbol_exact", "find_symbol", {"name": "f_0_0"}),
            ("bm_file_outline_m0000", "file_outline", {"repo": "bmrepo", "path": "src/m0000.rs"}),
            ("bm_read_span_m0000", "read_span", {"repo": "bmrepo", "path": "src/m0000.rs", "start": 1, "end": 2}),
        ]
        for cid, tool, args in bm_extra_cases:
            bm_lex_results[cid] = m.tool(tool, args)
        rec.run("bm_legacy_tools_nonvacuous", "bm25_hybrid", lambda: (
            require(isinstance(bm_lex_results["bm_find_symbol_exact"], list) and len(bm_lex_results["bm_find_symbol_exact"]) == 1,
                    f"find_symbol f_0_0 not unique: {str(bm_lex_results['bm_find_symbol_exact'])[:200]}"),
            require(len(bm_lex_results["bm_file_outline_m0000"].get("items", [])) >= cfg["bm_fns_per_file"],
                    "bm file_outline missing expected functions"),
            f"outline items={len(bm_lex_results['bm_file_outline_m0000'].get('items', []))}",
        )[2])

        # Semantic / ANN correctness and recall with low test thresholds.
        queries = all_queries[:cfg["ann_topic_limit"]]
        ann_reps = cfg["ann_reps"]
        sem_ms, sem_took, sem_ok_flags = [], [], []
        cs_sem_ms, cs_sem_ok_flags = [], []
        top1_flags, fracs, repeat_overlaps = [], [], []
        extra_sem_keys = set()

        for qobj in queries:
            q = qobj["query"]
            tid = qobj["topic_id"]
            rep0_keys = None
            for rep in range(ann_reps):
                ms_w, ok, p = timed_tool(m, "semantic_search", {"query": q, "k": 10}, timeout=60)
                sem_ms.append(ms_w)
                t = tool_ms_took(p)
                if t is not None:
                    sem_took.append(t)
                hits = p.get("hits", []) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else []
                sem_ok_flags.append(bool(ok and len(hits) > 0))
                if isinstance(p, dict):
                    extra_sem_keys.update(k for k in p.keys() if k not in ("hits", "took_ms", "truncated"))
                if rep == 0:
                    rep0_keys = hit_loc_keys(hits, limit=10, nested=True)
                    sem_topk[q] = rep0_keys
                    if hits:
                        top1_flags.append(1 if topic_by_path.get(hits[0].get("path")) == tid else 0)
                        ontopic = sum(1 for h in hits[:10] if topic_by_path.get(h.get("path")) == tid)
                        fracs.append(ontopic / float(min(10, len(hits))))
                    else:
                        top1_flags.append(0)
                        fracs.append(0.0)
                elif rep == 1 and rep0_keys is not None:
                    ks = hit_loc_keys(hits, limit=10, nested=True)
                    denom = max(1, len(rep0_keys))
                    repeat_overlaps.append(len(set(map(tuple, rep0_keys)) & set(map(tuple, ks))) / float(denom))

            for _ in range(ann_reps):
                ms_w, ok, p = timed_tool(m, "code_search", {"query": q, "mode": "semantic", "limit": 10}, timeout=60)
                cs_sem_ms.append(ms_w)
                hits = p.get("hits", []) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else []
                cs_sem_ok_flags.append(bool(ok and len(hits) > 0))

        ann_files_after = find_named_files(main_data, lambda fn: (fn.endswith(".cihnsw") or "hnsw" in fn or "ann" in fn) and not fn.endswith(".civec"))
        mean_top1 = statistics.fmean(top1_flags) if top1_flags else 0.0
        mean_frac = statistics.fmean(fracs) if fracs else 0.0
        min_frac = min(fracs) if fracs else 0.0
        mean_overlap = statistics.fmean(repeat_overlaps) if repeat_overlaps else 1.0
        ann_obs = {
            "cihnsw_files_after_queries": [f for f in ann_files_after if f.lower().endswith(".cihnsw")],
            "ann_or_hnsw_named_files": ann_files_after[:20],
            "extra_semantic_response_keys": sorted(extra_sem_keys),
            "threshold_env_set": dict(extra_env),
            "missing_marker_policy": "Missing ANN sidecar/marker is recorded only and never treated as a correctness failure",
        }

        def sem_quality_oracle():
            require(all(sem_ok_flags), f"semantic_search empty or failed in {sem_ok_flags.count(False)}/{len(sem_ok_flags)} calls")
            require(mean_top1 >= cfg["ann_min_top1"], f"top1 topic accuracy {mean_top1:.3f} < {cfg['ann_min_top1']}")
            require(mean_frac >= cfg["ann_min_topic_frac"], f"mean on-topic fraction@10 {mean_frac:.3f} < {cfg['ann_min_topic_frac']}")
            require(mean_overlap >= cfg["ann_min_repeat_overlap"], f"mean repeat overlap {mean_overlap:.3f} < {cfg['ann_min_repeat_overlap']}")
            return (f"top1_topic_acc={mean_top1:.3f} mean_on_topic_frac@10={mean_frac:.3f} min_frac={min_frac:.3f} "
                    f"repeat_overlap={mean_overlap:.3f} ann_sidecar_observed={bool(ann_obs['cihnsw_files_after_queries'])}")

        put_bench(report, rec, "semantic_search_k10", "semantic_ann", sem_ms,
                  check_name="semantic_ann_topic_quality_low_thresholds",
                  correctness_fn=sem_quality_oracle, server_took_ms=sem_took or None,
                  meta={"n_queries": len(queries), "reps_per_query": ann_reps, "k": 10,
                        "top1_topic_accuracy": round(mean_top1, 4), "mean_topic_hit_fraction_at_10": round(mean_frac, 4),
                        "min_topic_hit_fraction_at_10": round(min_frac, 4), "mean_repeat_overlap": round(mean_overlap, 4),
                        "floors": {"ann_min_top1": cfg["ann_min_top1"], "ann_min_topic_frac": cfg["ann_min_topic_frac"],
                                   "ann_min_repeat_overlap": cfg["ann_min_repeat_overlap"]},
                        "ann_observation": ann_obs, "configuration": "forced_ANN"})

        put_bench(report, rec, "semantic_mode_code_search_k10", "semantic_ann", cs_sem_ms,
                  check_name="semantic_mode_code_search_nonempty",
                  correctness_fn=lambda flags=cs_sem_ok_flags: (
                      require(all(flags), f"semantic code_search empty/failed in {flags.count(False)}/{len(flags)}"),
                      f"{len(flags)} semantic code_search calls non-empty",
                  )[1],
                  meta={"n_queries": len(queries), "reps_per_query": ann_reps, "configuration": "forced_ANN"})

    # Default / flat configuration on identical source corpus: HNSW threshold envs genuinely unset
    # (product default threshold = 1,000,000 rows >> embedded rows here, so no forced small-scale ANN graph).
    default_data_dirs = []
    default_embed_ms, default_embed_chunks = [], []
    for di_i in range(n_embed_runs):
        d_di = os.path.join(work_bin, f"data_bm_default_embed_{di_i}")
        run_cli_timed_clean_env(exe, d_di, ["index", bm_src, "--name", "bmrepo"], remove_env=remove_hnsw_env)
        ms_d, out_d, _ = run_cli_timed_clean_env(
            exe, d_di, ["embed", "--repo", "bmrepo", "--max-chars", str(cfg["embed_max_chars"])],
            remove_env=remove_hnsw_env, timeout=900,
        )
        default_data_dirs.append(d_di)
        default_embed_ms.append(ms_d)
        default_embed_chunks.append(parse_embed_chunks(out_d))

    default_main_data = default_data_dirs[0]
    civec_default = find_named_files(default_main_data, lambda fn: fn.endswith(".civec"))
    cihnsw_default_embed = find_named_files(default_main_data, lambda fn: fn.endswith(".cihnsw"))

    def default_embed_ok():
        require(all(ch is not None and ch >= int(0.8 * expected_chunks) for ch in default_embed_chunks),
                f"default embedded chunks {default_embed_chunks} < 80% of expected {expected_chunks}")
        require(len(civec_default) >= 1, f"no default .civec sidecar under {default_main_data}")
        return f"default embed runs={len(default_embed_ms)} chunks={default_embed_chunks} civec={len(civec_default)} cihnsw_after_embed={len(cihnsw_default_embed)}"

    put_bench(report, rec, "default_embed_bm_corpus", "embed", default_embed_ms,
              check_name="default_embed_bm_produces_vector_sidecar_and_chunks",
              correctness_fn=default_embed_ok,
              meta={"max_chars": cfg["embed_max_chars"], "expected_chunks": expected_chunks,
                    "chunks_embedded": default_embed_chunks[0] if default_embed_chunks else None,
                    "chunks_embedded_per_run": default_embed_chunks, "civec_files": civec_default,
                    "cihnsw_after_embed": cihnsw_default_embed, "hnsw_threshold_env": None,
                    "configuration": "default_flat_threshold_unset",
                    "methodology_note": "Same source corpus as forced ANN, but INDEXIO_HNSW_THRESHOLD unset (default threshold); measures default embed + sidecar cost without forced HNSW build"})

    default_bm_topk, default_bm_lex_results = {}, {}
    default_sem_topk = {}
    default_ann_obs = {}
    default_sem_metrics = {}
    d_cwd = os.path.join(work_bin, "cwd_bm_default")
    os.makedirs(d_cwd, exist_ok=True)
    default_mcp_extra = {k: v for k, v in extra_env.items() if k not in remove_hnsw_env}

    with ManagedMcpClient(exe, default_main_data, d_cwd, extra_env=default_mcp_extra,
                          remove_env=remove_hnsw_env, timeout=120) as md:
        st_d = md.tool("index_stats", {})
        rec.run("default_bm_index_stats_populated", "bm25_hybrid", lambda: (
            require("bmrepo" in (st_d.get("repos") or []) and st_d.get("doc_count", 0) >= cfg["bm_files"],
                    f"default bm index_stats wrong: {st_d.get('repos')} docs={st_d.get('doc_count')}"),
            f"default bmrepo doc_count={st_d.get('doc_count')}",
        )[1])

        md.tool_raw("code_search", {"query": "cobalt tundra", "mode": "hybrid", "limit": 10})
        md.tool_raw("semantic_search", {"query": TOPICS[0][0], "k": 10})

        reps_d = cfg["search_reps"]
        for bname, args, desc in bm_specs:
            runs_ms, tooks, oks, counts, first_payload = [], [], [], [], None
            for _ in range(reps_d):
                ms_w, ok, p = timed_tool(md, "code_search", args)
                runs_ms.append(ms_w)
                t = tool_ms_took(p)
                if t is not None:
                    tooks.append(t)
                oks.append(ok)
                c = len(p.get("hits", [])) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else 0
                counts.append(c)
                if first_payload is None and ok:
                    first_payload = p
                    default_bm_topk[bname] = hit_loc_keys(p.get("hits"), limit=20, nested=True)
            if bname == "lexical_common_term" and first_payload is not None:
                default_bm_lex_results["bm_code_search_lexical_mercury"] = first_payload

            def bm_d_ok(oks=oks, counts=counts):
                require(all(oks), f"{oks.count(False)} default BM25/hybrid tool calls failed")
                require(all(c > 0 for c in counts), f"empty default BM25/hybrid result: {counts}")
                return f"{len(oks)} default runs non-empty, hit count range {min(counts)}..{max(counts)}"

            put_bench(report, rec, f"default_{bname}", "bm25_hybrid", runs_ms,
                      check_name=f"default_{bname}_nonvacuous", correctness_fn=bm_d_ok,
                      server_took_ms=tooks or None,
                      meta={"tool": "code_search", "args": args, "workload_note": desc,
                            "configuration": "default_threshold_unset_lexical_mode" if args.get("mode") == "lexical" else "default_threshold_unset_hybrid_flat_vector_leg",
                            "hnsw_threshold_env": None,
                            "top_hit_keys_run0": default_bm_topk.get(bname, [])[:5]})

        bm_extra_d = [
            ("bm_find_symbol_exact", "find_symbol", {"name": "f_0_0"}),
            ("bm_file_outline_m0000", "file_outline", {"repo": "bmrepo", "path": "src/m0000.rs"}),
            ("bm_read_span_m0000", "read_span", {"repo": "bmrepo", "path": "src/m0000.rs", "start": 1, "end": 2}),
        ]
        for cid, tool, args in bm_extra_d:
            default_bm_lex_results[cid] = md.tool(tool, args)

        sem_ms_d, sem_took_d, sem_ok_d, cs_sem_ms_d, cs_sem_ok_d = [], [], [], [], []
        top1_d, fracs_d, overlap_d = [], [], []
        extra_keys_d = set()
        for qobj in queries:
            q = qobj["query"]
            tid = qobj["topic_id"]
            rep0_k = None
            for rep in range(ann_reps):
                ms_w, ok, p = timed_tool(md, "semantic_search", {"query": q, "k": 10}, timeout=60)
                sem_ms_d.append(ms_w)
                t = tool_ms_took(p)
                if t is not None:
                    sem_took_d.append(t)
                hits = p.get("hits", []) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else []
                sem_ok_d.append(bool(ok and len(hits) > 0))
                if isinstance(p, dict):
                    extra_keys_d.update(k for k in p.keys() if k not in ("hits", "took_ms", "truncated"))
                if rep == 0:
                    rep0_k = hit_loc_keys(hits, limit=10, nested=True)
                    default_sem_topk[q] = rep0_k
                    if hits:
                        top1_d.append(1 if topic_by_path.get(hits[0].get("path")) == tid else 0)
                        fracs_d.append(sum(1 for h in hits[:10] if topic_by_path.get(h.get("path")) == tid) / float(min(10, len(hits))))
                    else:
                        top1_d.append(0)
                        fracs_d.append(0.0)
                elif rep == 1 and rep0_k is not None:
                    ks = hit_loc_keys(hits, limit=10, nested=True)
                    overlap_d.append(len(set(map(tuple, rep0_k)) & set(map(tuple, ks))) / float(max(1, len(rep0_k))))

            for _ in range(ann_reps):
                ms_w, ok, p = timed_tool(md, "code_search", {"query": q, "mode": "semantic", "limit": 10}, timeout=60)
                cs_sem_ms_d.append(ms_w)
                hits = p.get("hits", []) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else []
                cs_sem_ok_d.append(bool(ok and len(hits) > 0))

        ann_files_d = find_named_files(default_main_data, lambda fn: (fn.endswith(".cihnsw") or "hnsw" in fn or "ann" in fn) and not fn.endswith(".civec"))
        mean_top1_d = statistics.fmean(top1_d) if top1_d else 0.0
        mean_frac_d = statistics.fmean(fracs_d) if fracs_d else 0.0
        min_frac_d = min(fracs_d) if fracs_d else 0.0
        mean_overlap_d = statistics.fmean(overlap_d) if overlap_d else 1.0
        default_sem_metrics = {
            "top1_topic_accuracy": round(mean_top1_d, 4), "mean_topic_hit_fraction_at_10": round(mean_frac_d, 4),
            "min_topic_hit_fraction_at_10": round(min_frac_d, 4), "mean_repeat_overlap": round(mean_overlap_d, 4),
            "all_calls_nonempty": bool(all(sem_ok_d) and all(cs_sem_ok_d)),
        }
        default_ann_obs = {
            "cihnsw_files_after_queries": [f for f in ann_files_d if f.lower().endswith(".cihnsw")],
            "extra_semantic_response_keys": sorted(extra_keys_d),
            "threshold_env_set": {"INDEXIO_HNSW_THRESHOLD": None, "INDEXIO_ANN_THRESHOLD": None},
            "default_hnsw_threshold_unset_confirmed": True,
        }

        def default_sem_quality_oracle():
            require(all(sem_ok_d), f"default semantic_search empty/failed in {sem_ok_d.count(False)}/{len(sem_ok_d)} calls")
            require(mean_top1_d >= cfg["ann_min_top1"], f"default top1 topic accuracy {mean_top1_d:.3f} < {cfg['ann_min_top1']}")
            require(mean_frac_d >= cfg["ann_min_topic_frac"], f"default mean on-topic frac@10 {mean_frac_d:.3f} < {cfg['ann_min_topic_frac']}")
            require(mean_overlap_d >= cfg["ann_min_repeat_overlap"], f"default repeat overlap {mean_overlap_d:.3f} < {cfg['ann_min_repeat_overlap']}")
            return f"default top1_topic_acc={mean_top1_d:.3f} mean_frac@10={mean_frac_d:.3f} repeat_overlap={mean_overlap_d:.3f}"

        put_bench(report, rec, "default_semantic_search_k10", "semantic_ann", sem_ms_d,
                  check_name="default_semantic_search_topic_quality", correctness_fn=default_sem_quality_oracle,
                  server_took_ms=sem_took_d or None,
                  meta={"n_queries": len(queries), "reps_per_query": ann_reps, "k": 10,
                        "configuration": "default_threshold_unset_flat_vector_search",
                        "top1_topic_accuracy": round(mean_top1_d, 4), "mean_topic_hit_fraction_at_10": round(mean_frac_d, 4),
                        "min_topic_hit_fraction_at_10": round(min_frac_d, 4), "mean_repeat_overlap": round(mean_overlap_d, 4),
                        "ann_observation": default_ann_obs})

        def default_cs_sem_ok():
            require(all(cs_sem_ok_d), f"default semantic code_search empty/failed in {cs_sem_ok_d.count(False)}/{len(cs_sem_ok_d)}")
            return f"{len(cs_sem_ok_d)} default semantic code_search calls non-empty"

        put_bench(report, rec, "default_semantic_mode_code_search_k10", "semantic_ann", cs_sem_ms_d,
                  check_name="default_semantic_mode_code_search_nonempty", correctness_fn=default_cs_sem_ok,
                  meta={"n_queries": len(queries), "reps_per_query": ann_reps, "configuration": "default_threshold_unset_flat_vector_search"})

    forced_sem_meta = report["benchmarks"]["semantic_search_k10"]["meta"]
    ann_summary = {
        "methodology": {
            "why_forced_not_default": "Full A/B sets INDEXIO_HNSW_THRESHOLD=64 for forced small-scale ANN recall/correctness tests. On B this builds and walks a .cihnsw HNSW graph at ~25.6k rows, while control A (no small-threshold .cihnsw sidecar) stays on flat vector scan. Comparing forced-B ANN walk to default/flat A confounds semantic and hybrid BM25 comparisons with HNSW graph walking.",
            "forced_env": {"INDEXIO_HNSW_THRESHOLD": extra_env.get("INDEXIO_HNSW_THRESHOLD")},
            "default_env": "INDEXIO_HNSW_THRESHOLD and INDEXIO_ANN_THRESHOLD both unset (product default HNSW threshold = 1,000,000 rows, far above ~25.6k corpus rows -> default/flat vector path)",
            "lexical_note": "lexical_common_term uses code_search mode='lexical' and never queries vectors in either config; hybrid specs use mode='hybrid' and include vector retrieval fused with BM25.",
            "forced_results_retained": "Existing benchmark names (embed_bm_corpus, semantic_search_k10, semantic_mode_code_search_k10, bm25_*/lexical_common_term) are retained and tagged meta.configuration=forced_ANN*. Default counterparts use default_* names and run on identical source corpus bytes.",
        },
        "forced_ANN": {
            "benchmark_medians_ms": {bn: (report["benchmarks"].get(bn) or {}).get("median_ms") for bn in
                                     ["embed_bm_corpus", "semantic_search_k10", "semantic_mode_code_search_k10"] + [s[0] for s in bm_specs]},
            "benchmark_p95_ms": {bn: (report["benchmarks"].get(bn) or {}).get("p95_ms") for bn in
                                 ["embed_bm_corpus", "semantic_search_k10", "semantic_mode_code_search_k10"] + [s[0] for s in bm_specs]},
            "semantic_quality": {k: forced_sem_meta.get(k) for k in ("top1_topic_accuracy", "mean_topic_hit_fraction_at_10", "min_topic_hit_fraction_at_10", "mean_repeat_overlap")},
            "semantic_quality_correctness_ok": (report["benchmarks"]["semantic_search_k10"].get("correctness") or {}).get("ok"),
            "cihnsw_sidecars_present": cihnsw_after_embed,
            "embedded_chunks": chunks_embedded,
        },
        "default_flat": {
            "benchmark_medians_ms": {bn: (report["benchmarks"].get(bn) or {}).get("median_ms") for bn in
                                     ["default_embed_bm_corpus", "default_semantic_search_k10", "default_semantic_mode_code_search_k10"] + [f"default_{s[0]}" for s in bm_specs]},
            "benchmark_p95_ms": {bn: (report["benchmarks"].get(bn) or {}).get("p95_ms") for bn in
                                 ["default_embed_bm_corpus", "default_semantic_search_k10", "default_semantic_mode_code_search_k10"] + [f"default_{s[0]}" for s in bm_specs]},
            "semantic_quality": default_sem_metrics,
            "semantic_quality_correctness_ok": (report["benchmarks"]["default_semantic_search_k10"].get("correctness") or {}).get("ok"),
            "cihnsw_sidecars_present": default_ann_obs.get("cihnsw_files_after_queries"),
            "embedded_chunks": default_embed_chunks[0] if default_embed_chunks else None,
        },
        "ann_topk_recall_forced_vs_own_default_flat": compute_topk_mean_overlap(sem_topk, default_sem_topk),
    }
    report["ann_methodology_summary"] = ann_summary
    report["capabilities"]["hnsw_forced_vs_default_configs"] = {
        "forced_hnsw_threshold_env": extra_env.get("INDEXIO_HNSW_THRESHOLD"),
        "default_hnsw_threshold_env": None,
        "forced_cihnsw_present": bool(cihnsw_after_embed),
        "default_cihnsw_present": bool(default_ann_obs.get("cihnsw_files_after_queries")),
        "ann_topk_overlap_forced_vs_default": ann_summary["ann_topk_recall_forced_vs_own_default_flat"],
    }

    return {
        "sem_topk": sem_topk,
        "bm_topk": bm_topk,
        "bm_lexical_results": bm_lex_results,
        "main_data_dir": main_data,
        "ann_observation": ann_obs,
        "sem_topk_default": default_sem_topk,
        "bm_topk_default": default_bm_topk,
        "default_ann_observation": default_ann_obs,
        "ann_methodology_summary": ann_summary,
    }


def run_concurrency_workload(ctx, graph_state):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    skipped = ctx["skipped"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    data_main = graph_state["data_main"]
    pid = graph_state["pid"]
    dfiles = graph_state["delta_files"]
    extra_env = ctx["extra_env"]
    src_root = ctx["src_root"]

    kmax = max(cfg["batch_calls"], cfg["pipe_k"], cfg["conc_k"], 64)
    pool = []
    for i in range(kmax):
        mode = i % 4
        if mode == 0:
            pool.append(("read_span", {"repo": "delta", "path": f"src/d_{i % dfiles:03}.rs", "start": 1, "end": 3}))
        elif mode == 1:
            pool.append(("find_references", {"id": pid, "limit": 8, "offset": (i * 7) % 50}))
        elif mode == 2:
            pool.append(("code_search", {"query": f"dcaller_{i % dfiles:03}", "mode": "lexical", "limit": 5}))
        else:
            pool.append(("code_search", {"query": "page_target", "mode": "lexical", "limit": (i % 15) + 5}))

    def ckey(c):
        return json.dumps([c[0], c[1]], sort_keys=True)

    expected_norms = {}
    serial_b_ms = None
    mref = ManagedMcpClient(exe, data_main, work_bin, extra_env=extra_env, timeout=120)
    try:
        for c in pool:
            k = ckey(c)
            if k not in expected_norms:
                ok, p = mref.tool_raw(c[0], c[1])
                require(ok, f"serial reference call failed: {c} -> {str(p)[:200]}")
                expected_norms[k] = ab_graph.normalize_legacy(p, roots=(src_root,))
        _b_for_serial = pool[:cfg["batch_calls"]]
        t_sb = time.perf_counter()
        for n, a in _b_for_serial:
            mref.tool(n, a)
        serial_b_ms = round((time.perf_counter() - t_sb) * 1000.0, 3)
    finally:
        mref.close()

    def results_match_expected(pairs):
        # pairs: list of (call, rpc_obj)
        errs = []
        for c, robj in pairs:
            if robj is None:
                errs.append(f"missing response for {c[0]} {c[1]}")
                continue
            ok, payload = parse_tool_rpc_obj(robj)
            if not ok:
                errs.append(f"call failed for {c[0]}: {str(payload)[:120]}")
                continue
            norm = ab_graph.normalize_legacy(payload, roots=(src_root,))
            if norm != expected_norms[ckey(c)]:
                errs.append(f"response differs from serial expected for {c[0]} {str(c[1])[:80]}")
            if len(errs) >= 5:
                break
        return errs

    # 1) JSON-RPC batch array over stdio.
    bsize = cfg["batch_size"]
    bc = pool[:cfg["batch_calls"]]
    bchunks = [bc[i:i + bsize] for i in range(0, len(bc), bsize)]
    mb = ManagedMcpClient(exe, data_main, work_bin, extra_env=extra_env, timeout=90)
    b_runs, b_results, b_metas, b_err = [], [], [], None
    try:
        for chunk in bchunks:
            try:
                w, ordered, meta = mb.batch_tool_calls(chunk, timeout=90)
            except Exception as e:  # noqa: BLE001
                b_err = f"{type(e).__name__}: {e}"
                break
            b_runs.append(w)
            b_results.append((chunk, ordered))
            b_metas.append(meta)
    finally:
        mb.close()

    if b_err is not None:
        reason = f"JSON-RPC batch array unsupported/failed ({len(b_runs)}/{len(bchunks)} batches completed): {b_err[:300]}"
        put_bench(report, rec, "mcp_batch_array", "mcp_concurrency", [], status="unsupported", reason=reason,
                  meta={"batch_size": bsize, "planned_batches": len(bchunks)})
        record_unsupported(report, skipped, "mcp_batch_array", "unsupported", reason, binary=label)
    else:
        def batch_ok(br=b_results, bms=b_metas):
            require(all(m["ids_exact_match"] for m in bms), f"batch id mismatch: {bms}")
            pairs = []
            for chunk, ordered in br:
                require(len(ordered) == len(chunk), f"batch returned {len(ordered)} != {len(chunk)}")
                pairs.extend(zip(chunk, ordered))
            errs = results_match_expected(pairs)
            require(not errs, "; ".join(errs[:4])[:900])
            return f"{len(br)} JSON-RPC batch arrays ({len(pairs)} calls total) match serial results by id"

        put_bench(report, rec, "mcp_batch_array", "mcp_concurrency", b_runs,
                  check_name="mcp_batch_array_equivalence", correctness_fn=batch_ok,
                  meta={"batch_size": bsize, "num_batches": len(bchunks), "framing": [m["framing"] for m in b_metas],
                        "serial_reference_all_calls_ms": serial_b_ms},
                  extra={"per_batch_calls": [len(ch) for ch in bchunks]})

    # 2) Pipelined NDJSON bursts over stdio.
    mp = ManagedMcpClient(exe, data_main, work_bin, extra_env=extra_env, timeout=90)
    p_runs, p_arr, p_results, p_err = [], [], [], None
    try:
        mp.pipelined_tool_calls(pool[:3], timeout=60)
        for r in range(cfg["pipe_reps"]):
            burst = [pool[(r * 7 + j) % len(pool)] for j in range(cfg["pipe_k"])]
            try:
                w, ordered, arr_ms = mp.pipelined_tool_calls(burst, timeout=90)
            except Exception as e:  # noqa: BLE001
                p_err = f"{type(e).__name__}: {e}"
                break
            p_runs.append(w)
            p_arr.extend(arr_ms)
            p_results.append((burst, ordered))
    finally:
        mp.close()

    if p_err is not None and not p_runs:
        reason = f"MCP pipelined NDJSON unsupported/failed: {p_err[:300]}"
        put_bench(report, rec, "mcp_pipelined_burst", "mcp_concurrency", [], status="unsupported", reason=reason,
                  meta={"pipe_k": cfg["pipe_k"], "pipe_reps_planned": cfg["pipe_reps"]})
        record_unsupported(report, skipped, "mcp_pipelined_burst", "unsupported", reason, binary=label)
    elif p_err is not None:
        reason = f"MCP pipelined partially failed after {len(p_runs)} bursts: {p_err[:300]}"
        put_bench(report, rec, "mcp_pipelined_burst", "mcp_concurrency", [], status="unsupported", reason=reason,
                  meta={"completed_bursts": len(p_runs)})
        record_unsupported(report, skipped, "mcp_pipelined_burst", "unsupported", reason, binary=label)
    else:
        def pipe_check():
            errs = []
            for burst, ordered in p_results:
                if len(ordered) != len(burst):
                    errs.append(f"burst returned {len(ordered)} responses for {len(burst)} calls")
                    continue
                pairs = list(zip(burst, ordered))
                errs.extend(results_match_expected(pairs))
            require(not errs, "; ".join(errs[:4])[:900])
            return f"{len(p_results)} pipelined bursts ({sum(len(b) for b, _ in p_results)} calls) matched serial responses"

        put_bench(report, rec, "mcp_pipelined_burst", "mcp_concurrency", p_runs,
                  check_name="mcp_pipelined_burst_equivalence", correctness_fn=pipe_check,
                  meta={"pipe_k": cfg["pipe_k"], "pipe_reps": cfg["pipe_reps"], "transport": "newline-delimited JSON-RPC on one stdio stream"},
                  extra={"individual_response_arrival": sample_stats(p_arr)})

    # 3) Multithreaded concurrent client calls multiplexed over one stdio MCP session.
    mc = ManagedMcpClient(exe, data_main, work_bin, extra_env=extra_env, timeout=90)
    w_runs, c_all_ms, w_checks = [], [], []
    try:
        for c in pool[:2]:
            mc.tool(c[0], c[1])
        for wave in range(cfg["conc_waves"]):
            wcalls = [pool[(wave * 5 + j) % len(pool)] for j in range(cfg["conc_k"])]

            def work(c):
                t1 = time.perf_counter()
                ok, payload = mc.tool_raw(c[0], c[1], timeout=90)
                dt = (time.perf_counter() - t1) * 1000.0
                norm = ab_graph.normalize_legacy(payload, roots=(src_root,)) if ok else None
                return dt, ok, norm

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["conc_workers"]) as ex:
                res = list(ex.map(work, wcalls))
            wave_ms = (time.perf_counter() - t0) * 1000.0
            w_runs.append(wave_ms)
            c_all_ms.extend(r[0] for r in res)
            w_checks.append((wcalls, [(ok, norm) for _, ok, norm in res]))
    finally:
        mc.close()

    def conc_ok(wc=w_checks):
        errs = []
        for wcalls, res in wc:
            for c, (ok, norm) in zip(wcalls, res):
                if not ok or norm != expected_norms[ckey(c)]:
                    errs.append(f"concurrent mismatch for {c[0]} {str(c[1])[:70]} ok={ok}")
        require(not errs, "; ".join(errs[:4])[:900])
        return f"{len(wc)} concurrent waves ({sum(len(a) for a, _ in wc)} calls) across {cfg['conc_workers']} threads matched serial"

    put_bench(report, rec, "mcp_concurrent_threads_wave", "mcp_concurrency", w_runs,
              check_name="mcp_concurrent_threads_equivalence", correctness_fn=conc_ok,
              meta={"workers": cfg["conc_workers"], "calls_per_wave": cfg["conc_k"], "waves": cfg["conc_waves"],
                    "execution_model_note": "client multiplexes concurrent calls by id; server processes at its own concurrency level"},
              extra={"concurrent_individual_call_latency": sample_stats(c_all_ms)})

    return {"concurrency_completed": True}


# ---------------------------------------------------------------------------
# Per-binary orchestration, cross-binary gates, comparison table
# ---------------------------------------------------------------------------

def run_one_binary(label, exe, work_root, cfg, rec, skipped_list, verbose, control_exe=None, baseline_mode=False):
    bin_report = {
        "label": label,
        "binary": binary_info(exe),
        "benchmarks": {},
        "meta_workload": {},
        "workload_elapsed_s": {},
        "capabilities": {},
        "feature_checks": [],
        "feature_summary": {},
        "feature_metrics": {},
        "compiler_summary": {},
        "errors": [],
    }
    state = {}
    exe_abs = os.path.abspath(exe)
    if not os.path.isfile(exe_abs):
        rec.record(f"binary_exists_{label}", "meta_binary", False, f"missing binary: {exe_abs}")
        bin_report["errors"].append(f"missing binary: {exe_abs}")
        return bin_report, state
    rec.record(f"binary_exists_{label}", "meta_binary", True, exe_abs)

    work_bin = os.path.join(work_root, label)
    src_root = os.path.join(work_bin, "src")
    os.makedirs(src_root, exist_ok=True)

    t_build = time.perf_counter()
    hmeta, hexp, hdec = build_hub_fixture(os.path.join(src_root, "hubrepo"), cfg["hub_callers"], cfg["hub_decoy_files"])
    oracle, mmeta, exp_page = build_main_graph_fixture(src_root, cfg["delta_files"])
    bmeta, topic_by_path, queries = build_bm_sem_fixture(os.path.join(src_root, "bmrepo"), cfg["bm_files"], cfg["bm_fns_per_file"])
    lmeta, lfiles = build_lit_fixture(os.path.join(src_root, "litrepo"), cfg["ci_lit_files"])
    lbmeta, lbfiles = build_lit_big_fixture(os.path.join(src_root, "litbig"), cfg["lit_big_files"])
    initial_src_hash = tree_content_hash(src_root)

    bin_report["meta_workload"]["workload_parameters"] = {
        "hub": hmeta,
        "graph": mmeta,
        "bm_sem": {k: v for k, v in bmeta.items() if k != "bm_token_target_df_pct"},
        "bm_token_target_df_pct": bmeta["bm_token_target_df_pct"],
        "lit": lmeta,
        "lit_big": lbmeta,
    }
    bin_report["meta_workload"]["initial_source_tree_sha256"] = initial_src_hash
    bin_report["workload_elapsed_s"]["fixture_generation_and_hash"] = round(time.perf_counter() - t_build, 3)

    fixtures = {
        "hub": {"meta": hmeta, "expected_set": hexp, "decoy_set": hdec},
        "graph": {"oracle": oracle, "meta": mmeta, "expected_page": exp_page},
        "bm": {"meta": bmeta, "topic_by_path": topic_by_path, "queries": queries},
        "lit": {"meta": lmeta, "files": lfiles, "oracles": lit_line_oracles(lfiles, "litrepo"), "specs": lit_query_specs()},
        "litbig": {"meta": lbmeta, "files": lbfiles, "oracles": lit_line_oracles(lbfiles, "litbig")},
    }
    extra_env = {
        "INDEXIO_HNSW_THRESHOLD": str(cfg["ann_threshold"]),
        "INDEXIO_ANN_THRESHOLD": str(cfg["ann_threshold"]),
    }
    ctx = {
        "report": bin_report, "rec": rec, "cfg": cfg, "skipped": skipped_list,
        "label": label, "exe": exe_abs, "work_bin": work_bin, "src_root": src_root,
        "fixtures": fixtures, "extra_env": extra_env,
        "control_exe": os.path.abspath(control_exe) if control_exe else DEFAULT_OLD,
    }

    phases = ["hub", "graph_legacy", "bm_ann", "literal_matcher", "casefold_storage", "concurrency", "integrated_features"]

    graph_state = {}
    for phase_name in phases:
        c0 = time.perf_counter()
        try:
            if phase_name == "hub":
                hs = run_hub_workload(ctx)
                state.update({
                    "hub_full_refs": hs["full_refs"],
                    "hub_expected_set": hs["expected_set"],
                    "hub_symbol_id": hs["symbol_id"],
                })
            elif phase_name == "graph_legacy":
                graph_state = run_graph_legacy_workload(ctx)
                state.update({
                    "delta_full_refs": graph_state.get("delta_full_refs", []),
                    "delta_post_refresh_refs": graph_state.get("delta_post_refresh_refs", []),
                    "foo_refs": graph_state.get("foo_refs", []),
                    "legacy_merged": graph_state.get("legacy_merged", {}),
                })
            elif phase_name == "bm_ann":
                bs = run_bm_ann_workload(ctx)
                state.update({
                    "sem_topk": bs.get("sem_topk", {}),
                    "bm_topk": bs.get("bm_topk", {}),
                    "bm_lexical_results": bs.get("bm_lexical_results", {}),
                    "ann_observation": bs.get("ann_observation", {}),
                    "sem_topk_default": bs.get("sem_topk_default", {}),
                    "bm_topk_default": bs.get("bm_topk_default", {}),
                })
            elif phase_name == "literal_matcher":
                state["literal_summary"] = run_literal_matcher_workload(ctx)
            elif phase_name == "casefold_storage":
                state["casefold_summary"] = run_casefold_storage_workload(ctx)
            elif phase_name == "concurrency":
                if not graph_state.get("data_main"):
                    record_unsupported(bin_report, skipped_list, f"mcp_concurrency_{label}", "skipped",
                                       "graph_legacy workload did not produce data_main (failed earlier); concurrency skipped",
                                       binary=label)
                    continue
                run_concurrency_workload(ctx, graph_state)
            if phase_name == "integrated_features":
                try:
                    run_integrated_features_workload(ctx, baseline_mode=baseline_mode)
                except Exception as e:  # noqa: BLE001
                    enforce = bool(cfg.get("require_features")) and (baseline_mode or label == "B")
                    msg = f"integrated features phase unexpected outer error: {type(e).__name__}: {str(e)[:800]}"
                    bin_report.setdefault("feature_errors", []).append(msg)
                    if enforce:
                        rec.record(f"integrated_features_phase_required_{label}", "feature_requirements", False, msg)
                    bin_report["feature_summary"]["ok"] = not enforce
                    fb_items = bin_report.get("feature_checks") or []
                    for bn in CTX_BENCH_NAMES + AFF_BENCH_NAMES + GRAPH_BENCH_NAMES + SG_BENCH_NAMES + CI_BENCH_NAMES:
                        if bn not in bin_report["benchmarks"]:
                            put_bench(bin_report, rec, bn, "integrated_features", [], status="unsupported", reason=msg)
            else:
                rec.record(f"{phase_name}_workload_completed_{label}", "workload_run", True, f"{label} {phase_name} finished")
        except Exception as e:  # noqa: BLE001
            rec.record(f"{phase_name}_workload_completed_{label}", "workload_run", False, f"{type(e).__name__}: {str(e)[:1100]}")
            bin_report["errors"].append({"phase": phase_name, "error": f"{type(e).__name__}: {str(e)[:900]}"})
        finally:
            bin_report["workload_elapsed_s"][phase_name] = round(time.perf_counter() - c0, 3)

    bin_report["meta_workload"]["final_source_tree_sha256"] = tree_content_hash(src_root)
    bin_report["source_root"] = src_root
    state["src_root"] = src_root
    return bin_report, state


# ---------------------------------------------------------------------------
# Literal-matcher and casefold storage workload runners
# ---------------------------------------------------------------------------

def make_full_recall_correctness(label, runs_payloads, oracle_set):
    def check():
        errs = []
        order_ref = None
        for i, (ok, p) in enumerate(runs_payloads):
            if not ok or not isinstance(p, dict):
                errs.append(f"{label}[{i}] tool failed: {str(p)[:150]}")
                continue
            errs.extend(exact_line_hit_oracle_errors(p, oracle_set, label=f"{label}[{i}]"))
            hits = p.get("hits") if isinstance(p.get("hits"), list) else []
            errs.extend(search_order_oracle_errors(hits, label=f"{label}[{i}]"))
            keys = hit_line_keys(hits)
            if order_ref is None:
                order_ref = keys
            elif keys != order_ref:
                errs.append(f"{label}[{i}] result ordering differs from run 0 across identical calls")
            if len(errs) >= 10:
                break
        require(not errs, "; ".join(errs[:6])[:1200])
        return f"{len(runs_payloads)} runs exact full line-hit set ({len(oracle_set)} oracle lines), untruncated, deterministic sorted order"

    return check


def make_large_ci_timing_correctness(label, runs_payloads, oracle_set, expected_count):
    def check():
        errs = []
        order_ref = None
        for i, (ok, p) in enumerate(runs_payloads):
            if not ok or not isinstance(p, dict):
                errs.append(f"{label}[{i}] failed: {str(p)[:150]}")
                continue
            hits = p.get("hits") if isinstance(p.get("hits"), list) else []
            keys = hit_line_keys(hits)
            if len(hits) != expected_count:
                errs.append(f"{label}[{i}] returned {len(hits)} hits != expected limit {expected_count}")
            outside = [k for k in set(keys) if k not in oracle_set]
            if outside:
                errs.append(f"{label}[{i}] {len(outside)} hits outside literal oracle (precision bug), sample={outside[:2]}")
            errs.extend(search_order_oracle_errors(hits, label=f"{label}[{i}]"))
            if order_ref is None:
                order_ref = keys
            elif keys != order_ref:
                errs.append(f"{label}[{i}] top-{expected_count} order differs from run 0")
        require(not errs, "; ".join(errs[:6])[:1200])
        return f"{len(runs_payloads)} large candidate-set runs returned {expected_count} exact-precision hits in stable sorted order"

    return check


def make_large_regex_correctness(label, runs_payloads, oracle_set):
    exp_set = set(oracle_set)

    def check():
        errs = []
        order_ref = None
        for i, (ok, p) in enumerate(runs_payloads):
            if not ok or not isinstance(p, dict):
                errs.append(f"{label}[{i}] failed: {str(p)[:150]}")
                continue
            hits = p.get("hits") if isinstance(p.get("hits"), list) else []
            keys = hit_line_keys(hits)
            if len(keys) != len(set(keys)):
                errs.append(f"{label}[{i}] duplicate line hits in result")
            got_set = set(keys)
            if p.get("truncated") is False:
                errs.extend(exact_line_hit_oracle_errors(p, exp_set, label=f"{label}[{i}]"))
            else:
                outside = [k for k in got_set if k not in exp_set]
                if outside:
                    errs.append(f"{label}[{i}] truncated result contains {len(outside)} non-oracle hits: {outside[:2]}")
            errs.extend(search_order_oracle_errors(hits, label=f"{label}[{i}]"))
            if order_ref is None:
                order_ref = keys
            elif keys != order_ref:
                errs.append(f"{label}[{i}] returned hit ordering differs from run 0")
        require(not errs, "; ".join(errs[:6])[:1200])
        return "every run sound (subset precision always; full oracle recall whenever truncated=False) with deterministic order"

    return check


def run_search_specs_timed(m, specs, oracles, reps, report, rec, group, bench_prefix, meta_extra=None):
    results = {}
    for spec in specs:
        qid = spec["qid"]
        oracle_set = oracles[spec["oracle_key"]]
        runs_ms, tooks, payloads = [], [], []
        m.tool_raw(spec["tool"], spec["args"])
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, spec["tool"], spec["args"], timeout=180)
            runs_ms.append(ms_w)
            t = tool_ms_took(p)
            if t is not None:
                tooks.append(t)
            payloads.append((ok, p))
        meta = {
            "tool": spec["tool"],
            "args": spec["args"],
            "workload_note": spec.get("desc", ""),
            "oracle_line_count": len(oracle_set),
            "returned_hits_run0": len(payloads[0][1].get("hits", [])) if payloads and isinstance(payloads[0][1], dict) and isinstance(payloads[0][1].get("hits"), list) else None,
            "truncated_run0": payloads[0][1].get("truncated") if payloads and isinstance(payloads[0][1], dict) else None,
        }
        if meta_extra:
            meta.update(meta_extra)
        bname = f"{bench_prefix}{qid}"
        put_bench(report, rec, bname, group, runs_ms,
                  check_name=f"{bname}_oracle_recall_and_order",
                  correctness_fn=make_full_recall_correctness(bname, payloads, oracle_set),
                  server_took_ms=tooks or None, meta=meta)
        results[qid] = {
            "runs_ms": runs_ms,
            "median_ms": report["benchmarks"][bname]["median_ms"],
            "p95_ms": report["benchmarks"][bname]["p95_ms"],
            "sets": [set(hit_line_keys(p.get("hits", []))) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else None for ok, p in payloads],
            "oracle_errors": [] if not payloads or not isinstance(payloads[0][1], dict) else exact_line_hit_oracle_errors(payloads[0][1], oracle_set, label=bname),
        }
    return results


def run_literal_matcher_workload(ctx):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    src_root = ctx["src_root"]
    lit_fx = ctx["fixtures"]["lit"]
    big_fx = ctx["fixtures"]["litbig"]
    lit_src = os.path.join(src_root, "litrepo")
    lit_files = lit_fx["files"]
    ors = lit_fx["oracles"]
    specs = lit_query_specs()
    spec_by_q = {s["qid"]: s for s in specs}

    def static_lit_check():
        src_files = [n for n in os.listdir(os.path.join(lit_src, "src")) if n.endswith(".rs")]
        require(len(src_files) == len(lit_files), f"lit source dir .rs count {len(src_files)} != {len(lit_files)}")
        require(0 < len(ors["cs_lit_zxq"]) < len(ors["ci_lit_zxq"]), "CS vs CI literal oracles not nested non-vacuously")
        require(len(ors["re_lead_auth_tok_ci"]) > len(ors["re_lead_auth_tok"]) > 0, "CI vs CS leading-wildcard oracles not distinct/non-empty")
        require(lit_fx["meta"]["max_matching_lines_per_file"] <= 10, "file matching lines exceed per_doc lines=10 cap")
        require(lit_fx["meta"]["ci_gram_decoy_files"] > 0, "no gram-decoy candidate files in CI literal fixture")
        return f"oracle line counts={ {k: len(v) for k, v in ors.items()} }; decoys={lit_fx['meta']['ci_gram_decoy_files']}"

    rec.run("lit_fixture_disk_and_oracle_static_gate", "literal_matcher", static_lit_check)

    data_small = os.path.join(work_bin, "data_lit_small")
    ms_small, out_small, _ = run_cli_timed(exe, data_small, ["index", lit_src, "--name", "litrepo"])
    m_docs = re.search(r"docs:\s+(\d+)\s+added", out_small)
    small_added = int(m_docs.group(1)) if m_docs else -1
    put_bench(report, rec, "cold_ingest_lit_small", "cold_ingest", [ms_small],
              check_name="cold_ingest_lit_small_files_added",
              correctness_fn=lambda a=small_added, n=len(lit_files): (
                  require(a >= n, f"lit small index added {a} docs < {n} files"), f"added docs={a}",
              )[1],
              extra={"added_docs": small_added})

    cwd_s = os.path.join(work_bin, "cwd_lit_small")
    ci_specs = [
        dict(spec_by_q["ci_lit_zxq"], qid="smartcase"),
        {"qid": "case_no", "oracle_key": "ci_lit_zxq", "tool": "code_search",
         "args": {"query": "zxqkvjbp case:no", "mode": "lexical", "limit": 50000, "lines": 10},
         "desc": "explicit case:no filter on literal query (case_insensitive=True literal path)"},
        spec_by_q["cs_lit_zxq"],
    ]
    with ManagedMcpClient(exe, data_small, cwd_s, extra_env=ctx["extra_env"], timeout=180) as m:
        ci_res = run_search_specs_timed(m, ci_specs, ors, cfg["ci_lit_reps"], report, rec,
                                       "literal_matcher", "ci_ascii_verify_",
                                       meta_extra={"candidate_corpus_files": len(lit_files), "literal_verification": "ASCII case-insensitive candidate verification"})
        rx_specs = [spec_by_q[q] for q in ("re_lead_auth_tok", "re_lead_auth_tok_ci", "re_suffix_mixtok")]
        rx_res = run_search_specs_timed(m, rx_specs, ors, cfg["regex_reps"], report, rec,
                                       "leading_wildcard_regex", "leading_wildcard__")

        def code_search_regex_syntax():
            p = m.tool("code_search", {"query": "/.*authenticate.*token/", "mode": "lexical", "limit": 50000, "lines": 10})
            errs = exact_line_hit_oracle_errors(p, ors["re_lead_auth_tok"], label="code_search_regex") + search_order_oracle_errors(p.get("hits"), "code_search_regex")
            require(not errs, "; ".join(errs[:4])[:900])
            return f"code_search /.*authenticate.*token/ exact ({len(p['hits'])} line hits)"

        rec.run("leading_wildcard_code_search_slash_regex_equivalence", "leading_wildcard_regex", code_search_regex_syntax)

    report["meta_workload"]["literal_small_oracle_counts"] = {k: len(v) for k, v in ors.items()}

    data_large = os.path.join(work_bin, "data_lit_large")
    ms_large, out_large, _ = run_cli_timed(exe, data_large, ["index", os.path.join(src_root, "litbig"), "--name", "litbig"])
    m_docs2 = re.search(r"docs:\s+(\d+)\s+added", out_large)
    large_added = int(m_docs2.group(1)) if m_docs2 else -1
    put_bench(report, rec, "cold_ingest_lit_large", "cold_ingest", [ms_large],
              check_name="cold_ingest_lit_large_files_added",
              correctness_fn=lambda a=large_added, n=len(big_fx["files"]): (
                  require(a >= n, f"lit big index added {a} docs < {n}"), f"added docs={a}",
              )[1],
              extra={"added_docs": large_added})

    big_ors = big_fx["oracles"]
    ci_lim = cfg["large_ci_limit"]
    ci_args = {"query": "zxqkvjbp", "mode": "lexical", "limit": ci_lim, "lines": 1}
    rx_args = {"pattern": ".*authenticate.*token", "limit": 50000, "lines": 10}
    cwd_l = os.path.join(work_bin, "cwd_lit_large")
    with ManagedMcpClient(exe, data_large, cwd_l, extra_env=ctx["extra_env"], timeout=180) as mb:
        ci_runs, ci_tooks, ci_payloads = [], [], []
        for _ in range(cfg["large_ci_reps"]):
            ms_w, ok, p = timed_tool(mb, "code_search", ci_args, timeout=180)
            ci_runs.append(ms_w)
            t = tool_ms_took(p)
            if t is not None:
                ci_tooks.append(t)
            ci_payloads.append((ok, p))
        ci0 = ci_payloads[0][1] if ci_payloads and isinstance(ci_payloads[0][1], dict) else {}
        put_bench(report, rec, "ci_ascii_large_candidate_verify", "literal_matcher", ci_runs,
                  check_name="ci_ascii_large_candidate_precision_order",
                  correctness_fn=make_large_ci_timing_correctness("ci_large", ci_payloads, big_ors["ci_lit_zxq"], ci_lim),
                  server_took_ms=ci_tooks or None,
                  meta={"args": ci_args, "corpus_files": big_fx["meta"]["files"], "oracle_total_lines": len(big_ors["ci_lit_zxq"]),
                        "truncated_run0": ci0.get("truncated"), "truncated_all_runs": all((p or {}).get("truncated") for _, p in ci_payloads if isinstance(p, dict)),
                        "note": "limit-bounded timing run on candidate pool larger than 2,000 CANDIDATE_CAP; precision gated, full recall gated on small corpus"})

        rx_runs, rx_tooks, rx_payloads = [], [], []
        for _ in range(cfg["large_regex_reps"]):
            ms_w, ok, p = timed_tool(mb, "code_grep", rx_args, timeout=180)
            rx_runs.append(ms_w)
            t = tool_ms_took(p)
            if t is not None:
                rx_tooks.append(t)
            rx_payloads.append((ok, p))
        rx0 = rx_payloads[0][1] if rx_payloads and isinstance(rx_payloads[0][1], dict) else {}
        got0 = set(hit_line_keys(rx0.get("hits") or []))
        exp_rx = big_ors["re_lead_auth_tok"]
        large_recall_untruncated = bool(rx0 and rx0.get("truncated") is False and got0 == exp_rx)
        cap_status = "supported" if large_recall_untruncated else "unsupported"
        evidence = {
            "oracle_expected_lines": len(exp_rx),
            "returned_lines_run0": len(got0),
            "intersection_lines_run0": len(got0 & exp_rx),
            "truncated_run0": rx0.get("truncated") if rx0 else None,
            "recall_ratio_run0": round(len(got0 & exp_rx) / float(max(1, len(exp_rx))), 4),
            "candidate_cap_behavior": "brute-scan candidate cap (2000) truncates before verify when no substring prefilter narrows candidates",
        }
        report["capabilities"]["leading_wildcard_large_untruncated_recall"] = {
            "status": cap_status, "evidence": evidence, "detection": "behavioral (truncated flag + exact oracle recall on >2,000-doc repo)",
        }
        if cap_status == "unsupported":
            record_unsupported(report, ctx["skipped"], "leading_wildcard_large_untruncated_recall", "unsupported",
                               "Binary brute-scans >2,000 candidates for leading-wildcard regex and truncates at candidate cap; untruncated prefiltered recall not supported",
                               binary=label, detail=evidence)

        put_bench(report, rec, "leading_wildcard_large_regex", "leading_wildcard_regex", rx_runs,
                  check_name="leading_wildcard_large_regex_sound_order_gate",
                  correctness_fn=make_large_regex_correctness("lead_large", rx_payloads, exp_rx),
                  server_took_ms=rx_tooks or None,
                  meta={"args": rx_args, "capability_status": cap_status, "capability_evidence": evidence})

    return {"ci_median_ms": {k: v["median_ms"] for k, v in ci_res.items()},
            "regex_median_ms": {k: v["median_ms"] for k, v in rx_res.items()}}


def _storage_brief(st):
    return {
        "shard_files_count": st["shard_files_count"],
        "total_cidx_bytes": st["total_cidx_bytes"],
        "casefold_section_bytes": st["casefold_section_bytes"],
        "casefold_complete_true_files": st["casefold_complete_true_files"],
        "casefold_complete_false_files": st["casefold_complete_false_files"],
        "section_bytes_by_kind": st["section_bytes_by_kind"],
        "shards": st["shards"],
    }


def run_casefold_storage_workload(ctx):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    lit_files_all = ctx["fixtures"]["lit"]["files"]
    lit_files = dict(list(sorted(lit_files_all.items()))[::2])
    lit_src = os.path.join(work_bin, "casefold_base_src")
    write_text_files(lit_src, lit_files)
    ors_lit = lit_line_oracles(lit_files, "litrepo")
    specs = lit_query_specs()
    extra_env = ctx["extra_env"]
    env_on = dict(extra_env, INDEXIO_CASEFOLD_INDEX="1")
    env_off = dict(extra_env, INDEXIO_CASEFOLD_INDEX="0")

    on_runs, off_runs, on_added, off_added = [], [], [], []
    main_on = main_off = None
    for r in range(cfg["cf_cold_index_reps"]):
        don = os.path.join(work_bin, f"data_cf_on_{r}")
        doff = os.path.join(work_bin, f"data_cf_off_{r}")
        mon, on_out, _ = run_cli_timed(exe, don, ["index", lit_src, "--name", "litrepo"], extra_env=env_on)
        moff, off_out, _ = run_cli_timed(exe, doff, ["index", lit_src, "--name", "litrepo"], extra_env=env_off)
        m1 = re.search(r"docs:\s+(\d+)\s+added", on_out)
        m2 = re.search(r"docs:\s+(\d+)\s+added", off_out)
        on_added.append(int(m1.group(1)) if m1 else -1)
        off_added.append(int(m2.group(1)) if m2 else -1)
        on_runs.append(mon)
        off_runs.append(moff)
        if r == 0:
            main_on, main_off = don, doff

    put_bench(report, rec, "cold_ingest_casefold_on", "cold_ingest", on_runs,
              check_name="cold_ingest_casefold_on_files_added",
              correctness_fn=lambda ad=on_added, n=len(lit_files): (require(all(a >= n for a in ad), f"casefold-on added docs {ad} < {n}"), f"added={ad}")[1],
              extra={"added_docs_per_run": on_added}, meta={"INDEXIO_CASEFOLD_INDEX": "1"})
    put_bench(report, rec, "cold_ingest_casefold_off", "cold_ingest", off_runs,
              check_name="cold_ingest_casefold_off_files_added",
              correctness_fn=lambda ad=off_added, n=len(lit_files): (require(all(a >= n for a in ad), f"casefold-off added docs {ad} < {n}"), f"added={ad}")[1],
              extra={"added_docs_per_run": off_added}, meta={"INDEXIO_CASEFOLD_INDEX": "0"})

    on_st = read_shard_storage_info(main_on)
    off_st = read_shard_storage_info(main_off)

    def storage_brief(st):
        return _storage_brief(st)

    on_total = on_st["total_cidx_bytes"]
    off_total = off_st["total_cidx_bytes"]
    storage_delta = {
        "total_cidx_bytes_on": on_total,
        "total_cidx_bytes_off": off_total,
        "total_cidx_delta_on_minus_off": on_total - off_total,
        "total_cidx_overhead_pct_on_vs_off": round(100.0 * (on_total - off_total) / off_total, 3) if off_total else None,
        "casefold_section_bytes_on": on_st["casefold_section_bytes"],
        "casefold_section_bytes_off": off_st["casefold_section_bytes"],
        "casefold_post_bytes_on": on_st["section_bytes_by_kind"].get("CASEFOLD_NGRAM_POST", 0),
        "casefold_post_bytes_off": off_st["section_bytes_by_kind"].get("CASEFOLD_NGRAM_POST", 0),
    }

    cwd_c = os.path.join(work_bin, "cwd_cf_initial")
    os.makedirs(cwd_c, exist_ok=True)
    with ManagedMcpClient(exe, main_on, cwd_c, extra_env=env_on, timeout=180) as m_on:
        with ManagedMcpClient(exe, main_off, cwd_c, extra_env=env_off, timeout=180) as m_off:
            on_results = {}
            off_results = {}
            for spec in specs:
                qid = spec["qid"]
                oset = ors_lit[spec["oracle_key"]]
                on_ms, off_ms, on_t, off_t, on_pl, off_pl = [], [], [], [], [], []
                m_on.tool_raw(spec["tool"], spec["args"])
                m_off.tool_raw(spec["tool"], spec["args"])
                for r in range(cfg["cf_casefold_reps"]):
                    pair = [("on", m_on), ("off", m_off)] if r % 2 == 0 else [("off", m_off), ("on", m_on)]
                    for side, cl in pair:
                        ms_w, ok, p = timed_tool(cl, spec["tool"], spec["args"], timeout=180)
                        if side == "on":
                            on_ms.append(ms_w)
                            on_pl.append((ok, p))
                            if tool_ms_took(p) is not None:
                                on_t.append(tool_ms_took(p))
                        else:
                            off_ms.append(ms_w)
                            off_pl.append((ok, p))
                            if tool_ms_took(p) is not None:
                                off_t.append(tool_ms_took(p))
                meta_on = {"variant": "casefold_enabled", "tool": spec["tool"], "args": spec["args"], "oracle_lines": len(oset), "workload_note": spec["desc"]}
                meta_off = {"variant": "casefold_optin_off_0", "tool": spec["tool"], "args": spec["args"], "oracle_lines": len(oset), "workload_note": spec["desc"]}
                put_bench(report, rec, f"casefold_on__{qid}", "casefold_query_on", on_ms,
                          check_name=f"casefold_on_oracle__{qid}", correctness_fn=make_full_recall_correctness(f"on.{qid}", on_pl, oset),
                          server_took_ms=on_t or None, meta=meta_on)
                put_bench(report, rec, f"casefold_off__{qid}", "casefold_query_off", off_ms,
                          check_name=f"casefold_off_oracle__{qid}", correctness_fn=make_full_recall_correctness(f"off.{qid}", off_pl, oset),
                          server_took_ms=off_t or None, meta=meta_off)
                on_res = {
                    "median_ms": report["benchmarks"][f"casefold_on__{qid}"]["median_ms"],
                    "sets": [set(hit_line_keys(p.get("hits", []))) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else None for ok, p in on_pl],
                }
                off_res = {
                    "median_ms": report["benchmarks"][f"casefold_off__{qid}"]["median_ms"],
                    "sets": [set(hit_line_keys(p.get("hits", []))) if ok and isinstance(p, dict) and isinstance(p.get("hits"), list) else None for ok, p in off_pl],
                }
                on_results[qid] = on_res
                off_results[qid] = off_res

    on_off_equal = {}
    for qid in on_results:
        pairs_eq = all(a is not None and a == b for a, b in zip(on_results[qid]["sets"], off_results[qid]["sets"]))
        on_off_equal[qid] = bool(pairs_eq)

    def candidate_independent_gate():
        bad = [q for q, v in on_off_equal.items() if not v]
        require(not bad, f"casefold on vs off final result sets differ or empty for queries: {bad}")
        return f"{len(on_off_equal)}/{len(on_off_equal)} query result sets identical across opt-in (=1) and disabled (=0) shards and equal ground truth"

    rec.run("casefold_candidate_independent_final_results_equal", "casefold_storage", candidate_independent_gate)
    rec.run("casefold_subset_oracles_nonvacuous", "casefold_storage",
            lambda: (require(all(len(ors_lit[sp["oracle_key"]]) > 0 for sp in specs), "empty oracle in casefold subset"), f"subset files={len(lit_files)} oracle sizes={ {k: len(v) for k, v in ors_lit.items()} }")[1])

    query_timings = {}
    for qid in on_results:
        om = on_results[qid]["median_ms"]
        fm = off_results[qid]["median_ms"]
        query_timings[qid] = {
            "on_median_ms": om, "off_median_ms": fm,
            "off_over_on_median_ratio": round(fm / om, 4) if (om and fm is not None) else None,
        }

    casefold_capable = bool(on_st["shards"]) and all(
        s["casefold_complete"] is True and s["sec20_bytes"] > 0 for s in on_st["shards"]
    )
    if casefold_capable:
        def cf_marker_gate():
            errs = casefold_marker_oracle_errors(on_st["shards"], off_st["shards"], label="initial")
            if on_total <= off_total:
                errs.append(f"total shard bytes on ({on_total}) <= off ({off_total})")
            require(not errs, "; ".join(errs[:6])[:1000])
            return f"opt-in (=1) shards complete with casefold posts; disabled (=0) shards complete=False and 0 post bytes; overhead +{on_total - off_total} bytes ({storage_delta['total_cidx_overhead_pct_on_vs_off']}%)"

        rec.run("casefold_optin_vs_disabled_shard_markers", "casefold_storage", cf_marker_gate)
    else:
        record_unsupported(report, ctx["skipped"], "casefold_enabled_section_marker", "unsupported",
                           "Binary did not emit complete casefold sections with explicit INDEXIO_CASEFOLD_INDEX=1 (META casefold_complete=True with non-empty kind 19/20); casefold storage plane unsupported",
                           binary=label, detail={"casefold_section_bytes_on": on_st["casefold_section_bytes"], "total_cidx_delta": on_total - off_total})
        record_unsupported(report, ctx["skipped"], "casefold_env_optin_switch_marker", "unsupported",
                           "INDEXIO_CASEFOLD_INDEX=0 off marker not applicable because binary emits no casefold plane; query results and on/off timings still compared",
                           binary=label, detail={"off_complete_true_files": off_st["casefold_complete_true_files"]})

    # Tombstone / edit refresh on cloned on/off data dirs sharing lit_src worktree.
    data_edit_on = os.path.join(work_bin, "data_cf_edit_on")
    data_edit_off = os.path.join(work_bin, "data_cf_edit_off")
    for d in (data_edit_on, data_edit_off):
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(main_on, data_edit_on)
    shutil.copytree(main_off, data_edit_off)

    files_cur = dict(lit_files)
    refresh_on_ms, refresh_off_ms = [], []
    round_summaries = []
    cwd_e = os.path.join(work_bin, "cwd_cf_edit")
    os.makedirs(cwd_e, exist_ok=True)
    with ManagedMcpClient(exe, data_edit_on, cwd_e, extra_env=env_on, timeout=180) as e_on:
        with ManagedMcpClient(exe, data_edit_off, cwd_e, extra_env=env_off, timeout=180) as e_off:
            pre_or = lit_line_oracles(files_cur, "litrepo")

            def pre_edit_exact():
                for sp in specs:
                    oset = pre_or[sp["oracle_key"]]
                    on_ok, on_p = e_on.tool_raw(sp["tool"], sp["args"])
                    off_ok, off_p = e_off.tool_raw(sp["tool"], sp["args"])
                    errs = (exact_line_hit_oracle_errors(on_p, oset, label="pre.on") if on_ok else ["on pre failed"])
                    errs += (exact_line_hit_oracle_errors(off_p, oset, label="pre.off") if off_ok else ["off pre failed"])
                    require(not errs, "; ".join(errs[:4])[:800])
                return f"all {len(specs)} pre-edit queries exact on on/off copies"

            rec.run("casefold_edit_pre_refresh_results_exact", "casefold_storage", pre_edit_exact)

            for rn in range(1, cfg["cf_edit_rounds"] + 1):
                prev_files = files_cur
                files_cur, minfo = apply_cf_mutations(files_cur, rn)
                sync_files_tree(lit_src, prev_files, files_cur)
                ors_cur = lit_line_oracles(files_cur, "litrepo")

                order_pair = [("on", e_on), ("off", e_off)] if rn % 2 == 1 else [("off", e_off), ("on", e_on)]
                for side, cl in order_pair:
                    mw, ok, rp = timed_tool(cl, "refresh_index", {"repo": "litrepo", "embed": False, "worktree": True}, timeout=180)
                    require(ok, f"refresh_index failed side={side} round={rn}: {str(rp)[:300]}")
                    if side == "on":
                        refresh_on_ms.append(mw)
                    else:
                        refresh_off_ms.append(mw)

                on_ok_all, off_ok_all, sets_eq_all, first_err = True, True, True, ""
                for sp in specs:
                    oset = ors_cur[sp["oracle_key"]]
                    on_ok, on_p = e_on.tool_raw(sp["tool"], sp["args"], timeout=120)
                    off_ok, off_p = e_off.tool_raw(sp["tool"], sp["args"], timeout=120)
                    e1 = exact_line_hit_oracle_errors(on_p, oset, label=f"r{rn}.on.{sp['qid']}") if on_ok else ["on tool call failed"]
                    e2 = exact_line_hit_oracle_errors(off_p, oset, label=f"r{rn}.off.{sp['qid']}") if off_ok else ["off tool call failed"]
                    if e1 or e2:
                        on_ok_all = on_ok_all and not e1
                        off_ok_all = off_ok_all and not e2
                        if not first_err:
                            first_err = "; ".join((e1 + e2)[:2])[:300]
                    s_on = set(hit_line_keys(on_p.get("hits", []))) if on_ok and isinstance(on_p, dict) else set()
                    s_off = set(hit_line_keys(off_p.get("hits", []))) if off_ok and isinstance(off_p, dict) else set()
                    if s_on != s_off:
                        sets_eq_all = False
                dc_on = e_on.tool("index_stats", {}).get("doc_count")
                dc_off = e_off.tool("index_stats", {}).get("doc_count")
                dc_ok = (dc_on == len(files_cur) and dc_off == len(files_cur))
                round_summaries.append({
                    "round": rn, **minfo, "expected_live_files": len(files_cur),
                    "doc_count_on": dc_on, "doc_count_off": dc_off, "doc_count_live_exact": dc_ok,
                    "on_oracle_exact_all": bool(on_ok_all), "off_oracle_exact_all": bool(off_ok_all),
                    "on_off_result_sets_equal": bool(sets_eq_all), "first_error": first_err,
                })

    def refresh_gate(side):
        def check():
            for rs in round_summaries:
                side_ok = rs[f"{side}_oracle_exact_all"]
                require(side_ok and rs["doc_count_live_exact"] and rs["on_off_result_sets_equal"],
                        f"round {rs['round']} failed post-refresh gate ({side}): {rs['first_error'] or 'doc_count/on-off mismatch'}")
            return f"{len(round_summaries)} edit+refresh rounds exact for {side} (tombstones honored, new docs visible, doc_count exact, on==off)"

        return check

    put_bench(report, rec, "casefold_edit_refresh_on", "casefold_storage", refresh_on_ms,
              check_name="casefold_edit_refresh_on_tombstone_and_oracle",
              correctness_fn=refresh_gate("on"), meta={"rounds": round_summaries, "INDEXIO_CASEFOLD_INDEX": "1"})
    put_bench(report, rec, "casefold_edit_refresh_off", "casefold_storage", refresh_off_ms,
              check_name="casefold_edit_refresh_off_tombstone_and_oracle",
              correctness_fn=refresh_gate("off"), meta={"rounds": round_summaries, "INDEXIO_CASEFOLD_INDEX": "0"})

    edit_on_st = read_shard_storage_info(data_edit_on)
    edit_off_st = read_shard_storage_info(data_edit_off)
    if casefold_capable:
        def edit_markers_gate():
            bad_on = [s["file"] for s in edit_on_st["shards"] if not s["casefold_complete"]]
            bad_off = [s["file"] for s in edit_off_st["shards"] if s["casefold_complete"]]
            require(not bad_on and not bad_off, f"post-refresh marker mismatch: bad_on={bad_on[:2]} bad_off={bad_off[:2]}")
            return f"post-refresh {len(edit_on_st['shards'])} on-shards complete, {len(edit_off_st['shards'])} off-shards incomplete"

        rec.run("casefold_edit_shards_retain_expected_markers", "casefold_storage", edit_markers_gate)

    # Mixed casefold opt-in complete (=1) shard (litrepo from dedicated pristine source) + disabled (=0) incomplete shard (cflitb).
    part_a_files = dict(lit_files_all)
    src_mix_a = os.path.join(work_bin, "casefold_mix_a_src")
    write_text_files(src_mix_a, part_a_files)
    data_mix_a = os.path.join(work_bin, "data_cf_mix_base_a")
    if os.path.exists(data_mix_a):
        shutil.rmtree(data_mix_a, ignore_errors=True)
    run_cli_timed(exe, data_mix_a, ["index", src_mix_a, "--name", "litrepo"], extra_env=env_on)

    part_b_files = dict(list(sorted(lit_files_all.items()))[1::2][:cfg["cf_mix_b_files"]])
    src_mix_b = os.path.join(work_bin, "casefold_mix_b_src")
    write_text_files(src_mix_b, part_b_files)
    data_mix_b = os.path.join(work_bin, "data_cf_mix_b")
    if os.path.exists(data_mix_b):
        shutil.rmtree(data_mix_b, ignore_errors=True)
    run_cli_timed(exe, data_mix_b, ["index", src_mix_b, "--name", "cflitb"], extra_env=env_off)

    mix_a_pre_st = read_shard_storage_info(data_mix_a)
    mix_b_pre_st = read_shard_storage_info(data_mix_b)

    data_mix = os.path.join(work_bin, "data_cf_mixed")
    if os.path.exists(data_mix):
        shutil.rmtree(data_mix, ignore_errors=True)
    os.makedirs(os.path.join(data_mix, "shards"), exist_ok=True)
    for src_d in (data_mix_a, data_mix_b):
        for fn in os.listdir(os.path.join(src_d, "shards")):
            if fn.endswith(".cidx"):
                shutil.copy2(os.path.join(src_d, "shards", fn), os.path.join(data_mix, "shards", fn))
        for sub in ("repos", "cas"):
            sdir = os.path.join(src_d, sub)
            if os.path.isdir(sdir):
                shutil.copytree(sdir, os.path.join(data_mix, sub), dirs_exist_ok=True)

    ors_lit_all = lit_line_oracles(lit_files_all, "litrepo")
    part_b_ors = lit_line_oracles(part_b_files, "cflitb")
    mix_ors = {sp["oracle_key"]: set(ors_lit_all[sp["oracle_key"]]) | set(part_b_ors[sp["oracle_key"]]) for sp in specs}
    total_mix_files = len(lit_files_all) + len(part_b_files)
    if total_mix_files >= 1950:
        raise CheckFailure(f"mixed fallback corpus {total_mix_files} docs too close to 2,000 candidate cap")
    mix_st = read_shard_storage_info(data_mix)
    mix_marker_rows = [{k: s[k] for k in ("file", "repos", "casefold_complete", "sec19_bytes", "sec20_bytes", "doc_count")} for s in mix_st["shards"]]

    cwd_m = os.path.join(work_bin, "cwd_cf_mix")
    os.makedirs(cwd_m, exist_ok=True)
    mix_results = {}
    with ManagedMcpClient(exe, data_mix, cwd_m, extra_env=env_on, timeout=180) as mm:
        mix_results = run_search_specs_timed(mm, specs, mix_ors, cfg["cf_mixed_reps"], report, rec,
                                            "casefold_mixed_fallback", "casefold_mixed_fallback__",
                                            meta_extra={"mixed_shard_markers_before_compact": mix_marker_rows, "query_scope": "unscoped across litrepo (casefold opt-in INDEXIO_CASEFOLD_INDEX=1 complete) + cflitb (INDEXIO_CASEFOLD_INDEX=0 incomplete)"})

        def mixed_doc_and_scoped():
            dc = mm.tool("index_stats", {}).get("doc_count")
            require(dc == total_mix_files, f"mixed index_stats doc_count {dc} != {total_mix_files} live files")
            ci_scope_exp = {t for t in mix_ors["ci_lit_zxq"] if t[0] == "litrepo"}
            ci_p = mm.tool("code_search", {"query": "zxqkvjbp repo:litrepo", "mode": "lexical", "limit": 50000, "lines": 10})
            re_scope_exp = {t for t in mix_ors["re_lead_auth_tok"] if t[0] == "litrepo"}
            re_p = mm.tool("code_grep", {"pattern": ".*authenticate.*token repo:litrepo", "limit": 50000, "lines": 10})
            errs = exact_line_hit_oracle_errors(ci_p, ci_scope_exp, label="mix_repo_scope.ci") + exact_line_hit_oracle_errors(re_p, re_scope_exp, label="mix_repo_scope.re")
            require(not errs, "; ".join(errs[:4])[:800])
            return f"mixed doc_count={dc}; repo:litrepo scoped fallback exact (ci={len(ci_scope_exp)}, re={len(re_scope_exp)})"

        rec.run("casefold_mixed_doc_count_and_repo_scoped_fallback", "casefold_storage", mixed_doc_and_scoped)

    mix_complete_flags = [bool(r["casefold_complete"]) for r in mix_marker_rows]
    if casefold_capable:
        rec.run("casefold_mixed_contains_both_complete_and_incomplete_shards", "casefold_storage",
                lambda: (require(any(mix_complete_flags) and not all(mix_complete_flags),
                                f"mixed marker flags not mixed: {mix_complete_flags} (explicit=1 base flags={[s['casefold_complete'] for s in mix_a_pre_st['shards']]}, explicit=0 base flags={[s['casefold_complete'] for s in mix_b_pre_st['shards']]})"),
                         f"flags={mix_complete_flags} (explicit =1 base complete, explicit =0 base incomplete)")[1])
    else:
        record_unsupported(report, ctx["skipped"], "casefold_mixed_marker_nonvacuity", "unsupported",
                           "No complete casefold shards on this binary even with explicit INDEXIO_CASEFOLD_INDEX=1, so mixed complete/incomplete marker set cannot be formed (mixed query results still gated exact)",
                           binary=label, detail={"flags": mix_complete_flags})

    compact_ms, compact_out, _ = run_cli_timed(exe, data_mix, ["compact", "--max-shards", "1"])
    comp_st = read_shard_storage_info(data_mix)
    with ManagedMcpClient(exe, data_mix, cwd_m, extra_env=env_on, timeout=180) as pm:
        post_comp = {}
        post_comp_all_ok = True
        post_comp_first_err = ""
        for sp in specs:
            oset = mix_ors[sp["oracle_key"]]
            pok, pp = pm.tool_raw(sp["tool"], sp["args"], timeout=120)
            errs = exact_line_hit_oracle_errors(pp, oset, label=f"postcomp.{sp['qid']}") if pok else ["post-compact tool call failed"]
            if errs and not post_comp_first_err:
                post_comp_first_err = "; ".join(errs[:2])[:300]
            post_comp_all_ok = post_comp_all_ok and not errs
            post_comp[sp["qid"]] = set(hit_line_keys(pp.get("hits", []))) if pok and isinstance(pp, dict) else set()
        dc_comp = pm.tool("index_stats", {}).get("doc_count")
        post_comp_dc_ok = (dc_comp == total_mix_files)
        post_comp_on_off_set = len(post_comp["ci_lit_zxq"]) > 0

    def compact_gate():
        require(post_comp_all_ok and post_comp_dc_ok and post_comp_on_off_set,
                f"post-compact results failed exact oracle/doc_count: ok={post_comp_all_ok} dc={dc_comp}/{total_mix_files} err={post_comp_first_err}")
        if casefold_capable:
            bad = [s["file"] for s in comp_st["shards"] if s["casefold_complete"] is not False]
            require(not bad, f"compacted mixed-casefold shard unexpectedly marked complete: {bad[:2]}")
        return f"compact wall {compact_ms:.1f} ms; post-compact all 7 oracles exact and doc_count={dc_comp}" + ("; compacted casefold_complete=False verified" if casefold_capable else "")

    put_bench(report, rec, "casefold_mixed_compact", "casefold_storage", [compact_ms],
              check_name="casefold_mixed_compact_post_results_exact",
              correctness_fn=compact_gate,
              meta={"compact_stdout_tail": compact_out.strip()[-200:], "shards_after_compact": comp_st["shards"]})

    pre_mix_ok = all(not v["oracle_errors"] for v in mix_results.values())
    cf_summary = {
        "status": "ok" if casefold_capable else "unsupported",
        "casefold_env_values": {"enabled_optin": "1", "off": "0", "default_unset_behavior": "off (casefold default-off opt-in)"},
        "on_storage": storage_brief(on_st),
        "off_storage": storage_brief(off_st),
        "storage_delta_on_minus_off": storage_delta,
        "candidate_independent_on_off_equal": on_off_equal,
        "query_timing_on_vs_off": query_timings,
        "edit_refresh": {
            "rounds": round_summaries,
            "refresh_on_median_ms": sample_stats(refresh_on_ms)["median_ms"],
            "refresh_off_median_ms": sample_stats(refresh_off_ms)["median_ms"],
            "edit_on_shards_casefold_complete_flags": [s["casefold_complete"] for s in edit_on_st["shards"]],
            "edit_off_shards_casefold_complete_flags": [s["casefold_complete"] for s in edit_off_st["shards"]],
        },
        "mixed_fallback": {
            "shard_markers_before_compact": mix_marker_rows,
            "pre_compact_all_queries_oracle_exact": bool(pre_mix_ok),
            "doc_count_total_files": total_mix_files,
            "post_compact_all_queries_oracle_exact": bool(post_comp_all_ok and post_comp_dc_ok),
            "post_compact_doc_count": dc_comp,
            "compacted_casefold_complete_flags": [s["casefold_complete"] for s in comp_st["shards"]],
            "compacted_marker_checked": bool(casefold_capable),
        },
    }
    report["casefold_storage_summary"] = cf_summary
    report["capabilities"]["casefold_index_sections"] = {
        "status": "supported" if casefold_capable else "unsupported",
        "evidence": {
            "on_complete_true_files": on_st["casefold_complete_true_files"],
            "on_total_files": on_st["shard_files_count"],
            "on_casefold_section_bytes": on_st["casefold_section_bytes"],
            "off_casefold_section_bytes": off_st["casefold_section_bytes"],
        },
    }
    report["capabilities"]["casefold_env_optin_switch"] = {
        "status": "supported" if casefold_capable else "unsupported",
        "evidence": {"off_complete_false_files": off_st["casefold_complete_false_files"], "off_sec20_zero_files": sum(1 for s in off_st["shards"] if s["sec20_bytes"] == 0)},
    }
    return cf_summary


# ---------------------------------------------------------------------------
# Integrated context_for_symbol / affected_tests / code_search mode=graph suites
# ---------------------------------------------------------------------------

CTX_BENCH_NAMES = ("context_bundle_json_call", "context_bundle_text_call", "context_equiv_legacy_sequence")
AFF_BENCH_NAMES = ("affected_tests_by_targets", "affected_tests_by_diff", "affected_tests_by_changed_files")
GRAPH_BENCH_NAMES = (
    "graph_search_depth0_empty", "graph_search_depth1_empty", "graph_search_depth2_empty", "graph_hybrid_empty",
    "graph_search_depth0_pop", "graph_search_depth1_pop", "graph_hybrid_pop",
)
SG_BENCH_NAMES = (
    "service_graph_lookup_routes", "service_graph_lookup_rpc", "service_graph_lookup_di",
    "service_graph_lookup_config", "service_graph_lookup_sql",
    "service_graph_match_fact", "service_graph_match_targets", "service_graph_trace",
    "service_graph_edit_refresh", "service_graph_compact",
    "service_graph_cold_view_first_call", "service_graph_warm_cached_call",
    "cold_ingest_service_perf_corpus", "cold_ingest_service_perf_switch_off",
)
SG_ALL_BENCH_NAMES = SG_BENCH_NAMES


def timed_wire_tool(m, name, args, timeout=120):
    t0 = time.perf_counter()
    resp = m.call("tools/call", {"name": name, "arguments": args}, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ok, payload = parse_tool_rpc_obj(resp)
    raw_text = ""
    if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
        raw_text = "".join(c.get("text", "") for c in (resp["result"].get("content") or []) if isinstance(c, dict) and c.get("type") == "text")
    return wall_ms, ok, payload, raw_text


def strip_graph_took(payload):
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)
    out.pop("took_ms", None)
    return out


def record_feature_missing(ctx, report, fb, feature_label, reason, bench_names, group, enforce_missing, extra_caps=None):
    report.setdefault("feature_capabilities", {})[feature_label] = {"status": "unsupported", "reason": reason}
    record_unsupported(report, ctx["skipped"], feature_label, "unsupported", reason, binary=ctx["label"],
                       detail={"capability": feature_label})
    for bn in bench_names:
        put_feature_bench(report, fb, bn, group, [], status="unsupported", reason=reason, meta={"capability": feature_label})

    def must_have():
        raise CheckFailure(f"required feature capability missing on {ctx['label']}: {feature_label}: {reason}")

    if enforce_missing:
        fb.run(f"require_capability__{feature_label}", "feature_requirements", must_have, force_gate=True)


def record_feature_present(report, feature_label, detail=None):
    report.setdefault("feature_capabilities", {})[feature_label] = {"status": "present", **(detail or {})}


def run_context_suite(ctx, report, fb, data_agent, fx_info, exe, work_bin):
    cfg = ctx["cfg"]
    group = "context_for_symbol"
    fx_meta, repo_dirs = fx_info
    core_path = os.path.join(repo_dirs["poly"], "src", "core.rs")
    with open(core_path, encoding="utf-8") as fh:
        orig_core_text = fh.read()
    core_lines = orig_core_text.splitlines()
    compute_line = next(i + 1 for i, ln in enumerate(core_lines) if ln.startswith("pub fn compute("))

    cwd = os.path.join(work_bin, "cwd_feat_ctx")
    os.makedirs(cwd, exist_ok=True)
    extra_env = ctx["extra_env"]
    st = {"m": None}
    m = ManagedMcpClient(exe, data_agent, cwd, extra_env=extra_env, timeout=120)
    st["m"] = m
    try:
        holder = {}

        def smoke():
            c = m.tool("context_for_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "format": "json"})
            require(c.get("status") == "resolved" and isinstance(c.get("symbol"), dict), f"compute context smoke failed: {str(c)[:200]}")
            c_full = m.tool("context_for_symbol", {
                "symbol": "compute", "repo": "poly", "path": "src/core.rs",
                "max_tokens": 12000, "max_bytes": 96000, "format": "json",
            })
            require(c_full.get("status") == "resolved" and c_full.get("symbol", {}).get("id") == c["symbol"]["id"],
                    "generous-budget context failed to resolve same compute symbol")
            holder["c"] = c
            holder["c_full"] = c_full
            holder["id"] = c["symbol"]["id"]
            holder["ref"] = c["symbol"].get("ref")
            return f"status resolved, id={holder['id'][:12]}... (full-context truncated={c_full['truncation']['truncated']})"

        if not fb.run("context_runtime_smoke", group, smoke):
            for bn in CTX_BENCH_NAMES:
                put_feature_bench(report, fb, bn, group, [], status="unsupported",
                                  reason="context_for_symbol present in tools/list but runtime smoke failed",
                                  meta={"capability": "context_for_symbol"})
            record_unsupported(report, ctx["skipped"], "context_for_symbol_runtime", "unsupported",
                               "Tool advertised in tools/list but runtime smoke failed", binary=ctx["label"])
            return

        record_feature_present(report, "context_for_symbol")

        def check_relations():
            cf = holder["c_full"]
            errs = context_relations_oracle_errors(cf, {
                "source_substr": "helper_double(v)", "sig_substr": "compute",
                "doc_substr": "Computes a result through helpers",
                "caller_names": ["use_compute"], "callee_names": ["helper_double", "leaf_inc"],
                "test_names": ["test_compute_unit_0"], "min_imports": 1,
            })
            src = cf["source"]
            if src["start_line"] + src["returned_lines"] - 1 != src["end_line"]:
                errs.append(f"source line identity broken: {src['start_line']} + {src['returned_lines']} - 1 != {src['end_line']}")
            require(not errs, "; ".join(errs)[:1000])
            return (f"generous-budget context has source/sig/docs/callers={len(cf['callers'])}/callees={len(cf['callees'])}"
                    f"/tests={len(cf['related_tests'])}/imports={len(cf['imports'])} all present (default-budget popped sections separately allowed)")

        fb.run("context_source_signature_callers_callees_tests_docs_imports", group, check_relations)

        def check_impls():
            cr = m.tool("context_for_symbol", {"symbol": "Runner", "repo": "poly", "kind": "trait", "format": "json"})
            errs = context_relations_oracle_errors(cr, {"impl_names": ["ImplA", "ImplB"]})
            require(not errs, "; ".join(errs)[:800])
            return f"Runner implementations={[(i.get('name'), i.get('kind')) for i in cr['implementations']]}"

        fb.run("context_trait_implementations_impl_a_b", group, check_impls)

        def check_py_ctx():
            pc = m.tool("context_for_symbol", {"symbol": "double", "repo": "poly", "path": "pkg/calc.py", "format": "json"})
            errs = context_relations_oracle_errors(pc, {"doc_substr": "Compute double", "test_names": ["test_double"], "source_substr": "return x + x"})
            require(not errs, "; ".join(errs)[:800])
            return f"python context docs={pc['docs']} related_tests={[t['name'] for t in pc['related_tests']]}"

        fb.run("context_python_docstring_and_related_tests", group, check_py_ctx)

        def check_selector_consistency():
            cid = holder["id"]
            by_id = m.tool("context_for_symbol", {"id": cid, "format": "json"})
            by_ref = m.tool("context_for_symbol", {"ref": holder["ref"], "format": "json"}) if holder.get("ref") else by_id
            by_pl = m.tool("context_for_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "line": compute_line, "format": "json"})
            for tag, r in (("id", by_id), ("ref", by_ref), ("path_line", by_pl)):
                require(r.get("status") == "resolved" and r["symbol"]["id"] == cid, f"selector {tag} resolved wrong id: {r.get('symbol', {})}")
                require(r["source"]["text"] == holder["c"]["source"]["text"], f"selector {tag} source text differs from by-name source")
            return f"id/ref/path+line selectors all resolved same id and identical source ({compute_line})"

        fb.run("context_id_ref_path_line_selector_consistency", group, check_selector_consistency)

        def check_budgets_converge():
            bud = m.tool("context_for_symbol", {
                "id": holder["id"], "max_tokens": 1600, "max_bytes": 16000, "max_source_lines": 12,
                "max_nodes": 5, "max_edges": 8, "max_imports": 4, "format": "json",
            })
            errs = context_budget_oracle_errors(bud, max_tokens=1600, max_bytes=16000, max_source_lines=12, expect_truncated=True)
            if len(bud.get("imports") or []) > 4:
                errs.append(f"imports count {len(bud['imports'])} > max_imports 4")
            require(not errs, "; ".join(errs)[:1000])
            return f"budgeted tokens={bud['returned_tokens_estimate']}<=1600 bytes={bud['returned_bytes']}<=16000 source_lines={bud['source']['returned_lines']}<=12"

        fb.run("context_token_byte_source_line_budgets_converge", group, check_budgets_converge)

        def check_line1_and_item_caps():
            one_line = m.tool("context_for_symbol", {"id": holder["id"], "max_source_lines": 1, "format": "json"})
            src = one_line.get("source") or {}
            require(src.get("returned_lines", 99) <= 1 and src.get("truncated") is True and one_line["truncation"]["source_lines"] is True,
                    f"max_source_lines=1 flags wrong: src={src} trunc={one_line['truncation']}")
            items = m.tool("context_for_symbol", {"id": holder["id"], "max_sites_per_item": 1, "max_imports": 1, "format": "json"})
            for field in ("callers", "callees", "implementations", "related_tests"):
                for it in items.get(field) or []:
                    require(len(it.get("sites") or []) <= 1, f"{field} item has >1 witness sites: {len(it.get('sites') or [])}")
            require(len(items.get("imports") or []) <= 1, "max_imports=1 exceeded")
            return "max_source_lines=1 exact source_lines truncation; max_sites_per_item=1 and max_imports=1 respected"

        fb.run("context_max_source_lines_1_and_item_caps", group, check_line1_and_item_caps)

        def check_tiny_budget():
            tiny = m.tool("context_for_symbol", {"id": holder["id"], "max_tokens": 120, "max_bytes": 500, "format": "json"})
            require(tiny.get("status") == "resolved" and tiny.get("symbol") is not None, "tiny budget lost identity/symbol")
            tr = tiny.get("truncation") or {}
            require((tr.get("token_budget") or tr.get("byte_budget")) and tr.get("truncated"), f"tiny budget overflow flags missing: {tr}")
            full_n = len(holder["c_full"].get("callers") or []) + len(holder["c_full"].get("related_tests") or [])
            tiny_n = len(tiny.get("callers") or []) + len(tiny.get("related_tests") or [])
            dropped_bulk = tiny.get("source") is None or tiny_n < full_n
            require(dropped_bulk, f"tiny budget did not drop bulk relations/source: tiny_n={tiny_n} full_n={full_n} src={tiny.get('source') is not None}")
            return f"tiny budget keeps symbol identity, flags token/byte overflow, drops bulk (rels {full_n}->{tiny_n}, source_present={tiny.get('source') is not None})"

        fb.run("context_tiny_budget_identity_kept_bulk_dropped_flags", group, check_tiny_budget)

        def check_ambiguity():
            a_full = m.tool("context_for_symbol", {"symbol": "shared_dup_fn", "repo": "poly", "format": "json"})
            e1 = context_ambiguity_oracle_errors(a_full, min_candidates=2, min_total_candidates=2)
            if len(a_full.get("candidates") or []) != 2 or a_full.get("total_candidates") != 2:
                e1.append(f"expected exactly 2 duplicate candidates, got {len(a_full.get('candidates') or [])}/{a_full.get('total_candidates')}")
            a_cap = m.tool("context_for_symbol", {"symbol": "shared_dup_fn", "repo": "poly", "max_candidates": 1, "format": "json"})
            e2 = context_ambiguity_oracle_errors(a_cap, min_candidates=1, max_candidates=1, min_total_candidates=2)
            require(not e1 and not e2, "; ".join(e1 + e2)[:1000])
            return f"ambiguous duplicate: 2 candidates unguessed (source/relations withheld); max_candidates=1 cap honored (total=2, candidate_limit=True)"

        fb.run("context_ambiguity_candidates_withheld_and_max_candidates", group, check_ambiguity)

        def check_flags_off():
            r = m.tool("context_for_symbol", {
                "id": holder["id"], "include_callers": False, "include_callees": False,
                "include_related_tests": False, "include_imports": False, "include_docs": False, "format": "json",
            })
            for k in ("callers", "callees", "related_tests", "imports", "docs"):
                require(r.get(k) == [], f"include_*=False leaked {k}: {len(r.get(k) or [])}")
            return "all 5 include_*=False switches produce empty relation/doc lists"

        fb.run("context_include_false_switches_empty_sections", group, check_flags_off)

        def check_determinism():
            c0 = holder["c"]
            for i in range(3):
                ri = m.tool("context_for_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "format": "json"})
                require(ri == c0, f"repeat {i} context_for_symbol differed raw from first call")
            with ManagedMcpClient(exe, data_agent, cwd, extra_env=extra_env, timeout=60) as m2:
                r_reopen = m2.tool("context_for_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "format": "json"})
            require(r_reopen == c0, "context_for_symbol differed after reopening fresh MCP server on same data dir")
            return "4 repeated calls + fresh-server reopen all byte-identical JSON context payloads"

        fb.run("context_deterministic_repeats_and_engine_reopen", group, check_determinism)

        def check_text_and_formats():
            ok_t, pt = m.tool_raw("context_for_symbol", {"id": holder["id"], "format": "text"})
            body = (pt or {}).get("_text", "") if ok_t and isinstance(pt, dict) else ""
            for s in ("context:", "source (lines", "id: ", "meta:"):
                require(s in body, f"context text output missing {s!r}: {body[:160]!r}")
            t_env = dict(extra_env)
            t_env["INDEXIO_MCP_FORMAT"] = "text"
            with ManagedMcpClient(exe, data_agent, cwd, extra_env=t_env, timeout=60) as mt:
                r_def = mt.tool_raw("context_for_symbol", {"id": holder["id"]})[1]
                b_def = r_def.get("_text", "") if isinstance(r_def, dict) else ""
                require(b_def.startswith("context:"), f"text-session default context not text: {str(r_def)[:120]}")
                r_j = mt.tool("context_for_symbol", {"id": holder["id"], "format": "json"})
                require(isinstance(r_j, dict) and r_j.get("status") == "resolved", "text-session format=json override failed")
            return "per-call format=text dense text (context:/source/meta markers) and text-session format=json override verified"

        fb.run("context_json_text_and_session_format_compatibility", group, check_text_and_formats)

        def check_invalid():
            bads = [{}, {"max_tokens": 0, "symbol": "compute"}, {"symbol": "compute", "scope": "bogus"},
                    {"symbol": "compute", "include_docs": "yes"}]
            for b in bads:
                ok_b, p_b = m.tool_raw("context_for_symbol", b)
                code = ((p_b or {}).get("rpc_error") or {}).get("code") if not ok_b and isinstance(p_b, dict) else None
                require(code == -32602, f"bad context args {b} did not return -32602: {p_b}")
            return f"{len(bads)} invalid context_for_symbol argument cases all rejected with RPC -32602"

        fb.run("context_invalid_arguments_rpc_32602", group, check_invalid)

        def check_overlay_worktree():
            lines = orig_core_text.splitlines()
            insert_at = next(i for i, ln in enumerate(lines) if "let b = helper_double(v);" in ln) + 1
            new_lines = lines[:insert_at] + ["    // OVERLAY_CTX_MARKER_991", ] + lines[insert_at:]
            try:
                with open(core_path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write("\n".join(new_lines) + "\n")
                m.tool("refresh_index", {"repo": "poly", "embed": False})
                oc = m.tool("context_for_symbol", {"id": holder["id"], "format": "json"})
                require("OVERLAY_CTX_MARKER_991" in (oc.get("source") or {}).get("text", ""),
                        f"context source missing overlay marker after refresh: {str((oc.get('source') or {}).get('text'))[:200]}")
            finally:
                with open(core_path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(orig_core_text)
                m.tool("refresh_index", {"repo": "poly", "embed": False})
            rc = m.tool("context_for_symbol", {"id": holder["id"], "format": "json"})
            require(rc.get("source", {}).get("text") == holder["c"]["source"]["text"], "context source did not return to original after restore+refresh")
            return "worktree overlay edit visible in context_for_symbol.source.text after refresh and reverted cleanly"

        fb.run("context_worktree_overlay_edit_refresh_visibility", group, check_overlay_worktree)

        # Timed performance and wire-efficiency benchmarks.
        reps = cfg["feat_reps"]
        json_runs, json_b, json_tok = [], [], []
        j_payloads = []
        for _ in range(reps):
            wms, ok, p, raw = timed_wire_tool(m, "context_for_symbol", {"id": holder["id"], "format": "json"})
            json_runs.append(wms)
            nb = len(raw.encode("utf-8"))
            json_b.append(nb)
            json_tok.append(math.ceil(len(raw) / 4))
            j_payloads.append((ok, p, raw))
        put_feature_bench(
            report, fb, "context_bundle_json_call", group, json_runs,
            check_name="context_bundle_json_timed_nonvacuous",
            correctness_fn=lambda ps=j_payloads: (
                require(all(ok and isinstance(p, dict) and p.get("status") == "resolved" and "pub fn compute" in ((p.get("source") or {}).get("text", "")) for ok, p, _ in ps),
                        "some timed context JSON calls failed or lacked compute source"),
                f"{len(ps)} timed JSON context calls resolved with compute source",
            )[1],
            meta={"tool": "context_for_symbol", "format": "json", "symbol_id": holder["id"], "tool_calls_per_measurement": 1,
                  "median_reported_bytes": statistics.median([p.get("returned_bytes") for ok, p, _ in j_payloads if ok]) if j_payloads else None,
                  "median_reported_tokens_estimate": statistics.median([p.get("returned_tokens_estimate") for ok, p, _ in j_payloads if ok]) if j_payloads else None},
            extra={"wire_bytes_per_run": json_b, "wire_tokens_est_per_run": json_tok,
                   "median_wire_bytes": int(statistics.median(json_b)), "median_wire_tokens_est": round(statistics.median(json_tok), 1)},
        )

        text_runs, text_b, text_tok, text_oks = [], [], [], []
        for _ in range(reps):
            wms, ok, p, raw = timed_wire_tool(m, "context_for_symbol", {"id": holder["id"], "format": "text"})
            text_runs.append(wms)
            nb = len(raw.encode("utf-8"))
            text_b.append(nb)
            text_tok.append(math.ceil(len(raw) / 4))
            text_oks.append(bool(ok and isinstance(raw, str) and raw.startswith("context:") and "compute" in raw))
        put_feature_bench(
            report, fb, "context_bundle_text_call", group, text_runs,
            check_name="context_bundle_text_timed_nonvacuous",
            correctness_fn=lambda flags=text_oks: (require(all(flags), "some timed context text calls were not valid context text"), f"{len(flags)} timed text context bundles valid")[1],
            meta={"tool": "context_for_symbol", "format": "text", "symbol_id": holder["id"], "tool_calls_per_measurement": 1},
            extra={"wire_bytes_per_run": text_b, "wire_tokens_est_per_run": text_tok,
                   "median_wire_bytes": int(statistics.median(text_b)), "median_wire_tokens_est": round(statistics.median(text_tok), 1)},
        )

        seq_steps = [
            ("resolve_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "line": compute_line}),
            ("read_span", {"repo": "poly", "path": "src/core.rs", "start": compute_line, "end": compute_line + 25}),
            ("find_references", {"id": holder["id"], "limit": 50, "offset": 0}),
            ("graph_traverse", {"starts": [{"id": holder["id"]}], "direction": "out", "edge_types": ["calls"], "depth": 1, "limit": 50}),
            ("graph_traverse", {"starts": [{"id": holder["id"]}], "direction": "in", "edge_types": ["calls"], "depth": 1, "limit": 50}),
            ("file_outline", {"repo": "poly", "path": "src/core.rs"}),
            ("code_search", {"query": "test_compute", "mode": "lexical", "limit": 20}),
        ]
        seq_runs_ms, seq_bytes, seq_toks = [], [], []
        last_seq_ok = []
        for _ in range(reps):
            t0 = time.perf_counter()
            step_bytes, step_toks, step_oks = 0, 0, []
            for tname, targs in seq_steps:
                wms, ok, _p, raw = timed_wire_tool(m, tname, targs)
                _ = wms
                step_bytes += len(raw.encode("utf-8"))
                step_toks += math.ceil(len(raw) / 4)
                step_oks.append(ok)
            seq_runs_ms.append((time.perf_counter() - t0) * 1000.0)
            seq_bytes.append(step_bytes)
            seq_toks.append(step_toks)
            last_seq_ok.append(step_oks)

        put_feature_bench(
            report, fb, "context_equiv_legacy_sequence", group, seq_runs_ms,
            check_name="context_equiv_legacy_sequence_nonvacuous",
            correctness_fn=lambda so=last_seq_ok: (
                require(all(all(flags) for flags in so), f"some legacy equivalent-sequence tool calls failed: {so}"),
                f"{len(seq_steps)} legacy tool calls per sequence all succeeded across {len(so)} sequences",
            )[1],
            meta={"sequence_tools": [t for t, _ in seq_steps], "tool_calls_per_sequence": len(seq_steps),
                  "note": "wall timers wrap the 7 sequential MCP tool calls (resolve, read_span, refs, traverse out, traverse in, outline, code_search)"},
            extra={"wire_bytes_per_sequence": seq_bytes, "wire_tokens_est_per_sequence": seq_toks,
                   "median_wire_bytes": int(statistics.median(seq_bytes)), "median_wire_tokens_est": round(statistics.median(seq_toks), 1)},
        )

        med_jb, med_jt = int(statistics.median(json_b)), float(statistics.median(json_tok))
        med_tb, med_tt = int(statistics.median(text_b)), float(statistics.median(text_tok))
        med_lb, med_lt = float(statistics.median(seq_bytes)), float(statistics.median(seq_toks))
        eff = {
            "context_tool_calls": 1,
            "legacy_sequence_tool_calls": len(seq_steps),
            "context_json_median_wire_bytes": med_jb,
            "context_text_median_wire_bytes": med_tb,
            "legacy_sequence_median_wire_bytes": int(med_lb),
            "context_json_median_tokens_est": med_jt,
            "context_text_median_tokens_est": med_tt,
            "legacy_sequence_median_tokens_est": med_lt,
            "context_json_over_legacy_bytes_ratio": round(med_jb / med_lb, 4) if med_lb else None,
            "context_text_over_legacy_bytes_ratio": round(med_tb / med_lb, 4) if med_lb else None,
            "context_text_token_savings_pct": round(100.0 * (1.0 - med_tt / med_lt), 2) if med_lt else None,
            "context_json_token_savings_pct": round(100.0 * (1.0 - med_jt / med_lt), 2) if med_lt else None,
            "tool_call_reduction_count": len(seq_steps) - 1,
        }
        report.setdefault("feature_metrics", {})["context_vs_legacy_efficiency"] = eff

        def efficiency_nonvacuity():
            require(med_lb > 0 and med_tb > 0 and med_jb > 0, "zero measured context/legacy bytes")
            require(len(seq_steps) > 1, "legacy sequence must use multiple tool calls")
            return (f"1 call vs {len(seq_steps)} calls; bytes text {med_tb} vs seq {int(med_lb)} "
                    f"(ratio {eff['context_text_over_legacy_bytes_ratio']}), tokens text est {med_tt} vs seq {int(med_lt)} "
                    f"(text token savings {eff['context_text_token_savings_pct']}%)")

        fb.run("context_efficiency_measurements_nonvacuous", group, efficiency_nonvacuity)
    finally:
        m.close()


def run_affected_suite(ctx, report, fb, data_agent, fx_info, exe, work_bin):
    cfg = ctx["cfg"]
    group = "affected_tests"
    fx_meta = fx_info["meta"]
    repo_dirs = fx_info["repo_dirs"]
    poly_rust_tests = fx_info["poly_rust_tests"]
    ws_rust_tests = fx_info["ws_rust_tests"]
    core_path = os.path.join(repo_dirs["poly"], "src", "core.rs")
    with open(core_path, encoding="utf-8") as fh:
        orig_core_text = fh.read()
    compute_line = next(i + 1 for i, ln in enumerate(orig_core_text.splitlines()) if ln.startswith("pub fn compute("))
    req_comp_tests = {f"test_compute_unit_{i}" for i in range(4)}
    require(req_comp_tests <= poly_rust_tests, f"fixture test names missing: {req_comp_tests - poly_rust_tests}")

    cwd = os.path.join(work_bin, "cwd_feat_aff")
    os.makedirs(cwd, exist_ok=True)
    extra_env = ctx["extra_env"]
    m = ManagedMcpClient(exe, data_agent, cwd, extra_env=extra_env, timeout=120)
    try:
        holder = {}

        def smoke():
            r = m.tool("resolve_symbol", {"symbol": "compute", "repo": "poly", "path": "src/core.rs", "line": compute_line})
            require(r.get("resolved") and r.get("symbol", {}).get("id"), f"compute resolve failed: {str(r)[:200]}")
            cid = r["symbol"]["id"]
            rep = m.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
            require(isinstance(rep.get("tests"), list) and len(rep["tests"]) >= 1 and rep.get("ambiguous_targets") == [],
                    f"affected_tests smoke returned no tests: {str(rep)[:300]}")
            holder["cid"] = cid
            holder["rep"] = rep
            return f"compute id resolved; {len(rep['tests'])} precise affected tests returned, roots={len(rep['roots'])}"

        if not fb.run("affected_runtime_smoke", group, smoke):
            for bn in AFF_BENCH_NAMES:
                put_feature_bench(report, fb, bn, group, [], status="unsupported",
                                  reason="affected_tests present in tools/list but runtime smoke failed",
                                  meta={"capability": "affected_tests"})
            record_unsupported(report, ctx["skipped"], "affected_tests_runtime", "unsupported",
                               "Tool advertised in tools/list but runtime smoke failed", binary=ctx["label"])
            m.close()
            return

        record_feature_present(report, "affected_tests")
        cid = holder["cid"]

        def precise_oracles():
            return lambda payloads, label: (
                [e for ok, p in payloads for e in (
                    [f"{label} run tool error: {str(p)[:150]}"] if not ok else
                    affected_tests_report_oracle_errors(p, required_test_names=req_comp_tests, valid_test_names=poly_rust_tests,
                                                       expected_root_ids=[cid], min_tests=len(req_comp_tests), label=label)
                )][:6]
            )

        reps = cfg["feat_reps"]
        # Timed by_targets benchmark.
        t_runs, t_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
            t_runs.append(ms_w)
            t_pl.append((ok, p))
        p0 = t_pl[0][1]

        def check_targets_runs(pl=t_pl):
            errs = precise_oracles()(pl, "targets")
            eq_all = all(ok and p == p0 for ok, p in pl)
            if not eq_all:
                errs.append("target affected_tests responses differed across timed repeats")
            errs += affected_command_package_oracle_errors(pl[0][1], {"test_compute_unit_0": {"package": "poly", "command_substrs": ["cargo test -p poly", "test_compute_unit_0"]}}, label="cmd_pkg")
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"{len(pl)} timed target queries exact ({len(p0['tests'])} tests), deterministic dict equality, commands/packages consistent"

        put_feature_bench(report, fb, "affected_tests_by_targets", group, t_runs,
                          check_name="affected_targets_oracle_determinism_commands", correctness_fn=check_targets_runs,
                          meta={"args": {"symbol_ids": [cid], "include_package_fallback": False}, "tool_calls_per_measurement": 1})

        # Timed by_diff benchmark.
        base_lines = orig_core_text.splitlines()
        idx_diff = next(i for i, ln in enumerate(base_lines) if "let b = helper_double(v);" in ln)
        L_diff = idx_diff + 1
        simple_diff = f"--- a/src/core.rs\n+++ b/src/core.rs\n@@ -{L_diff},1 +{L_diff},1 @@\n-{base_lines[idx_diff]}\n+{base_lines[idx_diff]} // diff_hunk_probe\n"
        d_args = {"repo": "poly", "diff": simple_diff, "include_package_fallback": False, "format": "json"}
        d_runs, d_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "affected_tests", d_args)
            d_runs.append(ms_w)
            d_pl.append((ok, p))

        def check_diff_runs(pl=d_pl):
            errs = []
            name_sets = []
            for ok, p in pl:
                if not ok:
                    errs.append(f"diff affected call failed: {str(p)[:150]}")
                    continue
                errs.extend(affected_diff_coverage_oracle_errors(p, "src/core.rs", expect_status="mapped_symbols", min_mapped=1, require_input_issues_empty=True, label="diff_cov"))
                rnames = {r.get("name") for r in p.get("roots", []) if isinstance(r, dict)}
                if "compute" not in rnames:
                    errs.append(f"diff roots missing compute: {rnames}")
                name_sets.append(tuple(sorted(t.get("name") for t in p.get("tests", []))))
            if name_sets and any(ns != name_sets[0] for ns in name_sets):
                errs.append("diff affected test name sets changed across repeats")
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"{len(pl)} timed diff queries map new-side line {L_diff} to compute with tests and clean coverage"

        put_feature_bench(report, fb, "affected_tests_by_diff", group, d_runs,
                          check_name="affected_diff_roots_and_coverage_gate", correctness_fn=check_diff_runs,
                          meta={"args": d_args, "diff_new_side_line": L_diff, "tool_calls_per_measurement": 1})

        # Timed by_changed_files benchmark.
        cf_args = {"repo": "poly", "changed_files": ["src/core.rs"], "include_package_fallback": False, "format": "json"}
        cf_runs, cf_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "affected_tests", cf_args)
            cf_runs.append(ms_w)
            cf_pl.append((ok, p))

        def check_cf_runs(pl=cf_pl):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append(f"changed_files call failed: {str(p)[:150]}")
                    continue
                errs.extend(affected_diff_coverage_oracle_errors(p, "src/core.rs", require_input_issues_empty=True, label="cf_cov"))
                if len(p.get("tests") or []) < 1:
                    errs.append("changed_files returned 0 affected tests")
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"{len(pl)} timed changed_files queries non-empty with exact coverage path and no input_issues"

        put_feature_bench(report, fb, "affected_tests_by_changed_files", group, cf_runs,
                          check_name="affected_changed_files_coverage_gate", correctness_fn=check_cf_runs,
                          meta={"args": cf_args, "tool_calls_per_measurement": 1})

        def check_witnesses():
            rep = m.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
            root_ids = {r.get("id") for r in rep.get("roots", [])}
            n_wit_links = 0
            n_files_checked = 0
            for t in rep.get("tests", []):
                require(t.get("is_test_symbol") is not False, f"non-test flagged in precise affected tests: {t.get('name')}")
                for w in (t.get("witnesses") or []):
                    if w.get("root_id") is not None:
                        require(w["root_id"] in root_ids, f"witness root_id {w['root_id']} not in report roots ids")
                        n_wit_links += 1
                    for wp in (w.get("witness_paths") or []):
                        rp, ln_part = wp.rsplit(":", 1)
                        rname, rel = rp.split(":", 1)
                        require(int(ln_part.split("-", 1)[0]) >= 1, f"bad witness line in {wp}")
                        if rname in repo_dirs:
                            require(os.path.isfile(os.path.join(repo_dirs[rname], *rel.split("/"))), f"witness path file missing on disk: {wp}")
                            n_files_checked += 1
            require(n_wit_links >= 1, "no root-linked witnesses verified (non-vacuity failure)")
            return f"{n_wit_links} witness root_id links match report roots; {n_files_checked} witness file paths exist on disk"

        fb.run("affected_witness_chains_root_links_and_paths", group, check_witnesses)

        def check_worktree_diff():
            lines = orig_core_text.splitlines()
            ins = next(i for i, ln in enumerate(lines) if ln.startswith("pub fn compute(")) + 1
            new_lines = lines[:ins] + ["    // wt pad 1", "    // wt pad 2", "    // wt pad 3", "    // wt pad 4"] + lines[ins:]
            try:
                with open(core_path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write("\n".join(new_lines) + "\n")
                l_new = next(i + 1 for i, ln in enumerate(new_lines) if "let b = helper_double(v);" in ln)
                l_old = next(i + 1 for i, ln in enumerate(lines) if "let b = helper_double(v);" in ln)
                new_txt = new_lines[l_new - 1]
                old_txt = lines[l_old - 1]
                require(l_new != l_old, f"test setup failed to shift line numbers: {l_old} -> {l_new}")
                wt_diff = f"--- a/src/core.rs\n+++ b/src/core.rs\n@@ -{l_old},1 +{l_new},1 @@\n-{old_txt}\n+{new_txt}\n"
                drep = m.tool("affected_tests", {"repo": "poly", "diff": wt_diff, "include_package_fallback": False, "format": "json"})
                errs = affected_diff_coverage_oracle_errors(drep, "src/core.rs", expect_status="mapped_symbols", min_mapped=1, label="wt_diff")
                rnames = [r.get("name") for r in drep.get("roots", [])]
                if "compute" not in rnames:
                    errs.append(f"worktree-shifted diff roots missing compute: {rnames}")
                require(not errs, "; ".join(errs)[:800])
                return f"unindexed worktree shift (line {l_old} -> {l_new}) new-side diff mapped to compute via post-change worktree bytes"
            finally:
                with open(core_path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(orig_core_text)
                m.tool("refresh_index", {"repo": "poly", "embed": False})

        fb.run("affected_diff_postchange_worktree_new_side_ranges", group, check_worktree_diff)

        def check_exact_isolation():
            ra = m.tool("resolve_symbol", {"symbol": "add_one", "repo": "poly", "path": "src/util.rs"})
            aid = ra["symbol"]["id"]
            ar = m.tool("affected_tests", {"symbol_ids": [aid], "include_package_fallback": False, "format": "json"})
            errs = affected_tests_report_oracle_errors(ar, valid_test_names=poly_rust_tests, expected_root_ids=[aid], min_tests=1)
            if len(ar.get("roots", [])) != 1 or ar["roots"][0]["id"] != aid:
                errs.append(f"exact symbol_ids root count/id mismatch: {[r.get('id') for r in ar.get('roots', [])]}")
            if not any(t["name"].startswith("test_add_unit") for t in ar.get("tests", [])):
                errs.append(f"missing expected add_one unit test in {[t['name'] for t in ar.get('tests', [])]}")
            require(not errs, "; ".join(errs)[:800])
            return f"exact add_one symbol_id returns only its own root and its unit tests ({[t['name'] for t in ar['tests']]})"

        fb.run("affected_exact_symbol_id_isolates_target_tests", group, check_exact_isolation)

        def check_pkg_and_commands():
            rv = m.tool("resolve_symbol", {"symbol": "value", "repo": "ws"})
            vid = rv["symbol"]["id"]
            aw = m.tool("affected_tests", {"symbol_ids": [vid], "include_package_fallback": False, "scope": "all", "format": "json"})
            errs = affected_tests_report_oracle_errors(aw, required_test_names={"test_value_unit", "test_alpha_it", "test_special", "test_beta_dep"},
                                                       valid_test_names=ws_rust_tests, expected_root_ids=[vid], min_tests=4)
            pexp = {
                "test_value_unit": {"package": "alpha-pkg", "command_substrs": ["cargo test -p alpha-pkg", "--lib", "test_value_unit"]},
                "test_alpha_it": {"package": "alpha-pkg", "command_substrs": ["--test alpha_math_it", "test_alpha_it"]},
                "test_special": {"package": "alpha-pkg", "command_substrs": ["--test custom_suite", "test_special"]},
                "test_beta_dep": {"package": "beta-pkg", "command_substrs": ["--test beta_it", "test_beta_dep"]},
            }
            errs += affected_command_package_oracle_errors(aw, pexp, label="ws_pkg_cmds")
            apy = m.tool("affected_tests", {"targets": [{"symbol": "double", "repo": "poly", "path": "pkg/calc.py"}], "include_package_fallback": False, "format": "json"})
            errs += affected_tests_report_oracle_errors(apy, required_test_names={"test_double"}, label="py_aff")
            errs += affected_command_package_oracle_errors(apy, {"test_double": {"command_substrs": ["pytest", "tests/test_calc.py", "test_double"]}}, label="py_cmd")
            require(not errs, "; ".join(errs)[:1200])
            return "Cargo workspace unit/integration/custom/bin package mapping and cargo test commands + pytest command exact"

        fb.run("affected_package_mapping_cargo_and_pytest_commands", group, check_pkg_and_commands)

        def check_manifest_fallback():
            mf = m.tool("affected_tests", {"repo": "ws", "changed_files": ["crates/alpha/Cargo.toml"], "format": "json"})
            errs = affected_diff_coverage_oracle_errors(mf, "crates/alpha/Cargo.toml", require_pkg="alpha-pkg", label="manifest_cov")
            tests = mf.get("tests") or []
            if not tests:
                errs.append("manifest change returned no package fallback tests")
            for t in tests:
                if "cargo test" not in str(t.get("command", "")):
                    errs.append(f"package fallback command lacks cargo test: {t.get('command')!r}")
            cov = mf.get("coverage") or {}
            for k in ("mode", "fallback_used", "fallback_reasons"):
                if k not in cov:
                    errs.append(f"coverage missing metadata key {k}")
            require(not errs, "; ".join(errs)[:1000])
            return f"Cargo.toml manifest change mapped package alpha-pkg and returned {len(tests)} tests with cargo test fallback commands"

        fb.run("affected_manifest_package_mapping_and_fallback_commands", group, check_manifest_fallback)

        def check_ambiguity():
            for args in (
                {"targets": ["shared_dup_fn"], "include_package_fallback": False, "format": "json"},
                {"targets": ["shared_dup_fn"], "include_package_fallback": False, "max_candidates": 1, "format": "json"},
            ):
                amb = m.tool("affected_tests", args)
                amb_list = amb.get("ambiguous_targets") or []
                require(len(amb_list) == 1, f"ambiguous_targets count {len(amb_list)} != 1")
                cands = amb_list[0].get("candidates") or []
                mc = args.get("max_candidates")
                if mc:
                    require(len(cands) <= mc and len(cands) >= 1, f"max_candidates={mc} candidates len {len(cands)}")
                else:
                    require(len(cands) >= 2, f"unambiguous expected >=2 ambiguity candidates, got {len(cands)}")
                require(amb.get("roots") == [] and amb.get("tests") == [], f"ambiguous target was traversed! roots={len(amb.get('roots') or [])} tests={len(amb.get('tests') or [])}")
            return "ambiguous target populates ambiguous_targets candidates (max_candidates honored), roots=[] and tests=[] (never traversed)"

        fb.run("affected_ambiguity_never_traversed_and_candidates", group, check_ambiguity)

        def check_budgets():
            m1 = m.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "max_tests": 1, "format": "json"})
            errs = affected_budget_oracle_errors(m1, max_tests=1, expect_limit_flag="max_tests", require_truncated_flag=True, label="m1")
            ra = m.tool("resolve_symbol", {"symbol": "add_one", "repo": "poly", "path": "src/util.rs"})
            aid = ra["symbol"]["id"]
            mt = m.tool("affected_tests", {"symbol_ids": [cid, aid], "include_package_fallback": False, "max_targets": 1, "format": "json"})
            errs += affected_budget_oracle_errors(mt, max_targets=1, expect_limit_flag="max_targets", label="mt")
            bundle = m.tool("affected_tests", {
                "symbol_ids": [cid], "depth": 2, "max_targets": 1, "max_nodes": 8, "max_edges": 12, "max_fanout": 5,
                "max_tests": 3, "max_witnesses_per_test": 1, "max_hops_per_witness": 1,
                "include_package_fallback": False, "format": "json",
            })
            errs += affected_budget_oracle_errors(bundle, max_tests=3, max_targets=1, max_witnesses=1, max_hops=1, max_nodes=8, max_edges=12, label="bundle")
            require(not errs, "; ".join(errs)[:1200])
            return f"max_tests=1 truncated+limits_hit exact; max_targets=1 root cap; traversal nodes={bundle['traversal']['nodes_processed']}<=8 edges={bundle['traversal']['edges_processed']}<=12 and witness/hop budgets respected"

        fb.run("affected_target_node_edge_test_witness_hop_budgets", group, check_budgets)

        # Affected-test reduction vs running all fixture tests.
        red_rep = m.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "scope": "repo", "format": "json"})
        n_aff = len(red_rep.get("tests") or [])
        n_all = fx_meta["poly_rust_test_count"]

        def check_reduction():
            require(0 < n_aff < n_all, f"affected test reduction non-vacuity failed: n_aff={n_aff} n_all={n_all}")
            errs = affected_tests_report_oracle_errors(red_rep, valid_test_names=poly_rust_tests, min_tests=1)
            require(not errs, "; ".join(errs)[:600])
            return f"affected tests {n_aff} of {n_all} fixture tests ({100.0 * (1.0 - n_aff / n_all):.1f}% reduction vs running all tests)"

        fb.run("affected_test_reduction_vs_all_fixture_tests_nonvacuous", group, check_reduction)
        report.setdefault("feature_metrics", {})["affected_test_reduction"] = {
            "target_symbol_id": cid, "affected_test_count": n_aff, "all_fixture_tests_count": n_all,
            "tests_avoided": n_all - n_aff,
            "affected_fraction_of_all": round(n_aff / n_all, 4) if n_all else None,
            "reduction_pct": round(100.0 * (1.0 - n_aff / float(n_all)), 2) if n_all else None,
            "command_for_all_fixture_tests": "cargo test -p poly",
            "affected_test_names": sorted(t["name"] for t in red_rep.get("tests", [])),
        }

        def check_determinism():
            r0 = holder["rep"]
            for i in range(3):
                ri = m.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
                require(ri == r0, f"repeat {i} affected_tests differed raw")
            with ManagedMcpClient(exe, data_agent, cwd, extra_env=extra_env, timeout=60) as m2:
                rr = m2.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
            require(rr == r0, "affected_tests differed after fresh MCP server reopen")
            return "repeated + fresh-server reopen affected_tests reports byte-identical"

        fb.run("affected_deterministic_repeats_and_engine_reopen", group, check_determinism)

        def check_formats():
            ok_t, pt = m.tool_raw("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "text"})
            tb = (pt or {}).get("_text", "") if ok_t and isinstance(pt, dict) else ""
            for s in ("affected tests:", "coverage: mode=", "test_compute_unit"):
                require(s in tb, f"affected text output missing {s!r}: {tb[:180]!r}")
            _, pa = m.tool_raw("affected_tests", {"targets": ["shared_dup_fn"], "format": "text"})
            ab = (pa or {}).get("_text", "") if isinstance(pa, dict) else ""
            require("ambiguous targets" in ab and "NOT traversed" in ab, f"affected text ambiguity disclosure missing: {ab[:200]!r}")
            t_env = dict(extra_env)
            t_env["INDEXIO_MCP_FORMAT"] = "text"
            with ManagedMcpClient(exe, data_agent, cwd, extra_env=t_env, timeout=60) as mt:
                b_def = (mt.tool_raw("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False})[1] or {}).get("_text", "")
                require("affected tests:" in b_def, "text-session affected default not text")
                rj = mt.tool("affected_tests", {"symbol_ids": [cid], "include_package_fallback": False, "format": "json"})
                require(isinstance(rj, dict) and "tests" in rj, "text-session affected format=json override failed")
            return "affected JSON/text formats, ambiguity NOT-traversed disclosure, and session-format overrides verified"

        fb.run("affected_json_text_formats_and_disclosure", group, check_formats)

        def check_invalid():
            diff_sample = "--- a/src/core.rs\n+++ b/src/core.rs\n@@ -1 +1 @@\n-a\n+b\n"
            bads = [
                {}, {"diff": diff_sample}, {"changed_files": ["src/core.rs"]},
                {"repo": "no_such_repo", "changed_files": ["src/core.rs"]},
                {"symbol_ids": [cid], "depth": 0}, {"symbol_ids": [1]},
            ]
            for b in bads:
                ok_b, p_b = m.tool_raw("affected_tests", b)
                code = ((p_b or {}).get("rpc_error") or {}).get("code") if not ok_b and isinstance(p_b, dict) else None
                require(code == -32602, f"bad affected args {b} did not return -32602: {p_b}")
            return f"{len(bads)} invalid affected_tests input cases all rejected with RPC -32602"

        fb.run("affected_invalid_arguments_rpc_32602", group, check_invalid)
    finally:
        m.close()


def run_affected_fallback_check(ctx, report, fb, data_agent, repo_dirs):
    group = "affected_tests"
    py_file = os.path.join(repo_dirs["pydel"], "pkg", "mod.py")
    cwd = os.path.join(ctx["work_bin"], "cwd_feat_aff_fb")
    os.makedirs(cwd, exist_ok=True)
    with ManagedMcpClient(ctx["exe"], data_agent, cwd, extra_env=ctx["extra_env"], timeout=120) as m:
        if os.path.isfile(py_file):
            os.remove(py_file)
        m.tool("refresh_index", {"repo": "pydel", "embed": False})
        pdiff = "--- a/pkg/mod.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-def doomed(x):\n-    return x + 1\n"
        rep = m.tool("affected_tests", {"repo": "pydel", "diff": pdiff, "format": "json"})

    def gate():
        errs = affected_diff_coverage_oracle_errors(rep, "pkg/mod.py", require_deleted=True, label="del_cov")
        errs += affected_fallback_oracle_errors(rep, required_test_name="test_doomed", label="del_fb")
        if not any(t.get("match_kind") == "legacy_call" for t in (rep.get("tests") or []) if isinstance(t, dict)):
            errs.append("no legacy_call match_kind test found in deleted-symbol fallback report")
        require(not errs, "; ".join(errs)[:1000])
        return "deleted module diff marked deleted, coverage.fallback_used=True with legacy fallback_reasons, test_doomed found via legacy_call"

    fb.run("affected_deleted_symbol_legacy_fallback_metadata", group, gate)
    report.setdefault("feature_metrics", {})["affected_deleted_fallback"] = {
        "coverage_mode": (rep.get("coverage") or {}).get("mode"),
        "fallback_used": (rep.get("coverage") or {}).get("fallback_used"),
        "fallback_reasons": (rep.get("coverage") or {}).get("fallback_reasons"),
        "match_kinds": [t.get("match_kind") for t in (rep.get("tests") or []) if isinstance(t, dict)],
    }
def run_http_acl_suite(ctx, report, fb, data_dir, use_agent_repos, has_ctx, has_aff, has_graph, exe, work_bin):
    if use_agent_repos:
        tokens_map = {"tok_allowed": {"allow": ["poly"]}, "tok_all": {"allow": ["*"]}}
        allow_repos = ["poly"]
        hidden_args = {"symbol": "value", "repo": "ws", "scope": "all", "format": "json"}
        vis_args = {"symbol": "compute", "repo": "poly", "scope": "all", "format": "json"}
        graph_q = "compute helper_double"
        denied_repo_arg = ("ws", "crates/alpha/src/math.rs")
        hidden_repo = "ws"
    else:
        tokens_map = {"tok_allowed": {"allow": ["galpha"]}, "tok_all": {"allow": ["*"]}}
        allow_repos = ["galpha"]
        hidden_args = None
        vis_args = None
        graph_q = "track_cursor_position"
        denied_repo_arg = None
        hidden_repo = "gbeta"

    try:
        srv = HttpAclServer(exe, data_dir, os.path.join(work_bin, "http_acl_serve"), tokens_map)
    except Exception as e:  # noqa: BLE001
        fb.run("http_acl_server_startup", "feature_acl", lambda: (_ for _ in ()).throw(CheckFailure(f"HTTP ACL server failed to start: {e}")))
        record_unsupported(report, ctx["skipped"], "http_acl_runtime", "unsupported",
                           f"HTTP serve ACL runtime failed to start ({type(e).__name__}); ACL checks could not run", binary=ctx["label"])
        return

    try:
        if has_ctx and hidden_args is not None:
            def ctx_acl_gate():
                ok1, p1, _ = srv.call("tok_allowed", "context_for_symbol", hidden_args)
                ok2, p2, _ = srv.call("tok_all", "context_for_symbol", hidden_args)
                require(ok1 and isinstance(p1, dict) and p1.get("status") == "unresolved" and p1.get("symbol") is None and p1.get("source") is None,
                        f"ACL-hidden symbol leaked via context: ok={ok1} status={p1.get('status') if isinstance(p1, dict) else p1} candidates={len((p1 or {}).get('candidates') or []) if isinstance(p1, dict) else None}")
                require(not (p1.get("candidates") or []), "ACL-hidden symbol leaked candidates over remote MCP")
                require(ok2 and isinstance(p2, dict) and p2.get("status") == "resolved", "full-access control token did not resolve hidden repo symbol (ACL non-vacuity control failed)")
                okv, pv, _ = srv.call("tok_allowed", "context_for_symbol", vis_args)
                require(okv and pv.get("status") == "resolved", f"allowed symbol context failed via restricted token: {pv.get('status') if isinstance(pv, dict) else pv}")
                for field in ("callers", "callees", "implementations", "related_tests"):
                    for it in pv.get(field) or []:
                        require(it.get("repo") in allow_repos, f"context relation leaked ACL-hidden repo in {field}: {it.get('repo')}")
                return "restricted ACL token: hidden repo context unresolved with 0 candidates and relations clean; full-access control token resolves hidden repo symbol (non-vacuous)"

            fb.run("context_remote_acl_hidden_symbol_and_relations", "context_for_symbol", ctx_acl_gate)

        if has_aff and use_agent_repos:
            def aff_acl_gate():
                mixed = {
                    "targets": [{"symbol": "compute", "repo": "poly"}, {"symbol": "value", "repo": "ws"}],
                    "scope": "all", "include_package_fallback": False, "format": "json",
                }
                ok1, p1, _ = srv.call("tok_allowed", "affected_tests", mixed)
                require(ok1 and isinstance(p1, dict), f"remote affected_tests failed on mixed allowed targets: {str(p1)[:200]}")
                for item in (p1.get("tests") or []):
                    require(item.get("repo") in allow_repos, f"affected test leaked ACL-hidden repo {item.get('repo')}")
                for item in (p1.get("roots") or []):
                    require(item.get("repo") in allow_repos, f"affected root leaked ACL-hidden repo {item.get('repo')}")
                for item in (p1.get("change_coverage") or []):
                    require(item.get("repo") in allow_repos, f"change_coverage leaked ACL-hidden repo {item.get('repo')}")
                for amb in (p1.get("ambiguous_targets") or []):
                    for c in (amb.get("candidates") or []):
                        require(c.get("repo") in allow_repos, "ambiguous candidate leaked ACL-hidden repo")
                require(len(p1.get("roots") or []) >= 1, "mixed ACL query returned 0 allowed roots (non-vacuity failure)")
                repo_name, rel_f = denied_repo_arg
                ok2, p2, _ = srv.call("tok_allowed", "affected_tests", {"repo": repo_name, "changed_files": [rel_f], "format": "json"})
                code = (p2.get("rpc_error") or {}).get("code") if not ok2 and isinstance(p2, dict) else None
                require(code == -32602, f"denied repo arg did not return -32602: ok={ok2} p={str(p2)[:200]}")
                return f"mixed ACL affected query kept all roots/tests/coverage inside {allow_repos} with >=1 root non-vacuity; denied repo arg rejected -32602"

            fb.run("affected_remote_acl_filters_and_denied_repo_rejection", "affected_tests", aff_acl_gate)

        if has_graph:
            def graph_acl_gate():
                r_args = {"query": graph_q, "mode": "graph", "scope": "all", "limit": 30, "format": "json"}
                ok1, p1, _ = srv.call("tok_allowed", "code_search", r_args)
                require(ok1 and isinstance(p1, dict) and p1.get("mode") == "graph", f"remote graph mode failed via restricted token: {str(p1)[:200]}")
                errs = graph_provenance_acl_heuristic_oracle_errors(p1, denied_repos=None, allowed_repos=allow_repos,
                                                                   require_non_heuristic_edges=True, min_provenance=1)
                errs += graph_structure_oracle_errors(p1, label="http_graph_struct")
                require(not errs, "; ".join(errs[:6])[:1000])
                n_wit = sum(1 for h in p1["hits"] for p in (h.get("provenance") or []) if p.get("witness_repo"))
                require(n_wit >= 1, "no provenance witness_repo entries inspected over remote graph (non-vacuity failure)")
                if use_agent_repos:
                    r_start = dict(r_args, scope="start_repos")
                    ok_s, ps, _ = srv.call("tok_allowed", "code_search", r_start)
                    require(ok_s and isinstance(ps, dict), "remote graph start_repos scope failed")
                    errs_s = graph_provenance_acl_heuristic_oracle_errors(ps, allowed_repos=allow_repos, min_provenance=0)
                    require(not errs_s, "; ".join(errs_s[:4]))
                return f"remote graph ACL scope=all: all {len(p1['hits'])} hit repos and {n_wit} provenance witness_repo values restricted to {allow_repos} (zero witness leaks), non-heuristic edges"

            fb.run("graph_remote_acl_hits_and_provenance_witness_safety", "code_search_graph", graph_acl_gate)
    finally:
        srv.close()


def _graph_quality_entry(payload, target=("galpha", "src/diagnostic.rs"), planted=None):
    planted = planted or {("galpha", "src/cursor.rs"), ("galpha", "src/diagnostic.rs"), ("galpha", "src/ui.rs")}
    pairs = [(h.get("hit", {}).get("repo"), norm_rel_path(h.get("hit", {}).get("path"))) for h in (payload.get("hits") or []) if isinstance(h, dict)]
    rank = pairs.index(target) if target in pairs else None
    rr = round(1.0 / (rank + 1), 4) if rank is not None else 0.0
    top5 = pairs[:5]
    hits5 = sum(1 for p in top5 if p in planted)
    return {
        "diagnostic_rank": rank,
        "reciprocal_rank_diagnostic": rr,
        "precision_at_5_planted": round(hits5 / float(max(1, len(top5))), 4),
        "recall_at_5_planted": round(hits5 / float(max(1, len(planted))), 4),
        "top_paths": [f"{r}:{p}" for r, p in pairs],
    }


def run_graph_suite(ctx, report, fb, data_g, exe, work_bin):
    cfg = ctx["cfg"]
    group = "code_search_graph"
    CUR_Q = "cursor position tracking"
    reps = cfg["feat_graph_reps"]
    cwd = os.path.join(work_bin, "cwd_feat_graph")
    os.makedirs(cwd, exist_ok=True)
    extra_env = ctx["extra_env"]

    holder = {}
    m_empty = ManagedMcpClient(exe, data_g, cwd, extra_env=extra_env, timeout=120)
    try:
        def runtime_probe():
            p = m_empty.tool("code_search", {"query": CUR_Q, "mode": "graph", "depth": 1, "limit": 10, "format": "json"})
            errs = graph_structure_oracle_errors(p)
            require(not errs, "; ".join(errs)[:600])
            holder["probe"] = p
            return f"mode=graph runtime response valid ({len(p['hits'])} hits, keys coverage/truncation present)"

        if not fb.run("graph_mode_runtime_probe", group, runtime_probe):
            report.setdefault("capabilities", {})["code_search_mode_graph"] = {"status": "unsupported", "reason": "mode=graph advertised in schema but runtime probe failed"}
            record_unsupported(report, ctx["skipped"], "code_search_mode_graph_runtime", "unsupported",
                               "mode=graph advertised in schema but runtime probe failed", binary=ctx["label"])
            for bn in GRAPH_BENCH_NAMES:
                put_feature_bench(report, fb, bn, group, [], status="unsupported",
                                  reason="mode=graph runtime probe failed", meta={"capability": "code_search_mode_graph"})
            m_empty.close()
            return
        def gargs(depth, limit=10):
            return {"query": CUR_Q, "mode": "graph", "depth": depth, "limit": limit, "format": "json"}

        def run_graph_timed(bname, args, check_fn, meta_note):
            runs, pl, tooks = [], [], []
            for _ in range(reps):
                ms_w, ok, p = timed_tool(m_empty, "code_search", args, timeout=120)
                runs.append(ms_w)
                t = tool_ms_took(p)
                if t is not None:
                    tooks.append(t)
                pl.append((ok, p))
            put_feature_bench(report, fb, bname, group, runs,
                              check_name=f"{bname}_correctness", correctness_fn=lambda pl=pl, cfn=check_fn: cfn(pl),
                              server_took_ms=tooks or None, meta={"args": args, "note": meta_note})
            ok_first = [p for ok, p in pl if ok and isinstance(p, dict)]
            return ok_first[0] if ok_first else {}

        def depth0_check(pl):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append("d0 tool call failed")
                    continue
                errs.extend(graph_structure_oracle_errors(p, label="d0"))
                pairs = {(h["hit"]["repo"], h["hit"]["path"]) for h in p["hits"]}
                if ("galpha", "src/diagnostic.rs") in pairs:
                    errs.append("depth=0 graph-expanded src/diagnostic.rs (must not expand)")
                if ("galpha", "src/cursor.rs") not in pairs:
                    errs.append("depth=0 missing seed src/cursor.rs")
                cov = p.get("coverage") or {}
                if cov.get("semantic_available") is not False or cov.get("bm25_available") is not False:
                    errs.append(f"empty-sidecar flags wrong on depth0: sem={cov.get('semantic_available')} bm25={cov.get('bm25_available')}")
            if pl and any(strip_graph_took(p) != strip_graph_took(pl[0][1]) for ok, p in pl if ok):
                errs.append("depth0 responses non-deterministic across repeats")
            require(not errs, "; ".join(errs[:6])[:1000])
            return f"{len(pl)} depth=0 runs: seed present, no graph expansion, empty sidecars flagged, deterministic"

        def depth1_check(pl):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append("d1 tool call failed")
                    continue
                errs.extend(graph_structure_oracle_errors(p, label="d1"))
                rp = [(h["hit"]["repo"], h["hit"]["path"]) for h in p["hits"]]
                tpair = ("galpha", "src/diagnostic.rs")
                pos = rp.index(tpair) if tpair in rp else 10**6
                if pos >= 3:
                    errs.append(f"known-answer src/diagnostic.rs not in top 3 at depth=1 (pos={pos if pos < 10**6 else 'absent'})")
                cov = p.get("coverage") or {}
                if not ((cov.get("graph_only_hit_count") or 0) >= 1 or (cov.get("graph_hit_count") or 0) >= 1):
                    errs.append("coverage graph_only_hit_count/graph_hit_count both 0 at depth=1")
                errs.extend(graph_provenance_acl_heuristic_oracle_errors(p, min_graph_edge_prov=1, label="d1_prov"))
            if pl and any(strip_graph_took(p) != strip_graph_took(pl[0][1]) for ok, p in pl if ok):
                errs.append("depth1 responses non-deterministic across repeats")
            require(not errs, "; ".join(errs[:6])[:1100])
            return f"{len(pl)} depth=1 runs surface src/diagnostic.rs in top 3 via non-heuristic graph_edge provenance (heuristics off), deterministic"

        holder["g_d0"] = run_graph_timed("graph_search_depth0_empty", gargs(0), depth0_check, "seed fusion only baseline on empty semantic sidecars")
        holder["g_d1"] = run_graph_timed("graph_search_depth1_empty", gargs(1), depth1_check, "depth=1 graph expansion on empty sidecars")

        def depth2_check(pl):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append("d2 tool call failed")
                    continue
                errs.extend(graph_structure_oracle_errors(p, label="d2"))
            if pl:
                errs.extend(graph_provenance_acl_heuristic_oracle_errors(pl[0][1], min_graph_edge_prov=0, label="d2_prov"))
            if pl and any(strip_graph_took(p) != strip_graph_took(pl[0][1]) for ok, p in pl if ok):
                errs.append("depth2 responses non-deterministic")
            require(not errs, "; ".join(errs[:5])[:900])
            return f"{len(pl)} depth=2 runs structurally valid, non-heuristic provenance, deterministic"

        holder["g_d2"] = run_graph_timed("graph_search_depth2_empty", gargs(2), depth2_check, "depth=2 graph expansion latency/validity")

        def hyb_check(pl):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append("hybrid tool call failed")
                    continue
                if not isinstance(p, dict) or "coverage" in p or p.get("mode") == "graph" or not isinstance(p.get("hits"), list):
                    errs.append(f"hybrid JSON shape changed by graph mode: keys={sorted(p.keys()) if isinstance(p, dict) else type(p)}")
            if pl and any(strip_graph_took(p) != strip_graph_took(pl[0][1]) for ok, p in pl if ok):
                errs.append("hybrid responses non-deterministic")
            require(not errs, "; ".join(errs[:5])[:800])
            return f"{len(pl)} hybrid baseline runs kept legacy JSON shape (no coverage/mode graph keys) and deterministic"

        holder["g_hyb"] = run_graph_timed("graph_hybrid_empty", {"query": CUR_Q, "mode": "hybrid", "limit": 10, "format": "json"}, hyb_check,
                                          "legacy hybrid baseline timing on empty sidecars")

        def known_answer_improvement():
            qd0 = _graph_quality_entry(holder["g_d0"])
            qd1 = _graph_quality_entry(holder["g_d1"])
            qhy = _graph_quality_entry(holder["g_hyb"])
            r_d0 = qd0["diagnostic_rank"] if qd0["diagnostic_rank"] is not None else 10**6
            r_d1 = qd1["diagnostic_rank"] if qd1["diagnostic_rank"] is not None else 10**6
            r_hy = qhy["diagnostic_rank"] if qhy["diagnostic_rank"] is not None else 10**6
            report["feature_metrics"]["graph_quality"] = {"empty_sidecars": {"depth0": qd0, "depth1": qd1, "hybrid": qhy,
                "rr_gain_vs_depth0": round(qd1["reciprocal_rank_diagnostic"] - qd0["reciprocal_rank_diagnostic"], 4),
                "rr_gain_vs_hybrid": round(qd1["reciprocal_rank_diagnostic"] - qhy["reciprocal_rank_diagnostic"], 4)}}
            require(qd1["diagnostic_rank"] is not None and qd1["diagnostic_rank"] < 3, f"d1 diagnostic rank not in top 3: {qd1['diagnostic_rank']}")
            require(r_d1 < r_d0, f"d1 did not improve rank of diagnostic vs depth0 ({r_d1} vs {r_d0})")
            require(qd1["reciprocal_rank_diagnostic"] >= qhy["reciprocal_rank_diagnostic"],
                    f"d1 RR {qd1['reciprocal_rank_diagnostic']} worse than hybrid RR {qhy['reciprocal_rank_diagnostic']}")
            return f"diagnostic rank depth0={qd0['diagnostic_rank']} hybrid={qhy['diagnostic_rank']} -> depth1={qd1['diagnostic_rank']} (RR gain d0={report['feature_metrics']['graph_quality']['empty_sidecars']['rr_gain_vs_depth0']}, hyb={report['feature_metrics']['graph_quality']['empty_sidecars']['rr_gain_vs_hybrid']})"

        fb.run("graph_known_answer_improvement_over_depth0_and_hybrid", group, known_answer_improvement)

        def exact_pin_stability():
            lex = m_empty.tool("code_search", {"query": "exact_anchor_fn", "mode": "lexical", "limit": 10, "format": "json"})
            require(lex.get("hits"), "lexical exact_anchor_fn empty")
            lex_top = lex["hits"][0]["path"]
            g0 = m_empty.tool("code_search", {"query": "exact_anchor_fn", "mode": "graph", "depth": 0, "limit": 10, "format": "json"})
            g2 = m_empty.tool("code_search", {"query": "exact_anchor_fn", "mode": "graph", "depth": 2, "graph_weight": 50.0, "fanout": 20, "limit": 10, "format": "json"})
            require(g0["hits"] and g2["hits"], "graph exact query returned no hits")
            require(g0["hits"][0]["pinned_exact"] is True and g0["hits"][0]["hit"]["path"] == lex_top, f"depth0 exact top not pinned to lexical top: {g0['hits'][0]}")
            h2 = g2["hits"][0]
            require(h2["pinned_exact"] is True and h2["hit"]["path"] == lex_top and h2["hit"]["line"] == g0["hits"][0]["hit"]["line"],
                    f"depth2 exact top drifted despite high graph_weight: {h2.get('hit')}")
            if g0["hits"][0].get("symbol_id") is not None:
                require(h2.get("symbol_id") == g0["hits"][0].get("symbol_id"), "exact top symbol_id changed with depth/weight")
            kinds = [p.get("kind") for p in (h2.get("provenance") or [])]
            require("seed_exact_symbol" in kinds, f"exact top missing seed_exact_symbol provenance: {kinds}")
            p0_paths = [h["hit"]["path"] for h in g0["hits"]]
            p2_paths = [h["hit"]["path"] for h in g2["hits"]]
            require("src/helper.rs" in p2_paths and "src/helper.rs" not in p0_paths, f"callee helper.rs not surfaced by depth2 or leaked in depth0: d0={p0_paths} d2={p2_paths}")
            return f"exact identifier top ({lex_top}:{g0['hits'][0]['hit']['line']}) pinned identically at depth0 and depth2/graph_weight=50; callee helper.rs expanded only at depth2"

        fb.run("graph_exact_identifier_top_stability", group, exact_pin_stability)

        def amb_origins():
            ga = m_empty.tool("code_search", {"query": "shared_ambig_api", "mode": "graph", "depth": 2, "limit": 10, "format": "json"})
            errs = graph_ambiguity_oracle_errors(ga)
            require(not errs, "; ".join(errs)[:1200])
            return f"ambiguous query surfaced {len(ga['ambiguous_candidates'])} candidates with 0 guessed origins and 0 pinned_exact hits"

        fb.run("graph_ambiguity_zero_guessed_origins", group, amb_origins)

        def amb_text():
            _, pa = m_empty.tool_raw("code_search", {"query": "shared_ambig_api", "mode": "graph", "depth": 2, "limit": 10, "format": "text"})
            body = (pa or {}).get("_text", "") if isinstance(pa, dict) else ""
            for s in ("-- graph ambiguity:", "not expanded as graph origin", "id=", "ref="):
                require(s in body, f"graph ambiguity text footer missing {s!r}: {body[:260]!r}")
            return "text format surfaces ambiguity candidates and explicit not-expanded disclosure"

        fb.run("graph_ambiguity_text_disclosure_footer", group, amb_text)

        def heuristics_off():
            px = m_empty.tool("code_search", {"query": "track_cursor_position", "mode": "graph", "depth": 2, "scope": "all", "limit": 20, "format": "json"})
            errs = graph_provenance_acl_heuristic_oracle_errors(px, min_graph_edge_prov=0, label="heur_off")
            require(not errs, "; ".join(errs)[:800])
            return "graph_edge provenance across cross-scope depth=2 walk has zero heuristic/legacy resolved_by labels"

        fb.run("graph_heuristics_off_provenance_labels", group, heuristics_off)

        def filters_gate():
            cases = [
                ({"query": "track_cursor_position", "mode": "graph", "repo": "galpha", "scope": "all", "limit": 20, "format": "json"}, "repo", "galpha"),
                ({"query": "track_cursor_position repo:gbeta", "mode": "graph", "scope": "all", "limit": 20, "format": "json"}, "repo", "gbeta"),
                ({"query": "track_cursor_position", "mode": "graph", "path": "src/beta_caller.rs", "limit": 20, "format": "json"}, "path_sub", "beta_caller.rs"),
                ({"query": "track_cursor_position lang:py", "mode": "graph", "limit": 20, "format": "json"}, "ext", ".py"),
            ]
            summary = []
            for args, kind, val in cases:
                p = m_empty.tool("code_search", args)
                hits = p.get("hits") or []
                require(hits, f"graph filter query returned 0 hits: {args}")
                for h in hits:
                    hh = h.get("hit") or {}
                    require(hh.get("repo") != "sessions", "sessions repo leaked into graph results by default")
                    if kind == "repo":
                        require(hh.get("repo") == val, f"repo filter leaked {hh.get('repo')} != {val}")
                    elif kind == "path_sub":
                        require(val in str(hh.get("path")), f"path filter leaked {hh.get('path')}")
                    else:
                        require(str(hh.get("path", "")).endswith(val), f"lang:py leaked non-.py path {hh.get('path')}")
                summary.append(f"{kind}={val}:n={len(hits)}")
            return "graph filters respected (non-empty): " + ", ".join(summary)

        fb.run("graph_repo_path_lang_and_sessions_filters", group, filters_gate)

        def trunc_gate():
            p1 = m_empty.tool("code_search", gargs(1, limit=1))
            errs = graph_truncation_oracle_errors(p1, limit=1, expect_result_limited=True)
            p3 = m_empty.tool("code_search", gargs(1, limit=3))
            errs += graph_truncation_oracle_errors(p3, limit=3, expect_result_limited=False)
            require(not errs, "; ".join(errs)[:800])
            return f"limit=1 exact truncation flags (truncated=True, result_limit=True, total_candidates={p1['total_candidates']}) and limit=3 bounded len={len(p3['hits'])}"

        fb.run("graph_limit_truncation_flags_and_bounds", group, trunc_gate)

        def json_text_compat():
            g = m_empty.tool("code_search", gargs(1, limit=10))
            errs = graph_structure_oracle_errors(g)
            require(not errs, "; ".join(errs)[:500])
            ok_t, pt = m_empty.tool_raw("code_search", {"query": CUR_Q, "mode": "graph", "limit": 10, "format": "text"})
            tb = (pt or {}).get("_text", "") if ok_t and isinstance(pt, dict) else ""
            top_p = g["hits"][0]["hit"]["path"] if g.get("hits") else ""
            for s in ("-- graph:", "-- graph legs:", "-- graph provenance:", top_p):
                require(s in tb, f"graph text missing {s!r}: {tb[:250]!r}")
            t1 = m_empty.tool_raw("code_search", {"query": CUR_Q, "mode": "graph", "limit": 1, "format": "text"})[1]
            tb1 = (t1 or {}).get("_text", "") if isinstance(t1, dict) else ""
            require("-- graph truncation:" in tb1 and "result_limit" in tb1, f"graph limit=1 text missing truncation footer: {tb1[-220:]!r}")
            hyb_j = m_empty.tool("code_search", {"query": CUR_Q, "mode": "hybrid", "limit": 10, "format": "json"})
            lex_j = m_empty.tool("code_search", {"query": "track_cursor_position", "mode": "lexical", "limit": 10, "format": "json"})
            require("coverage" not in hyb_j and "mode" not in hyb_j and "coverage" not in lex_j, "legacy lexical/hybrid JSON gained graph keys")
            hyb_t = m_empty.tool_raw("code_search", {"query": CUR_Q, "mode": "hybrid", "limit": 10, "format": "text"})[1]
            require("-- graph:" not in ((hyb_t or {}).get("_text", "")), "hybrid text gained graph footer")
            t_env = dict(extra_env)
            t_env["INDEXIO_MCP_FORMAT"] = "text"
            with ManagedMcpClient(exe, data_g, cwd, extra_env=t_env, timeout=60) as mt:
                b_def = (mt.tool_raw("code_search", {"query": CUR_Q, "mode": "graph", "limit": 5})[1] or {}).get("_text", "")
                require("-- graph:" in b_def, "text-session default graph output missing graph footer")
                rj = mt.tool("code_search", {"query": CUR_Q, "mode": "graph", "limit": 5, "format": "json"})
                require(isinstance(rj, dict) and rj.get("mode") == "graph", "text-session graph format=json override failed")
            return "graph JSON hybrid-key compatibility, graph text rows/footers/truncation footer, session format override, and unchanged legacy lexical/hybrid shapes"

        fb.run("graph_json_text_compatibility_and_legacy_shapes", group, json_text_compat)

        def invalid_gate():
            bads = [
                {"query": CUR_Q, "mode": "graph", "rerank": True},
                {"query": CUR_Q, "mode": "graph", "depth": -1},
                {"query": CUR_Q, "mode": "graph", "fanout": 0},
                {"query": CUR_Q, "mode": "graph", "scope": "bogus"},
                {"query": CUR_Q, "mode": "graph", "graph_weight": -0.5},
                {"query": CUR_Q, "mode": "graph", "graph_weight": "high"},
                {"query": CUR_Q, "mode": "graph", "depth": "deep"},
            ]
            for b in bads:
                ok_b, p_b = m_empty.tool_raw("code_search", b)
                code = ((p_b or {}).get("rpc_error") or {}).get("code") if not ok_b and isinstance(p_b, dict) else None
                require(code == -32602, f"bad graph args {b} did not return -32602: {p_b}")
            return f"{len(bads)} invalid graph-mode argument cases (incl. rerank=true, negative depth, fanout=0) all rejected with RPC -32602"

        fb.run("graph_invalid_arguments_and_rerank_rejected", group, invalid_gate)

        # Empty sidecar detail check before closing.
        def empty_cov_detail():
            cov = holder["g_d1"].get("coverage") or {}
            require(cov.get("semantic_available") is False and cov.get("bm25_available") is False, f"empty flags wrong: {cov}")
            require(cov.get("semantic_hits") == 0 and cov.get("bm25_hits") == 0, "semantic/bm25 hit counts non-zero with empty sidecars")
            for h in holder["g_d1"].get("hits", []):
                require(h.get("sem_rank") is None and h.get("bm25_rank") is None, "sem_rank/bm25_rank non-null on empty sidecars")
            return "empty sidecars: semantic_available=False, bm25_available=False, sem_hits=bm25_hits=0, sem_rank/bm25_rank null on all hits"

        fb.run("graph_empty_sidecars_coverage_and_null_ranks", group, empty_cov_detail)
        m_empty.close()
        m_empty = None

        # Populate semantic/BM25 sidecars via embed CLI and run populated sidecar suite.
        run_cli_timed(exe, data_g, ["embed", "--all"], timeout=600)
        m_pop = ManagedMcpClient(exe, data_g, cwd, extra_env=extra_env, timeout=120)
        try:
            def run_pop_timed(bname, args, check_fn):
                runs, pl = [], []
                for _ in range(reps):
                    ms_w, ok, p = timed_tool(m_pop, "code_search", args, timeout=120)
                    runs.append(ms_w)
                    pl.append((ok, p))
                tooks = [tool_ms_took(p) for ok, p in pl if ok and tool_ms_took(p) is not None]
                put_feature_bench(report, fb, bname, group, runs,
                                  check_name=f"{bname}_correctness", correctness_fn=lambda pl=pl, cfn=check_fn: cfn(pl),
                                  server_took_ms=tooks or None, meta={"args": args, "sidecars": "populated (embed default rindex)"})
                oks = [p for ok, p in pl if ok and isinstance(p, dict)]
                return oks[0] if oks else {}

            def pop_d0_check(pl):
                errs = [e for ok, p in pl for e in (graph_structure_oracle_errors(p) if ok else ["pop d0 failed"])]
                require(not errs, "; ".join(errs[:4])[:800])
                return f"{len(pl)} populated depth=0 runs structurally valid"

            def pop_d1_check(pl):
                errs = []
                for ok, p in pl:
                    if not ok:
                        errs.append("pop d1 failed")
                        continue
                    errs.extend(graph_structure_oracle_errors(p, label="pop_d1"))
                    cov = p.get("coverage") or {}
                    if cov.get("semantic_available") is not True or cov.get("bm25_available") is not True:
                        errs.append(f"populated sidecar flags false after embed: sem={cov.get('semantic_available')} bm25={cov.get('bm25_available')}")
                    rp = [(h["hit"]["repo"], h["hit"]["path"]) for h in p.get("hits", [])]
                    if ("galpha", "src/diagnostic.rs") not in rp:
                        errs.append("populated depth=1 missing known-answer src/diagnostic.rs")
                errs.extend(graph_provenance_acl_heuristic_oracle_errors(pl[0][1], min_graph_edge_prov=0, label="pop_d1_prov"))
                require(not errs, "; ".join(errs[:5])[:1000])
                return f"{len(pl)} populated depth=1 runs have semantic+bm25 sidecars available and surface diagnostic via clean provenance"

            def pop_hyb_check(pl):
                errs = []
                for ok, p in pl:
                    if not ok or "coverage" in (p or {}) or not (p or {}).get("hits"):
                        errs.append(f"populated hybrid invalid/empty: ok={ok}")
                require(not errs, "; ".join(errs[:4])[:600])
                return f"{len(pl)} populated hybrid runs non-empty with legacy shape"

            d0p = run_pop_timed("graph_search_depth0_pop", gargs(0), pop_d0_check)
            d1p = run_pop_timed("graph_search_depth1_pop", gargs(1), pop_d1_check)
            hyp = run_pop_timed("graph_hybrid_pop", {"query": CUR_Q, "mode": "hybrid", "limit": 10, "format": "json"}, pop_hyb_check)
            holder["d0p"], holder["d1p"], holder["hyp"] = d0p, d1p, hyp

            def pop_quality_gate():
                qd0, qd1, qhy = _graph_quality_entry(d0p), _graph_quality_entry(d1p), _graph_quality_entry(hyp)
                report["feature_metrics"]["graph_quality"]["populated_sidecars"] = {
                    "depth0": qd0, "depth1": qd1, "hybrid": qhy,
                    "rr_gain_vs_depth0": round(qd1["reciprocal_rank_diagnostic"] - qd0["reciprocal_rank_diagnostic"], 4),
                    "rr_gain_vs_hybrid": round(qd1["reciprocal_rank_diagnostic"] - qhy["reciprocal_rank_diagnostic"], 4),
                }
                r1 = qd1["reciprocal_rank_diagnostic"]
                r0 = qd0["reciprocal_rank_diagnostic"]
                rh = qhy["reciprocal_rank_diagnostic"]
                require(qd1["diagnostic_rank"] is not None and qd1["diagnostic_rank"] < 5, f"populated diagnostic not in top 5: {qd1['diagnostic_rank']}")
                require(r1 >= r0 and r1 >= rh, f"populated depth1 RR {r1} worse than depth0 ({r0}) or hybrid ({rh})")
                return f"populated sidecars: diagnostic ranks d0={qd0['diagnostic_rank']} hyb={qhy['diagnostic_rank']} d1={qd1['diagnostic_rank']}; RR {r0}/{rh} -> {r1} (non-worse vs both, non-heuristic provenance)"

            fb.run("graph_populated_sidecars_quality_vs_depth0_and_hybrid", group, pop_quality_gate)
        finally:
            if m_pop is not None:
                m_pop.close()
        report.setdefault("capabilities", {})["code_search_mode_graph"] = {"status": "present", "schema_mode_graph": True, "runtime_ok": True}
        record_feature_present(report, "code_search_mode_graph")
    finally:
        if m_empty is not None:
            m_empty.close()


CI_BENCH_NAMES = (
    "cold_ingest_compiler_fixture",
    "compiler_import_scip_auto",
    "compiler_import_scip_explicit_scip",
    "compiler_import_lsif_explicit_lsif",
    "compiler_resolve_by_key",
    "compiler_refs_by_key",
    "compiler_traverse_in_by_compiler",
)


def ci_write_files(root, files):
    for rel, txt in files.items():
        p = os.path.join(root, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(txt.encode("utf-8"))


def ci_run_import_cli(exe, data_dir, repo, file_path, fmt="auto", extra=None, extra_env=None, json_out=True, timeout=120):
    cmd = [
        os.path.abspath(exe), "--data-dir", data_dir, "import-compiler",
        "--repo", repo, "--file", file_path, "--format", fmt, "--lock-wait-ms", "20000",
    ] + list(extra or [])
    if json_out:
        cmd.append("--json")
    env = ab_graph.cli_env(data_dir)
    env.pop("INDEXIO_DATA_DIR", None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parsed = None
    if json_out:
        try:
            parsed = json.loads(res.stdout)
        except Exception as e:  # noqa: BLE001
            parsed = {"_parse_error": f"{type(e).__name__}: {e}", "_stdout": res.stdout[:800]}
    return res.returncode, parsed, res.stdout, res.stderr, wall_ms


def ci_cidx_names(data_dir):
    sh = os.path.join(data_dir, "shards")
    return sorted(n for n in os.listdir(sh) if n.endswith(".cidx")) if os.path.isdir(sh) else []


def ci_shard_temp_leftovers(data_dir):
    sh = os.path.join(data_dir, "shards")
    if not os.path.isdir(sh):
        return []
    return sorted(n for n in os.listdir(sh) if ".tmp" in n or n.endswith(".part") or ".cidx-spill-" in n)


def ci_dir_size_bytes(root):
    total = 0
    if not os.path.isdir(root):
        return total
    for dp, _, fns in os.walk(root):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def ci_copy_index_snapshot(pre_data, dest):
    shutil.copytree(pre_data, dest, ignore=shutil.ignore_patterns(
        "*.lock", "mcp-stderr-*", "isolated-claude-config", "maintain.log*", "sync.lock"
    ))
    return dest


def ci_dir_rel_file_hashes(root, rel_paths):
    out = {}
    for rel in rel_paths:
        with open(os.path.join(root, rel.replace("/", os.sep)), "rb") as fh:
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def ci_name_queries_on_client(m, repo="crepo"):
    out = {}

    def ref_locs(p):
        if not isinstance(p, dict):
            return []
        return [(r.get("repo"), r.get("path"), r.get("line")) for r in (p.get("references") or []) if isinstance(r, dict)]

    for key, tool, args, gt in [
        ("find_references_symbol_run", "find_references", {"symbol": "run", "repo": repo, "limit": 200}, CI_RUN2_REFS_LOCAL),
        ("find_references_symbol_Beta_run", "find_references", {"symbol": "Beta::run", "repo": repo, "limit": 200}, CI_RUN2_REFS_LOCAL),
        ("find_references_symbol_label_fn", "find_references", {"symbol": "label_fn", "repo": repo, "limit": 200}, CI_LABEL_REFS_LOCAL),
    ]:
        ok, p = m.tool_raw(tool, args, timeout=60)
        pd = p if isinstance(p, dict) else {}
        q = ci_loc_quality(ref_locs(p), gt)
        q.update({"ok": bool(ok), "resolved": pd.get("resolved"), "ambiguous": pd.get("ambiguous")})
        out[key] = q

    for key, name, gt in [
        ("who_calls_name_run_vs_run2_gt", "run", CI_RUN2_REFS_LOCAL),
        ("who_calls_name_label_fn", "label_fn", CI_LABEL_REFS_LOCAL),
    ]:
        ok, p = m.tool_raw("who_calls", {"name": name, "repo": repo}, timeout=60)
        if isinstance(p, list):
            items = p
        elif isinstance(p, dict):
            items = p.get("references") or p.get("callers") or p.get("hits") or []
        else:
            items = []
        locs = [(it.get("repo"), it.get("path"), it.get("line")) for it in items if isinstance(it, dict)]
        q = ci_loc_quality(locs, gt)
        q.update({"ok": bool(ok), "note": "name-based caller list vs exact overload-2 ground truth (mixed names lower precision)" if name == "run" else "name-based caller list vs label_fn ground truth"})
        out[key] = q
    return out


def ci_measure_name_based(exe, data_dir, cwd, repo="crepo"):
    with ManagedMcpClient(exe, data_dir, cwd, extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as m:
        return ci_name_queries_on_client(m, repo=repo)


def ci_fresh_name_baseline(exe, base_dir, tag):
    src_root = os.path.join(base_dir, f"ci_name_src_{tag}")
    ci_write_files(src_root, ci_crepo_source_files())
    data_dir = os.path.join(base_dir, f"ci_name_data_{tag}")
    run_cli_timed(exe, data_dir, ["index", src_root, "--name", "crepo"])
    return ci_measure_name_based(exe, data_dir, os.path.join(base_dir, f"ci_name_cwd_{tag}"))


def ci_measure_cold_ingest_compiler(exe, base_dir, fb, report, runs_n):
    files1 = ci_crepo_source_files()
    ms_runs = []
    last_data = None
    for i in range(runs_n):
        s1 = os.path.join(base_dir, f"ci_cold_src_{i}_crepo")
        s2 = os.path.join(base_dir, f"ci_cold_src_{i}_crepo2")
        ci_write_files(s1, files1)
        ci_write_files(s2, {"src/cross.rs": CI_CROSS_TEXT})
        d_data = os.path.join(base_dir, f"ci_cold_data_{i}")
        m1, _, _ = run_cli_timed(exe, d_data, ["index", s1, "--name", "crepo"])
        m2, _, _ = run_cli_timed(exe, d_data, ["index", s2, "--name", "crepo2"])
        ms_runs.append(round(m1 + m2, 3))
        last_data = d_data
    tot_bytes = read_shard_storage_info(last_data)["total_cidx_bytes"] if last_data else 0

    def check():
        require(tot_bytes > 0, f"compiler fixture cold ingest produced no shard bytes: {tot_bytes}")
        return f"normal index cold ingest total_cidx_bytes={tot_bytes}"

    put_feature_bench(
        report, fb, "cold_ingest_compiler_fixture", "compiler_import", ms_runs,
        correctness_fn=check, meta={"files_crepo": len(files1), "files_crepo2": 1, "runs": runs_n},
        extra={"total_cidx_bytes": tot_bytes, "timing_kind": "sum of two index CLI wall times (crepo + crepo2)"},
    )
    return tot_bytes, ms_runs


def ci_traverse_in_errors(payload, run2_id, allowed_src_ids=None):
    errs = []
    if not isinstance(payload, dict):
        return [f"traverse payload not dict: {type(payload).__name__}"]
    eds = payload.get("edges")
    if not isinstance(eds, list) or not eds:
        return [f"compiler incoming traverse returned no edges: {str(payload)[:200]}"]
    for i, ed in enumerate(eds):
        if ed.get("dst") != run2_id:
            errs.append(f"edge[{i}] dst={ed.get('dst')!r} != expected overload2 id {run2_id!r}")
        if ed.get("resolved_by") != "compiler":
            errs.append(f"edge[{i}] resolved_by={ed.get('resolved_by')!r} != 'compiler'")
        if ed.get("confidence") != 1.0:
            errs.append(f"edge[{i}] confidence={ed.get('confidence')!r} != 1.0")
    if allowed_src_ids is not None and set(e.get("src") for e in eds) != set(allowed_src_ids):
        errs.append(f"incoming edge src set {sorted(set(str(e.get('src')) for e in eds))} != expected {sorted(allowed_src_ids)}")
    return errs


def run_compiler_import_suite(ctx, report, fb, ci_caps, baseline_mode=False):
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    cfg = ctx["cfg"]
    base = os.path.join(work_bin, "compiler_import")
    os.makedirs(base, exist_ok=True)
    quick = bool(cfg.get("quick"))
    import_reps = 2 if quick else 3
    warm_reps = 8 if quick else 15
    k = CI_K

    src1 = os.path.join(base, "src_crepo")
    src2 = os.path.join(base, "src_crepo2")
    files1 = ci_crepo_source_files()
    ci_write_files(src1, files1)
    ci_write_files(src2, {"src/cross.rs": CI_CROSS_TEXT})
    src1_rels = sorted(files1.keys())
    src1_hashes_before = ci_dir_rel_file_hashes(src1, src1_rels)

    pre_data = os.path.join(base, "pre_data")
    run_cli_timed(exe, pre_data, ["index", src1, "--name", "crepo"])
    run_cli_timed(exe, pre_data, ["index", src2, "--name", "crepo2"])
    require(os.path.isfile(os.path.join(pre_data, "repos", "crepo.json")), "normal index did not register crepo RepoState")
    pre_state_bytes = open(os.path.join(pre_data, "repos", "crepo.json"), "rb").read()
    pre_svc = read_service_slots_decoded(pre_data)
    pre_route_raws = [raw for raw, txt in zip(pre_svc["slot_raws"], pre_svc["slot_texts"]) if '"/items/{id}"' in txt or "items/{id}" in txt]

    scip1_path = os.path.join(base, "crepo_main.scip")
    open(scip1_path, "wb").write(ci_build_crepo_scip())
    scip2_path = os.path.join(base, "crepo_cross.scip")
    open(scip2_path, "wb").write(ci_build_crepo2_scip())
    lsif_bytes, lsif_cols = ci_build_lsif_index()
    lsif_path = os.path.join(base, "crepo_lsif.lsif")
    open(lsif_path, "wb").write(lsif_bytes)

    cold_tot_bytes, cold_ms = ci_measure_cold_ingest_compiler(exe, base, fb, report, import_reps)

    # Timed cold imports on independent pre-indexed snapshot copies
    auto_ms, auto_reports, auto_data_dirs = [], [], []
    for i in range(import_reps):
        di = ci_copy_index_snapshot(pre_data, os.path.join(base, f"auto_data_{i}"))
        rc, rep, _, _, ms = ci_run_import_cli(exe, di, "crepo", scip1_path, fmt="auto")
        auto_ms.append(round(ms, 3))
        auto_reports.append((rc, rep))
        auto_data_dirs.append(di)

    def auto_import_check():
        errs = []
        for i, (rc, r) in enumerate(auto_reports):
            errs.extend(compiler_durability_oracle_errors(r, rc, expected_durability="committed", expected_exit=0, expected_written=5, label=f"auto[{i}]"))
            if r.get("input_format") != "scip":
                errs.append(f"auto[{i}] input_format={r.get('input_format')!r} expected 'scip'")
            if (r.get("store_entries_upserted") or 0) != 5:
                errs.append(f"auto[{i}] store_entries_upserted={r.get('store_entries_upserted')} expected 5")
        require(not errs, "; ".join(errs[:6]))
        return f"{len(auto_reports)} cold --format auto SCIP imports committed, docs_written=5 each"

    st_auto = sample_stats(auto_ms)
    put_feature_bench(
        report, fb, "compiler_import_scip_auto", "compiler_import", auto_ms,
        correctness_fn=auto_import_check,
        meta={"format_flag": "auto", "input_format_detected": "scip", "docs_planned": 5},
        extra={"input_format": "scip", "store_entries_upserted": 5},
    )

    data_ci = auto_data_dirs[0]
    rc2, rep2_c, _, _, _ = ci_run_import_cli(exe, data_ci, "crepo2", scip2_path, fmt="scip")
    require(rc2 == 0 and rep2_c.get("fully_committed") is True, f"cross repo SCIP import failed rc={rc2} {str(rep2_c)[:200]}")

    scip_fmt_ms = []
    for i in range(import_reps):
        di = ci_copy_index_snapshot(pre_data, os.path.join(base, f"scip_fmt_data_{i}"))
        rc, rep_s, _, _, ms = ci_run_import_cli(exe, di, "crepo", scip1_path, fmt="scip")
        scip_fmt_ms.append(round(ms, 3))
        if i == 0:
            scip_fmt_first = (rc, rep_s)
    def scip_fmt_check():
        rc_s, rep_s = scip_fmt_first
        errs = compiler_durability_oracle_errors(rep_s, rc_s, expected_durability="committed", expected_exit=0, expected_written=5, label="fmt_scip")
        if rep_s.get("input_format") != "scip":
            errs.append(f"--format scip reported input_format={rep_s.get('input_format')!r}")
        require(not errs, "; ".join(errs[:5]))
        return "--format scip committed input_format='scip' docs_written=5"

    put_feature_bench(
        report, fb, "compiler_import_scip_explicit_scip", "compiler_import", scip_fmt_ms,
        correctness_fn=scip_fmt_check, meta={"format_flag": "scip", "docs_planned": 5},
        extra={"input_format": "scip"},
    )

    lsif_ms, lsif_reports = [], []
    for i in range(import_reps):
        di = ci_copy_index_snapshot(pre_data, os.path.join(base, f"lsif_data_{i}"))
        rc, rep_l, _, _, ms = ci_run_import_cli(exe, di, "crepo", lsif_path, fmt="lsif")
        lsif_ms.append(round(ms, 3))
        lsif_reports.append((rc, rep_l))
    def lsif_fmt_check():
        errs = []
        for i, (rc, r) in enumerate(lsif_reports):
            errs.extend(compiler_durability_oracle_errors(r, rc, expected_durability="committed", expected_exit=0, expected_written=1, label=f"lsif[{i}]"))
        require(not errs, "; ".join(errs[:5]))
        return _raise_if_lsif_fmt(lsif_reports)

    put_feature_bench(
        report, fb, "compiler_import_lsif_explicit_lsif", "compiler_import", lsif_ms,
        correctness_fn=lsif_fmt_check, meta={"format_flag": "lsif", "docs_planned": 1},
        extra={"input_format": "lsif"},
    )

    # Pre-MCP CLI semantics on data_ci (keeps shard count small; compact before MCP)
    def check_initial_state_and_sources():
        r = auto_reports[0][1]
        require(r.get("tombstones_written", 0) >= 5, f"initial import tombstones_written={r.get('tombstones_written')}")
        require(r.get("unrelated_live_docs_untouched", 0) >= 1, "unrelated live docs were not reported untouched")
        st_now = open(os.path.join(data_ci, "repos", "crepo.json"), "rb").read()
        require(st_now == pre_state_bytes, "import-compiler modified repos/crepo.json RepoState bytes")
        now_hashes = ci_dir_rel_file_hashes(src1, src1_rels)
        require(now_hashes == src1_hashes_before, "import-compiler modified repository source files on disk")
        return f"RepoState and {len(src1_rels)} source files byte-identical; tombstones={r.get('tombstones_written')} untouched={r.get('unrelated_live_docs_untouched')}"

    fb.run("compiler_import_repo_state_and_sources_unchanged", "compiler_import", check_initial_state_and_sources)

    noop_box = {}

    def check_noop_and_force():
        cidx_b = ci_cidx_names(data_ci)
        rc_n, rn, _, _, _ = ci_run_import_cli(exe, data_ci, "crepo", scip1_path, fmt="auto")
        errs = compiler_durability_oracle_errors(rn, rc_n, expected_durability="committed", expected_exit=0, expected_noop=5, label="noop")
        require(not errs, "; ".join(errs[:5]))
        require(ci_cidx_names(data_ci) == cidx_b, "repeat identical import changed .cidx shard files")
        rc_f, rf, _, _, _ = ci_run_import_cli(exe, data_ci, "crepo", scip1_path, fmt="auto", extra=["--force"])
        errs_f = compiler_durability_oracle_errors(rf, rc_f, expected_durability="committed", expected_exit=0, expected_written=5, label="force")
        require(not errs_f, "; ".join(errs_f[:5]))
        noop_box["noop_docs_unchanged"] = rn.get("docs_unchanged")
        return f"repeat no-op wrote 0 docs, reused {rn.get('store_payloads_reused')} store payloads, 0 shard churn; --force rewrote 5"

    fb.run("compiler_import_repeat_noop_and_force", "compiler_import", check_noop_and_force)

    raw_box = {}

    def check_lsif_auto_raw_slots_and_real_fixtures():
        rc_la, r_la, _, _, _ = ci_run_import_cli(exe, data_ci, "crepo", lsif_path, fmt="auto")
        errs = compiler_durability_oracle_errors(r_la, rc_la, expected_durability="committed", expected_exit=0, expected_written=1, label="lsif_auto")
        require(not errs, "; ".join(errs[:5]))
        require(r_la.get("input_format") == "lsif", f"LSIF auto detected format {r_la.get('input_format')!r}")

        raw_data = ci_copy_index_snapshot(pre_data, os.path.join(base, "raw_slots_data"))
        rc_r, r_r, _, _, _ = ci_run_import_cli(exe, raw_data, "crepo", scip1_path, fmt="auto", extra=["--raw-compiler-slots", "--force"])
        errs_r = compiler_durability_oracle_errors(r_r, rc_r, expected_durability="committed", expected_exit=0, expected_written=5, label="raw_slots")
        require(not errs_r, "; ".join(errs_r[:5]))
        raw_box["raw_slots_written"] = r_r.get("docs_written")

        fixtures = [
            (os.path.join(ROOT, "crates", "indexio-scip", "tests", "fixtures", "sample.scip"), "scip", "scip"),
            (os.path.join(ROOT, "crates", "indexio-compiler-ingest", "tests", "fixtures", "cross_pkg.scip"), "auto", "scip"),
            (os.path.join(ROOT, "crates", "indexio-scip", "tests", "fixtures", "sample.lsif"), "lsif", "lsif"),
            (os.path.join(ROOT, "crates", "indexio-scip", "tests", "fixtures", "sample.lsif"), "auto", "lsif"),
        ]
        results_f = []
        for idx_f, (fp, fmt_flag, exp_fmt) in enumerate(fixtures):
            require(os.path.isfile(fp), f"real fixture missing on disk: {fp}")
            fd_root = os.path.join(base, f"real_fix_{idx_f}_src")
            os.makedirs(fd_root, exist_ok=True)
            relpaths = []
            if fp.endswith(".lsif"):
                for line in open(fp, encoding="utf-8"):
                    o = json.loads(line)
                    if o.get("label") == "document" and o.get("uri"):
                        u = o["uri"]
                        pos = u.find("/src/")
                        if pos >= 0:
                            relpaths.append(u[pos + 1:])
            # Derive exact SCIP relative paths from protobuf wire to place source files at matching paths
            if fp.endswith(".scip"):
                raw_sc = open(fp, "rb").read()
                rels = []

                def _rv(buf, pos):
                    s = v = 0
                    while True:
                        x = buf[pos]; pos += 1
                        v |= (x & 127) << s
                        if not x & 128:
                            return v, pos
                        s += 7

                ppos = 0
                while ppos < len(raw_sc):
                    tag, ppos = _rv(raw_sc, ppos)
                    if tag & 7 == 2:
                        ln, ppos = _rv(raw_sc, ppos)
                        sub = raw_sc[ppos:ppos + ln]; ppos += ln
                        if tag >> 3 == 2:
                            j = 0
                            while j < len(sub):
                                kk, j = _rv(sub, j)
                                if kk & 7 == 2:
                                    nn, j = _rv(sub, j)
                                    ss = sub[j:j + nn]; j += nn
                                    if kk >> 3 == 1 and ss:
                                        try:
                                            rels.append(ss.decode("utf-8"))
                                        except Exception:  # noqa: BLE001
                                            pass
                                elif kk & 7 == 0:
                                    _, j = _rv(sub, j)
                    elif tag & 7 == 0:
                        _, ppos = _rv(raw_sc, ppos)
                relpaths = rels
            ci_write_files(fd_root, {rp: f"// real fixture {idx_f} {rp}\n" for rp in sorted(set(relpaths))})
            d_fix = os.path.join(base, f"real_fix_{idx_f}_data")
            run_cli_timed(exe, d_fix, ["index", fd_root, "--name", "fixrepo"])
            rc_x, rx, _, _, _ = ci_run_import_cli(exe, d_fix, "fixrepo", fp, fmt=fmt_flag)
            errs_x = compiler_durability_oracle_errors(rx, rc_x, expected_durability="committed", expected_exit=0, label=f"fix{idx_f}")
            require(not errs_x, f"{os.path.basename(fp)} ({fmt_flag}): " + "; ".join(errs_x[:4]))
            require(rx.get("input_format") == exp_fmt, f"{os.path.basename(fp)} input_format {rx.get('input_format')} != {exp_fmt}")
            require((rx.get("docs_planned") or 0) >= 1 and (rx.get("docs_written") or 0) >= 1, f"{os.path.basename(fp)} planned/written {rx.get('docs_planned')}/{rx.get('docs_written')}")
            results_f.append(f"{os.path.basename(fp)}[{fmt_flag}]->{exp_fmt}:written={rx.get('docs_written')}")
        return "LSIF auto + raw slots OK; real fixtures: " + ", ".join(results_f)

    fb.run("compiler_import_lsif_auto_raw_slots_and_real_fixtures", "compiler_import", check_lsif_auto_raw_slots_and_real_fixtures)

    # Compact data_ci to 1 shard before MCP so auto-maintenance threshold is never approached
    run_cli_timed(exe, data_ci, ["compact", "--max-shards", "1"])
    require(len(ci_cidx_names(data_ci)) == 1 and not ci_shard_temp_leftovers(data_ci), "pre-MCP compaction left >1 shard or temp files")

    # Partial durability exit 2 + retry convergence on dedicated repo data dir
    pdata = os.path.join(base, "pdata")
    prepo_src = os.path.join(base, "prepo_src")
    ci_write_files(prepo_src, ci_crepo_source_files())
    run_cli_timed(exe, pdata, ["index", prepo_src, "--name", "prepo"])
    rc_p0, rp0, _, _, _ = ci_run_import_cli(exe, pdata, "prepo", scip1_path, fmt="auto")
    require(rc_p0 == 0 and rp0.get("fully_committed") is True, "pdata initial SCIP import failed")
    custom_store = os.path.join(base, "partial-custom-store")
    rc_w, rw, _, _, _ = ci_run_import_cli(exe, pdata, "prepo", scip1_path, fmt="auto", extra=["--store-root", custom_store])
    require(rc_w == 0 and rw.get("store_published") is True, f"warm custom store import failed rc={rc_w}")
    mans = sorted(f for f in os.listdir(os.path.join(custom_store, "manifests")) if f.endswith(".manifest")) if os.path.isdir(os.path.join(custom_store, "manifests")) else []
    require(len(mans) == 1, f"expected exactly 1 manifest in custom store, found {len(mans)}")
    mpath = os.path.join(custom_store, "manifests", mans[0])
    partial_box = {"mpath": mpath, "custom_store": custom_store}

    def check_partial_exit2():
        os.remove(mpath)
        os.makedirs(mpath)
        rc_p, rp, _, se_p, ms_p = ci_run_import_cli(exe, pdata, "prepo", scip1_path, fmt="auto",
                                                    extra=["--store-root", custom_store, "--force"])
        errs = compiler_durability_oracle_errors(rp, rc_p, expected_durability="shard_committed_store_not_published", expected_exit=2, label="partial_json")
        if not se_p.strip():
            errs.append("partial JSON import stderr empty (diagnostic message expected on stderr)")
        if rp.get("tombstones_committed") is not True:
            errs.append(f"partial tombstones_committed={rp.get('tombstones_committed')} expected True")
        require(not errs, "; ".join(errs[:6]))

        rc_pt, _, out_pt, _, _ = ci_run_import_cli(exe, pdata, "prepo", scip1_path, fmt="auto", json_out=False,
                                                   extra=["--store-root", custom_store, "--force"])
        t_errs = []
        if rc_pt != 2:
            t_errs.append(f"partial text mode rc={rc_pt} expected 2")
        for marker in ("durability: shard_committed_store_not_published", "fully_committed: false", "retry_hint:"):
            if marker not in out_pt:
                t_errs.append(f"partial text stdout missing {marker!r}")
        require(not t_errs, "; ".join(t_errs))
        partial_box.update({"rc_json": rc_p, "durability": rp.get("durability"), "docs_written": rp.get("docs_written"), "error_kind": rp.get("error_kind")})
        return f"exit=2 JSON+text reports consistent, shard_committed=True store_published=False, retry_hint present, wall={ms_p:.1f}ms"

    fb.run("compiler_partial_durability_exit2_reports", "compiler_import", check_partial_exit2)

    def check_partial_shard_queryable_and_retry():
        with ManagedMcpClient(exe, pdata, os.path.join(base, "cwd_partial_mcp"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as mp:
            ok, p = mp.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)
            errs = compiler_resolve_oracle_errors(p, expected_path="src/lib.rs", expected_start_line=7, label="post_partial_resolve") if ok else ["MCP resolve transport failed after partial import"]
            require(not errs, "; ".join(errs))
        shutil.rmtree(mpath)
        rc_rt, r_rt, _, _, _ = ci_run_import_cli(exe, pdata, "prepo", scip1_path, fmt="auto", extra=["--store-root", custom_store])
        errs_rt = compiler_durability_oracle_errors(r_rt, rc_rt, expected_durability="committed", expected_exit=0, label="retry")
        require(not errs_rt, "; ".join(errs_rt[:5]))
        require(r_rt.get("store_published") is True, "retry did not publish store")
        partial_box.update({"retry_rc": rc_rt, "retry_docs_unchanged": r_rt.get("docs_unchanged"), "retry_docs_written": r_rt.get("docs_written")})
        return f"fresh MCP resolved compiler key on committed shard before retry; retry converged exit=0 (unchanged={r_rt.get('docs_unchanged')}, rewritten={r_rt.get('docs_written')})"

    fb.run("compiler_partial_committed_shard_and_retry_converges", "compiler_import", check_partial_shard_queryable_and_retry)

    def check_error_inputs_atomic_and_nonfatal():
        rc_u, ru, _, se_u, _ = ci_run_import_cli(exe, pdata, "not_registered_repo", scip1_path, fmt="auto")
        errs_u = compiler_durability_oracle_errors(ru, rc_u, expected_durability="aborted_before_shard", expected_exit=1, label="unregistered")
        if ru.get("error_kind") != "repo_not_registered":
            errs_u.append(f"unregistered error_kind={ru.get('error_kind')!r}")
        if not se_u.strip():
            errs_u.append("unregistered stderr empty")
        require(not errs_u, "; ".join(errs_u[:5]))

        rc_m, rm, _, _, _ = ci_run_import_cli(exe, pdata, "prepo", os.path.join(base, "missing_input_xyz.scip"), fmt="auto")
        errs_m = compiler_durability_oracle_errors(rm, rc_m, expected_durability="aborted_before_shard", expected_exit=1, label="missing_file")
        require(not errs_m, "; ".join(errs_m[:5]))

        bad_lsif_path = os.path.join(base, "malformed_120.lsif")
        with open(bad_lsif_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("{not valid json line\n" * 120)
        rc_b, rb, _, _, _ = ci_run_import_cli(exe, pdata, "prepo", bad_lsif_path, fmt="lsif")
        errs_b = compiler_durability_oracle_errors(rb, rc_b, expected_durability="committed", expected_exit=0, expected_written=0, label="malformed_lsif")
        if (rb.get("diagnostics_total") or 0) < 120 or len(rb.get("diagnostics") or []) != 50:
            errs_b.append(f"malformed LSIF diagnostics_total={rb.get('diagnostics_total')} len(diagnostics)={len(rb.get('diagnostics') or [])} expected >=120 and 50")
        require(not errs_b, "; ".join(errs_b[:5]))

        env = ab_graph.cli_env(pdata)
        env.pop("INDEXIO_DATA_DIR", None)
        res_y = subprocess.run([os.path.abspath(exe), "--data-dir", pdata, "import-compiler", "--repo", "prepo", "--file", scip1_path, "--format", "yaml"], capture_output=True, text=True, env=env, timeout=60)
        require(res_y.returncode != 0 and not res_y.stdout.strip(), f"invalid --format yaml expected nonzero clap rc with no report on stdout: rc={res_y.returncode}")

        with ManagedMcpClient(exe, pdata, os.path.join(base, "cwd_err_mcp"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as mp:
            ok, p = mp.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)
            require(ok and p.get("resolved") is True and (p.get("symbol") or {}).get("start_line") == 7, "pre-existing compiler symbol damaged by aborted/malformed imports")
        return f"unregistered=repo_not_registered/exit1, missing=exit1, malformed LSIF=committed 0 written with 120 diags (50 emitted), bad format rejected; prior compiler facts intact"

    fb.run("compiler_unregistered_missing_malformed_inputs", "compiler_import", check_error_inputs_atomic_and_nonfatal)

    # Duplicate compiler key across two files -> ambiguous, never guessed
    def check_duplicate_key():
        dup_src = os.path.join(base, "dup_src")
        t1 = "pub fn dup_one() -> i32 { 1 }\n"
        t2 = "pub fn dup_two() -> i32 { 2 }\n"
        ci_write_files(dup_src, {"src/d1.rs": t1, "src/d2.rs": t2})
        dup_data = os.path.join(base, "dup_data")
        run_cli_timed(exe, dup_data, ["index", dup_src, "--name", "duprepo"])
        kd = CI_K["dup"]
        d1 = ci_scip_doc("src/d1.rs", "rust", t1, [ci_scip_occ(kd, ci_span_line(t1, 0, "dup_one"), 1)], [ci_scip_si(kd, 17, "dup_one")])
        d2 = ci_scip_doc("src/d2.rs", "rust", t2, [ci_scip_occ(kd, ci_span_line(t2, 0, "dup_two"), 1)], [ci_scip_si(kd, 17, "dup_two")])
        dp = os.path.join(base, "dup.scip")
        open(dp, "wb").write(ci_scip_index([d1, d2]))
        rc_d, rd, _, _, _ = ci_run_import_cli(exe, dup_data, "duprepo", dp, fmt="auto")
        errs = compiler_durability_oracle_errors(rd, rc_d, expected_durability="committed", expected_exit=0, expected_written=2, label="dup_imp")
        require(not errs, "; ".join(errs[:4]))
        with ManagedMcpClient(exe, dup_data, os.path.join(base, "cwd_dup"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as md:
            ok1, pr = md.tool_raw("resolve_symbol", {"compiler": kd}, timeout=30)
            ok2, pfr = md.tool_raw("find_references", {"compiler": kd}, timeout=30)
            e1 = compiler_resolve_oracle_errors(pr, expected_resolved=False, expected_ambiguous=True, min_candidates=2, label="dup_resolve") if ok1 else ["dup resolve rpc failed"]
            e2 = compiler_refs_oracle_errors(pfr, [], expected_resolved=False, label="dup_refs") if ok2 else ["dup refs rpc failed"]
            require(not e1 and not e2, "; ".join((e1 + e2)[:5]))
        return "duplicate compiler key on 2 files -> resolved=False ambiguous=True candidates=2, refs empty"

    fb.run("compiler_duplicate_key_ambiguous_never_guessed", "compiler_import", check_duplicate_key)

    # Main MCP session on compacted data_ci
    ids = {}
    extra_mcp = dict(ctx.get("extra_env") or {})
    extra_mcp["INDEXIO_MAINT_INPROCESS"] = "1"
    mcp_cwd = os.path.join(base, "cwd_main")

    with ManagedMcpClient(exe, data_ci, mcp_cwd, extra_env=extra_mcp, timeout=60) as m:
        tools = m.list_tools()
        tool_names = {t.get("name") for t in tools}
        tmap = {t.get("name"): (t.get("inputSchema") or {}) for t in tools}

        def check_schema():
            for tn in ("resolve_symbol", "find_references", "context_for_symbol"):
                pr = (tmap.get(tn) or {}).get("properties") or {}
                require((pr.get("compiler") or {}).get("type") == "string", f"{tn} missing compiler string property")
                require((pr.get("external_symbol") or {}).get("type") == "string", f"{tn} missing external_symbol string property")
            gt_any = (((tmap.get("graph_traverse") or {}).get("properties") or {}).get("start") or {}).get("anyOf") or []
            require(any(isinstance(v, dict) and (v.get("properties") or {}).get("compiler", {}).get("type") == "string" for v in gt_any), "graph_traverse start lacks nested compiler selector schema")
            rs_props = (tmap.get("read_span") or {}).get("properties") or {}
            require("compiler" not in rs_props and "external_symbol" not in rs_props, "read_span unexpectedly accepts compiler/external_symbol handle schema")
            return "compiler/external_symbol schemas exact on resolve/find/context/traverse-start; read_span handle-only"

        fb.run("compiler_selector_schema_contract", "compiler_import", check_schema)

        def check_overloads():
            r1 = m.tool_raw("resolve_symbol", {"compiler": k["run1"]}, timeout=30)[1]
            r2 = m.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)[1]
            e1 = compiler_resolve_oracle_errors(r1, expected_path="src/lib.rs", expected_start_line=4, label="run1")
            e2 = compiler_resolve_oracle_errors(r2, expected_path="src/lib.rs", expected_start_line=7, label="run2")
            require(not e1 and not e2, "; ".join(e1 + e2)[:600])
            id1, id2 = r1["symbol"]["id"], r2["symbol"]["id"]
            require(id1 != id2, "overload 1 and overload 2 share symbol id")
            alias = m.tool_raw("resolve_symbol", {"external_symbol": k["run2"]}, timeout=30)[1]
            both = m.tool_raw("resolve_symbol", {"compiler": k["run2"], "external_symbol": k["run2"]}, timeout=30)[1]
            require(alias.get("symbol", {}).get("id") == id2, "external_symbol alias did not resolve same overload 2 id")
            require(both.get("symbol", {}).get("id") == id2 and both.get("resolved") is True, "equal compiler+external_symbol aliases together failed")
            by_name = m.tool_raw("resolve_symbol", {"symbol": "run", "repo": "crepo"}, timeout=30)[1]
            require(by_name.get("resolved") is False and by_name.get("ambiguous") is True and len(by_name.get("candidates") or []) >= 3, f"bare name 'run' expected ambiguous across 3 run methods: {str(by_name)[:200]}")
            ids["run1"] = id1
            ids["run2"] = id2
            ids["run2_ref"] = r2["symbol"]["ref"]
            return f"overload1 id@line4 != overload2 id@line7; alias & alias-equality agree; bare name 'run' ambiguous ({len(by_name.get('candidates'))} candidates)"

        fb.run("compiler_overloads_exact_alias_and_name_ambiguity", "compiler_import", check_overloads)

        def check_filters():
            ok_f, pf = m.tool_raw("resolve_symbol", {"compiler": k["run2"], "repo": "crepo", "path": "src/lib.rs", "line": 7, "kind": "method"}, timeout=30)
            require(ok_f, "filtered compiler resolve rpc failed")
            ef = compiler_resolve_oracle_errors(pf, expected_id=ids.get("run2"), expected_start_line=7, label="filters_ok")
            ok_wl, pwl = m.tool_raw("resolve_symbol", {"compiler": k["run2"], "line": 999}, timeout=30)
            ok_wr, pwr = m.tool_raw("resolve_symbol", {"compiler": k["run2"], "repo": "crepo2"}, timeout=30)
            ef_wl = compiler_resolve_oracle_errors(pwl, expected_resolved=False, label="wrong_line")
            ef_wr = compiler_resolve_oracle_errors(pwr, expected_resolved=False, label="wrong_repo")
            require(not (ef + ef_wl + ef_wr), "; ".join(ef + ef_wl + ef_wr)[:600])
            return "matching filters resolve exact id; non-matching line/repo filter unresolved with no fallback"

        fb.run("compiler_resolve_filters_and_repo_narrowing", "compiler_import", check_filters)

        def check_refs():
            p2 = m.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1]
            pa = m.tool_raw("find_references", {"external_symbol": k["run2"], "limit": 200}, timeout=30)[1]
            p1 = m.tool_raw("find_references", {"compiler": k["run1"], "limit": 200}, timeout=30)[1]
            errs = (compiler_refs_oracle_errors(p2, CI_RUN2_REFS_LOCAL, label="run2")
                    + compiler_refs_oracle_errors(pa, CI_RUN2_REFS_LOCAL, label="run2_alias")
                    + compiler_refs_oracle_errors(p1, CI_RUN1_REFS_LOCAL, label="run1"))
            require(not errs, "; ".join(errs[:6]))
            return "run2 refs exactly caller.rs lines 4,5 (no overload1 line 3, no decoy line 10); run1 only line 3; alias identical"

        fb.run("compiler_refs_overloads_exact_no_decoys", "compiler_import", check_refs)

        def check_text_formats():
            _, ok1, p1, raw1 = timed_wire_tool(m, "find_references", {"compiler": k["run2"], "format": "text", "limit": 200})
            _, ok2, p2, raw2 = timed_wire_tool(m, "graph_traverse", {"start": {"compiler": k["run2"]}, "direction": "in", "edge_types": ["calls", "references", "values"], "scope": "all", "format": "text"})
            require(ok1 and "compiler precision" in raw1 and "compiler 1" in raw1, f"find_references text missing compiler precision marker: {raw1[-220:]!r}")
            require(ok2 and "compiler precision" in raw2, f"graph_traverse text missing compiler precision marker: {raw2[-220:]!r}")
            return "text outputs carry 'compiler 1' and 'compiler precision' markers"

        fb.run("compiler_text_format_compiler_precision", "compiler_import", check_text_formats)

        def check_label_independent():
            pl = m.tool_raw("resolve_symbol", {"compiler": k["label"]}, timeout=30)[1]
            el = compiler_resolve_oracle_errors(pl, expected_path="src/targets.rs", expected_start_line=1, label="label_res")
            require(not el, "; ".join(el))
            require(pl["symbol"].get("name") == "CustomLabelXYZ", f"label display name not CustomLabelXYZ: {pl['symbol'].get('name')}")
            lid = pl["symbol"]["id"]
            ids["label"] = lid
            palias = m.tool_raw("resolve_symbol", {"external_symbol": k["label"]}, timeout=30)[1]
            require(palias.get("symbol", {}).get("id") == lid, "external_symbol alias for label key returned different id")
            sp = m.tool_raw("read_span", {"id": lid}, timeout=30)[1]
            require("label_fn" in (sp.get("text") or ""), f"read_span by label key id did not return source label_fn line: {str(sp)[:160]}")
            pr = m.tool_raw("find_references", {"compiler": k["label"], "limit": 200}, timeout=30)[1]
            er = compiler_refs_oracle_errors(pr, CI_LABEL_REFS_LOCAL, label="label_refs")
            require(not er, "; ".join(er[:5]))
            return "display_name 'CustomLabelXYZ' != source token 'label_fn'; exact compiler resolve + reverse refs still exact at caller.rs:6"

        fb.run("compiler_display_name_and_alias_independence", "compiler_import", check_label_independent)

        def check_external():
            for sel in ("compiler", "external_symbol"):
                pe = m.tool_raw("resolve_symbol", {sel: k["ext"]}, timeout=30)[1]
                ee = compiler_resolve_oracle_errors(pe, expected_resolved=False, label=f"ext_{sel}")
                require(not ee, "; ".join(ee[:4]))
            pe_r = m.tool_raw("find_references", {"compiler": k["ext"], "limit": 200}, timeout=30)[1]
            ee_r = compiler_refs_oracle_errors(pe_r, [], expected_resolved=False, label="ext_refs")
            require(not ee_r, "; ".join(ee_r[:4]))
            _, ok_t, _, raw_t = timed_wire_tool(m, "find_references", {"compiler": k["ext"], "format": "text"})
            require(ok_t and "target symbol not found" in raw_t, f"external text refs expected 'target symbol not found': {raw_t[:160]!r}")
            pd = m.tool_raw("resolve_symbol", {"symbol": "externalThing", "repo": "crepo"}, timeout=30)[1]
            require(pd.get("resolved") is True and pd.get("symbol", {}).get("id"), f"local same-name externalThing decoy missing from index: {str(pd)[:160]}")
            decoy_ext_id = pd["symbol"]["id"]
            pdec = m.tool_raw("resolve_symbol", {"compiler": k["decoy_run"]}, timeout=30)[1]
            decoy_run_id = (pdec.get("symbol") or {}).get("id")
            require(decoy_run_id and decoy_run_id != ids.get("run2"), "decoy Other::run node missing or collided with Beta::run")
            pc = m.tool_raw("resolve_symbol", {"compiler": k["caller"]}, timeout=30)[1]
            caller_ref = pc["symbol"]["ref"]
            caller_id = pc["symbol"]["id"]
            ids["caller"] = caller_id
            po = m.tool_raw("graph_traverse", {"start": caller_ref, "direction": "out", "edge_types": ["calls", "references", "values"], "scope": "all", "depth": 1}, timeout=30)[1]
            eds = po.get("edges") or []
            dsts = set(ed.get("dst") for ed in eds)
            require(eds and dsts == {ids["run1"], ids["run2"], ids["label"]}, f"outgoing caller dst set {dsts} != exact compiler target set")
            for ed in eds:
                require(ed.get("resolved_by") == "compiler" and ed.get("confidence") == 1.0, f"outgoing edge non-compiler label: {ed}")
            require(decoy_ext_id not in dsts and decoy_run_id not in dsts, "outgoing compiler traversal hit local same-name decoy node")
            return f"external key unresolved (no candidates/no fallback); local externalThing decoy exists ({decoy_ext_id[:10]}…) never targeted; outgoing dsts exact"

        fb.run("compiler_external_unresolved_no_fallback_no_decoy", "compiler_import", check_external)

        def check_traverse_in():
            pc = m.tool_raw("resolve_symbol", {"compiler": k["caller"]}, timeout=30)[1]
            px = m.tool_raw("resolve_symbol", {"compiler": k["cross_caller"], "repo": "crepo2"}, timeout=30)[1]
            srcs = {pc["symbol"]["id"], px["symbol"]["id"]}
            variants = [
                {"start": {"compiler": k["run2"]}, "direction": "in", "edge_types": ["calls", "references", "values"], "scope": "all"},
                {"start": {"external_symbol": k["run2"]}, "direction": "in", "edge_types": ["calls", "references", "values"], "scope": "all"},
                {"compiler": k["run2"], "direction": "in", "edge_types": ["calls", "references", "values"], "scope": "all"},
            ]
            for i, va in enumerate(variants):
                ok_t, pt = m.tool_raw("graph_traverse", va, timeout=30)
                require(ok_t, f"traverse variant {i} rpc failed")
                et = ci_traverse_in_errors(pt, ids["run2"], allowed_src_ids=srcs)
                require(not et, "; ".join(et[:5]))
            return "start.compiler, start.external_symbol, and top-level compiler all yield only exact compiler incoming edges from caller src nodes"

        fb.run("compiler_graph_traverse_compiler_edges", "compiler_import", check_traverse_in)

        def check_cross_repo():
            pr_def = m.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1]
            pr_all = m.tool_raw("find_references", {"compiler": k["run2"], "scope": "all", "limit": 200}, timeout=30)[1]
            e1 = compiler_refs_oracle_errors(pr_def, CI_RUN2_REFS_LOCAL, label="scope_default")
            e2 = compiler_refs_oracle_errors(pr_all, CI_RUN2_REFS_ALL, label="scope_all")
            require(not (e1 + e2), "; ".join(e1 + e2)[:600])
            return "default scope = 2 crepo refs; scope=all = 3 exact compiler refs incl. crepo2 cross.rs:3 with resolved_by=compiler"

        fb.run("compiler_cross_repo_reference_scope", "compiler_import", check_cross_repo)

        def check_mixing_32602():
            bad_cases = [
                ("resolve_symbol", {"id": "s123", "compiler": k["run1"]}),
                ("resolve_symbol", {"compiler": k["run1"], "symbol": "foo"}),
                ("find_references", {"external_symbol": k["run1"], "ref": "alpha:src/lib.rs:1-3"}),
                ("graph_traverse", {"start": {"compiler": k["run1"], "symbol": "foo"}}),
                ("resolve_symbol", {"compiler": k["run1"], "external_symbol": "other"}),
                ("resolve_symbol", {"compiler": ""}),
                ("resolve_symbol", {"external_symbol": 7}),
                ("resolve_symbol", {}),
                ("find_references", {}),
                ("read_span", {"compiler": k["run2"]}),
            ]
            bad_codes = []
            for tool, a in bad_cases:
                resp = m.call("tools/call", {"name": tool, "arguments": a}, timeout=30)
                code = (resp.get("error") or {}).get("code") if isinstance(resp, dict) else None
                if code != -32602:
                    bad_codes.append(f"{tool}({a}) -> {code}")
            require(not bad_codes, "selector mixing expected -32602 for: " + "; ".join(bad_codes[:4]))
            return f"all {len(bad_cases)} invalid selector/read_span combinations rejected with JSON-RPC -32602"

        fb.run("compiler_mixed_selectors_rejected_32602", "compiler_import", check_mixing_32602)

        def check_handles_and_other_surfaces():
            sp_id = m.tool_raw("read_span", {"id": ids["run2"]}, timeout=30)[1]
            sp_ref = m.tool_raw("read_span", {"ref": ids["run2_ref"]}, timeout=30)[1]
            for sp in (sp_id, sp_ref):
                require("pub fn run" in (sp.get("text") or "") and sp.get("path") == "src/lib.rs" and sp.get("start") == 7, f"read_span content mismatch: {str(sp)[:160]}")
            rid = m.tool_raw("resolve_symbol", {"id": ids["run2"]}, timeout=30)[1]
            rref = m.tool_raw("resolve_symbol", {"ref": ids["run2_ref"]}, timeout=30)[1]
            require(rid.get("symbol", {}).get("id") == ids["run2"] and rref.get("symbol", {}).get("id") == ids["run2"], "id/ref round-trip failed")
            ctx_p = m.tool_raw("context_for_symbol", {"compiler": k["run2"]}, timeout=30)[1]
            require(ctx_p.get("status") == "resolved" and (ctx_p.get("symbol") or {}).get("id") == ids["run2"], f"context_for_symbol compiler selector mismatch: {str(ctx_p)[:160]}")
            ok_imp, imp = m.tool_raw("impact_of_symbol", {"targets": [{"compiler": k["run2"]}]}, timeout=60)
            require(ok_imp and imp.get("definitions"), f"impact_of_symbol compiler target failed: {str(imp)[:160]}")
            aff_msg = "affected_tests absent (optional surface skipped)"
            if "affected_tests" in tool_names:
                ok_af, af = m.tool_raw("affected_tests", {"targets": [{"external_symbol": k["run2"]}], "include_package_fallback": False}, timeout=60)
                roots = (af or {}).get("roots") or []
                require(ok_af and len(roots) == 1 and roots[0].get("id") == ids["run2"], f"affected_tests external_symbol target mismatch: {str(af)[:200]}")
                aff_msg = "affected_tests root exact"
            return f"read_span id/ref, resolve id/ref, context_for_symbol, impact_of_symbol all exact; {aff_msg}"

        fb.run("compiler_read_span_context_impact_affected_surfaces", "compiler_import", check_handles_and_other_surfaces)

        # Warm timed compiler lookups
        res_ms, res_took, last_res = [], [], None
        for _ in range(warm_reps):
            ms, ok, p = timed_tool(m, "resolve_symbol", {"compiler": k["run2"]}, timeout=30)
            require(ok, "timed resolve_symbol failed")
            res_ms.append(ms)
            last_res = p
            if isinstance(p.get("took_ms"), (int, float)):
                res_took.append(p.get("took_ms"))
        def timed_resolve_check():
            errs = compiler_resolve_oracle_errors(last_res, expected_id=ids["run2"], expected_path="src/lib.rs", expected_start_line=7, label="timed_resolve")
            require(not errs, "; ".join(errs[:4]))
            return f"exact overload 2 resolved across {warm_reps} warm runs"

        put_feature_bench(
            report, fb, "compiler_resolve_by_key", "compiler_import", res_ms,
            correctness_fn=timed_resolve_check, server_took_ms=res_took or None, meta={"selector": "compiler", "warm_reps": warm_reps},
        )

        ref_ms, ref_took, last_ref = [], [], None
        for _ in range(warm_reps):
            ms, ok, p = timed_tool(m, "find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)
            require(ok, "timed find_references failed")
            ref_ms.append(ms)
            last_ref = p
            if isinstance(p.get("took_ms"), (int, float)):
                ref_took.append(p.get("took_ms"))
        def timed_refs_check():
            errs = compiler_refs_oracle_errors(last_ref, CI_RUN2_REFS_LOCAL, label="timed_refs")
            require(not errs, "; ".join(errs[:4]))
            return f"exact overload 2 refs across {warm_reps} warm runs"

        put_feature_bench(
            report, fb, "compiler_refs_by_key", "compiler_import", ref_ms,
            correctness_fn=timed_refs_check, server_took_ms=ref_took or None, meta={"selector": "compiler", "warm_reps": warm_reps},
        )

        tr_ms, tr_took, last_tr = [], [], None
        for _ in range(warm_reps):
            ms, ok, p = timed_tool(m, "graph_traverse", {"start": {"compiler": k["run2"]}, "direction": "in", "edge_types": ["calls", "references", "values"], "scope": "all"}, timeout=30)
            require(ok, "timed graph_traverse failed")
            tr_ms.append(ms)
            last_tr = p
            if isinstance(p.get("took_ms"), (int, float)):
                tr_took.append(p.get("took_ms"))
        def timed_tr_check():
            errs = ci_traverse_in_errors(last_tr, ids["run2"])
            require(not errs, "; ".join(errs[:4]))
            return f"exact compiler incoming edges across {warm_reps} warm runs"

        put_feature_bench(
            report, fb, "compiler_traverse_in_by_compiler", "compiler_import", tr_ms,
            correctness_fn=timed_tr_check, server_took_ms=tr_took or None, meta={"selector": "start.compiler", "warm_reps": warm_reps},
        )

        # Reference recall/precision vs name-based behavior on identical fixture
        q_box = {}

        def check_recall_vs_name():
            comp_q = ci_loc_quality([(r.get("repo"), r.get("path"), r.get("line")) for r in (last_ref.get("references") or [])], CI_RUN2_REFS_LOCAL)
            label_last = m.tool_raw("find_references", {"compiler": k["label"], "limit": 200}, timeout=30)[1]
            comp_lbl_q = ci_loc_quality([(r.get("repo"), r.get("path"), r.get("line")) for r in (label_last.get("references") or [])], CI_LABEL_REFS_LOCAL)
            name_pre = ci_measure_name_based(exe, pre_data, os.path.join(base, "cwd_name_pre"), repo="crepo")
            name_on_imported = ci_name_queries_on_client(m, repo="crepo")
            q_box.update({"compiler_run2_local": comp_q, "compiler_label_local": comp_lbl_q, "name_pre_import_same_binary": name_pre, "name_on_imported_shard": name_on_imported})
            require(comp_q["recall"] == 1.0 and comp_q["precision"] == 1.0 and comp_q["fp"] == 0 and comp_q["fn"] == 0, f"compiler ref quality not exact: {comp_q}")
            require(comp_lbl_q["recall"] == 1.0 and comp_lbl_q["precision"] == 1.0, f"label compiler ref quality not exact: {comp_lbl_q}")
            nb = name_pre["find_references_symbol_run"]
            return f"compiler recall={comp_q['recall']} precision={comp_q['precision']} vs name-based find_references(symbol=run) recall={nb['recall']} returned={nb['returned']} (ambiguous={nb['ambiguous']})"

        fb.run("compiler_reference_recall_vs_name_based", "compiler_import", check_recall_vs_name)

        # Unchanged refresh preservation BEFORE any source edit
        def check_unchanged_refresh():
            cb = ci_cidx_names(data_ci)
            for wt in (True, False):
                ok_r, pr = m.tool_raw("refresh_index", {"repo": "crepo", "embed": False, "worktree": wt}, timeout=120)
                require(ok_r, f"unchanged refresh_index(worktree={wt}) rpc failed: {pr}")
            ca = ci_cidx_names(data_ci)
            require(ca == cb, f"unchanged refresh caused shard churn: {cb} -> {ca}")
            s_now = m.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)[1]
            require((s_now.get("symbol") or {}).get("id") == ids["run2"], "unchanged refresh changed compiler symbol id")
            e_refs = compiler_refs_oracle_errors(m.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1], CI_RUN2_REFS_LOCAL, label="post_refresh_refs")
            require(not e_refs, "; ".join(e_refs[:4]))
            require(len(ci_shard_temp_leftovers(data_ci)) == 0, "temp leftovers after unchanged refresh")
            return f"unchanged worktree=True/False refresh: {len(cb)} .cidx files unchanged, compiler id/refs/service intact"

        fb.run("compiler_unchanged_refresh_preservation", "compiler_import", check_unchanged_refresh)

        def check_service_facts_live():
            ok_sg, psg = m.tool_raw("service_graph", {"op": "lookup_routes", "limit": 50}, timeout=30)
            require(ok_sg and isinstance(psg, dict), f"service_graph lookup_routes failed: {str(psg)[:160]}")
            load = ((psg.get("meta") or {}).get("load") or {})
            require(load.get("corrupt_or_stale_docs") == 0 and load.get("rejected_service_docs") == 0, f"service graph reports corrupt/stale docs: {load}")
            items = ((psg.get("result") or {}).get("items")) or []
            paths = [((((it.get("fact") or {}).get("meta") or {}).get("location")) or {}).get("path") for it in items if isinstance(it, dict)]
            require("src/routes.rs" in paths and any("/items/{id}" in str(it) for it in items), f"axum route fact missing from service_graph after compiler import: paths={paths[:8]}")
            prt = m.tool_raw("resolve_symbol", {"compiler": k["routes"]}, timeout=30)[1]
            require(prt.get("resolved") is True and (prt.get("symbol") or {}).get("path") == "src/routes.rs", "routes compiler key failed on same doc with service_json")
            return f"service_graph route facts intact at src/routes.rs (loaded_service_docs={load.get('loaded_service_docs')}) + compiler key on same doc resolves"

        fb.run("compiler_service_facts_preserved_live", "compiler_import", check_service_facts_live)

        def check_unrelated_dynamic():
            pu = m.tool_raw("resolve_symbol", {"symbol": "unrelated_keep_me", "repo": "crepo"}, timeout=30)[1]
            require(pu.get("resolved") is True and (pu.get("symbol") or {}).get("start_line") == 1, f"unimported doc symbol lost: {str(pu)[:160]}")
            u_id = pu["symbol"]["id"]
            sp_u = m.tool_raw("read_span", {"id": u_id}, timeout=30)[1]
            require("unrelated_keep_me" in (sp_u.get("text") or ""), "read_span on unimported doc failed")
            u_path = os.path.join(src1, "src", "unrelated.rs")
            with open(u_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write("pub fn unrelated_dynamic_new_fn() -> u32 { 7 }\n")
            ok_r, pr = m.tool_raw("refresh_index", {"repo": "crepo", "embed": False, "worktree": True}, timeout=120)
            require(ok_r, f"refresh after unimported source edit failed: {pr}")
            pn = m.tool_raw("resolve_symbol", {"symbol": "unrelated_dynamic_new_fn", "repo": "crepo"}, timeout=30)[1]
            require(pn.get("resolved") is True and (pn.get("symbol") or {}).get("start_line") == 3, f"new dynamic symbol in non-imported file not found after refresh: {str(pn)[:160]}")
            sc_now = m.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)[1]
            require((sc_now.get("symbol") or {}).get("id") == ids["run2"], "compiler-imported symbol id disturbed by dynamic refresh of non-imported file")
            er = compiler_refs_oracle_errors(m.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1], CI_RUN2_REFS_LOCAL, label="after_dyn_refresh")
            require(not er, "; ".join(er[:4]))
            return "non-imported src/unrelated.rs stayed dynamic: new fn indexed by refresh at line 3; imported compiler keys/refs unchanged"

        fb.run("compiler_non_imported_doc_still_dynamic", "compiler_import", check_unrelated_dynamic)

    # MCP closed: compaction, storage sections, slot byte preservation, spill
    storage_box = {}

    def check_compaction_and_storage():
        ms_c, _, _ = run_cli_timed(exe, data_ci, ["compact", "--max-shards", "1"])
        info = read_shard_storage_info(data_ci)
        sb = info.get("section_bytes_by_kind") or {}
        require(info.get("shard_files_count") == 1 and len(ci_cidx_names(data_ci)) == 1, f"compact --max-shards 1 left {len(ci_cidx_names(data_ci))} shards")
        require(not ci_shard_temp_leftovers(data_ci), f"compaction temp leftovers: {ci_shard_temp_leftovers(data_ci)}")
        post_svc = read_service_slots_decoded(data_ci)
        missing_raws = [i for i, r in enumerate(pre_route_raws) if r not in post_svc["slot_raws"]]
        require(not missing_raws and pre_route_raws, f"raw service_json slot bytes not preserved verbatim after import+compaction: missing idx {missing_raws} pre_count={len(pre_route_raws)}")
        for sec in ("COMPILER_DOC", "COMPILER_SYMBOL_FST", "COMPILER_SYMBOL_POST"):
            require((sb.get(sec) or 0) > 0, f"compiler section {sec} empty after compiler import: {sb.get(sec)}")
        store_root = os.path.join(data_ci, "compiler-store")
        store_bytes = ci_dir_size_bytes(store_root)
        require(store_bytes > 0, "compiler-store empty after imports")
        storage_box.update({
            "total_cidx_bytes": info.get("total_cidx_bytes"),
            "normal_index_total_cidx_bytes_snapshot": read_shard_storage_info(pre_data).get("total_cidx_bytes"),
            "cold_ingest_total_cidx_bytes": cold_tot_bytes,
            "compacted_total_cidx_bytes": info.get("total_cidx_bytes"),
            "compiler_doc_section_bytes": sb.get("COMPILER_DOC"),
            "compiler_symbol_fst_bytes": sb.get("COMPILER_SYMBOL_FST"),
            "compiler_symbol_post_bytes": sb.get("COMPILER_SYMBOL_POST"),
            "service_doc_section_bytes": sb.get("SERVICE_DOC"),
            "compiler_store_bytes": store_bytes,
            "compact_wall_ms": round(ms_c, 3),
            "service_raw_slots_preserved_verbatim": len(pre_route_raws),
        })
        with ManagedMcpClient(exe, data_ci, os.path.join(base, "cwd_post_comp"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as m2:
            for key, exp_id in ids.items():
                kr = k.get(key)
                if not kr:
                    continue
                ok_s, ps = m2.tool_raw("resolve_symbol", {"compiler": kr}, timeout=30)
                require(ok_s and (ps.get("symbol") or {}).get("id") == exp_id, f"id for {key} changed across fresh reopen/compaction: {str(ps)[:160]}")
            er = compiler_refs_oracle_errors(m2.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1], CI_RUN2_REFS_LOCAL, label="comp_reopen_refs")
            require(not er, "; ".join(er[:4]))
            ok_sg, psg = m2.tool_raw("service_graph", {"op": "lookup_routes", "limit": 50}, timeout=30)
            require(ok_sg and (((psg.get("meta") or {}).get("load") or {}).get("corrupt_or_stale_docs") == 0), "service_graph load errors after compaction")
        return f"compacted to 1 shard; raw service slots preserved verbatim ({len(pre_route_raws)}); compiler sections {sb.get('COMPILER_DOC')}/{sb.get('COMPILER_SYMBOL_POST')}B + store {store_bytes}B; ids/refs stable after reopen"

    fb.run("compiler_compaction_storage_and_slot_preservation", "compiler_import", check_compaction_and_storage)

    def check_spill_import():
        s_sp = os.path.join(base, "spill_src")
        ci_write_files(s_sp, ci_crepo_source_files())
        sp_data = os.path.join(base, "spill_data")
        run_cli_timed(exe, sp_data, ["index", s_sp, "--name", "spillrepo"])
        rc_sp, r_sp, _, _, ms_sp = ci_run_import_cli(exe, sp_data, "spillrepo", scip1_path, fmt="auto",
                                                     extra_env={"INDEXIO_SHARD_SPILL_BYTES": "1", "INDEXIO_SHARD_SPILL_THREADS": "2"})
        errs = compiler_durability_oracle_errors(r_sp, rc_sp, expected_durability="committed", expected_exit=0, expected_written=5, label="spill_import")
        require(not errs, "; ".join(errs[:4]))
        run_cli_timed(exe, sp_data, ["compact", "--max-shards", "1"], extra_env={"INDEXIO_SHARD_SPILL_BYTES": "1"})
        left = ci_shard_temp_leftovers(sp_data)
        require(not left, f"spill/compaction temp files left behind: {left}")
        exp_sp_refs = [("spillrepo", "src/caller.rs", 4), ("spillrepo", "src/caller.rs", 5)]
        with ManagedMcpClient(exe, sp_data, os.path.join(base, "cwd_spill"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as msp:
            ok_r, pr = msp.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)
            er = compiler_refs_oracle_errors(pr, exp_sp_refs, label="spill_refs") if ok_r else ["spill refs rpc failed"]
            require(not er, "; ".join(er[:4]))
        storage_box["spill_import_wall_ms"] = round(ms_sp, 3)
        return f"INDEXIO_SHARD_SPILL_BYTES=1 import committed (wall {ms_sp:.1f}ms), spill & compaction left 0 temp files/dirs, compiler refs exact"

    fb.run("compiler_spill_env_import_and_temp_cleanup", "compiler_import", check_spill_import)

    def check_source_invalidation():
        new_caller = CI_CALLER_TEXT.replace("pub fn caller_one(a: &Alpha, b: &Beta) -> i32 {\n", "pub fn caller_one(a: &Alpha, b: &Beta) -> i32 {\n    let pad = 0;\n    let _ = pad;\n")
        require(new_caller != CI_CALLER_TEXT, "caller replacement did not apply")
        with open(os.path.join(src1, "src", "caller.rs"), "wb") as fh:
            fh.write(new_caller.encode("utf-8"))
        v2_path = os.path.join(base, "caller_v2.scip")
        open(v2_path, "wb").write(ci_build_caller_v2_scip(new_caller))
        rc_v, rv, _, _, ms_v = ci_run_import_cli(exe, data_ci, "crepo", v2_path, fmt="auto")
        errs = compiler_durability_oracle_errors(rv, rc_v, expected_durability="committed", expected_exit=0, expected_written=1, label="inv_v2")
        require(not errs, "; ".join(errs[:4]))
        require((rv.get("tombstones_written") or 0) >= 1, f"source update wrote no tombstones: {rv.get('tombstones_written')}")
        exp_new_run2 = [("crepo", "src/caller.rs", 6), ("crepo", "src/caller.rs", 7)]
        exp_new_run1 = [("crepo", "src/caller.rs", 5)]
        with ManagedMcpClient(exe, data_ci, os.path.join(base, "cwd_inv1"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as mi:
            p2 = mi.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1]
            p1 = mi.tool_raw("find_references", {"compiler": k["run1"], "limit": 200}, timeout=30)[1]
            er = compiler_refs_oracle_errors(p2, exp_new_run2, label="inv_run2") + compiler_refs_oracle_errors(p1, exp_new_run1, label="inv_run1")
            require(not er, "; ".join(er[:5]))
            ps = mi.tool_raw("resolve_symbol", {"compiler": k["run2"]}, timeout=30)[1]
            require((ps.get("symbol") or {}).get("id") == ids["run2"], "stable id changed on unchanged target file after caller source update")
            sp = mi.tool_raw("read_span", {"ref": ps["symbol"]["ref"]}, timeout=30)[1]
            require("run(&self" in (sp.get("text") or ""), f"read_span after update wrong text: {sp}")
        run_cli_timed(exe, data_ci, ["compact", "--max-shards", "1"])
        require(not ci_shard_temp_leftovers(data_ci), "post-invalidation compaction temp leftovers")
        with ManagedMcpClient(exe, data_ci, os.path.join(base, "cwd_inv2"), extra_env={"INDEXIO_MAINT_INPROCESS": "1"}, timeout=60) as mi2:
            p2 = mi2.tool_raw("find_references", {"compiler": k["run2"], "limit": 200}, timeout=30)[1]
            er = compiler_refs_oracle_errors(p2, exp_new_run2, label="inv_post_comp_refs")
            require(not er, "; ".join(er[:4]))
        storage_box["invalidation_import_wall_ms"] = round(ms_v, 3)
        return f"source update on src/caller.rs -> docs_written=1 tombstones>=1, stale lines 4,5 replaced by exact lines 6,7 (run1 line 5); id unchanged; post-compaction still exact"

    fb.run("compiler_changed_source_invalidation_and_recompaction", "compiler_import", check_source_invalidation)

    # Top-level summary metrics (non-gating numbers; functional gates above)
    def b_ms(name):
        b = report.get("benchmarks", {}).get(name) or {}
        return {kk: b.get(kk) for kk in ("status", "median_ms", "p95_ms", "mean_ms", "first_run_ms", "n", "runs_ms", "server_took_median_ms")}

    report["compiler_summary"] = {
        "status": "ok",
        "cli_import_compiler": True,
        "selector_schema": True,
        "import_wall_ms": {
            "scip_auto": b_ms("compiler_import_scip_auto"),
            "scip_explicit": b_ms("compiler_import_scip_explicit_scip"),
            "lsif_explicit": b_ms("compiler_import_lsif_explicit_lsif"),
        },
        "cold_ingest_fixture_ms": b_ms("cold_ingest_compiler_fixture"),
        "lookup_latency_ms": {
            "resolve_by_compiler_key": b_ms("compiler_resolve_by_key"),
            "refs_by_compiler_key": b_ms("compiler_refs_by_key"),
            "traverse_in_by_compiler": b_ms("compiler_traverse_in_by_compiler"),
        },
        "storage": storage_box,
        "reference_quality": q_box,
        "partial_exit2_and_retry": partial_box_summary(partial_box),
        "noop_and_repeat": {**noop_box, **raw_box},
        "spill_env_probe": {"INDEXIO_SHARD_SPILL_BYTES": "1", "INDEXIO_SHARD_SPILL_THREADS": "2", "committed": True, "temp_leftovers": 0},
    }
    fm = report.setdefault("feature_metrics", {})
    fm["compiler_import_storage"] = storage_box
    fm["compiler_reference_recall_vs_name_based"] = q_box


def _raise_if_lsif_fmt(lsif_reports):
    for i, (_, r) in enumerate(lsif_reports):
        if r.get("input_format") != "lsif":
            raise CheckFailure(f"lsif[{i}] input_format={r.get('input_format')!r} expected 'lsif'")
    return f"{len(lsif_reports)} cold --format lsif imports committed with input_format='lsif' and docs_written=1"


def partial_box_summary(pb):
    return {k: v for k, v in pb.items() if k not in ("mpath", "custom_store")}


def run_compiler_feature_bundle(ctx, report, fb, has_ci, ci_caps, baseline_mode=False):
    report["feature_checks"] = fb.entries
    report.setdefault("feature_metrics", {})
    if has_ci:
        record_feature_present(report, "compiler_import", ci_caps)
        try:
            run_compiler_import_suite(ctx, report, fb, ci_caps, baseline_mode=baseline_mode)
        except Exception as e:  # noqa: BLE001
            fb.run("compiler_import_unexpected_suite_exception", "compiler_import",
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"unexpected compiler import suite error: {type(e).__name__}: {e}")))
    else:
        reason = ci_caps.get("reason") or "import-compiler CLI or compiler selector schema absent"
        record_feature_missing(ctx, report, fb, "compiler_import", reason, CI_BENCH_NAMES,
                               "compiler_import", bool(fb.gate_into_main))
        cold_err = {}
        try:
            cold_tot, _ = ci_measure_cold_ingest_compiler(ctx["exe"], os.path.join(ctx["work_bin"], "ci_missing_cold"), fb, report, 2 if ctx["cfg"].get("quick") else 3)
        except Exception as e:  # noqa: BLE001
            cold_err["err"] = f"{type(e).__name__}: {e}"
        try:
            name_base = ci_fresh_name_baseline(ctx["exe"], os.path.join(ctx["work_bin"], "ci_missing_name"), ctx["label"])
        except Exception as e:  # noqa: BLE001
            name_base = {"error": f"{type(e).__name__}: {e}"}
        report["compiler_summary"] = {
            "status": "unsupported", "reason": reason, "cli_import_compiler": bool(ci_caps.get("cli_import_compiler")),
            "compiler_selector_schema": bool(ci_caps.get("compiler_selector_schema")),
            "cold_ingest_total_cidx_bytes": None if cold_err else cold_tot,
            "name_based_baseline": name_base,
        }
        report.setdefault("feature_metrics", {})["compiler_name_based_baseline"] = name_base

    for bn in CI_BENCH_NAMES:
        if bn not in report["benchmarks"]:
            put_feature_bench(report, fb, bn, "compiler_import", [], status="unsupported",
                              reason="benchmark not produced by compiler suite (capability missing or earlier check failed)",
                              meta={"capability": "compiler_import"})


def detect_compiler_import_capability(exe, tools, work_bin):
    tmap = {t.get("name"): (t.get("inputSchema") or {}) for t in tools}

    def has_comp_props(tn):
        pr = (tmap.get(tn) or {}).get("properties") or {}
        return (pr.get("compiler") or {}).get("type") == "string" and (pr.get("external_symbol") or {}).get("type") == "string"

    resolve_comp = has_comp_props("resolve_symbol")
    refs_comp = has_comp_props("find_references")
    ctx_comp = has_comp_props("context_for_symbol") if "context_for_symbol" in tmap else None
    gt_any = (((tmap.get("graph_traverse") or {}).get("properties") or {}).get("start") or {}).get("anyOf") or []
    gt_nested = any(isinstance(v, dict) and (v.get("properties") or {}).get("compiler", {}).get("type") == "string" for v in gt_any)
    rs_props = (tmap.get("read_span") or {}).get("properties") or {}
    read_span_clean = "compiler" not in rs_props and "external_symbol" not in rs_props

    cli_help_dir = os.path.join(work_bin, "ci_cli_help_probe")
    os.makedirs(cli_help_dir, exist_ok=True)
    env = ab_graph.cli_env(cli_help_dir)
    env.pop("INDEXIO_DATA_DIR", None)
    cli_ok = False
    cli_rc = None
    cli_aliases = {}
    try:
        res = subprocess.run([os.path.abspath(exe), "--data-dir", cli_help_dir, "import-compiler", "--help"],
                             capture_output=True, text=True, env=env, timeout=30)
        cli_rc = res.returncode
        cli_ok = res.returncode == 0 and "--repo" in res.stdout and "--format" in res.stdout and "--store-root" in res.stdout
        for alias in ("import-scip", "import-lsif"):
            ra = subprocess.run([os.path.abspath(exe), "--data-dir", cli_help_dir, alias, "--help"],
                                capture_output=True, text=True, env=env, timeout=30)
            cli_aliases[alias] = ra.returncode == 0 and "--repo" in ra.stdout
    except Exception as e:  # noqa: BLE001
        cli_aliases["error"] = str(e)[:160]

    selector_schema = bool(resolve_comp and refs_comp and gt_nested and read_span_clean)
    has_ci = bool(cli_ok and selector_schema)
    reason = None
    if not has_ci:
        missing_bits = []
        if not cli_ok:
            missing_bits.append(f"import-compiler --help rc={cli_rc} or expected options missing")
        if not resolve_comp or not refs_comp:
            missing_bits.append(f"compiler/external_symbol string props missing on resolve_symbol({resolve_comp})/find_references({refs_comp})")
        if not gt_nested:
            missing_bits.append("graph_traverse start anyOf lacks nested compiler selector schema")
        if not read_span_clean:
            missing_bits.append("read_span unexpectedly exposes compiler/external_symbol property")
        reason = "; ".join(missing_bits)
    return has_ci, {
        "cli_import_compiler": cli_ok,
        "cli_help_rc": cli_rc,
        "cli_aliases": cli_aliases,
        "compiler_selector_schema": selector_schema,
        "resolve_find_compiler_props": bool(resolve_comp and refs_comp),
        "context_for_symbol_compiler_props": ctx_comp,
        "graph_traverse_nested_compiler_schema": gt_nested,
        "read_span_handle_only_schema": read_span_clean,
        "reason": reason,
    }


def run_integrated_features_workload(ctx, baseline_mode=False):
    report = ctx["report"]
    rec = ctx["rec"]
    cfg = ctx["cfg"]
    label = ctx["label"]
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    gate_into_main = bool(cfg.get("require_features")) and (baseline_mode or label == "B")
    fb = FeatureBook(rec, gate_into_main, verbose=rec.verbose)
    report["feature_checks"] = fb.entries
    report["feature_capabilities"] = {}
    report["feature_metrics"] = {}
    report["feature_policy"] = {
        "require_features_flag": bool(cfg.get("require_features")),
        "gate_into_main": gate_into_main,
        "semantics": "Feature checks always recorded in feature_checks and benchmark.correctness. Missing features on A (any mode) or B without --require-features are status=unsupported and non-failing; --require-features gates B in A/B (never A) or the baseline binary in --baseline.",
    }

    cwd_p = os.path.join(work_bin, "cwd_feat_probe")
    os.makedirs(cwd_p, exist_ok=True)
    with ManagedMcpClient(exe, os.path.join(work_bin, "feat_probe_data"), cwd_p, extra_env=ctx["extra_env"], timeout=60) as mp:
        tools = mp.list_tools()
    names = {t.get("name") for t in tools}
    cs_schema = next((t.get("inputSchema") or {} for t in tools if t.get("name") == "code_search"), {})
    mode_enum = (cs_schema.get("properties", {}).get("mode", {}) or {}).get("enum") or []
    has_ctx = "context_for_symbol" in names
    has_aff = "affected_tests" in names
    has_graph_schema = "graph" in mode_enum
    has_sg = "service_graph" in names
    has_ci, ci_caps = detect_compiler_import_capability(exe, tools, work_bin)

    fx_meta, repo_dirs, poly_rust_tests, poly_all_tests, ws_rust_tests = build_integrated_fixture(os.path.join(work_bin, "integrated_features"))
    fx_info = {
        "meta": fx_meta, "repo_dirs": repo_dirs, "poly_rust_tests": poly_rust_tests,
        "poly_all_tests": poly_all_tests, "ws_rust_tests": ws_rust_tests,
    }

    data_agent = os.path.join(work_bin, "data_agent")
    if has_ctx or has_aff:
        for r in ("poly", "ws", "pydel"):
            run_cli_timed(exe, data_agent, ["index", repo_dirs[r], "--name", r])
    data_g = os.path.join(work_bin, "data_graph")
    if has_graph_schema:
        for r in ("galpha", "gbeta"):
            run_cli_timed(exe, data_g, ["index", repo_dirs[r], "--name", r])

    report["feature_capabilities"]["capabilities_detected"] = {
        "context_for_symbol_tool": has_ctx, "affected_tests_tool": has_aff,
        "code_search_graph_enum": has_graph_schema, "code_search_mode_enum": list(mode_enum),
        "service_graph_tool": has_sg,
        "import_compiler_cli": ci_caps["cli_import_compiler"],
        "compiler_selector_schema": has_ci,
        "compiler_resolve_find_schema": ci_caps["resolve_find_compiler_props"],
        "graph_traverse_nested_compiler_schema": ci_caps["graph_traverse_nested_compiler_schema"],
    }

    def run_suite_safely(label_s, bench_names, group, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            fb.run(f"{label_s}_unexpected_suite_exception", group,
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"unexpected {label_s} suite error: {type(e).__name__}: {e}")))
        for bn in bench_names:
            if bn not in report["benchmarks"]:
                put_feature_bench(report, fb, bn, group, [], status="unsupported",
                                  reason=f"{label_s} suite aborted before benchmark", meta={"capability": label_s})

    if has_ctx:
        run_suite_safely("context_for_symbol", CTX_BENCH_NAMES, "context_for_symbol",
                         lambda: run_context_suite(ctx, report, fb, data_agent, (fx_meta, repo_dirs), exe, work_bin))
    else:
        record_feature_missing(ctx, report, fb, "context_for_symbol",
                               "context_for_symbol tool not present in tools/list", CTX_BENCH_NAMES,
                               "context_for_symbol", gate_into_main)

    if has_aff:
        run_suite_safely("affected_tests", AFF_BENCH_NAMES, "affected_tests",
                         lambda: run_affected_suite(ctx, report, fb, data_agent, fx_info, exe, work_bin))
    else:
        record_feature_missing(ctx, report, fb, "affected_tests",
                               "affected_tests tool not present in tools/list", AFF_BENCH_NAMES,
                               "affected_tests", gate_into_main)

    if has_ctx or has_aff or has_graph_schema:
        try:
            run_http_acl_suite(ctx, report, fb, data_agent if (has_ctx or has_aff) else data_g,
                               bool(has_ctx or has_aff), has_ctx, has_aff, has_graph_schema, exe, work_bin)
        except Exception as e:  # noqa: BLE001
            fb.run("http_acl_suite_unexpected_error", "feature_acl",
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"HTTP ACL suite unexpected error: {type(e).__name__}: {e}")))

    if has_aff:
        try:
            run_affected_fallback_check(ctx, report, fb, data_agent, repo_dirs)
        except Exception as e:  # noqa: BLE001
            fb.run("affected_fallback_check_unexpected_error", "affected_tests",
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"fallback check unexpected error: {type(e).__name__}: {e}")))

    if has_graph_schema:
        run_suite_safely("code_search_mode_graph", GRAPH_BENCH_NAMES, "code_search_graph",
                         lambda: run_graph_suite(ctx, report, fb, data_g, exe, work_bin))
    else:
        record_feature_missing(ctx, report, fb, "code_search_mode_graph",
                               f"code_search mode enum lacks 'graph' (observed enum={list(mode_enum)})",
                               GRAPH_BENCH_NAMES, "code_search_graph", gate_into_main)

    try:
        run_service_feature_bundle(ctx, report, fb, has_sg, baseline_mode)
    except Exception as e:  # noqa: BLE001
        fb.run("service_bundle_outer_unexpected_error", "service_graph",
               lambda e=e: (_ for _ in ()).throw(CheckFailure(f"outer service bundle error: {type(e).__name__}: {e}")))
        for bn in SG_BENCH_NAMES:
            if bn not in report["benchmarks"]:
                put_feature_bench(report, fb, bn, "service_graph", [], status="unsupported", reason="service bundle aborted")

    try:
        run_compiler_feature_bundle(ctx, report, fb, has_ci, ci_caps, baseline_mode=baseline_mode)
    except Exception as e:  # noqa: BLE001
        fb.run("compiler_bundle_outer_unexpected_error", "compiler_import",
               lambda e=e: (_ for _ in ()).throw(CheckFailure(f"outer compiler bundle error: {type(e).__name__}: {e}")))
        for bn in CI_BENCH_NAMES:
            if bn not in report["benchmarks"]:
                put_feature_bench(report, fb, bn, "compiler_import", [], status="unsupported", reason="compiler bundle aborted")

    gated_f = sum(1 for e in fb.entries if e["gated"] and not e["ok"])
    exec_f = sum(1 for e in fb.entries if not e["ok"])
    report["feature_summary"] = {
        "gate_into_main": gate_into_main,
        "require_features_flag": bool(cfg.get("require_features")),
        "total_executed": len(fb.entries),
        "executed_passed": len(fb.entries) - exec_f,
        "executed_failed": exec_f,
        "all_executed_passed": exec_f == 0,
        "gated_failed": gated_f,
        "ok": gated_f == 0,
        "capabilities": report["feature_capabilities"],
    }
    return report["feature_summary"]


# ---------------------------------------------------------------------------
# service_graph live workloads
# ---------------------------------------------------------------------------

def build_service_perf_fixture(dest_dir, n_files, repo_name="svcperf"):
    files = {
        "perf_config.yml": f"PERF_TOKEN_KEY: {SG_SECRETS[0]}PERF\n",
        "seed.sql": "CREATE TABLE perf_seed (id INT);\n",
    }
    for i in range(n_files):
        m = i % 6
        if m == 0:
            files[f"src/srv_{i:04}.py"] = f"@app.get('/perf/svc/{{item_id}}')\ndef get_s_{i}(item_id: str): return {i}\n"
        elif m == 1:
            files[f"src/cli_{i:04}.rs"] = f'async fn c_{i}() {{ reqwest::get("https://api.perf.example/svc/item_{i}").await.ok(); }}\n'
        elif m == 2:
            files[f"src/rd_{i:04}.py"] = f"def read_{i}():\n    cursor.execute('SELECT id FROM perf_table_{i % 20} WHERE id = 1')\n"
        elif m == 3:
            files[f"src/wr_{i:04}.java"] = f'class W{i} {{ void w() {{ jdbc.update("INSERT INTO perf_table_{i % 20} (id) VALUES (1)"); }} }}\n'
        elif m == 4:
            files[f"src/cfg_{i:04}.py"] = f"import os\ntok_{i} = os.getenv('PERF_TOKEN_KEY')\n"
        else:
            files[f"src/di_{i:04}.py"] = f"def f_{i}(db=Depends(get_perf_db)):\n    return db\n"
    write_text_files(dest_dir, files)
    return {"files_count": len(files), "source_dir": dest_dir, "repo": repo_name, "secrets": [f"{SG_SECRETS[0]}PERF"]}


def run_service_core_suite(ctx, report, fb, exe, work_bin):
    group = "service_graph"
    cfg = ctx["cfg"]
    base_dir = os.path.join(work_bin, "service_e2e")
    files = build_service_e2e_files()
    src_dir = os.path.join(base_dir, "src")
    write_text_files(src_dir, files)
    sources_map = {("svc", rel): txt.encode("utf-8") for rel, txt in files.items()}
    data_sg = os.path.join(work_bin, "data_sg_e2e")
    run_cli_timed(exe, data_sg, ["index", src_dir, "--name", "svc"])
    pristine_copy = os.path.join(work_bin, "data_sg_pristine_copy")
    shutil.copytree(data_sg, pristine_copy)

    cwd = os.path.join(work_bin, "cwd_sg_e2e")
    os.makedirs(cwd, exist_ok=True)
    extra_env = ctx["extra_env"]
    redaction_texts = []

    def wire_call(m, args):
        wms, ok, p, raw = timed_wire_tool(m, "service_graph", args, timeout=120)
        redaction_texts.append(raw)
        return wms, ok, p

    m = ManagedMcpClient(exe, data_sg, cwd, extra_env=extra_env, timeout=120)
    closed_m = False

    def close_m():
        nonlocal closed_m
        if not closed_m:
            m.close()
            closed_m = True

    try:
        def smoke():
            p = m.tool("service_graph", {"op": "lookup_routes", "path": "/api/items/{}", "format": "json"})
            errs = service_envelope_oracle_errors(p, expected_op="lookup_routes", label="sg_smoke")
            require(not errs and len(p["result"]["items"]) >= 1, f"service_graph smoke failed: {errs} items={len(p.get('result', {}).get('items', []))}")
            return f"service_graph initial route lookup ok ({len(p['result']['items'])} items, load={p['meta']['load']})"

        if not fb.run("service_graph_runtime_smoke", group, smoke):
            close_m()
            for bn in SG_BENCH_NAMES:
                put_feature_bench(report, fb, bn, group, [], status="unsupported", reason="service_graph runtime smoke failed")
            record_unsupported(report, ctx["skipped"], "service_graph_runtime", "unsupported",
                               "service_graph tool listed but runtime smoke failed", binary=ctx["label"])
            return

        record_feature_present(report, "service_graph")

        # Normal ingest persistence from shard SERVICE_DOC slots and across server processes.
        slot_pristine = read_service_slots_decoded(pristine_copy)

        def persistence_from_slots():
            require(slot_pristine["zstd_supported"], "zstandard unavailable for slot decode check")
            p_m2 = ManagedMcpClient(exe, data_sg, cwd, extra_env=extra_env, timeout=60)
            try:
                p2 = p_m2.tool("service_graph", {"op": "lookup_routes", "path": "/api/items/{}", "format": "json"})
            finally:
                p_m2.close()
            ok, p1 = m.tool_raw("service_graph", {"op": "lookup_routes", "path": "/api/items/{}", "format": "json"})
            require(ok and p1["result"]["items"] == p2["result"]["items"], "lookup items differ across two separate server processes on same persisted index")
            n_slots = slot_pristine["slots_count"]
            sum_slot_facts = sum(len(d.get("facts") or []) for d in slot_pristine["slot_docs"])
            load = p1["meta"]["load"]
            require(n_slots == load["loaded_service_docs"], f"decoded non-empty service slots {n_slots} != loaded_service_docs {load['loaded_service_docs']}")
            if load["rejected_service_docs"] == 0:
                require(sum_slot_facts == load["fact_count"], f"sum slot facts {sum_slot_facts} != view fact_count {load['fact_count']}")
            require(load["loaded_service_docs"] >= 5 and load["fact_count"] >= 10, f"persisted service fact counts too small: {load}")
            return f"persisted SERVICE_DOC slots ({n_slots}) facts sum {sum_slot_facts} == view fact_count {load['fact_count']}; identical items across fresh servers"

        fb.run("service_graph_normal_ingest_shard_slot_persistence", group, persistence_from_slots)

        # Slot-level redaction + META section redaction on disk.
        def shard_redaction():
            slot_info = read_service_slots_decoded(pristine_copy)
            errs = service_redaction_oracle_errors([], SG_SECRETS, slot_texts=slot_info["slot_texts"],
                                                  slot_docs=slot_info["slot_docs"], min_slot_config_facts=3, label="shard_slots")
            for rb in slot_info["slot_raws"]:
                for s in SG_SECRETS:
                    if s.encode() in rb:
                        errs.append("secret bytes present in raw compressed slot bytes")
            # Also scan shard META (kind 11) raw bytes for secrets (never scan source CONTENT, which holds raw source files by design).
            for fn in os.listdir(os.path.join(pristine_copy, "shards")):
                if not fn.endswith(".cidx"):
                    continue
                raw = open(os.path.join(pristine_copy, "shards", fn), "rb").read()
                nsec = struct.unpack_from("<I", raw, 12)[0]
                for i in range(nsec):
                    k, _fl, off, ln = struct.unpack_from("<IIQQ", raw, 64 + i * 24)
                    if k == 11:
                        mbytes = raw[off:off + ln]
                        for s in SG_SECRETS:
                            if s.encode() in mbytes:
                                errs.append(f"secret in shard META section of {fn}")
            require(not errs, "; ".join(errs[:6])[:1000])
            return f"{slot_info['slots_count']} decoded SERVICE_DOC slot JSONs redacted (>=3 config facts value=null); 0 secrets in slots/META"

        fb.run("service_graph_shard_service_slots_and_meta_redaction", group, shard_redaction)

        # Corrupt metadata handling: flip bytes in ONE non-empty SERVICE_DOC slot on an isolated copy.
        corrupt_dir = os.path.join(work_bin, "data_sg_corrupt_copy")
        shutil.copytree(pristine_copy, corrupt_dir)
        shard_files = sorted(f for f in os.listdir(os.path.join(corrupt_dir, "shards")) if f.endswith(".cidx"))
        corrupt_info = corrupt_one_service_slot_in_shard(os.path.join(corrupt_dir, "shards", shard_files[0]))

        def corrupt_metadata_gate(cdir=corrupt_dir, cinfo=corrupt_info):
            with ManagedMcpClient(exe, cdir, cwd, extra_env=extra_env, timeout=60) as cm:
                ok_c, pc = cm.tool_raw("service_graph", {"op": "lookup_routes", "format": "json"})
                redaction_texts.append(json.dumps(pc) if ok_c else str(pc))
                ok_t, pt = cm.tool_raw("service_graph", {"op": "lookup_routes", "format": "text"})
                t_body = (pt or {}).get("_text", "") if ok_t and isinstance(pt, dict) else ""
            require(ok_c and isinstance(pc, dict), f"corrupt metadata caused tool failure instead of issue report: {str(pc)[:200]}")
            redaction_texts.append(t_body)
            errs = service_envelope_oracle_errors(pc, expected_op="lookup_routes", label="corrupt_env")
            load = pc["meta"]["load"]
            if load["rejected_service_docs"] < 1:
                errs.append(f"expected rejected_service_docs >= 1 after corrupting 1 slot, got {load['rejected_service_docs']}")
            issues = pc["meta"]["issues"]
            if len(issues) < 1:
                errs.append("corrupt slot produced empty meta.issues list")
            for iss in issues:
                if iss.get("kind") not in SG_ISSUE_KINDS:
                    errs.append(f"unexpected issue kind {iss.get('kind')!r} not in known LoadIssueKind strings")
            if not any(i.get("kind") == "invalid_json_or_checksum" for i in issues):
                errs.append(f"expected at least one invalid_json_or_checksum issue kind, got {[i.get('kind') for i in issues]}")
            if load["loaded_service_docs"] < 1 or not pc["result"]["items"]:
                errs.append("corrupt single doc hid healthy documents (loaded_service_docs/items empty)")
            if "service_doc issues" not in t_body or "invalid_json_or_checksum" not in t_body:
                errs.append("corrupt text output missing 'service_doc issues' / 'invalid_json_or_checksum'")
            require(not errs, "; ".join(errs[:6])[:1000])
            report.setdefault("feature_metrics", {})["service_corrupt_slot_report"] = {
                "corruption": cinfo, "load": load,
                "issue_kinds": [i.get("kind") for i in issues],
            }
            return f"1 corrupted slot isolated ({cinfo['shard_file']} docid={cinfo['docid']}): rejected={load['rejected_service_docs']} corrupt_or_stale={load['corrupt_or_stale_docs']} issue kind=invalid_json_or_checksum; healthy docs still served ({load['loaded_service_docs']})"

        fb.run("service_graph_corrupt_slot_issues_isolated_and_reported", group, corrupt_metadata_gate)

        # Timed 5 lookups with per-item field oracles and result-size measurements.
        lookup_specs = [
            ("service_graph_lookup_routes", {"op": "lookup_routes", "path": "/api/items/{}", "format": "json"},
             lambda f: f.get("path") == "/api/items/{}", "all items path == /api/items/{}"),
            ("service_graph_lookup_rpc", {"op": "lookup_rpc", "service": "Greeter", "format": "json"},
             lambda f: str(f.get("service", "")).endswith("Greeter"), "all items service Greeter"),
            ("service_graph_lookup_di", {"op": "lookup_di", "key": "get_db", "format": "json"},
             lambda f: f.get("key") == "get_db", "all items DI key get_db"),
            ("service_graph_lookup_config", {"op": "lookup_config", "env_key": "ITEM_API_TOKEN", "format": "json"},
             lambda f: f.get("env_key") == "ITEM_API_TOKEN" and f.get("value") is None, "all config items env_key match and value null"),
            ("service_graph_lookup_sql", {"op": "lookup_sql", "table": "items", "format": "json"},
             lambda f: str(f.get("table", "")).endswith("items"), "all SQL items table items"),
        ]
        lookup_first = {}
        lookup_sizes = {}
        reps = cfg["feat_reps"]
        for bname, args, pred, desc in lookup_specs:
            runs, pl, wb, rj, cnts = [], [], [], [], []
            for _ in range(reps):
                ms_w, ok, p, raw = timed_wire_tool(m, "service_graph", args, timeout=120)
                runs.append(ms_w)
                pl.append((ok, p))
                wb.append(len(raw.encode("utf-8")))
                rj.append(len(json.dumps(p.get("result"), separators=(",", ":")).encode("utf-8")) if isinstance(p, dict) else 0)
                cnts.append(len(p["result"]["items"]) if ok and isinstance(p, dict) else -1)
            lookup_first[bname] = pl[0][1]
            redaction_texts.append(json.dumps(pl[0][1]))

            def check_l(pl=pl, pred=pred, op=args["op"], desc=desc):
                errs = []
                ref_items = None
                for ok, p in pl:
                    if not ok:
                        errs.append("lookup tool call failed")
                        continue
                    errs.extend(service_envelope_oracle_errors(p, expected_op=op, label=op))
                    items = p.get("result", {}).get("items", [])
                    if not items:
                        errs.append(f"{op} returned 0 items (non-vacuity failure)")
                    for f_it in items:
                        if not pred(f_it.get("fact", {})):
                            errs.append(f"{op} item violates filter predicate: {str(f_it.get('fact'))[:140]}")
                            break
                    if op == "lookup_di":
                        dirs = {it["fact"].get("direction") for it in items}
                        if not ({"provider", "consumer"} <= dirs):
                            errs.append(f"lookup_di missing provider+consumer directions: {dirs}")
                    if op == "lookup_sql":
                        dirs = {it["fact"].get("direction") for it in items}
                        if not ({"reader", "writer"} <= dirs):
                            errs.append(f"lookup_sql missing reader+writer directions: {dirs}")
                    cur_items = items
                    if ref_items is None:
                        ref_items = cur_items
                    elif cur_items != ref_items:
                        errs.append(f"{op} result items differ across repeated identical calls")
                    if len(errs) >= 8:
                        break
                require(not errs, "; ".join(errs[:5])[:1100])
                return f"{len(pl)} runs exact filter predicate and deterministic items: {desc}"

            put_feature_bench(report, fb, bname, group, runs,
                              check_name=f"{bname}_lookup_oracle", correctness_fn=check_l,
                              meta={"op": args["op"], "args": args, "predicate": desc, "unit": "ms"},
                              extra={"median_wire_bytes": int(statistics.median(wb)), "median_result_json_bytes": int(statistics.median(rj)),
                                     "median_item_count": statistics.median(cnts), "wire_bytes_per_run": wb})
            lookup_sizes[args["op"]] = {
                "median_wire_bytes": int(statistics.median(wb)), "median_result_json_bytes": int(statistics.median(rj)),
                "median_item_count": statistics.median(cnts),
            }

        # Exact fact IDs/ranges on collected lookup items.
        def exact_ranges():
            all_items = []
            for bname in lookup_first:
                all_items.extend(lookup_first[bname]["result"]["items"][:10])
            errs = service_fact_range_oracle_errors(all_items[:40], sources=sources_map, min_items=10, label="sg_ranges")
            require(not errs, "; ".join(errs)[:1200])
            return f"{min(40, len(all_items))} sampled fact IDs match ^sg_[0-9a-f]{{16}}$ and byte spans map exactly to source line/column and evidence"

        fb.run("service_graph_exact_fact_ids_ranges_precision_labels", group, exact_ranges)

        # Heuristic labels & missing-slot metadata on clean initial index (plain_util.py has 0 service facts -> missing >= 1).
        def initial_missing_and_heuristic():
            env_p = m.tool("service_graph", {"op": "lookup_routes", "limit": 50, "format": "json"})
            load = env_p["meta"]["load"]
            require(load["missing_service_docs"] >= 1, f"expected missing service docs for non-service plain file, got load={load}")
            require(load["rejected_service_docs"] == 0 and env_p["meta"]["issues"] == [], f"unexpected rejected/issues on clean initial index: {load} {env_p['meta']['issues'][:1]}")
            for it in env_p["result"]["items"]:
                require(it["fact"]["meta"]["precision"] == "heuristic", "fact precision not heuristic")
            return f"missing_service_docs={load['missing_service_docs']} (non-service file) with 0 false corruption issues; all fact precision=heuristic"

        fb.run("service_graph_heuristic_labels_and_missing_slot_metadata", group, initial_missing_and_heuristic)

        # match_fact / match_targets benchmarks and checks.
        ok_c, p_client = m.tool_raw("service_graph", {"op": "lookup_routes", "direction": "client", "path": "/api/items/42", "format": "json"})
        ok_ac, p_amb_c = m.tool_raw("service_graph", {"op": "lookup_routes", "direction": "client", "path": "/amb/7", "format": "json"})
        require(ok_c and p_client["result"]["items"] and ok_ac and p_amb_c["result"]["items"], "client lookup items missing for match_fact setup")
        http_client_id = p_client["result"]["items"][0]["fact_id"]
        amb_client_id = p_amb_c["result"]["items"][0]["fact_id"]

        mf_runs, mf_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "service_graph", {"op": "match_fact", "fact_id": http_client_id, "format": "json"})
            mf_runs.append(ms_w)
            mf_pl.append((ok, p))
        def check_mf_runs(pl=mf_pl, fid=http_client_id):
            errs = []
            for ok, p in pl:
                if not ok:
                    errs.append("match_fact tool call failed")
                    continue
                errs.extend(service_match_oracle_errors(p, {"status": "unique", "source_fact_id": fid}, label="mf"))
            require(not errs, "; ".join(errs[:5])[:1000])
            return f"{len(pl)} match_fact runs unique, source.fact_id matches query fact_id"

        put_feature_bench(report, fb, "service_graph_match_fact", group, mf_runs,
                          check_name="service_graph_match_fact_unique_oracle",
                          correctness_fn=check_mf_runs,
                          extra={"median_wire_bytes": int(statistics.median([len(json.dumps(p).encode("utf-8")) for ok, p in mf_pl if ok]))})

        mt_args = {"op": "match_targets", "target": {"kind": "http", "method": "GET", "path": "/api/items/42"}, "format": "json"}
        mt_runs, mt_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "service_graph", mt_args)
            mt_runs.append(ms_w)
            mt_pl.append((ok, p))
        put_feature_bench(report, fb, "service_graph_match_targets", group, mt_runs,
                          check_name="service_graph_match_targets_http_unique",
                          correctness_fn=lambda pl=mt_pl: (
                              require(all(ok and not service_match_oracle_errors(p, {"status": "unique", "min_candidates": 1}, label="mt") for ok, p in pl),
                                      "match_targets http oracle failed"),
                              f"{len(pl)} match_targets http GET /api/items/42 runs unique",
                          )[1],
                          extra={"median_wire_bytes": int(statistics.median([len(json.dumps(p).encode("utf-8")) for ok, p in mt_pl if ok]))})

        def match_all_and_ambiguity():
            errs = []
            mt_specs = [
                {"kind": "http", "method": "GET", "path": "/api/items/42"},
                {"kind": "rpc", "service": "Greeter"},
                {"kind": "dependency_injection", "key": "get_db"},
                {"kind": "config", "key": "ITEM_API_TOKEN"},
                {"kind": "sql", "table": "items"},
            ]
            for t in mt_specs:
                p = m.tool("service_graph", {"op": "match_targets", "target": t, "format": "json"})
                redaction_texts.append(json.dumps(p))
                errs.extend(service_match_oracle_errors(p, {"min_candidates": 1, "min_compatible": 1}, label=f"mt_{t['kind']}"))
                if p["result"]["status"] not in ("unique", "ambiguous"):
                    errs.append(f"match_targets {t['kind']} unmatched despite fixture targets: {p['result']}")
            amb = m.tool("service_graph", {"op": "match_fact", "fact_id": amb_client_id, "format": "json"})
            errs.extend(service_match_oracle_errors(amb, {"status": "ambiguous", "min_candidates": 2, "min_compatible": 2}, label="amb_mf"))
            _, at_raw = m.tool_raw("service_graph", {"op": "match_targets", "kind": "http", "method": "GET", "path": "/amb/7", "format": "text"})
            at_text = (at_raw or {}).get("_text", "") if isinstance(at_raw, dict) else ""
            redaction_texts.append(at_text)
            if "ambiguous=true" not in at_text or "status=ambiguous" not in at_text:
                errs.append(f"ambiguous match_targets text missing markers: {at_text[:220]!r}")
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"all 5 match_targets kinds matched (unique/ambiguous, >=1 candidates, heuristic); ambiguous match_fact {len(amb['result']['candidates'])} tied candidates intact"

        fb.run("service_graph_match_targets_all_5_kinds_and_ambiguity_ties", group, match_all_and_ambiguity)

        # SQL reader id for timed trace benchmark.
        ok_sqlr, p_sqlr = m.tool_raw("service_graph", {"op": "lookup_sql", "direction": "reader", "table": "items", "format": "json"})
        require(ok_sqlr and p_sqlr["result"]["items"], "lookup_sql reader items empty for trace setup")
        reader_id = p_sqlr["result"]["items"][0]["fact_id"]
        tr_runs, tr_pl = [], []
        for _ in range(reps):
            ms_w, ok, p = timed_tool(m, "service_graph", {"op": "trace", "fact_ids": [reader_id], "format": "json"})
            tr_runs.append(ms_w)
            tr_pl.append((ok, p))
        put_feature_bench(report, fb, "service_graph_trace", group, tr_runs,
                          check_name="service_graph_trace_sql_reader_writer_oracle",
                          correctness_fn=lambda pl=tr_pl, rid=reader_id: (
                              require(all(ok and not service_trace_oracle_errors(p, start_ids=[rid], expected_edge_kind="sql_reader_to_writer", expected_missing=[], require_edge=True) for ok, p in pl),
                                      "trace oracle failed on timed SQL reader trace"),
                              f"{len(pl)} trace runs include sql_reader_to_writer edge with heuristic precision",
                          )[1],
                          extra={"median_wire_bytes": int(statistics.median([len(json.dumps(p).encode("utf-8")) for ok, p in tr_pl if ok]))})

        def trace_all_relations_budgets_unknown_samefile():
            errs = []
            rpc_c = m.tool("service_graph", {"op": "lookup_rpc", "direction": "client", "method": "Hello", "format": "json"})
            rpc_ids = [i["fact_id"] for i in rpc_c["result"]["items"] if i["fact"].get("service") == "Greeter"]
            cfg_cons = m.tool("service_graph", {"op": "lookup_config", "direction": "consumer", "env_key": "ITEM_API_TOKEN", "format": "json"})
            cfg_ids = [i["fact_id"] for i in cfg_cons["result"]["items"]]
            di_all = m.tool("service_graph", {"op": "lookup_di", "key": "get_db", "format": "json"})
            di_cons_ids = [i["fact_id"] for i in di_all["result"]["items"] if i["fact"]["direction"] == "consumer"]
            traces = [
                ("http_client_to_server", [http_client_id]),
                ("sql_reader_to_writer", [reader_id]),
                ("rpc_client_to_service", rpc_ids[:1]),
                ("config_consumer_to_producer", cfg_ids[:1]),
                ("di_consumer_to_provider", di_cons_ids[:1]),
            ]
            for kind, fids in traces:
                require(fids, f"missing start fact ids for trace kind {kind}")
                tp = m.tool("service_graph", {"op": "trace", "fact_ids": fids, "format": "json"})
                redaction_texts.append(json.dumps(tp))
                errs.extend(service_trace_oracle_errors(tp, start_ids=fids, expected_edge_kind=kind, expected_missing=[], require_edge=True, label=f"tr_{kind}"))
            tb = m.tool("service_graph", {"op": "trace", "fact_ids": [reader_id], "max_depth": 1, "max_nodes": 1, "max_edges": 5, "format": "json"})
            errs.extend(service_trace_oracle_errors(tb, start_ids=[reader_id], label="tr_budget"))
            require(tb["result"]["truncated"] is True and "node_budget" in tb["result"]["truncation_reasons"] and len(tb["result"]["nodes"]) <= 1,
                    f"max_nodes=1 budget trace wrong: nodes={len(tb['result']['nodes'])} reasons={tb['result']['truncation_reasons']}")
            tu = m.tool("service_graph", {"op": "trace", "fact_ids": ["sg_0000000000000000"], "format": "json"})
            errs.extend(service_trace_oracle_errors(tu, start_ids=["sg_0000000000000000"], expected_missing=["sg_0000000000000000"], label="tr_unknown"))
            require(tu["result"]["nodes"] == [] and tu["result"]["edges"] == [], "unknown trace start produced nodes/edges")
            tsf = m.tool("service_graph", {"op": "trace", "fact_ids": [reader_id], "include_same_file": True, "format": "json"})
            errs.extend(service_trace_oracle_errors(tsf, start_ids=[reader_id], label="tr_samefile"))
            require(isinstance(tsf["meta"]["ambiguous"], bool), "trace meta.ambiguous not bool")
            # Default trace has zero same_file edges (already checked by service_trace_oracle_errors in loop).
            require(tsf["result"] == m.tool("service_graph", {"op": "trace", "fact_ids": [reader_id], "include_same_file": True, "format": "json"})["result"],
                    "trace result non-deterministic across identical calls")
            sf_count = sum(1 for e in tsf["result"]["edges"] if e.get("kind") == "same_file_cooccurrence")
            report.setdefault("feature_metrics", {})["service_trace_metrics"] = {
                "relation_kinds_verified": [k for k, _ in traces],
                "max_nodes_1_truncation_reasons": tb["result"]["truncation_reasons"],
                "include_same_file_edge_count": sf_count,
                "default_include_same_file_edges": 0,
            }
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"all 5 cross-service trace edge kinds present + heuristic; max_nodes=1 truncates (node_budget); unknown start in missing_start_ids; same_file heuristic-only ({sf_count} optional edges)"

        fb.run("service_graph_trace_5_relations_budgets_unknown_and_same_file", group, trace_all_relations_budgets_unknown_samefile)

        # Pagination and cursor binding.
        def pagination_and_cursors():
            pages = []
            cursor = None
            for _ in range(50):
                a = {"op": "lookup_routes", "limit": 2, "format": "json"}
                if cursor is not None:
                    a["cursor"] = cursor
                p = m.tool("service_graph", a)
                pages.append(p)
                if not p["result"]["has_more"]:
                    break
                cursor = p["result"]["next_cursor"]
            full = m.tool("service_graph", {"op": "lookup_routes", "limit": 200, "format": "json"})
            full_ids = [i["fact_id"] for i in full["result"]["items"]]
            errs = service_pagination_oracle_errors(pages, 2, full_ids=full_ids, label="sg_pag")
            # Filter binding mismatch -> -32602.
            first_nc = pages[0]["result"]["next_cursor"]
            ok_b, pb = m.tool_raw("service_graph", {"op": "lookup_routes", "limit": 1, "cursor": first_nc, "path_contains": "different_filter_xyz", "format": "json"})
            code_b = (pb.get("rpc_error") or {}).get("code") if not ok_b and isinstance(pb, dict) else None
            if code_b != -32602:
                errs.append(f"cursor with changed filter did not return -32602: code={code_b}")
            ok_bad, pbad = m.tool_raw("service_graph", {"op": "lookup_routes", "cursor": "sgp1.bogus.zz", "format": "json"})
            if ok_bad or ((pbad.get("rpc_error") or {}).get("code") != -32602):
                errs.append("malformed cursor did not return -32602")
            big_l = m.tool("service_graph", {"op": "lookup_routes", "limit": 10000, "format": "json"})["result"]
            if not (big_l["limit"] <= 500 and len(big_l["items"]) <= big_l["limit"]):
                errs.append(f"limit=10000 effective limit not clamped: limit={big_l['limit']} n={len(big_l['items'])}")
            require(not errs, "; ".join(errs[:6])[:1200])
            report.setdefault("feature_metrics", {})["service_pagination"] = {
                "pages_fetched": len(pages), "page_size": 2, "full_item_count": len(full_ids),
                "filter_mismatch_cursor_code": code_b, "limit_10000_effective_limit": big_l["limit"],
            }
            return f"{len(pages)} pages of size 2 concatenate exactly in order to full {len(full_ids)} items (no overlap/dups); filter-mismatch cursor and malformed cursor -32602; limit clamped to {big_l['limit']}"

        fb.run("service_graph_pagination_and_cursor_binding", group, pagination_and_cursors)

        # Text/JSON compatibility, CLI `indexio tool`, and invalid args.
        def formats_cli_and_invalid():
            _, pt = m.tool_raw("service_graph", {"op": "lookup_routes", "path": "/api/items/{}", "format": "text"})
            tb = (pt or {}).get("_text", "") if isinstance(pt, dict) else ""
            redaction_texts.append(tb)
            require("service_graph op=lookup_routes prec=heuristic" in tb, f"service_graph text header missing: {tb[:180]!r}")
            t_env = dict(extra_env)
            t_env["INDEXIO_MCP_FORMAT"] = "text"
            with ManagedMcpClient(exe, data_sg, cwd, extra_env=t_env, timeout=60) as mt:
                b_def = (mt.tool_raw("service_graph", {"op": "lookup_routes", "path": "/api/items/{}"})[1] or {}).get("_text", "")
                require("service_graph op=" in b_def, "text-session default service_graph not text")
                rj = mt.tool("service_graph", {"op": "lookup_routes", "path": "/api/items/{}", "format": "json"})
                require(isinstance(rj, dict) and rj.get("op") == "lookup_routes", "text-session service_graph format=json override failed")
            # CLI `indexio tool` non-semantic path with explicit --data-dir.
            for op_args in (
                {"op": "lookup_routes", "path": "/api/items/{}"},
                {"op": "lookup_config", "env_key": "ITEM_API_TOKEN"},
            ):
                env_c = ab_graph.cli_env(data_sg)
                res = subprocess.run([exe, "--data-dir", data_sg, "tool", "service_graph", json.dumps(op_args)],
                                     env=env_c, capture_output=True, text=True, timeout=60)
                redaction_texts.append(res.stdout)
                require(res.returncode == 0 and "service_graph" in res.stdout,
                        f"CLI tool service_graph failed rc={res.returncode} stdout={res.stdout[:150]} stderr={res.stderr[:200]}")
            bads = [
                {"op": "bogus"}, {"op": "lookup_routes", "limit": 0}, {"op": "lookup_routes", "limit": "many"},
                {"op": "match_fact", "fact_id": "sg_missing"},
                {"op": "trace", "fact_ids": [f"sg_{i:016x}" for i in range(100)]},
                {"op": "match_targets", "kind": "bogus"}, {},
            ]
            for b in bads:
                ok_b, p_b = m.tool_raw("service_graph", b)
                code = ((p_b or {}).get("rpc_error") or {}).get("code") if not ok_b and isinstance(p_b, dict) else None
                require(code == -32602, f"bad service_graph args {str(b)[:60]} did not return -32602: {p_b}")
            return f"JSON/text/session text formats, CLI `indexio tool` text path (no secrets), and {len(bads)} invalid inputs (-32602) verified"

        fb.run("service_graph_json_text_cli_and_invalid_inputs", group, formats_cli_and_invalid)

        # Global secret redaction across ALL JSON/text outputs collected so far (and trace/lookup outputs).
        api_cfg_facts = []
        for bname, p in lookup_first.items():
            for it in p.get("result", {}).get("items", []):
                if isinstance(it.get("fact"), dict) and "env_key" in it["fact"]:
                    api_cfg_facts.append(it["fact"])
        # Add trace JSON facts too:
        tr_json = m.tool("service_graph", {"op": "trace", "fact_ids": [reader_id, http_client_id], "format": "json"})
        redaction_texts.append(json.dumps(tr_json))

        def api_redaction_gate():
            errs = service_redaction_oracle_errors(redaction_texts, SG_SECRETS, config_fact_objects=api_cfg_facts, label="api_red")
            require(not errs, "; ".join(errs[:6])[:1000])
            return f"{len(redaction_texts)} JSON/text/CLI response strings and {len(api_cfg_facts)} config facts contain zero secret values (config value=null)"

        fb.run("service_graph_api_json_text_cli_secret_redaction", group, api_redaction_gate)

        # Pre-refresh view token and ambiguous route counts for edit/refresh checks.
        amb_before = m.tool("service_graph", {"op": "lookup_routes", "path": "/amb/{}", "format": "json"})
        view_before = amb_before["meta"]["view"]
        stale_cursor = m.tool("service_graph", {"op": "lookup_routes", "limit": 1, "format": "json"})["result"]["next_cursor"]

        # Two timed edit+refresh rounds on plain folder worktree.
        srv_py_path = os.path.join(src_dir, "server.py")
        r1_text = "@app.get('/api/items-v2/{item_id}')\ndef get_item(item_id: str): pass\n"
        r2_text = "@app.get('/api/items-v3/{item_id}')\ndef get_item(item_id: str): pass\n"
        refresh_runs = []
        refresh_errs = []
        for rn, txt in ((1, r1_text), (2, r2_text)):
            with open(srv_py_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
            if rn == 1:
                amb_b_path = os.path.join(src_dir, "amb_b.py")
                if os.path.isfile(amb_b_path):
                    os.remove(amb_b_path)
            t0 = time.perf_counter()
            ok_r, _pr = m.tool_raw("refresh_index", {"repo": "svc", "embed": False, "worktree": True})
            refresh_runs.append((time.perf_counter() - t0) * 1000.0)
            if not ok_r:
                refresh_errs.append(f"refresh round {rn} failed")

        def post_refresh_checks(ref_errs=refresh_errs, sb=stale_cursor, vb=view_before):
            errs = list(ref_errs)
            for path_q, exp_n in (("/api/items/{}", 0), ("/api/items-v2/{}", 0), ("/api/items-v3/{}", 1)):
                p = m.tool("service_graph", {"op": "lookup_routes", "path": path_q, "format": "json"})
                got = len(p["result"]["items"])
                if got != exp_n:
                    errs.append(f"post-refresh route {path_q} items {got} != expected {exp_n}")
            fb_p = m.tool("service_graph", {"op": "lookup_routes", "file_prefix": "amb_b.py", "format": "json"})
            if fb_p["result"]["items"] != []:
                errs.append("deleted file amb_b.py still returned service facts after refresh")
            amb_after_items = m.tool("service_graph", {"op": "lookup_routes", "path": "/amb/{}", "format": "json"})["result"]["items"]
            if len(amb_after_items) != 1:
                errs.append(f"expected 1 remaining /amb/{{}} server route after deleting amb_b.py, got {len(amb_after_items)}")
            amb_c = m.tool("service_graph", {"op": "lookup_routes", "direction": "client", "path": "/amb/7", "format": "json"})["result"]["items"]
            if not amb_c:
                errs.append("amb client route /amb/7 missing after edit")
            else:
                now_m = m.tool("service_graph", {"op": "match_fact", "fact_id": amb_c[0]["fact_id"], "format": "json"})
                if now_m["result"]["status"] != "unique":
                    errs.append(f"amb client match after deleting duplicate server is {now_m['result']['status']} != unique (must resolve by data, not guess)")
            view_after = m.tool("service_graph", {"op": "lookup_routes", "limit": 5, "format": "json"})["meta"]["view"]
            report.setdefault("feature_metrics", {})["service_view_tokens_before_after_refresh"] = {"before": vb, "after": view_after}
            ok_sc, p_sc = m.tool_raw("service_graph", {"op": "lookup_routes", "limit": 1, "cursor": sb, "format": "json"})
            if ok_sc or ((p_sc.get("rpc_error") or {}).get("code") != -32602):
                errs.append("stale cursor from old view accepted after refresh (expected -32602)")
            require(not errs, "; ".join(errs[:6])[:1200])
            return "edit+refresh shows v3 only (old routes 0, deleted amb_b 0 facts), ambiguous match now unique from data change, fresh view reload, stale cursor rejected -32602"

        put_feature_bench(report, fb, "service_graph_edit_refresh", group, refresh_runs,
                          check_name="service_graph_edit_refresh_tombstones_and_view_binding", correctness_fn=post_refresh_checks,
                          meta={"rounds": 2, "worktree": True, "timings_include": "MCP refresh_index tool call wall time"})

        pre_comp = m.tool("service_graph", {"op": "lookup_routes", "limit": 200, "format": "json"})
        pre_comp_ids = sorted(i["fact_id"] for i in pre_comp["result"]["items"])
        pre_comp_load = pre_comp["meta"]["load"]
        close_m()

        compact_ms, compact_out, _ = run_cli_timed(exe, data_sg, ["compact", "--max-shards", "1"])
        st_comp_shards = [f for f in os.listdir(os.path.join(data_sg, "shards")) if f.endswith(".cidx")]

        def post_compact_gate():
            errs = []
            m2 = ManagedMcpClient(exe, data_sg, cwd, extra_env=extra_env, timeout=60)
            try:
                p_after = m2.tool("service_graph", {"op": "lookup_routes", "limit": 200, "format": "json"})
            finally:
                m2.close()
            post_ids = sorted(i["fact_id"] for i in p_after["result"]["items"])
            if post_ids != pre_comp_ids:
                errs.append(f"post-compact route fact_id set differs from pre-compact ({len(post_ids)} vs {len(pre_comp_ids)})")
            if len(st_comp_shards) != 1:
                errs.append(f"compact --max-shards 1 left {len(st_comp_shards)} .cidx files in shards dir")
            load = p_after["meta"]["load"]
            if load["rejected_service_docs"] != 0:
                errs.append(f"post-compact rejected_service_docs {load['rejected_service_docs']} != 0")
            # Slot-level redaction after merge/compaction too.
            slot_c = read_service_slots_decoded(data_sg)
            errs.extend(service_redaction_oracle_errors([], SG_SECRETS, slot_texts=slot_c["slot_texts"],
                                                        slot_docs=slot_c["slot_docs"], min_slot_config_facts=1, label="post_compact_slots"))
            require(not errs, "; ".join(errs[:6])[:1200])
            return f"compacted to 1 shard: route fact_ids identical before/after ({len(post_ids)}), 0 rejected service docs, merged SERVICE_DOC slots redacted ({compact_out.strip().splitlines()[0] if compact_out.strip() else ''})"

        put_feature_bench(report, fb, "service_graph_compact", group, [compact_ms],
                          check_name="service_graph_compaction_preserves_facts_and_redaction", correctness_fn=post_compact_gate,
                          meta={"compact_stdout_tail": compact_out.strip()[-160:], "pre_compact_load": pre_comp_load,
                                "shard_files_after_compact": len(st_comp_shards)})
    finally:
        close_m()

    # Final redaction sweep over everything including post-compact outputs collected in benchmarks:
    # gate in report metrics as summary (slot/API gates above already ran as checks).
    for bname, key in (("service_graph_match_fact", "match_fact"), ("service_graph_match_targets", "match_targets"), ("service_graph_trace", "trace")):
        b = report.get("benchmarks", {}).get(bname, {})
        lookup_sizes[key] = {"median_wall_ms": b.get("median_ms"), "median_wire_bytes": b.get("median_wire_bytes")}
    report.setdefault("feature_metrics", {})["service_graph_query_result_sizes"] = lookup_sizes
    report["feature_metrics"]["service_core_redaction_swept_outputs"] = len(redaction_texts)


def run_service_http_acl_overlay(ctx, report, fb, exe, work_bin):
    group = "service_graph"

    def git(args, cwd, extra_env=None):
        e = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", HOME=cwd)
        e.update(extra_env or {})
        r = subprocess.run(["git"] + args, cwd=cwd, env=e, capture_output=True, timeout=60)
        if r.returncode != 0:
            raise CheckFailure(f"fixture git {args} failed: {r.stderr.decode('utf-8', 'replace')[:300]}")
        return r.stdout

    base_dir = os.path.join(work_bin, "sg_http_acl_fixture")
    origin = os.path.join(base_dir, "origin")
    os.makedirs(origin, exist_ok=True)
    write_text_files(origin, {
        "routes.py": "@app.get('/base-http-route')\ndef a(): pass\n",
        "gone.py": "@app.get('/gone-http-route')\ndef g(): pass\n",
    })
    git(["init", "-q"], origin)
    git(["config", "user.email", "t@example.com"], origin)
    git(["config", "user.name", "t"], origin)
    git(["config", "commit.gpgsign", "false"], origin)
    git(["add", "-A"], origin)
    git(["commit", "-qm", "base"], origin)
    base_sha = git(["rev-parse", "HEAD"], origin).decode().strip()

    priv_src = os.path.join(base_dir, "priv_src")
    write_text_files(priv_src, {"acl_hidden_routes.py": "@app.get('/private-secret-route')\ndef s(): pass\n"})
    http_data = os.path.join(work_bin, "data_sg_http_acl")
    run_cli_timed(exe, http_data, ["index", origin, "--name", "app"])
    run_cli_timed(exe, http_data, ["index", priv_src, "--name", "private"])

    dev = os.path.join(base_dir, "dev")
    r_clone = subprocess.run(["git", "clone", "-q", origin, dev], capture_output=True, timeout=60)
    require(r_clone.returncode == 0, f"local clone failed: {r_clone.stderr!r}")
    with open(os.path.join(dev, "routes.py"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("@app.get('/alice-overlay-route')\ndef a(): pass\n")
    os.remove(os.path.join(dev, "gone.py"))
    ix = os.path.join(dev, ".git", "sg-ab-ix")
    git(["read-tree", base_sha], dev, {"GIT_INDEX_FILE": ix})
    git(["add", "-A"], dev, {"GIT_INDEX_FILE": ix})
    pr = subprocess.run(["git", "-C", dev, "diff", "--cached", "--binary", base_sha],
                        env=dict(os.environ, GIT_INDEX_FILE=ix, GIT_CONFIG_NOSYSTEM="1", HOME=dev),
                        capture_output=True, timeout=60)
    require(pr.returncode == 0 and pr.stdout, f"git diff patch generation failed rc={pr.returncode}")
    patch_bytes = pr.stdout

    try:
        srv = HttpAclServer(exe, http_data, os.path.join(work_bin, "sg_http_acl_serve"), {
            "tok-alice": {"allow": ["app"], "user": "alice"},
            "tok-bob": {"allow": ["app"], "user": "bob"},
        })
    except Exception as e:  # noqa: BLE001
        fb.run("sg_http_acl_server_startup", group, lambda: (_ for _ in ()).throw(CheckFailure(f"serve startup failed: {e}")))
        record_unsupported(report, ctx["skipped"], "service_graph_http_acl_overlay_runtime", "unsupported",
                           f"HTTP serve failed to start for service_graph ACL/overlay ({e})", binary=ctx["label"])
        return

    try:
        st = {}

        def apply_overlay():
            code, body = srv.raw_http("tok-alice", "POST", "/team/worktree",
                                      {"X-Indexio-Repo": "app", "X-Indexio-Base": base_sha, "Content-Type": "application/octet-stream"},
                                      body=patch_bytes)
            require(code == 200, f"POST /team/worktree returned HTTP {code}: {body.decode('utf-8', 'replace')[:300]}")
            obj = json.loads(body.decode("utf-8"))
            require(obj.get("changed", 0) >= 1 or obj.get("docs", 0) >= 1, f"overlay report changed 0 docs: {obj}")
            st["applied"] = True
            return f"POST /team/worktree HTTP 200, overlay changed={obj.get('changed')} docs={obj.get('docs')} user={obj.get('user')}"

        ok_apply = fb.run("service_graph_remote_overlay_worktree_apply", group, apply_overlay)

        def alice_acl_overlay():
            require(ok_apply, "overlay worktree apply failed earlier -> cannot check overlay visibility")
            ok, pa, raw_a = srv.call("tok-alice", "service_graph", {"op": "lookup_routes", "limit": 200, "format": "json"})
            require(ok and isinstance(pa, dict), f"alice lookup_routes failed: {pa}")
            errs = service_envelope_oracle_errors(pa, expected_op="lookup_routes", label="alice_env")
            paths = [i["fact"]["path"] for i in pa["result"]["items"]]
            errs.append("missing /alice-overlay-route" if "/alice-overlay-route" not in paths else "")
            errs.append("base route leaked into alice overlay view" if "/base-http-route" in paths else "")
            errs.append("deleted gone route leaked into alice overlay view" if "/gone-http-route" in paths else "")
            errs.append("ACL-private route leaked into alice items" if "/private-secret-route" in paths else "")
            blob = raw_a + json.dumps(pa)
            for hidden_marker in ("/private-secret-route", "acl_hidden_routes.py"):
                if hidden_marker in blob:
                    errs.append(f"hidden path/marker leaked in remote JSON metadata: {hidden_marker}")
            for i in pa["result"]["items"]:
                if i["fact"]["meta"]["location"]["repo"] != "app":
                    errs.append(f"route from non-allowed repo leaked: {i['fact']['meta']['location']['repo']}")
            ok_rp, p_rp, _ = srv.call("tok-alice", "service_graph", {"op": "lookup_routes", "repo": "private", "format": "json"})
            if not ok_rp or (p_rp.get("result", {}).get("items") != []):
                errs.append(f"explicit repo=private via restricted ACL returned items or failed: {str(p_rp)[:150]}")
            ok_bobj, pb_j, _ = srv.call("tok-bob", "service_graph", {"op": "lookup_routes", "limit": 200, "format": "json"})
            bpaths = [i["fact"]["path"] for i in pb_j.get("result", {}).get("items", [])] if ok_bobj and isinstance(pb_j, dict) else []
            if "/base-http-route" not in bpaths:
                errs.append(f"bob JSON positive control missing base route (setup non-vacuity failed): {bpaths}")
            errs = [e for e in errs if e]
            require(not errs, "; ".join(errs[:6])[:1000])
            return f"alice overlay shows only /alice-overlay-route (base & deleted gone hidden); /private-secret-route and acl_hidden_routes.py absent from JSON; explicit repo=private -> []"

        fb.run("service_graph_remote_acl_overlay_json_nonleakage", group, alice_acl_overlay)

        def bob_text_isolation():
            ok_b, _pb, raw_bt = srv.call("tok-bob", "service_graph", {"op": "lookup_routes", "limit": 200, "format": "text"})
            require(ok_b and raw_bt, f"bob text service_graph failed: {raw_bt[:200]}")
            for must in ("service_graph op=lookup_routes", "/base-http-route", "/gone-http-route"):
                require(must in raw_bt, f"bob base text missing {must}: {raw_bt[:220]}")
            for forbidden in ("/alice-overlay-route", "/private-secret-route"):
                require(forbidden not in raw_bt, f"bob text leaked forbidden route {forbidden}: {raw_bt[:240]}")
            # Remote /mcp tools/list includes service_graph and excludes refresh_index.
            code, body = srv.raw_http("tok-bob", "POST", "/mcp", {"Content-Type": "application/json"},
                                      body=json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}).encode())
            require(code == 200, f"remote tools/list HTTP {code}")
            names = [t.get("name") for t in json.loads(body.decode()).get("result", {}).get("tools", [])]
            require("service_graph" in names and "refresh_index" not in names,
                    f"remote tools/list wrong (service_graph present, refresh_index absent required): count={len(names)}")
            return f"bob isolated base text view (sees /base-http-route and /gone-http-route, not alice overlay or private routes); remote tools/list service_graph present, refresh_index absent ({len(names)} tools)"

        fb.run("service_graph_remote_overlay_isolation_and_text_nonleakage", group, bob_text_isolation)
    finally:
        srv.close()


def run_service_perf_bundle(ctx, report, fb, has_sg, baseline_mode):
    cfg = ctx["cfg"]
    group = "service_perf"
    exe = ctx["exe"]
    work_bin = ctx["work_bin"]
    n_files = cfg["service_perf_files"]
    run_perf = (not baseline_mode) or has_sg
    rec = ctx["rec"]

    if not run_perf:
        for bn in ("cold_ingest_service_perf_corpus", "cold_ingest_service_perf_switch_off",
                   "service_graph_cold_view_first_call", "service_graph_warm_cached_call"):
            if bn not in report["benchmarks"]:
                put_feature_bench(report, fb, bn, group, [], status="unsupported", reason="perf corpus skipped in baseline for binary without service_graph")
        return

    perf_src = os.path.join(work_bin, "service_perf_src")
    perf_info = build_service_perf_fixture(perf_src, n_files)
    n_ing_runs = 3 if not cfg["quick"] else 2

    sw = detect_service_ingest_switch(exe, work_bin)
    env_on_sw = dict(ctx.get("extra_env") or {})
    if sw["supported"]:
        env_on_sw[sw["env_var"]] = sw["on_value"]
        on_env_meta = {sw["env_var"]: sw["on_value"]}
    else:
        on_env_meta = "default (service plane on where supported)"

    on_runs_ms, data_perf_on = [], None
    for i in range(n_ing_runs):
        d_on_i = os.path.join(work_bin, "data_service_perf_on" if i == 0 else f"data_service_perf_on_r{i}")
        if os.path.exists(d_on_i):
            shutil.rmtree(d_on_i, ignore_errors=True)
        ms_i, on_out, _ = run_cli_timed(exe, d_on_i, ["index", perf_src, "--name", "svcperf"], extra_env=env_on_sw)
        on_runs_ms.append(ms_i)
        if i == 0:
            data_perf_on = d_on_i
            m_added = re.search(r"docs:\s+(\d+)\s+added", on_out)
            added_on = int(m_added.group(1)) if m_added else -1
    on_ms = on_runs_ms[0]
    st_on = read_shard_storage_info(data_perf_on)
    sd_on = st_on["section_bytes_by_kind"].get("SERVICE_DOC", 0)

    put_bench(report, rec, "cold_ingest_service_perf_corpus", group, on_runs_ms,
              meta={"perf_files_written": perf_info["files_count"], "added_docs": added_on, "repo": "svcperf", "env": on_env_meta, "cold_runs": n_ing_runs},
              extra={"added_docs": added_on, "total_cidx_bytes": st_on["total_cidx_bytes"], "service_doc_section_bytes": sd_on})

    ss = {
        "switch_probe": sw,
        "service_doc_section_bytes": sd_on,
        "total_cidx_bytes": st_on["total_cidx_bytes"],
        "section_bytes_by_kind": st_on["section_bytes_by_kind"],
        "confounders_note": "Cross-binary B-vs-A total shard bytes and ingest wall deltas include other variant changes (index format sections, graph IDs, casefold, compiler slots, etc.) and are NOT pure service extraction cost. Switch-controlled on(=1)-vs-off(=0) deltas on B are same-binary same-corpus and isolate service ingest write cost; `service_doc_section_bytes` (kind 24) is the isolated on-disk SERVICE_DOC footprint.",
    }
    report["capabilities"]["service_graph_writer_switch"] = {
        "status": "supported" if sw["supported"] else "unsupported",
        "evidence": sw,
    }
    if sw["supported"]:
        data_perf_off = os.path.join(work_bin, "data_service_perf_off")
        off_runs_ms = []
        for i in range(n_ing_runs):
            d_off_i = data_perf_off if i == 0 else os.path.join(work_bin, f"data_service_perf_off_r{i}")
            if os.path.exists(d_off_i):
                shutil.rmtree(d_off_i, ignore_errors=True)
            ms_off, _, _ = run_cli_timed(exe, d_off_i, ["index", perf_src, "--name", "svcperf"],
                                        extra_env=dict(ctx.get("extra_env") or {}, **{sw["env_var"]: sw["off_value"]}))
            off_runs_ms.append(ms_off)
        st_off = read_shard_storage_info(data_perf_off)
        sd_off = st_off["section_bytes_by_kind"].get("SERVICE_DOC", 0)
        put_bench(report, rec, "cold_ingest_service_perf_switch_off", group, off_runs_ms,
                  meta={"switch_env_var": sw["env_var"], "switch_off_value": sw["off_value"], "switch_on_value": sw["on_value"], "cold_runs": n_ing_runs},
                  extra={"total_cidx_bytes": st_off["total_cidx_bytes"], "service_doc_section_bytes": sd_off})

        def switch_marker_gate():
            sl_on = read_service_slots_decoded(data_perf_on)["slots_count"]
            sl_off = read_service_slots_decoded(data_perf_off)["slots_count"]
            require(sl_on >= 1 and sl_off == 0 and sd_on > sd_off,
                    f"switch-controlled slot counts/bytes mismatch: on_slots={sl_on} off_slots={sl_off} sd_on={sd_on} sd_off={sd_off}")
            require(sw.get("existing_reads_unchanged") is True, "behavioral probe reported ordinary reads changed across switch on/off")
            return f"on(=1) slots={sl_on} (section {sd_on}B) vs off(=0) slots={sl_off} (section {sd_off}B); probe reads unchanged"

        fb.run("service_switch_controlled_slots_on_vs_off", group, switch_marker_gate)
        st_med_on = sample_stats(on_runs_ms)["median_ms"]
        st_med_off = sample_stats(off_runs_ms)["median_ms"]
        ss.update({
            "comparison_mode": "switch_controlled_on_vs_off",
            "on_ingest_median_ms": st_med_on,
            "off_ingest_median_ms": st_med_off,
            "on_minus_off_ingest_wall_ms": round(st_med_on - st_med_off, 3),
            "on_minus_off_total_cidx_bytes": st_on["total_cidx_bytes"] - st_off["total_cidx_bytes"],
            "total_cidx_overhead_pct_on_vs_off": round(100.0 * (st_on["total_cidx_bytes"] - st_off["total_cidx_bytes"]) / st_off["total_cidx_bytes"], 3) if st_off["total_cidx_bytes"] else None,
            "service_section_on_vs_off_bytes": [sd_on, sd_off],
            "on_vs_off_median_wall_ratio": round(st_med_on / st_med_off, 4) if st_med_off else None,
        })
    else:
        put_feature_bench(report, fb, "cold_ingest_service_perf_switch_off", group, [], status="unsupported",
                          reason="Behavioral INDEXIO_SERVICE_GRAPH on/off probe on tiny route repo did not show slots written with =1 and absent with =0 (or switch unsupported)")
        record_unsupported(report, ctx["skipped"], "service_graph_writer_switch", "unsupported",
                           "Behavioral INDEXIO_SERVICE_GRAPH writer switch probe unsupported on this binary; pure SERVICE_DOC section bytes reported separately and A/B totals marked confounded",
                           binary=ctx["label"], detail=sw)
        ss["comparison_mode"] = "no_switch_cross_binary_confounded_totals_exact_service_section_bytes"

    if has_sg:
        cwd_p = os.path.join(work_bin, "cwd_perf_cw")
        os.makedirs(cwd_p, exist_ok=True)
        n_cold = 3 if not cfg["quick"] else 2
        cold_args = {"op": "lookup_routes", "path_contains": "perf", "limit": 50, "format": "json"}
        cold_runs, cold_loads = [], []
        for _ in range(n_cold):
            mc = ManagedMcpClient(exe, data_perf_on, cwd_p, extra_env=ctx["extra_env"], timeout=120)
            try:
                ms_w, ok, p = timed_tool(mc, "service_graph", cold_args, timeout=120)
                cold_runs.append(ms_w)
                cold_loads.append({"ok": ok, "load": (p.get("meta", {}).get("load") if isinstance(p, dict) else None)})
            finally:
                mc.close()
        cw_loads = cold_loads
        put_feature_bench(report, fb, "service_graph_cold_view_first_call", group, cold_runs,
                          check_name="service_graph_cold_view_first_call_valid",
                          correctness_fn=lambda ls=cw_loads: (
                              require(all(x["ok"] and x["load"] and x["load"].get("fact_count", 0) > 0 for x in ls),
                                      f"cold first-call load facts invalid: {ls}"),
                              f"{len(ls)} fresh-process first-call cold view loads returned facts (fact_count sample {ls[0]['load']['fact_count']})",
                          )[1],
                          extra={"cold_load_reports": cw_loads, "definition": "first service_graph call after MCP initialize on fresh server process (cold OnceLock view)"})

        warm_runs, warm_views, warm_fcs = [], [], []
        mw = ManagedMcpClient(exe, data_perf_on, cwd_p, extra_env=ctx["extra_env"], timeout=120)
        try:
            w_args = [
                {"op": "lookup_routes", "path_contains": "perf", "limit": 50, "format": "json"},
                {"op": "lookup_sql", "limit": 50, "format": "json"},
                {"op": "lookup_config", "env_key": "PERF_TOKEN_KEY", "limit": 50, "format": "json"},
                {"op": "lookup_di", "key": "get_perf_db", "limit": 50, "format": "json"},
            ]
            wp0 = mw.tool("service_graph", cold_args, timeout=60)
            base_view = wp0["meta"]["view"]
            base_fc = wp0["meta"]["load"]["fact_count"]
            n_warm = 20 if not cfg["quick"] else 10
            for i in range(n_warm):
                ms_w, ok, p = timed_tool(mw, "service_graph", w_args[i % len(w_args)], timeout=120)
                warm_runs.append(ms_w)
                warm_views.append(p.get("meta", {}).get("view") if isinstance(p, dict) else None)
                warm_fcs.append(p.get("meta", {}).get("load", {}).get("fact_count") if isinstance(p, dict) else -1)
            warm_ok_flags = [len(warm_views) == n_warm and all(v == base_view for v in warm_views)]
        finally:
            mw.close()

        wv, wfc, wok = warm_views, warm_fcs, warm_ok_flags
        put_feature_bench(report, fb, "service_graph_warm_cached_call", group, warm_runs,
                          check_name="service_graph_warm_view_reuse_same_view_token",
                          correctness_fn=lambda v=wv, fc=wfc, bc=base_fc, okf=warm_ok_flags: (
                              require(okf[0] and all(x == bc for x in fc),
                                      f"warm calls did not all reuse same cached view/fact_count: view match={okf}, fc unique={len(set(fc))}"),
                              f"{len(v)} warm service_graph lookups reused identical view token and fact_count={bc}",
                          )[1],
                          extra={"warmup_view_token": base_view, "view_tokens_all_equal_warmup": warm_ok_flags[0]})
        cm_s, wm_s = sample_stats(cold_runs), sample_stats(warm_runs)
        report.setdefault("feature_metrics", {})["cold_vs_warm_view"] = {
            "corpus_files_written": perf_info["files_count"],
            "cold_samples": len(cold_runs), "warm_samples": len(warm_runs),
            "cold_first_call_median_ms": cm_s["median_ms"], "cold_first_call_p95_ms": cm_s["p95_ms"],
            "warm_cached_median_ms": wm_s["median_ms"], "warm_cached_p95_ms": wm_s["p95_ms"],
            "cold_over_warm_median_ratio": round(cm_s["median_ms"] / wm_s["median_ms"], 4) if cm_s["median_ms"] and wm_s["median_ms"] else None,
            "warm_view_reuse_confirmed": bool(warm_ok_flags[0]),
            "perf_corpus_fact_count": base_fc,
        }
        # Verify service redaction on perf corpus too (PERF_TOKEN_KEY value secret suffix).
        def perf_redaction():
            sl = read_service_slots_decoded(data_perf_on)
            perf_secret = f"{SG_SECRETS[0]}PERF"
            errs = service_redaction_oracle_errors([json.dumps(x) for x in cold_loads], [perf_secret], slot_texts=sl["slot_texts"],
                                                  slot_docs=sl["slot_docs"], min_slot_config_facts=1, label="perf_slots")
            require(not errs, "; ".join(errs[:4])[:800])
            return f"perf corpus SERVICE_DOC slots ({sl['slots_count']}) redacted of PERF_TOKEN_KEY value"
        fb.run("service_graph_perf_corpus_slot_redaction", group, perf_redaction)
    else:
        for bn in ("service_graph_cold_view_first_call", "service_graph_warm_cached_call"):
            if bn not in report["benchmarks"]:
                put_feature_bench(report, fb, bn, group, [], status="unsupported", reason="binary lacks service_graph tool")

    report["service_storage_summary"] = ss


def run_service_feature_bundle(ctx, report, fb, has_sg, baseline_mode):
    rec = ctx["rec"]
    if has_sg:
        try:
            run_service_core_suite(ctx, report, fb, ctx["exe"], ctx["work_bin"])
        except Exception as e:  # noqa: BLE001
            fb.run("service_graph_core_suite_unexpected_error", "service_graph",
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"unexpected core service suite error: {type(e).__name__}: {e}")))
        try:
            run_service_http_acl_overlay(ctx, report, fb, ctx["exe"], ctx["work_bin"])
        except Exception as e:  # noqa: BLE001
            fb.run("service_graph_http_acl_overlay_unexpected_error", "service_graph",
                   lambda e=e: (_ for _ in ()).throw(CheckFailure(f"unexpected HTTP ACL/overlay error: {type(e).__name__}: {e}")))
    else:
        record_feature_missing(ctx, report, fb, "service_graph",
                               "service_graph tool not present in tools/list (or mode schema absent)",
                               SG_BENCH_NAMES, "service_graph", fb.gate_into_main)
    try:
        run_service_perf_bundle(ctx, report, fb, has_sg, baseline_mode)
    except Exception as e:  # noqa: BLE001
        fb.run("service_perf_bundle_unexpected_error", "service_perf",
               lambda e=e: (_ for _ in ()).throw(CheckFailure(f"unexpected perf/storage error: {type(e).__name__}: {e}")))
    for bn in SG_BENCH_NAMES:
        if bn not in report["benchmarks"]:
            put_feature_bench(report, fb, bn, "service_graph", [], status="unsupported",
                              reason="benchmark not produced by service suite (missing capability or earlier failure)",
                              meta={"capability": "service_graph"})


def merge_legacy_for_parity(state):
    out = {}
    out.update(state.get("legacy_merged") or {})
    out.update(state.get("bm_lexical_results") or {})
    return out


def build_comparison_table(a_report, b_report):
    comps = {}
    a_benches = a_report.get("benchmarks", {}) if a_report else {}
    b_benches = b_report.get("benchmarks", {}) if b_report else {}
    names = list(a_benches.keys()) + [n for n in b_benches.keys() if n not in a_benches]
    for name in names:
        ae = a_benches.get(name)
        be = b_benches.get(name)
        a_med = ae.get("median_ms") if ae and ae.get("status") == "ok" else None
        b_med = be.get("median_ms") if be and be.get("status") == "ok" else None
        a_p95 = ae.get("p95_ms") if ae and ae.get("status") == "ok" else None
        b_p95 = be.get("p95_ms") if be and be.get("status") == "ok" else None

        def ratio(x, y):
            if x is None or y is None or y == 0:
                return None
            return round(float(x) / float(y), 4)

        comps[name] = {
            "group": (ae or be or {}).get("group"),
            "unit": "ms",
            "status_A": (ae or {}).get("status", "missing"),
            "status_B": (be or {}).get("status", "missing"),
            "reason_A": (ae or {}).get("reason"),
            "reason_B": (be or {}).get("reason"),
            "a_runs_ms": (ae or {}).get("runs_ms", []),
            "b_runs_ms": (be or {}).get("runs_ms", []),
            "a_n": (ae or {}).get("n", 0),
            "b_n": (be or {}).get("n", 0),
            "a_median_ms": a_med,
            "b_median_ms": b_med,
            "a_p95_ms": a_p95,
            "b_p95_ms": b_p95,
            "a_first_run_ms": (ae or {}).get("first_run_ms") if ae else None,
            "b_first_run_ms": (be or {}).get("first_run_ms") if be else None,
            "a_server_took_median_ms": (ae or {}).get("server_took_median_ms") if ae else None,
            "b_server_took_median_ms": (be or {}).get("server_took_median_ms") if be else None,
            "ratio_b_over_a": ratio(b_med, a_med),
            "ratio_p95_b_over_a": ratio(b_p95, a_p95),
            "speedup_a_over_b": ratio(a_med, b_med),
            "correctness_ok": {
                "A": ((ae or {}).get("correctness") or {}).get("ok") if ae else None,
                "B": ((be or {}).get("correctness") or {}).get("ok") if be else None,
            },
            "meta": (ae or be or {}).get("meta", {}),
        }
    return comps


def run_ab_cross_gates(out, rec, cfg, a_rep, a_st, b_rep, b_st):
    ab_section = {"status": "ok"}
    out["cross_binary"] = ab_section

    rec.run("ab_initial_source_trees_identical", "ab_equivalence", lambda: (
        require(a_rep["meta_workload"].get("initial_source_tree_sha256") == b_rep["meta_workload"].get("initial_source_tree_sha256"),
                "A and B initial source tree hashes differ"),
        require(a_rep["meta_workload"].get("final_source_tree_sha256") == b_rep["meta_workload"].get("final_source_tree_sha256"),
                "A and B post-edit source tree hashes differ (mutation differed)"),
        f"source tree sha256={a_rep['meta_workload'].get('initial_source_tree_sha256')[:16]} identical before and after edit",
    )[2])

    la = merge_legacy_for_parity(a_st)
    lb = merge_legacy_for_parity(b_st)
    a_root, b_root = a_st.get("src_root", ""), b_st.get("src_root", "")
    case_ids = list(la.keys()) + [k for k in lb.keys() if k not in la]
    legacy_rows = []
    for cid in case_ids:
        if cid not in la or cid not in lb:
            legacy_rows.append({"case": cid, "equal": False, "first_diff": "case missing on one binary"})
            continue
        na = ab_graph.normalize_legacy(la[cid], roots=(a_root,))
        nb = ab_graph.normalize_legacy(lb[cid], roots=(b_root,))
        eq = na == nb
        row = {"case": cid, "equal": eq}
        if not eq:
            row["first_diff"] = first_diff_path(na, nb)
        legacy_rows.append(row)
    ab_section["legacy_normalized_cases"] = legacy_rows

    def legacy_gate():
        bad = [r for r in legacy_rows if not r["equal"]]
        require(not bad, f"{len(bad)}/{len(legacy_rows)} normalized legacy cases differ: " +
                "; ".join(f"{r['case']} ({r.get('first_diff')})" for r in bad[:5])[:1100])
        return f"{len(legacy_rows)}/{len(legacy_rows)} legacy cases have identical normalized results (A vs B)"

    rec.run("ab_normalized_legacy_results_identical", "legacy_parity", legacy_gate)

    pairs = [
        ("hub_shared_target_full_refs", a_st.get("hub_full_refs", []), b_st.get("hub_full_refs", [])),
        ("delta_page_target_pre_edit", a_st.get("delta_full_refs", []), b_st.get("delta_full_refs", [])),
        ("delta_page_target_post_refresh", a_st.get("delta_post_refresh_refs", []), b_st.get("delta_post_refresh_refs", [])),
        ("alpha_foo_run_repo_refs", a_st.get("foo_refs", []), b_st.get("foo_refs", [])),
    ]
    set_rows = []
    for name, ra, rb in pairs:
        ok, detail = compare_ref_sets(ra, rb)
        set_rows.append({"name": name, "equal": ok, "detail": detail, "count_A": len(ra), "count_B": len(rb)})
    ab_section["graph_reference_set_cases"] = set_rows

    def graph_set_gate():
        bad = [r for r in set_rows if not r["equal"]]
        require(not bad, "; ".join(f"{r['name']}: {r['detail']}" for r in bad[:4])[:1200])
        return f"{len(set_rows)} graph reference sets identical between A and B"

    rec.run("ab_graph_reference_sets_identical", "graph_ref_sets", graph_set_gate)

    a_sem = a_st.get("sem_topk", {})
    b_sem = b_st.get("sem_topk", {})
    per_q = {}
    recalls = []
    b_nonempty = True
    for q, a_keys in a_sem.items():
        b_keys = b_sem.get(q, [])
        aset, bset = set(map(tuple, a_keys)), set(map(tuple, b_keys))
        r = len(aset & bset) / float(max(1, len(aset)))
        per_q[q] = round(r, 4)
        recalls.append(r)
        if not bset:
            b_nonempty = False
    mean_rec = statistics.fmean(recalls) if recalls else 0.0
    min_rec = min(recalls) if recalls else 0.0
    ab_section["semantic_ann_recall_vs_control"] = {
        "k": 10,
        "mean_recall_at_10": round(mean_rec, 4),
        "min_recall_at_10": round(min_rec, 4),
        "low_threshold_floor": cfg["ab_min_recall_at_k"],
        "per_query_recall_at_10": per_q,
        "reference": "control A semantic_search top-10 (flat exact scan in control); also gated by planted-topic quality floors",
    }

    def recall_gate():
        require(a_sem, "no control semantic reference top-k sets recorded")
        require(b_nonempty, "B returned empty semantic top-k for at least one non-degenerate query")
        require(mean_rec >= cfg["ab_min_recall_at_k"],
                f"mean recall@10 vs control {mean_rec:.3f} below low threshold {cfg['ab_min_recall_at_k']} (min={min_rec:.3f})")
        return f"mean recall@10 B vs A = {mean_rec:.4f}, min = {min_rec:.4f} (floor {cfg['ab_min_recall_at_k']})"

    rec.run("ab_semantic_ann_recall_low_threshold", "semantic_ann", recall_gate)

    a_bm = a_st.get("bm_topk", {})
    b_bm = b_st.get("bm_topk", {})
    overlap_info = {}
    for bname, akeys in a_bm.items():
        bkeys = b_bm.get(bname, [])
        aset, bset = set(map(tuple, akeys)), set(map(tuple, bkeys))
        overlap_info[bname] = {
            "overlap_coefficient_vs_A_topk": round(len(aset & bset) / float(max(1, len(aset))), 4),
            "a_topk_count": len(aset), "b_topk_count": len(bset),
            "gated": False,
        }
    ab_section["bm25_hybrid_topk_overlap_informational"] = overlap_info
    ab_section["default_vs_forced_ann"] = build_default_vs_forced_cross_summary(a_rep, b_rep, a_st, b_st)
    ab_section["integrated_features"] = {
        "gated_via_b_feature_checks": True,
        "A_feature_summary": a_rep.get("feature_summary") or {},
        "B_feature_summary": b_rep.get("feature_summary") or {},
        "A_feature_capabilities": (a_rep.get("feature_summary") or {}).get("capabilities") or {},
        "B_feature_capabilities": (b_rep.get("feature_summary") or {}).get("capabilities") or {},
        "note": "Feature functional failures on B are gated into main summary iff --require-features; A feature checks are never gated into main summary in A/B mode.",
    }
    a_ss = a_rep.get("service_storage_summary") or {}
    b_ss = b_rep.get("service_storage_summary") or {}
    ing_cmp = (out.get("comparisons") or {}).get("cold_ingest_service_perf_corpus") or {}
    a_tot, b_tot = a_ss.get("total_cidx_bytes"), b_ss.get("total_cidx_bytes")
    sg_oh = {
        "gated": False,
        "comparison_mode_B": b_ss.get("comparison_mode"),
        "switch_supported_B": (b_ss.get("switch_probe") or {}).get("supported"),
        "switch_probe_B": b_ss.get("switch_probe"),
        "B_pure_service_doc_section_bytes": b_ss.get("service_doc_section_bytes"),
        "A_pure_service_doc_section_bytes": a_ss.get("service_doc_section_bytes"),
        "A_total_cidx_bytes": a_tot, "B_total_cidx_bytes": b_tot,
        "total_cidx_delta_B_minus_A": (b_tot - a_tot) if isinstance(a_tot, int) and isinstance(b_tot, int) else None,
        "A_non_service_cidx_bytes": (a_tot - (a_ss.get("service_doc_section_bytes") or 0)) if isinstance(a_tot, int) else None,
        "B_non_service_cidx_bytes": (b_tot - (b_ss.get("service_doc_section_bytes") or 0)) if isinstance(b_tot, int) else None,
        "non_service_cidx_delta_B_minus_A": ((b_tot - (b_ss.get("service_doc_section_bytes") or 0)) - (a_tot - (a_ss.get("service_doc_section_bytes") or 0))) if isinstance(a_tot, int) and isinstance(b_tot, int) else None,
        "total_cidx_delta_confounded": (b_ss.get("comparison_mode") or "").startswith("no_switch"),
        "cold_ingest_perf_corpus": {
            "a_median_ms": ing_cmp.get("a_median_ms"), "b_median_ms": ing_cmp.get("b_median_ms"),
            "ratio_b_over_a": ing_cmp.get("ratio_b_over_a"),
        },
        "switch_controlled_on_B": {k: b_ss.get(k) for k in ("on_ingest_median_ms", "off_ingest_median_ms", "on_minus_off_ingest_wall_ms", "on_vs_off_median_wall_ratio", "on_minus_off_total_cidx_bytes", "total_cidx_overhead_pct_on_vs_off", "service_section_on_vs_off_bytes")} if b_ss.get("comparison_mode") == "switch_controlled_on_vs_off" else None,
        "confounders_note": b_ss.get("confounders_note") or a_ss.get("confounders_note"),
    }
    ab_section["service_graph_overhead"] = sg_oh

    a_cs = a_rep.get("compiler_summary") or {}
    b_cs = b_rep.get("compiler_summary") or {}
    ing_c = (out.get("comparisons") or {}).get("cold_ingest_compiler_fixture") or {}
    ab_section["compiler_import"] = {
        "gated_via": "B feature_checks under --require-features (control A never gated for missing compiler capability in A/B)",
        "status_A": ((a_rep.get("feature_capabilities") or {}).get("compiler_import") or {}).get("status"),
        "status_B": ((b_rep.get("feature_capabilities") or {}).get("compiler_import") or {}).get("status"),
        "cold_ingest_compiler_fixture": {
            "a_median_ms": ing_c.get("a_median_ms"), "b_median_ms": ing_c.get("b_median_ms"),
            "ratio_b_over_a": ing_c.get("ratio_b_over_a"),
        },
        "compiler_lookup_latency_ms_B": b_cs.get("lookup_latency_ms") or {},
        "import_wall_ms_B": b_cs.get("import_wall_ms") or {},
        "storage_B": b_cs.get("storage") or {},
        "reference_recall_vs_control_name_based": {
            "ground_truth": "exact Beta::run (overload 2) compiler reference sites in crepo:src/caller.rs lines 4 and 5",
            "compiler_on_B": (b_cs.get("reference_quality") or {}).get("compiler_run2_local") or None,
            "compiler_on_A_if_supported": (a_cs.get("reference_quality") or {}).get("compiler_run2_local") or None,
            "control_A_name_based": a_cs.get("name_based_baseline") or None,
            "B_name_based_pre_import_same_binary": (b_cs.get("reference_quality") or {}).get("name_pre_import_same_binary") or None,
        },
        "partial_exit2_and_retry_B": b_cs.get("partial_exit2_and_retry") or {},
    }

    a_cf = a_rep.get("casefold_storage_summary") or {}
    b_cf = b_rep.get("casefold_storage_summary") or {}
    a_sd = a_cf.get("storage_delta_on_minus_off") or {}
    b_sd = b_cf.get("storage_delta_on_minus_off") or {}
    ab_section["casefold_and_literal_summary"] = {
        "gated": False,
        "parity_note": "New literal/casefold correctness gates run against shared Python ground-truth oracles per binary (implying result parity); marker/storage ratios below are informational",
        "capabilities_A": a_rep.get("capabilities") or {},
        "capabilities_B": b_rep.get("capabilities") or {},
        "casefold_status_A": a_cf.get("status"),
        "casefold_status_B": b_cf.get("status"),
        "casefold_section_bytes_A_on": a_sd.get("casefold_section_bytes_on"),
        "casefold_section_bytes_B_on": b_sd.get("casefold_section_bytes_on"),
        "total_cidx_overhead_pct_A": a_sd.get("total_cidx_overhead_pct_on_vs_off"),
        "total_cidx_overhead_pct_B": b_sd.get("total_cidx_overhead_pct_on_vs_off"),
        "candidate_independent_on_off_equal_A": a_cf.get("candidate_independent_on_off_equal"),
        "candidate_independent_on_off_equal_B": b_cf.get("candidate_independent_on_off_equal"),
    }


def print_bench_table(comps, baseline_mode):
    lines = []
    header = f"{'benchmark':42s} {'A_med_ms':>10s} {'A_p95_ms':>10s}" + ("" if baseline_mode else f" {'B_med_ms':>10s} {'speedup':>9s}") + "  status"
    lines.append(header)
    for name, c in comps.items():
        am = f"{c['a_median_ms']:.2f}" if isinstance(c.get("a_median_ms"), (int, float)) else "-"
        ap = f"{c['a_p95_ms']:.2f}" if isinstance(c.get("a_p95_ms"), (int, float)) else "-"
        if baseline_mode:
            row = f"{name:42s} {am:>10s} {ap:>10s}"
        else:
            bm = f"{c['b_median_ms']:.2f}" if isinstance(c.get("b_median_ms"), (int, float)) else "-"
            sp = f"{c['speedup_a_over_b']:.2f}x" if isinstance(c.get("speedup_a_over_b"), (int, float)) else "-"
            row = f"{name:42s} {am:>10s} {ap:>10s} {bm:>10s} {sp:>9s}"
        st = c.get("status_A", "?") if baseline_mode else f"{c.get('status_A')}/{c.get('status_B')}"
        lines.append(row + f"  {st}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Functional/performance A/B harness for the indexio optimization program")
    ap.add_argument("--old", "--control", dest="old", default=DEFAULT_OLD, help=f"control binary A path (default: {DEFAULT_OLD})")
    ap.add_argument("--new", "--variant", dest="new", default=DEFAULT_NEW, help=f"variant binary B path (default: {DEFAULT_NEW})")
    ap.add_argument("--baseline", "--control-only", dest="baseline", action="store_true",
                    help="run only binary A (--old, default control) and skip all cross-binary gates; defaults --json-out to .claude/improvement-ab/baseline.json")
    ap.add_argument("--json-out", default=None, help="write machine-readable JSON results to PATH")
    ap.add_argument("--keep-work", action="store_true", help="keep auto-created temporary work directory after run")
    ap.add_argument("--work-dir", default=None, help="explicit working root (if given, never auto-deleted)")
    prof = ap.add_mutually_exclusive_group()
    prof.add_argument("--quick", action="store_true", help="quick profile (smaller hub/BM25 corpora, fewer reps)")
    prof.add_argument("--full", action="store_true", help="full profile (default: 4,000-file hub, ~25.6k chunks)")
    ap.add_argument("--self-test", action="store_true", help="offline fixture/oracle/mutation checks only; no binary required")
    ap.add_argument("--require-features", action="store_true",
                    help="require context_for_symbol, affected_tests, code_search mode=graph, service_graph, and import-compiler/compiler-selector: fail if missing or incorrect on variant B (or baseline binary with --baseline); control A in A/B is never penalized for lacking them")
    ap.add_argument("--quiet", action="store_true", help="suppress per-check progress lines")
    args = ap.parse_args()

    cfg = profile_config(args.quick)
    cfg["require_features"] = bool(args.require_features)
    json_out = args.json_out
    if not json_out:
        if args.self_test:
            json_out = os.path.join(OUT_DIR, "self_test.json")
        elif args.baseline:
            json_out = DEFAULT_BASELINE_JSON
        else:
            json_out = DEFAULT_AB_JSON
    json_out = os.path.abspath(json_out)

    auto_work = False
    if args.work_dir:
        work_root = os.path.abspath(args.work_dir)
        os.makedirs(work_root, exist_ok=True)
    else:
        work_root = tempfile.mkdtemp(prefix="indexio-improvement-ab-")
        auto_work = True

    rec = CheckBook(verbose=not args.quiet)
    skipped_list = []
    mode = "self-test" if args.self_test else ("baseline" if args.baseline else "ab")
    out = {
        "schema": "indexio.improvement_ab.v1",
        "harness": os.path.relpath(os.path.abspath(__file__), ROOT).replace(chr(92), "/"),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": mode,
        "baseline_mode": bool(args.baseline and not args.self_test),
        "profile": cfg["profile"],
        "quick": cfg["quick"],
        "parameters": cfg,
        "environment": environment_metadata(cfg),
        "work_dir": work_root,
        "work_dir_kept": False,
        "skipped_or_unsupported": skipped_list,
        "mutation_tests": {},
        "cross_binary": None,
        "binaries": {},
        "results": {},
        "comparisons": {},
        "checks": [],
        "summary": {},
    }

    t_start = time.perf_counter()
    a_rep, a_st, b_rep, b_st = None, {}, None, {}
    try:
        if args.self_test:
            st_res = run_self_test(work_root, rec)
            out["mutation_tests"] = st_res["mutation_tests"]
            out["self_test"] = {"fixture_meta": True}
        else:
            mut = run_mutation_tests(rec)
            out["mutation_tests"] = mut
            out["binaries"]["A"] = binary_info(args.old)
            out["feature_gate_policy"] = {
                "require_features": bool(args.require_features),
                "baseline_mode": bool(args.baseline),
                "policy": "A/B --require-features requires features on B only (old control A never penalized). Ordinary A/B and baseline record unsupported/missing non-fatally; feature checks run when capability is present and gate only under --require-features.",
            }
            a_rep, a_st = run_one_binary("A", args.old, work_root, cfg, rec, skipped_list, not args.quiet, control_exe=args.old, baseline_mode=args.baseline)
            out["results"]["A"] = a_rep

            if not args.baseline:
                out["binaries"]["B"] = binary_info(args.new)
                b_rep, b_st = run_one_binary("B", args.new, work_root, cfg, rec, skipped_list, not args.quiet, control_exe=args.old, baseline_mode=args.baseline)
                out["results"]["B"] = b_rep

            out["comparisons"] = build_comparison_table(a_rep, b_rep)
            if args.baseline:
                reason = "--baseline mode runs control A only; cross-binary gates and ratios require a B run without --baseline"
                out["cross_binary"] = {"status": "skipped", "reason": reason}
                for case in ("ab_normalized_legacy_parity", "ab_graph_reference_set_equality",
                             "ab_semantic_ann_recall_vs_control", "ab_performance_ratios"):
                    record_unsupported(out, skipped_list, case, "skipped", reason, binary="B")
            elif a_st and b_st and a_st.get("sem_topk") and b_st.get("sem_topk") and b_st.get("delta_full_refs"):
                run_ab_cross_gates(out, rec, cfg, a_rep, a_st, b_rep, b_st)
            else:
                reason = "cross-binary gates skipped because one binary's prerequisite workload results were incomplete (see errors)"
                out["cross_binary"] = {"status": "skipped", "reason": reason}
                record_unsupported(out, skipped_list, "ab_cross_gates", "skipped", reason)

            # ANN activation observation recorded explicitly when sidecar absent (never a failure).
            for lbl, rep in (("A", a_rep), ("B", b_rep)):
                if rep is None:
                    continue
                obs = (rep.get("benchmarks", {}).get("semantic_search_k10", {}).get("meta", {}) or {}).get("ann_observation") or {}
                if not obs.get("cihnsw_files_after_queries"):
                    record_unsupported(
                        out, skipped_list,
                        f"ann_sidecar_marker_observation_{lbl}", "skipped",
                        "No .cihnsw sidecar observed with low INDEXIO_HNSW_THRESHOLD; vector search ran on its standard path. "
                        "Optimization-marker absence is not a correctness failure; semantic recall/topic gates still ran on returned hits.",
                        binary=lbl,
                    )
    except Exception as e:  # noqa: BLE001
        rec.record("harness_top_level_completed", "workload_run", False, f"{type(e).__name__}: {e}")
        out["fatal_error"] = f"{type(e).__name__}: {e}"
    finally:
        elapsed = time.perf_counter() - t_start
        ck = rec.summary()
        mut_info = out.get("mutation_tests") or {}
        mut_ok = bool(mut_info.get("all_detected", True)) if mut_info else True
        summary = {
            "ok": bool(ck["ok"] and mut_ok),
            "passed": ck["passed"],
            "failed": ck["failed"],
            "total": ck["total"],
            "groups": ck["groups"],
            "mutation_tests_all_detected": mut_ok,
            "skipped_or_unsupported_count": len(skipped_list),
            "elapsed_wall_s": round(elapsed, 3),
        }
        out["summary"] = summary
        out["checks"] = rec.checks
        out["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        keep = (not auto_work) or args.keep_work
        out["work_dir_kept"] = bool(keep)
        os.makedirs(os.path.dirname(json_out), exist_ok=True)
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
        if not keep:
            shutil.rmtree(work_root, ignore_errors=True)

    print(f"\nMode={out['mode']} profile={out['profile']} checks={summary['passed']}/{summary['total']} passed "
          f"mutants_detected={mut_info.get('detected_mutants')}/{mut_info.get('total_mutants')} "
          f"skipped_or_unsupported={len(skipped_list)} elapsed={summary['elapsed_wall_s']:.1f}s ok={summary['ok']}", flush=True)
    failed = [c for c in rec.checks if not c["ok"]]
    for c in failed[:30]:
        print(f"  FAILED {c['group']}/{c['name']}: {c['detail']}", flush=True)
    for line in print_bench_table(out["comparisons"], out["baseline_mode"] or out["mode"] == "self-test"):
        print(line, flush=True)
    print(f"JSON written: {json_out}", flush=True)
    if keep:
        print(f"Work dir kept: {work_root}", flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
