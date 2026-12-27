#!/usr/bin/env python3
"""Offline regression suite for Ameli-Zero streaming loaders and gradient accumulation.

Verifies all three trainers (1B dense CUDA, 3B MoE CUDA, 3B MoE TPU):
  1. Single-shard holdout skip across row-group boundaries and epoch wraps (zero reserved leak).
  2. Multi-shard permanent exclusion of shard 0 across epoch wraps and stale resumes.
  3. Exact resumable chunk state: chunk_id + chunk_start_cursors + chunk_sha256 + seq_offset
     reproduces bit-for-bit identical next 2 batches after interruption.
  4. Static AST check confirming neither CUDA trainer multiplies gradients by inv_ga inside
     optimizer_step (guards against double gradient division).
"""

from __future__ import annotations

import ast
import hashlib
import json
import queue
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
TRAINERS = (
    "train_ameli_zero_1b_dense_cuda.py",
    "train_ameli_zero_3b_moe_cuda.py",
    "train_ameli_zero_3b_moe_tpu.py",
)


def _load_producer_cls(path: Path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Verify required stdlib modules used by StreamingTokenProducer are imported in the script itself.
    imported: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            for a in n.names:
                imported.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                imported.add(a.asname or a.name)
    for req_mod in ("hashlib", "json", "queue", "threading", "time"):
        assert req_mod in imported, f"{path.name}: missing top-level import {req_mod}"
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamingTokenProducer")
    module = ast.Module(body=[node], type_ignores=[])
    scope = dict(
        SEQ_LEN=2,
        EOS_ID=0,
        Path=Path,
        threading=threading,
        queue=queue,
        json=json,
        hashlib=hashlib,
        time=time,
        np=np,
        download_shard=lambda *a, **kw: None,
        log=lambda *x: None,
    )
    exec(compile(module, path.name, "exec"), scope)
    return scope["StreamingTokenProducer"]


def _check_single_and_multi_shard(name: str, Cls) -> dict:
    class Tokenizer:
        def encode_batch(self, texts):
            return [types.SimpleNamespace(ids=[int(x.split()[0])]) for x in texts]

    # Single-shard fixture with split row groups and empty string before reserved IDs.
    single_groups = [["", "1 text for regression checks", "2 text for regression checks"],
                     ["3 text for regression checks", "4 text for regression checks", "5 text for regression checks", "6 text for regression checks"]]

    # Multi-shard fixture: shard 0 holds reserved IDs 1..99, shards 1 and 2 hold legal IDs 101..106 and 201..206.
    multi_shards = {
        "s0.parquet": [[f"{k} text for regression checks" for k in (1, 2, 3)], [f"{k} text for regression checks" for k in (4, 5, 6)]],
        "s1.parquet": [[f"{k} text for regression checks" for k in (101, 102, 103, 104)], [f"{k} text for regression checks" for k in (105, 106, 107, 108)]],
        "s2.parquet": [[f"{k} text for regression checks" for k in (201, 202, 203, 204)], [f"{k} text for regression checks" for k in (205, 206, 207, 208)]],
    }
    accessed_shards: list[str] = []
    mode = {"kind": "single"}

    class Table:
        def __init__(self, rows):
            self.rows = rows

        def column(self, _i):
            return self

        def to_pylist(self):
            return list(self.rows)

    class Parquet:
        schema_arrow = types.SimpleNamespace(names=["text"])

        def __init__(self, p):
            if mode["kind"] == "single":
                self.groups = single_groups
            else:
                fn = Path(p).name
                sidx = int(fn.split("__")[1].split(".")[0])
                key = f"s{sidx}.parquet"
                accessed_shards.append(key)
                self.groups = multi_shards[key]
            self.num_row_groups = len(self.groups)

        def read_row_group(self, i, **_kw):
            return Table(self.groups[i])

    pq = types.ModuleType("pyarrow.parquet")
    pq.ParquetFile = Parquet
    pa = types.ModuleType("pyarrow")
    pa.parquet = pq

    with patch.dict(sys.modules, {"pyarrow": pa, "pyarrow.parquet": pq}), tempfile.TemporaryDirectory() as td:
        # 1. Single-shard cross-group + epoch wrap holdout test (skip0=3 valid non-empty texts)
        mode["kind"] = "single"
        p = Cls(Tokenizer(), Path(td), chunk_tokens=4)
        p.catalog = {"test": [{"path": "s0.parquet", "size": 1}]}
        ep0 = p._read_source_tokens("test", "dummy", "test", 3, 4)[:, 0].tolist()
        ep1 = p._read_source_tokens("test", "dummy", "test", 3, 4)[:, 0].tolist()
        reserved = {1, 2, 3}
        assert not (set(ep0) & reserved), f"{name} single-shard ep0 leak: {ep0}"
        assert not (set(ep1) & reserved), f"{name} single-shard ep1 leak: {ep1}"

        # 2. Multi-shard permanent shard-0 exclusion (even across wrap & stale shard_idx=0 resume)
        mode["kind"] = "multi"
        accessed_shards.clear()
        pm = Cls(Tokenizer(), Path(td), chunk_tokens=4, cursors={"test": {"shard_idx": 0, "rg_idx": 0, "row_off": 0, "epochs": 0}})
        pm.catalog = {"test": [{"path": f"s{i}.parquet", "size": 1} for i in range(3)]}
        m0 = pm._read_source_tokens("test", "dummy", "test", 3, 16)[:, 0].tolist()
        m1 = pm._read_source_tokens("test", "dummy", "test", 3, 16)[:, 0].tolist()
        assert "s0.parquet" not in accessed_shards, f"{name} accessed reserved shard 0: {accessed_shards}"
        assert not (set(m0 + m1) & {1, 2, 3, 4, 5, 6}), f"{name} multi-shard leak: {m0} {m1}"

        # 3. Exact resumable chunk test: uninterrupted 3 batches vs save after batch 1 and resume
        def run_one_chunk(cur, start_cid):
            pr = Cls(Tokenizer(), Path(td), chunk_tokens=16, cursors=cur, start_chunk_id=start_cid)
            pr.catalog = {"test": [{"path": f"s{i}.parquet", "size": 1} for i in range(3)]}
            pr.active_sources = [("test", "dummy", "test", 1.0, 3)]
            pr.SOURCES = pr.active_sources
            acc = []

            class StopQ:
                def put(self, val, timeout=None):
                    acc.append(val)
                    pr.stop()

            pr.q = StopQ()
            pr._run()
            if pr.err:
                raise pr.err
            return acc[0]

        ch_a, start_cur, cid_a, sha_a = run_one_chunk({}, 0)
        assert ch_a.shape[0] >= 3, f"{name} chunk too small: {ch_a.shape}"
        expected_next2 = ch_a[1:3].copy()

        # Simulate checkpoint written right after consuming batch 0 (seq_offset=1)
        ch_r, _, cid_r, sha_r = run_one_chunk(start_cur, cid_a)
        assert cid_r == cid_a and sha_r == sha_a, f"{name} chunk hash/id mismatch on resume"
        resumed_next2 = ch_r[1:3]
        assert np.array_equal(expected_next2, resumed_next2), f"{name} resumed batches differ!"

    return {
        "file": name,
        "single_ep0": ep0,
        "single_ep1": ep1,
        "multi_shards_accessed": sorted(set(accessed_shards)),
        "resume_chunk_sha": sha_a[:12],
        "resume_next2_exact": True,
    }


def _check_no_double_inv_ga(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "optimizer_step":
            arg_names = [a.arg for a in node.args.args]
            assert "inv_ga" not in arg_names, f"{path.name}: optimizer_step must not take inv_ga (got {arg_names})"
            src = ast.unparse(node)
            assert "inv_ga" not in src, f"{path.name}: inv_ga referenced inside optimizer_step"
            return
    raise AssertionError(f"{path.name}: optimizer_step not found")


def _check_stable_moe_argsort(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "argsort(flat_e, stable=True)" in text, f"{path.name}: must use argsort(flat_e, stable=True) for deterministic overflow routing"


def main() -> None:
    results = []
    for fn in TRAINERS:
        p = SRC / fn
        Cls = _load_producer_cls(p)
        results.append(_check_single_and_multi_shard(fn, Cls))
        if "cuda" in fn:
            _check_no_double_inv_ga(p)
        if fn == "train_ameli_zero_3b_moe_cuda.py":
            _check_stable_moe_argsort(p)
    print(json.dumps({"ALL_LOADER_AND_GA_TESTS_PASS": True, "results": results}, indent=2))


if __name__ == "__main__":
    main()
