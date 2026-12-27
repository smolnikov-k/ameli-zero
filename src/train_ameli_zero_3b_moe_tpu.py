#!/usr/bin/env python3
"""Ameli-Zero-3B-A0.8B v0.1: Sovereign RU+TT+EN+Code+Math Fine-Grained Sparse MoE
(Qwen3MoeForCausalLM native, 2.974B total / 766.1M active) pretrainer in pure JAX
for Kaggle TPU v5e-8 (with cross-accelerator safetensors resume support).

Six frontier methods integrated:
  1. Sovereign 49,152 RU+TT+EN+Code+Math Byte-Level BPE (loaded from Stage 0).
  2. Muon (Moonlight scaling, 5-step quintic Newton-Schulz) + AdamW.
  3. DeepSeek-V3 Aux-Loss-Free MoE load balancing (dynamic e_bias, zero infer overhead) + router z-loss.
  4. Auxiliary Multi-Token Prediction (MTP-1, lambda=0.2) for denser gradients.
  5. WSD (Warmup-Stable-Decay) schedule with resumable phase control.
  6. Blockwise int8 Muon momentum checkpointing (~15.6 GB total < 19.5 GB Kaggle cap).

CRITICAL: Never upgrade/install jax, jaxlib, libtpu, flax, or optax on Kaggle TPU v5e-8.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import queue
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Exact Qwen3MoeForCausalLM geometry (all MXU-aligned to 128)
# ---------------------------------------------------------------------------
CFG_MOE = {
    "vocab_size": 49152,
    "hidden_size": 1536,
    "num_hidden_layers": 25,       # Layer 0 dense + 24 MoE layers (3 MoE layers/chip on v5e-8)
    "mlp_only_layers": [0],
    "decoder_sparse_step": 1,
    "num_attention_heads": 12,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 4864,     # Layer 0 dense SwiGLU
    "num_experts": 32,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 768,  # Fine-grained experts (6 * 128)
    "norm_topk_prob": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
}

N_MOE_LAYERS = CFG_MOE["num_hidden_layers"] - len(CFG_MOE["mlp_only_layers"])  # 24
EOS_ID = 0
PAD_ID = 3
SEQ_LEN = 4096
CE_CHUNK_TOKENS = 512
EXPERT_CAPACITY_FACTOR = 1.25
ROUTER_Z_LOSS_COEFF = 1e-3
LOGIT_Z_LOSS_COEFF = 1e-4
MTP_WEIGHT = 0.2
E_BIAS_GAMMA = 1e-3

# Muon / AdamW defaults
MUON_BETA = 0.95
MUON_WD = 0.1
ADAM_B1 = 0.9
ADAM_B2 = 0.95
ADAM_EPS = 1e-8
EMBED_WD = 0.1
CLIP_NORM = 1.0


def ensure_safe_packages() -> None:
    needed = []
    for mod, pkg in [("tokenizers", "tokenizers"), ("pyarrow", "pyarrow"), ("safetensors", "safetensors")]:
        try:
            __import__(mod)
        except Exception:
            needed.append(pkg)
    if needed:
        log(f"Installing safe non-JAX packages: {needed}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *needed], check=True)


# ---------------------------------------------------------------------------
# Blockwise int8 Muon momentum pack/unpack + zero-dependency Safetensors I/O
# ---------------------------------------------------------------------------
def quantize_int8_block(arr, block: int = 128):
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    orig_shape = f32.shape
    assert f32.size % block == 0, f"Size {f32.size} not divisible by block={block}"
    blocks = f32.reshape(-1, block)
    mx = np.max(np.abs(blocks), axis=1)
    scales = (mx / 127.0).astype("<f2")
    safe = np.where(scales.astype(np.float32) > 0, scales.astype(np.float32), 1.0)[:, None]
    q = np.clip(np.rint(blocks / safe), -127, 127).astype(np.int8)
    return q.reshape(orig_shape), scales.reshape(orig_shape[:-1] + (orig_shape[-1] // block,))


def dequantize_int8_block(q_int8, scales_fp16, block: int = 128):
    import numpy as np

    orig_shape = q_int8.shape
    qb = np.ascontiguousarray(q_int8, dtype=np.float32).reshape(-1, block)
    sb = np.ascontiguousarray(scales_fp16, dtype=np.float32).reshape(-1, 1)
    return (qb * sb).reshape(orig_shape)


EXPERT_4D_KEYS = frozenset({
    "moe_layers.e_gate_proj",
    "moe_layers.e_up_proj",
    "moe_layers.e_down_proj",
})


def jnp_quantize_int8_block(arr, block: int = 128):
    import jax.numpy as jnp

    orig_shape = arr.shape
    blocks = arr.astype(jnp.float32).reshape(-1, block)
    mx = jnp.max(jnp.abs(blocks), axis=1)
    scales = (mx / 127.0).astype(jnp.float16)
    safe = jnp.where(scales.astype(jnp.float32) > 0, scales.astype(jnp.float32), 1.0)[:, None]
    q = jnp.clip(jnp.rint(blocks / safe), -127.0, 127.0).astype(jnp.int8)
    return q.reshape(orig_shape), scales.reshape(orig_shape[:-1] + (orig_shape[-1] // block,))


def jnp_dequantize_int8_block(q_int8, scales_fp16, block: int = 128):
    import jax.numpy as jnp

    orig_shape = q_int8.shape
    qb = q_int8.astype(jnp.float32).reshape(-1, block)
    sb = scales_fp16.astype(jnp.float32).reshape(-1, 1)
    return (qb * sb).reshape(orig_shape)


def _to_bf16_bytes(np_arr) -> tuple[bytes, list[int]]:
    import numpy as np

    if np_arr.dtype.itemsize == 2 and "bfloat" in str(np_arr.dtype).lower():
        u16 = np.ascontiguousarray(np_arr).view("<u2")
        return u16.tobytes(), [int(s) for s in np_arr.shape]
    f32 = np.ascontiguousarray(np_arr, dtype="<f4")
    u32 = f32.view("<u4")
    l = (u32 >> np.uint32(16)) & np.uint32(1)
    u32_r = u32 + np.uint32(0x7FFF) + l
    bf = (u32_r >> np.uint32(16)).astype("<u2")
    is_nan = np.isnan(f32)
    if np.any(is_nan):
        bf = np.where(is_nan, np.uint16(0x7FC0), bf)
    return bf.tobytes(), [int(s) for s in f32.shape]


def save_safetensors(path: Path, tensors: dict[str, tuple[Any, str]], metadata: dict[str, str] | None = None) -> int:
    """Save dict[name -> (array, dtype_tag)] where dtype_tag in {BF16, F32, F16, I8}."""
    import numpy as np

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr, dtag = tensors[name]
        np_arr = np.asarray(arr)
        if dtag == "BF16":
            raw, shape = _to_bf16_bytes(np_arr)
        elif dtag == "F32":
            a = np.ascontiguousarray(np_arr, dtype="<f4")
            raw, shape = a.tobytes(), [int(s) for s in a.shape]
        elif dtag == "F16":
            a = np.ascontiguousarray(np_arr, dtype="<f2")
            raw, shape = a.tobytes(), [int(s) for s in a.shape]
        elif dtag == "I8":
            a = np.ascontiguousarray(np_arr, dtype=np.int8)
            raw, shape = a.tobytes(), [int(s) for s in a.shape]
        else:
            raise ValueError(f"Unsupported dtype tag: {dtag}")
        header[name] = {"dtype": dtag, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)

    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for ch in chunks:
            fh.write(ch)
    tmp.replace(path)
    return path.stat().st_size


def load_safetensors_raw(path: Path) -> dict[str, Any]:
    """Read raw safetensors (supports F32, F16, I8, BF16) without external torch dependency."""
    import numpy as np

    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, Any] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt, shape, (s, e) = meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]
            fh.seek(base + s)
            raw = fh.read(e - s)
            if dt == "F32":
                out[k] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "F16":
                out[k] = np.frombuffer(raw, dtype="<f2").reshape(shape).copy()
            elif dt == "I8":
                out[k] = np.frombuffer(raw, dtype=np.int8).reshape(shape).copy()
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype("<u4")
                out[k] = (u16 << np.uint32(16)).view("<f4").reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
        return out


# ---------------------------------------------------------------------------
# Streaming background CPU pre-tokenizer for multi-shard ungated HF corpora
# ---------------------------------------------------------------------------
UA = {"User-Agent": "ameli-zero-3b-moe/0.1"}


def hf_list_parquets(repo: str, subdir: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}".rstrip("/")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            pqs = sorted([x for x in items if x.get("path", "").endswith((".parquet", ".jsonl"))], key=lambda x: x["path"])
            assert pqs
            return pqs
        except Exception as exc:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def download_shard(repo: str, rel_path: str, dest: Path, expected_size: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while True:
                    buf = resp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise IOError("size mismatch")
            tmp.replace(dest)
            return dest
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError("unreachable")


class StreamingTokenProducer:
    """Downloads multi-shard ungated HF parquets and yields shuffled 250M-token buffers."""

    # (alias, repo, subdir, mix_weight, skip_docs_shard0)
    SOURCES = [
        ("ru", "HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train", 0.32, 0),
        ("en_edu", "HuggingFaceFW/fineweb-edu", "sample/10BT", 0.17, 6000),
        ("en_cosmo", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.08, 0),
        ("code_web", "OpenCoder-LLM/opc-fineweb-code-corpus", "data", 0.10, 6000),
        ("code_algo", "OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", 0.065, 0),
        ("code_snip", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", 0.065, 0),
        ("math", "HuggingFaceTB/finemath", "finemath-4plus", 0.12, 6000),
        ("tt", "HuggingFaceFW/fineweb-2", "data/tat_Cyrl/train", 0.08, 0),
    ]

    SOURCES_ANNEAL = [
        ("ru_wiki", "wikimedia/wikipedia", "20231101.ru", 0.14, 0),
        ("ru", "HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train", 0.12, 0),
        ("tt_wiki", "wikimedia/wikipedia", "20231101.tt", 0.06, 0),
        ("tt", "HuggingFaceFW/fineweb-2", "data/tat_Cyrl/train", 0.04, 0),
        ("en_cosmo", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.16, 0),
        ("en_edu", "HuggingFaceFW/fineweb-edu", "sample/10BT", 0.06, 6000),
        ("code_algo", "OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", 0.12, 0),
        ("code_snip", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", 0.10, 0),
        ("math", "HuggingFaceTB/finemath", "finemath-4plus", 0.20, 6000),
    ]

    def __init__(
        self,
        tok: Any,
        cache_dir: Path,
        chunk_tokens: int,
        cursors: dict[str, Any] | None = None,
        seed: int = 20261227,
        phase: str = "pretrain",
        seq_len: int = SEQ_LEN,
        start_chunk_id: int = 0,
    ):
        self.tok = tok
        self.cache_dir = cache_dir
        self.chunk_tokens = chunk_tokens
        self.seed = seed
        self.phase = phase
        self.seq_len = int(seq_len)
        self.chunk_id = int(start_chunk_id)
        self.active_sources = self.SOURCES_ANNEAL if phase == "anneal" else self.SOURCES
        self.cursors: dict[str, dict[str, int]] = json.loads(json.dumps(cursors)) if cursors else {}
        self.catalog: dict[str, list[dict[str, Any]]] = {}
        self.q: queue.Queue[tuple[Any, dict[str, dict[str, int]], int, str]] = queue.Queue(maxsize=3)
        self.stop_evt = threading.Event()
        self.err: Exception | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_evt.set()

    def next_chunk(self):
        while True:
            if self.err is not None:
                raise self.err
            try:
                return self.q.get(timeout=2.0)
            except queue.Empty:
                continue

    def _read_source_tokens(self, alias: str, repo: str, subdir: str, skip0: int, target_tokens: int):
        import numpy as np
        import pyarrow.parquet as pq

        if alias not in self.catalog:
            self.catalog[alias] = hf_list_parquets(repo, subdir)
        files = self.catalog[alias]
        # For multi-shard sources with validation holdout on shard 0, exclude shard 0 permanently.
        min_shard = 1 if (skip0 > 0 and len(files) > 1) else 0
        cur = self.cursors.setdefault(alias, {"shard_idx": min_shard, "rg_idx": 0, "row_off": 0, "epochs": 0, "skipped_valid": 0})
        cur.setdefault("skipped_valid", 0)
        if cur["shard_idx"] < min_shard or cur["shard_idx"] >= len(files):
            cur["shard_idx"] = min_shard
            cur["rg_idx"] = 0
            cur["row_off"] = 0
            cur["skipped_valid"] = 0
        chunks = []
        total = 0

        while total < target_tokens and not self.stop_evt.is_set():
            s_idx = cur["shard_idx"]
            if s_idx < min_shard:
                s_idx = min_shard
                cur["shard_idx"] = min_shard
                cur["rg_idx"] = 0
                cur["row_off"] = 0
                cur["skipped_valid"] = 0
            item = files[s_idx]
            ext = ".jsonl" if item["path"].endswith(".jsonl") else ".parquet"
            dest = self.cache_dir / f"{alias}__{s_idx}{ext}"
            download_shard(repo, item["path"], dest, item.get("size"))
            if ext == ".jsonl":
                if s_idx == 0 and cur["rg_idx"] == 0 and cur["row_off"] == 0:
                    cur["skipped_valid"] = 0
                raw_lines = []
                with dest.open("r", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            o = json.loads(ln)
                        except Exception:
                            continue
                        tv = o.get("text") or o.get("content")
                        raw_lines.append(tv if isinstance(tv, str) else "")
                batch = []
                i = cur["row_off"]
                while i < len(raw_lines) and total < target_tokens:
                    t = raw_lines[i]
                    i += 1
                    if not t or not t.strip():
                        continue
                    if s_idx == 0 and skip0 > 0 and cur["skipped_valid"] < skip0:
                        cur["skipped_valid"] += 1
                        continue
                    if len(t) < 20:
                        continue
                    batch.append(t)
                    if len(batch) >= 2048:
                        encs = self.tok.encode_batch(batch)
                        buf = []
                        for e in encs:
                            buf.extend(e.ids)
                            buf.append(EOS_ID)
                        arr = np.asarray(buf, dtype=np.uint16)
                        chunks.append(arr)
                        total += arr.size
                        batch.clear()
                if batch and total < target_tokens:
                    encs = self.tok.encode_batch(batch)
                    buf = []
                    for e in encs:
                        buf.extend(e.ids)
                        buf.append(EOS_ID)
                    arr = np.asarray(buf, dtype=np.uint16)
                    chunks.append(arr)
                    total += arr.size
                if i < len(raw_lines):
                    cur["row_off"] = i
                    continue
                cur["shard_idx"] += 1
                if cur["shard_idx"] >= len(files):
                    cur["shard_idx"] = min_shard
                    cur["epochs"] += 1
                cur["rg_idx"] = 0
                cur["row_off"] = 0
                cur["skipped_valid"] = 0
                if dest.exists() and len(files) > 1:
                    dest.unlink()
                continue
            pf = pq.ParquetFile(dest)
            cols = pf.schema_arrow.names
            tcol = "text" if "text" in cols else ("content" if "content" in cols else cols[0])
            if s_idx == 0 and cur["rg_idx"] == 0 and cur["row_off"] == 0:
                cur["skipped_valid"] = 0

            while cur["rg_idx"] < pf.num_row_groups and total < target_tokens:
                tbl = pf.read_row_group(cur["rg_idx"], columns=[tcol])
                texts = tbl.column(0).to_pylist()
                batch: list[str] = []
                i = cur["row_off"]
                while i < len(texts) and total < target_tokens:
                    t = texts[i]
                    i += 1
                    if not isinstance(t, str) or not t.strip():
                        continue
                    if s_idx == 0 and skip0 > 0 and cur["skipped_valid"] < skip0:
                        cur["skipped_valid"] += 1
                        continue
                    if len(t) < 20:
                        continue
                    batch.append(t)
                    if len(batch) >= 2048:
                        encs = self.tok.encode_batch(batch)
                        buf: list[int] = []
                        for e in encs:
                            buf.extend(e.ids)
                            buf.append(EOS_ID)
                        arr = np.asarray(buf, dtype=np.uint16)
                        chunks.append(arr)
                        total += arr.size
                        batch.clear()
                if batch and total < target_tokens:
                    encs = self.tok.encode_batch(batch)
                    buf = []
                    for e in encs:
                        buf.extend(e.ids)
                        buf.append(EOS_ID)
                    arr = np.asarray(buf, dtype=np.uint16)
                    chunks.append(arr)
                    total += arr.size
                if i < len(texts):
                    cur["row_off"] = i
                else:
                    cur["rg_idx"] += 1
                    cur["row_off"] = 0

            if cur["rg_idx"] >= pf.num_row_groups:
                cur["shard_idx"] += 1
                if cur["shard_idx"] >= len(files):
                    cur["shard_idx"] = min_shard
                    cur["epochs"] += 1
                cur["rg_idx"] = 0
                cur["row_off"] = 0
                cur["skipped_valid"] = 0
                # Delete finished shard to keep /tmp tidy.
                try:
                    if dest.exists() and len(files) > 1:
                        dest.unlink()
                except Exception:
                    pass

        if not chunks:
            return np.zeros((0, self.seq_len), dtype=np.uint16)
        cat = np.concatenate(chunks, axis=0)
        n_seqs = cat.size // self.seq_len
        return cat[: n_seqs * self.seq_len].reshape(n_seqs, self.seq_len)

    def _run(self) -> None:
        import numpy as np

        try:
            while not self.stop_evt.is_set():
                t_c = time.time()
                cid = self.chunk_id
                start_cursors = json.loads(json.dumps(self.cursors))
                parts = []
                for alias, repo, subdir, weight, skip0 in self.active_sources:
                    tgt = int(self.chunk_tokens * weight)
                    seqs = self._read_source_tokens(alias, repo, subdir, skip0, tgt)
                    parts.append(seqs)
                all_seqs = np.concatenate(parts, axis=0)
                rng = np.random.default_rng(self.seed + cid)
                all_seqs = all_seqs[rng.permutation(all_seqs.shape[0])]
                chunk_sha = hashlib.sha256(all_seqs.tobytes()).hexdigest()
                log(f"STREAM chunk={cid} ready: {all_seqs.shape[0]} seqs ({all_seqs.size / 1e6:.1f}M tok) sha={chunk_sha[:12]} in {time.time() - t_c:.1f}s")
                self.chunk_id += 1
                while not self.stop_evt.is_set():
                    try:
                        self.q.put((all_seqs, start_cursors, cid, chunk_sha), timeout=2.0)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self.err = exc


# ---------------------------------------------------------------------------
# Pure-JAX Qwen3MoeForCausalLM + Aux-Loss-Free + MTP-1 + Muon/AdamW
# ---------------------------------------------------------------------------
def build_rope_cache(seq_len: int, head_dim: int, theta: float):
    import jax.numpy as jnp

    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    freqs = jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def apply_hf_rope(x, cos, sin):
    import jax.numpy as jnp

    xf = x.astype(jnp.float32)
    h = xf.shape[-1] // 2
    rot = jnp.concatenate([-xf[..., h:], xf[..., :h]], axis=-1)
    return (xf * cos + rot * sin).astype(x.dtype)


def rms_norm(x, w, eps: float):
    import jax
    import jax.numpy as jnp

    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * w.astype(jnp.float32)).astype(x.dtype)


def chunked_causal_attn(q, k, v, q_chunk: int = 512):
    import jax
    import jax.numpy as jnp

    B, T, Hq, D = q.shape
    rep = Hq // k.shape[2]
    kt = jnp.transpose(jnp.repeat(k, rep, axis=2), (0, 2, 1, 3))
    vt = jnp.transpose(jnp.repeat(v, rep, axis=2), (0, 2, 1, 3))
    qt = jnp.transpose(q, (0, 2, 1, 3))
    q_chunk = min(q_chunk, T)
    n_q = T // q_chunk
    scale = 1.0 / math.sqrt(float(D))
    k_pos = jnp.arange(T)[None, :]

    def body(_, q_i):
        qc, qi = q_i
        sc = jnp.einsum("bhqd,bhkd->bhqk", qc.astype(jnp.float32), kt.astype(jnp.float32)) * scale
        mask = k_pos <= (qi * q_chunk + jnp.arange(q_chunk)[:, None])
        sc = jnp.where(mask[None, None, :, :], sc, -1e30)
        p = jnp.exp(sc - jnp.max(sc, axis=-1, keepdims=True))
        p = p / jnp.sum(p, axis=-1, keepdims=True)
        return None, jnp.einsum("bhqk,bhkd->bhqd", p.astype(jnp.bfloat16), vt)

    qt_c = jnp.transpose(qt.reshape(B, Hq, n_q, q_chunk, D), (2, 0, 1, 3, 4))
    _, outs = jax.lax.scan(body, None, (qt_c, jnp.arange(n_q)))
    return jnp.transpose(jnp.transpose(outs, (1, 2, 0, 3, 4)).reshape(B, Hq, T, D), (0, 2, 1, 3))


def probe_attn_backend() -> str:
    import jax
    import jax.numpy as jnp

    q = jnp.ones((1, 256, 12, 128), dtype=jnp.bfloat16) * 0.01
    k = jnp.ones((1, 256, 4, 128), dtype=jnp.bfloat16) * 0.01
    v = jnp.ones((1, 256, 4, 128), dtype=jnp.bfloat16) * 0.01
    if hasattr(jax.nn, "dot_product_attention"):
        for mode in ("dpa_gqa", "dpa_mha"):
            try:
                @jax.jit
                def fn(qq, kk, vv):
                    def lf(a, b, c):
                        if mode == "dpa_mha":
                            b = jnp.repeat(b, 3, axis=2)
                            c = jnp.repeat(c, 3, axis=2)
                        return jnp.sum(jax.nn.dot_product_attention(a, b, c, is_causal=True).astype(jnp.float32))
                    return jax.value_and_grad(lf, argnums=(0, 1, 2))(qq, kk, vv)
                val, grads = fn(q, k, v)
                val.block_until_ready()
                if bool(jnp.isfinite(val)) and all(bool(jnp.all(jnp.isfinite(g))) for g in grads):
                    log(f"Attention probe PASS: {mode}")
                    return mode
            except Exception as exc:
                log(f"Attention probe {mode} failed: {exc}")
    log("Attention fallback: chunked_causal")
    return "chunked_causal"


def run_attn(q, k, v, backend: str):
    import jax
    import jax.numpy as jnp

    if backend == "dpa_gqa":
        return jax.nn.dot_product_attention(q, k, v, is_causal=True)
    if backend == "dpa_mha":
        rep = q.shape[2] // k.shape[2]
        return jax.nn.dot_product_attention(q, jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2), is_causal=True)
    return chunked_causal_attn(q, k, v)


def count_params(tree) -> int:
    import jax

    return sum(int(x.size) for x in jax.tree_util.tree_leaves(tree))


def init_moe_params(seed: int = 20261227) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (params_pytree, e_bias_initial [24, E])."""
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(seed)
    H = CFG_MOE["hidden_size"]
    Hq = CFG_MOE["num_attention_heads"]
    Hkv = CFG_MOE["num_key_value_heads"]
    D = CFG_MOE["head_dim"]
    F_d = CFG_MOE["intermediate_size"]
    E = CFG_MOE["num_experts"]
    Fe = CFG_MOE["moe_intermediate_size"]
    V = CFG_MOE["vocab_size"]
    L = CFG_MOE["num_hidden_layers"]
    q_dim, kv_dim = Hq * D, Hkv * D
    std = 0.02
    res_std = std / math.sqrt(2.0 * L)

    def nrm(shape, s):
        nonlocal key
        key, sk = jax.random.split(key)
        return jax.random.normal(sk, shape, dtype=jnp.float32) * s

    def attn_block(prefix_layers: int):
        return {
            "input_ln": jnp.ones((prefix_layers, H), dtype=jnp.float32),
            "post_ln": jnp.ones((prefix_layers, H), dtype=jnp.float32),
            "q_norm": jnp.ones((prefix_layers, D), dtype=jnp.float32),
            "k_norm": jnp.ones((prefix_layers, D), dtype=jnp.float32),
            "q_proj": nrm((prefix_layers, q_dim, H), std),
            "k_proj": nrm((prefix_layers, kv_dim, H), std),
            "v_proj": nrm((prefix_layers, kv_dim, H), std),
            "o_proj": nrm((prefix_layers, H, q_dim), res_std),
        }

    # Exact HF Qwen3MoeForCausalLM backbone (2,974,370,560 params).
    l0 = {
        "input_ln": jnp.ones((H,), dtype=jnp.float32),
        "post_ln": jnp.ones((H,), dtype=jnp.float32),
        "q_norm": jnp.ones((D,), dtype=jnp.float32),
        "k_norm": jnp.ones((D,), dtype=jnp.float32),
        "q_proj": nrm((q_dim, H), std),
        "k_proj": nrm((kv_dim, H), std),
        "v_proj": nrm((kv_dim, H), std),
        "o_proj": nrm((H, q_dim), res_std),
        "gate_proj": nrm((F_d, H), std),
        "up_proj": nrm((F_d, H), std),
        "down_proj": nrm((H, F_d), res_std),
    }
    moe_layers = attn_block(N_MOE_LAYERS)
    moe_layers.update({
        "router_w": nrm((N_MOE_LAYERS, E, H), std),
        "e_gate_proj": nrm((N_MOE_LAYERS, E, Fe, H), std),
        "e_up_proj": nrm((N_MOE_LAYERS, E, Fe, H), std),
        "e_down_proj": nrm((N_MOE_LAYERS, E, H, Fe), res_std),
    })

    # Lightweight auxiliary MTP-1 head (predicts t+2; exported separately).
    mtp = {
        "h_norm": jnp.ones((H,), dtype=jnp.float32),
        "e_norm": jnp.ones((H,), dtype=jnp.float32),
        "eh_proj": nrm((H, 2 * H), std),
        "input_ln": jnp.ones((H,), dtype=jnp.float32),
        "post_ln": jnp.ones((H,), dtype=jnp.float32),
        "q_norm": jnp.ones((D,), dtype=jnp.float32),
        "k_norm": jnp.ones((D,), dtype=jnp.float32),
        "q_proj": nrm((q_dim, H), std),
        "k_proj": nrm((kv_dim, H), std),
        "v_proj": nrm((kv_dim, H), std),
        "o_proj": nrm((H, q_dim), res_std),
        "gate_proj": nrm((F_d, H), std),
        "up_proj": nrm((F_d, H), std),
        "down_proj": nrm((H, F_d), res_std),
        "out_norm": jnp.ones((H,), dtype=jnp.float32),
    }

    params = {
        "embed_tokens": nrm((V, H), std),
        "final_norm": jnp.ones((H,), dtype=jnp.float32),
        "layer0": l0,
        "moe_layers": moe_layers,
        "mtp": mtp,
    }
    e_bias = jnp.zeros((N_MOE_LAYERS, E), dtype=jnp.float32)
    return params, e_bias


def gqa_attn_step(h, w, cos_b, sin_b, attn_backend: str):
    eps = CFG_MOE["rms_norm_eps"]
    Hq, Hkv, D = CFG_MOE["num_attention_heads"], CFG_MOE["num_key_value_heads"], CFG_MOE["head_dim"]
    import jax.numpy as jnp

    r = rms_norm(h, w["input_ln"], eps)
    B, T, _ = r.shape
    q = (r @ w["q_proj"].astype(jnp.bfloat16).T).reshape(B, T, Hq, D)
    k = (r @ w["k_proj"].astype(jnp.bfloat16).T).reshape(B, T, Hkv, D)
    v = (r @ w["v_proj"].astype(jnp.bfloat16).T).reshape(B, T, Hkv, D)
    q = apply_hf_rope(rms_norm(q, w["q_norm"], eps), cos_b, sin_b)
    k = apply_hf_rope(rms_norm(k, w["k_norm"], eps), cos_b, sin_b)
    ao = run_attn(q, k, v, attn_backend).reshape(B, T, Hq * D)
    return h + (ao @ w["o_proj"].astype(jnp.bfloat16).T)


def dense_mlp_step(h, w):
    import jax
    import jax.numpy as jnp

    r = rms_norm(h, w["post_ln"], CFG_MOE["rms_norm_eps"])
    g = r @ w["gate_proj"].astype(jnp.bfloat16).T
    u = r @ w["up_proj"].astype(jnp.bfloat16).T
    return h + ((jax.nn.silu(g) * u) @ w["down_proj"].astype(jnp.bfloat16).T)


def moe_ffn_single_seq(r_seq, lw, eb_layer):
    """Static-shape capacity-factor MoE dispatch for 1 sequence [T, H].
    Uses DeepSeek-V3 Aux-Loss-Free routing (biased top-K selection, unbiased renorm gating).
    """
    import jax
    import jax.numpy as jnp

    T, H = r_seq.shape
    E = CFG_MOE["num_experts"]
    K = CFG_MOE["num_experts_per_tok"]
    cap = int(math.ceil(T * K * EXPERT_CAPACITY_FACTOR / E))

    r_logits = (r_seq @ lw["router_w"].astype(jnp.bfloat16).T).astype(jnp.float32)  # [T, E]
    lse = jax.nn.logsumexp(r_logits, axis=-1)
    r_zloss = jnp.mean(lse * lse)
    probs = jax.nn.softmax(r_logits, axis=-1)
    biased = probs + jax.lax.stop_gradient(eb_layer)[None, :]
    _, top_idx = jax.lax.top_k(biased, K)  # [T, K]
    gate_w = jnp.take_along_axis(probs, top_idx, axis=-1)
    gate_w = gate_w / (jnp.sum(gate_w, axis=-1, keepdims=True) + 1e-9)

    flat_e = top_idx.reshape(-1)  # [M = T*K]
    flat_w = gate_w.reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(T), K)
    mask_flat = jax.nn.one_hot(flat_e, E, dtype=jnp.int32)  # [M, E]
    actual_load = jnp.sum(mask_flat.astype(jnp.float32), axis=0) / float(T * K)
    pos_in_e = jnp.sum(jnp.cumsum(mask_flat, axis=0) * mask_flat, axis=-1) - 1
    keep = pos_in_e < cap
    slot = jnp.where(keep, pos_in_e, 0)

    x_tok = jnp.where(keep[:, None], r_seq[flat_tok], jnp.bfloat16(0.0))
    x_in = jnp.zeros((E, cap, H), dtype=jnp.bfloat16).at[flat_e, slot].add(x_tok)

    wg = lw["e_gate_proj"].astype(jnp.bfloat16)
    wu = lw["e_up_proj"].astype(jnp.bfloat16)
    wd = lw["e_down_proj"].astype(jnp.bfloat16)
    g = jnp.einsum("ech,efh->ecf", x_in, wg)
    u = jnp.einsum("ech,efh->ecf", x_in, wu)
    y_e = jnp.einsum("ecf,ehf->ech", jax.nn.silu(g) * u, wd)

    y_sel = y_e[flat_e, slot] * jnp.where(keep, flat_w, 0.0).astype(jnp.bfloat16)[:, None]
    out = jnp.zeros((T, H), dtype=jnp.bfloat16).at[flat_tok].add(y_sel)
    return out, r_zloss, actual_load


def forward_moe_backbone(params, e_bias, input_ids, cos_t, sin_t, attn_backend: str):
    import jax
    import jax.numpy as jnp

    eps = CFG_MOE["rms_norm_eps"]
    embed_bf16 = params["embed_tokens"].astype(jnp.bfloat16)
    x = jnp.take(embed_bf16, input_ids, axis=0)  # [B, T, H]
    cos_b = cos_t[None, :, None, :]
    sin_b = sin_t[None, :, None, :]

    # Layer 0 (dense SwiGLU warmup layer).
    x = gqa_attn_step(x, params["layer0"], cos_b, sin_b, attn_backend)
    x = dense_mlp_step(x, params["layer0"])

    # Layers 1..24 (sparse MoE scanned with remat).
    @jax.checkpoint
    def moe_layer_fn(h, layer_and_bias):
        lw, eb = layer_and_bias
        h = gqa_attn_step(h, lw, cos_b, sin_b, attn_backend)
        r = rms_norm(h, lw["post_ln"], eps)
        # Scan over batch dim to bound temporary [E, cap, H] expert buffers.
        def seq_body(_, r_seq):
            return None, moe_ffn_single_seq(r_seq, lw, eb)
        _, (y_b, z_b, ld_b) = jax.lax.scan(seq_body, None, r)
        h = h + y_b
        return h, (jnp.mean(z_b), jnp.mean(ld_b, axis=0))

    x, (z_layers, load_layers) = jax.lax.scan(moe_layer_fn, x, (params["moe_layers"], e_bias))
    h_pre_norm = x
    h_norm = rms_norm(x, params["final_norm"], eps)
    return h_norm, h_pre_norm, embed_bf16, jnp.mean(z_layers), load_layers


def chunked_ce_z(hidden, targets, valid_mask, embed_bf16):
    import jax
    import jax.numpy as jnp

    B, T, H = hidden.shape
    c = min(CE_CHUNK_TOKENS, T)
    n_c = T // c
    h_c = jnp.transpose(hidden.reshape(B, n_c, c, H), (1, 0, 2, 3))
    t_c = jnp.transpose(targets.reshape(B, n_c, c), (1, 0, 2))
    m_c = valid_mask.reshape(n_c, c)

    @jax.checkpoint
    def ce_body(carry, htm):
        cs, zs, ms = carry
        hc, tc, mc = htm
        logits = (hc @ embed_bf16.T).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        tgt = jnp.take_along_axis(logits, tc[..., None], axis=-1)[..., 0]
        return (cs + jnp.sum((lse - tgt) * mc[None, :]), zs + jnp.sum((lse * lse) * mc[None, :]), ms + jnp.sum(mc) * float(B)), None

    (cs, zs, ms), _ = jax.lax.scan(ce_body, (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)), (h_c, t_c, m_c))
    return cs / jnp.maximum(ms, 1.0), zs / jnp.maximum(ms, 1.0)


def compute_moe_loss(params, e_bias, seqs, cos_t, sin_t, attn_backend: str, use_mtp: bool = True):
    import jax
    import jax.numpy as jnp

    h_norm, h_pre, emb_bf16, r_zloss, load_layers = forward_moe_backbone(params, e_bias, seqs, cos_t, sin_t, attn_backend)
    B, T = seqs.shape
    tgt1 = jnp.roll(seqs, -1, axis=1)
    m1 = (jnp.arange(T) < (T - 1)).astype(jnp.float32)
    ce1, z1 = chunked_ce_z(h_norm, tgt1, m1, emb_bf16)

    if use_mtp:
        mw = params["mtp"]
        emb_next = jnp.take(emb_bf16, tgt1, axis=0)
        cat = jnp.concatenate([rms_norm(h_pre, mw["h_norm"], CFG_MOE["rms_norm_eps"]), rms_norm(emb_next, mw["e_norm"], CFG_MOE["rms_norm_eps"])], axis=-1)
        hm = cat @ mw["eh_proj"].astype(jnp.bfloat16).T
        cos_b = cos_t[None, :, None, :]
        sin_b = sin_t[None, :, None, :]
        hm = gqa_attn_step(hm, mw, cos_b, sin_b, attn_backend)
        hm = dense_mlp_step(hm, mw)
        hm = rms_norm(hm, mw["out_norm"], CFG_MOE["rms_norm_eps"])
        tgt2 = jnp.roll(seqs, -2, axis=1)
        m2 = (jnp.arange(T) < (T - 2)).astype(jnp.float32)
        ce2, _ = chunked_ce_z(hm, tgt2, m2, emb_bf16)
    else:
        ce2 = jnp.float32(0.0)

    total = ce1 + MTP_WEIGHT * ce2 + LOGIT_Z_LOSS_COEFF * z1 + ROUTER_Z_LOSS_COEFF * r_zloss
    return total, (ce1, ce2, z1, r_zloss, load_layers)


def newton_schulz_5(G):
    import jax.numpy as jnp

    a, b, c = 3.4445, -4.7750, 2.0315
    Xf = G.astype(jnp.float32)
    X = (Xf / (jnp.linalg.norm(Xf) + 1e-7)).astype(jnp.bfloat16)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if tr:
        X = X.T
    return X.astype(jnp.float32)


def is_muon_key(path_tuple: tuple[str, ...]) -> bool:
    leaf = path_tuple[-1]
    return leaf in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "e_gate_proj", "e_up_proj", "e_down_proj", "eh_proj"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", default="/kaggle/input/ameli-zero-stage-0-tokenizer-val/tokenizer")
    ap.add_argument("--val-dir", default="/kaggle/input/ameli-zero-stage-0-tokenizer-val/val_tokens")
    ap.add_argument("--resume-dir", default="")
    ap.add_argument("--work-dir", default="/kaggle/working")
    ap.add_argument("--cache-dir", default="/tmp/zero_stream")
    ap.add_argument("--low-mem-single-chip", action="store_true", default=None)
    ap.add_argument("--phase", choices=["pretrain", "anneal"], default="pretrain")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--rope-theta", type=float, default=CFG_MOE["rope_theta"])
    ap.add_argument("--global-batch-seqs", type=int, default=64)
    ap.add_argument("--microbatch-global", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--lr-muon", type=float, default=1e-3)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--chunk-tokens", type=int, default=50_000_000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-hours", type=float, default=7.8)
    ap.add_argument("--cpu-self-test", action="store_true")
    args = ap.parse_args()

    if args.cpu_self_test:
        import tempfile
        import numpy as np
        rng = np.random.default_rng(42)
        w = rng.standard_normal((2, 4, 256), dtype=np.float32) * 0.5
        q8, sc = quantize_int8_block(w, block=128)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "rt.safetensors"
            save_safetensors(sp, {"mm_q.x": (q8, "I8"), "mm_s.x": (sc, "F16"), "p.x": (w, "F32")})
            ld = load_safetensors_raw(sp)
            w_rec = dequantize_int8_block(ld["mm_q.x"], ld["mm_s.x"], block=128)
            err = float(np.max(np.abs(w - w_rec)))
            assert err < 0.02, f"int8 round-trip error too high: {err}"
            assert float(np.max(np.abs(w - ld["p.x"]))) == 0.0
        print(f"CPU_SELF_TEST_PASS max_int8_err={err:.6f}")
        return

    ensure_safe_packages()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tokenizers import Tokenizer

    devs = jax.devices()
    n_devs = len(devs)
    assert n_devs >= 1 and devs[0].platform == "tpu", f"Need >=1 TPU device, got {devs}"
    dev_kind = str(getattr(devs[0], "device_kind", ""))
    low_mem_single_chip = args.low_mem_single_chip if args.low_mem_single_chip is not None else (n_devs == 1)
    peak_tflops = 918e12 if "v6" in dev_kind.lower() else (float(n_devs) * 197e12)
    cpu_dev = jax.devices("cpu")[0]
    log(f"TPU READY: jax={jax.__version__}, devices={n_devs} ({dev_kind}), low_mem_single_chip={low_mem_single_chip}, peak_tflops={peak_tflops/1e12:.0f}")

    tok_dir = Path(args.tok_dir)
    if not (tok_dir / "tokenizer.json").exists():
        matches = sorted(Path("/kaggle/input").rglob("tokenizer/tokenizer.json"))
        assert matches, f"No tokenizer/tokenizer.json found under /kaggle/input (tried {tok_dir})"
        tok_dir = matches[0].parent
    tok_path = tok_dir / "tokenizer.json"
    log(f"Using tokenizer: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == CFG_MOE["vocab_size"]

    val_dir = Path(args.val_dir)
    if not (val_dir / "val_ru.bin").exists():
        matches = sorted(Path("/kaggle/input").rglob("val_tokens/val_ru.bin"))
        assert matches, f"No val_tokens/val_ru.bin found under /kaggle/input (tried {val_dir})"
        val_dir = matches[0].parent
    log(f"Using val_dir: {val_dir}")

    seq_len = int(args.seq_len)
    rope_theta = float(args.rope_theta)
    run_cfg = dict(CFG_MOE)
    run_cfg["max_position_embeddings"] = seq_len
    run_cfg["rope_theta"] = rope_theta
    log(f"Phase={args.phase}, seq_len={seq_len}, rope_theta={rope_theta:.1f}")

    val_arrays: dict[str, np.ndarray] = {}
    for dom in ("ru", "tt", "en", "code", "math"):
        vp = val_dir / f"val_{dom}.bin"
        raw = np.fromfile(vp, dtype=np.uint16)
        val_arrays[dom] = raw[: (raw.size // seq_len) * seq_len].reshape(-1, seq_len)
    log("Loaded frozen 5-domain val suite: " + ", ".join(f"{k}={v.shape[0]}" for k, v in val_arrays.items()))

    attn_backend = probe_attn_backend()

    # Allocate full 3B master weights & optimizer states strictly on host CPU RAM (377 GiB),
    # then shard leaf-by-leaf onto TPU HBM (16 GB/chip) so chip 0 never OOMs during init!
    mesh = Mesh(np.array(devs), ("fsdp",))
    sh_rep = NamedSharding(mesh, P())
    sh_batch = NamedSharding(mesh, P("fsdp", None))

    def choose_sharding(ps: str, shape: tuple[int, ...]):
        if ps.startswith("moe_layers.") and shape[0] == N_MOE_LAYERS:
            return NamedSharding(mesh, P("fsdp",) + (None,) * (len(shape) - 1))
        if ps == "embed_tokens":
            return NamedSharding(mesh, P("fsdp", None))
        return sh_rep

    with jax.default_device(cpu_dev):
        params_cpu, eb_cpu = init_moe_params(seed=20261227)
        backbone_n = count_params({k: v for k, v in params_cpu.items() if k != "mtp"})
        mtp_n = count_params(params_cpu["mtp"])
        log(f"Exact params: backbone={backbone_n:,} ({backbone_n/1e9:.3f}B), mtp={mtp_n:,} ({mtp_n/1e6:.2f}M)")
        assert 2_970_000_000 <= backbone_n <= 2_980_000_000

        flat_params, treedef = jax.tree_util.tree_flatten_with_path(params_cpu)

        def path_str(kp) -> str:
            return ".".join(str(x.key if hasattr(x, "key") else x) for x in kp)

        muon_m_cpu: dict[str, Any] = {}
        adam_m_cpu: dict[str, Any] = {}
        adam_v_cpu: dict[str, Any] = {}
        start_step = 0
        tokens_seen = 0
        cursors: dict[str, Any] = {}
        resume_stream_state: dict[str, Any] | None = None
        if args.resume_dir and (Path(args.resume_dir) / "state.safetensors").exists():
            rd = Path(args.resume_dir)
            log(f"Resuming from {rd}...")
            meta = json.loads((rd / "trainer_state.json").read_text(encoding="utf-8"))
            start_step = int(meta["step"])
            tokens_seen = int(meta["tokens_seen"])
            resume_stream_state = meta.get("stream_state")
            cursors = (resume_stream_state or {}).get("chunk_start_cursors") or meta.get("data_cursors", {})
            st = load_safetensors_raw(rd / "state.safetensors")
            eb_cpu = jnp.asarray(st["e_bias"], dtype=jnp.float32)
            new_leaves = []
            for kp, leaf in flat_params:
                ps = path_str(kp)
                new_leaves.append(jnp.asarray(st[f"p.{ps}"], dtype=jnp.float32))
                if is_muon_key(tuple(str(x.key) for x in kp)):
                    q = st[f"mm_q.{ps}"]
                    sc = st[f"mm_s.{ps}"]
                    muon_m_cpu[ps] = jnp.asarray(dequantize_int8_block(q, sc), dtype=jnp.bfloat16)
                else:
                    adam_m_cpu[ps] = jnp.asarray(st[f"am.{ps}"], dtype=jnp.float32)
                    adam_v_cpu[ps] = jnp.asarray(st[f"av.{ps}"], dtype=jnp.float32)
            params_cpu = jax.tree_util.tree_unflatten(treedef, new_leaves)
            log(f"Resumed cleanly at step={start_step}, tokens_seen={tokens_seen:,}")
        else:
            for kp, leaf in flat_params:
                ps = path_str(kp)
                if is_muon_key(tuple(str(x.key) for x in kp)):
                    muon_m_cpu[ps] = jnp.zeros(leaf.shape, dtype=jnp.bfloat16)
                else:
                    adam_m_cpu[ps] = jnp.zeros(leaf.shape, dtype=jnp.float32)
                    adam_v_cpu[ps] = jnp.zeros(leaf.shape, dtype=jnp.float32)

    p_leaves = []
    for (kp, _), l in zip(flat_params, jax.tree_util.tree_leaves(params_cpu)):
        p_leaves.append(jax.device_put(np.asarray(l), choose_sharding(path_str(kp), l.shape)))
    params = jax.tree_util.tree_unflatten(treedef, p_leaves)
    e_bias = jax.device_put(np.asarray(eb_cpu), NamedSharding(mesh, P("fsdp", None)))
    muon_m = {}
    for k in list(muon_m_cpu.keys()):
        v = muon_m_cpu.pop(k)
        if low_mem_single_chip and k in EXPERT_4D_KEYS:
            q_np, s_np = quantize_int8_block(np.asarray(v, dtype=np.float32))
            sh = choose_sharding(k, q_np.shape)
            sh_s = NamedSharding(mesh, P()) if n_devs == 1 else choose_sharding(k, s_np.shape)
            muon_m[k] = (jax.device_put(q_np, sh), jax.device_put(s_np, sh_s))
        else:
            muon_m[k] = jax.device_put(v, choose_sharding(k, v.shape))
    adam_m = {}
    for k in list(adam_m_cpu.keys()):
        v = adam_m_cpu.pop(k)
        adam_m[k] = jax.device_put(np.asarray(v), choose_sharding(k, v.shape))
    adam_v = {}
    for k in list(adam_v_cpu.keys()):
        v = adam_v_cpu.pop(k)
        adam_v[k] = jax.device_put(np.asarray(v), choose_sharding(k, v.shape))
    del params_cpu, eb_cpu, muon_m_cpu, adam_m_cpu, adam_v_cpu

    cos_t, sin_t = build_rope_cache(seq_len, CFG_MOE["head_dim"], rope_theta)
    cos_t = jax.device_put(cos_t, sh_rep)
    sin_t = jax.device_put(sin_t, sh_rep)

    grad_accum = args.global_batch_seqs // args.microbatch_global
    assert args.global_batch_seqs % args.microbatch_global == 0
    tokens_per_step = args.global_batch_seqs * seq_len
    target_load = 1.0 / float(CFG_MOE["num_experts"])

    key_paths = [path_str(kp) for kp, _ in flat_params]
    muon_flags = [is_muon_key(tuple(str(x.key) for x in kp)) for kp, _ in flat_params]

    @jax.jit
    def eval_mb(p, eb, mb):
        _, (ce1, _, _, rz, ld) = compute_moe_loss(p, eb, mb, cos_t, sin_t, attn_backend, use_mtp=False)
        return ce1, rz, ld

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3, 4))
    def train_step(p, eb, mm_d, am_d, av_d, batch_mb, lr_m, lr_a, step_f, bias_gamma):
        if low_mem_single_chip:
            def _z_init(kp, leaf):
                ps_ = path_str(kp)
                dt_ = jnp.bfloat16 if ps_ in EXPERT_4D_KEYS else jnp.float32
                return jnp.zeros(leaf.shape, dtype=dt_)
            zg = jax.tree_util.tree_map_with_path(_z_init, p)
        else:
            zg = jax.tree_util.tree_map(jnp.zeros_like, p)

        def mb_loss(pp, mb):
            return compute_moe_loss(pp, eb, mb, cos_t, sin_t, attn_backend, use_mtp=True)

        def accum(carry, mb):
            g_acc, c1, c2, rz_s, ld_s = carry
            (_, (ce1, ce2, _, rz, ld)), g = jax.value_and_grad(mb_loss, has_aux=True)(p, mb)
            if low_mem_single_chip:
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b.astype(a.dtype), g_acc, g)
            else:
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)
            return (g_acc, c1 + ce1, c2 + ce2, rz_s + rz, ld_s + ld), None

        z_ld = jnp.zeros_like(eb)
        (grads, c1, c2, rz_s, ld_s), _ = jax.lax.scan(accum, (zg, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), z_ld), batch_mb)
        inv = 1.0 / float(grad_accum)
        grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv).astype(g.dtype) if low_mem_single_chip else g * inv, grads)
        ce1, ce2, rz, avg_load = c1 * inv, c2 * inv, rz_s * inv, ld_s * inv

        # Global clip
        sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads))
        gnorm = jnp.sqrt(sq + 1e-12)
        cscale = jnp.minimum(1.0, CLIP_NORM / (gnorm + 1e-6))
        grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * cscale).astype(g.dtype) if low_mem_single_chip else g * cscale, grads)

        p_l = jax.tree_util.tree_leaves(p)
        g_l = jax.tree_util.tree_leaves(grads)
        new_p_l = []
        new_mm = dict(mm_d)
        new_am = dict(am_d)
        new_av = dict(av_d)
        bc1 = 1.0 - (ADAM_B1 ** step_f)
        bc2 = 1.0 - (ADAM_B2 ** step_f)

        for ps, is_m, w, g in zip(key_paths, muon_flags, p_l, g_l):
            gf = g.astype(jnp.float32)
            if is_m:
                is_i8 = isinstance(mm_d[ps], tuple)
                m_prev_f = jnp_dequantize_int8_block(mm_d[ps][0], mm_d[ps][1]) if is_i8 else mm_d[ps].astype(jnp.float32)
                m_new_f = MUON_BETA * m_prev_f + (1.0 - MUON_BETA) * gf
                u = (MUON_BETA * m_new_f + (1.0 - MUON_BETA) * gf).astype(jnp.bfloat16)
                if u.ndim == 2:
                    orth = newton_schulz_5(u)
                elif u.ndim == 3:
                    orth = jax.vmap(newton_schulz_5)(u)
                elif u.ndim == 4:
                    orth = jax.vmap(jax.vmap(newton_schulz_5))(u)
                else:
                    raise ValueError(f"Unexpected Muon ndim {u.ndim} for {ps}")
                adj = 0.2 * math.sqrt(float(max(w.shape[-2], w.shape[-1])))
                new_p_l.append(w * (1.0 - lr_m * MUON_WD) - lr_m * adj * orth)
                new_mm[ps] = jnp_quantize_int8_block(m_new_f) if is_i8 else m_new_f.astype(jnp.bfloat16)
            else:
                wd = EMBED_WD if ps == "embed_tokens" else 0.0
                mn = ADAM_B1 * am_d[ps] + (1.0 - ADAM_B1) * gf
                vn = ADAM_B2 * av_d[ps] + (1.0 - ADAM_B2) * (gf * gf)
                new_p_l.append(w * (1.0 - lr_a * wd) - lr_a * (mn / bc1) / (jnp.sqrt(vn / bc2) + ADAM_EPS))
                new_am[ps] = mn
                new_av[ps] = vn

        new_eb = eb + bias_gamma * jnp.sign(target_load - avg_load)
        new_p = jax.tree_util.tree_unflatten(treedef, new_p_l)
        return new_p, new_eb, new_mm, new_am, new_av, (ce1, ce2, rz, gnorm, avg_load)

    def lr_mult(step_i: int) -> tuple[float, float]:
        if step_i < args.warmup_steps:
            return float(step_i + 1) / float(max(args.warmup_steps, 1)), E_BIAS_GAMMA
        if args.decay_steps > 0 and step_i >= args.max_steps - args.decay_steps:
            rem = max(args.max_steps - step_i, 0)
            prog = 1.0 - float(rem) / float(args.decay_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)), 0.0
        return 1.0, E_BIAS_GAMMA

    src_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def save_resume(step_i: int, tok_seen: int, stream_st: dict[str, Any]) -> None:
        out_dir = Path(args.work_dir) / "resume_state"
        out_dir.mkdir(parents=True, exist_ok=True)
        ph = jax.device_get(params)
        ebh = jax.device_get(e_bias)
        mmh = jax.device_get(muon_m)
        amh = jax.device_get(adam_m)
        avh = jax.device_get(adam_v)
        tensors: dict[str, tuple[Any, str]] = {"e_bias": (ebh, "F32")}
        for ps, is_m, leaf in zip(key_paths, muon_flags, jax.tree_util.tree_leaves(ph)):
            tensors[f"p.{ps}"] = (leaf, "F32")
            if is_m:
                if isinstance(mmh[ps], tuple):
                    q8, sc = mmh[ps]
                else:
                    q8, sc = quantize_int8_block(mmh[ps])
                tensors[f"mm_q.{ps}"] = (q8, "I8")
                tensors[f"mm_s.{ps}"] = (sc, "F16")
            else:
                tensors[f"am.{ps}"] = (amh[ps], "F32")
                tensors[f"av.{ps}"] = (avh[ps], "F32")
        free_b = shutil.disk_usage(out_dir).free
        est_b = sum(int(np.asarray(a).nbytes) for a, _ in tensors.values())
        if free_b < 2 * est_b:
            log(f"WARN low disk for atomic checkpoint: free={free_b / 1e9:.2f}GB < 2x est={est_b / 1e9:.2f}GB")
        sz = save_safetensors(out_dir / "state.safetensors", tensors, metadata={"format": "ameli_zero_moe_int8_v1"})
        st_meta = {
            "project": "Ameli-Zero-3B-A0.8B",
            "source_sha256": src_sha256,
            "phase": args.phase,
            "seq_len": seq_len,
            "rope_theta": rope_theta,
            "step": step_i,
            "tokens_seen": tok_seen,
            "config": run_cfg,
            "data_cursors": stream_st["chunk_start_cursors"],
            "stream_state": stream_st,
            "state_bytes": sz,
        }
        (out_dir / "trainer_state.json").write_text(json.dumps(st_meta, indent=2), encoding="utf-8")
        log(f"CHECKPOINT SAVED step={step_i} tokens={tok_seen:,} size={sz / 1e9:.2f} GB")

    def eval_all(step_i: int) -> dict[str, Any]:
        res = {}
        for dom in ("ru", "tt", "en", "code", "math"):
            arr = val_arrays[dom]
            n_u = min(64, (arr.shape[0] // args.microbatch_global) * args.microbatch_global)
            losses = []
            for s in range(0, n_u, args.microbatch_global):
                mb = jax.device_put(arr[s : s + args.microbatch_global].astype(np.int32), sh_batch)
                ce, _, _ = eval_mb(params, e_bias, mb)
                losses.append(float(ce))
            m = sum(losses) / max(len(losses), 1)
            res[dom] = {"loss": round(m, 5), "ppl": round(math.exp(min(m, 20.0)), 3)}
        log(f"EVAL step={step_i}: " + " | ".join(f"{d}={v['loss']:.4f}" for d, v in res.items()))
        return res

    start_chunk_id = int((resume_stream_state or {}).get("chunk_id", 0))
    stream_seed = int((resume_stream_state or {}).get("seed", 20261227))
    producer = StreamingTokenProducer(
        tok,
        Path(args.cache_dir),
        chunk_tokens=args.chunk_tokens,
        cursors=cursors,
        seed=stream_seed,
        phase=args.phase,
        seq_len=seq_len,
        start_chunk_id=start_chunk_id,
    )
    producer.start()

    cur_seqs = None
    cur_pos = 0
    cur_chunk_start_cursors = cursors
    cur_chunk_id = start_chunk_id
    cur_chunk_sha = ""
    if resume_stream_state and (
        resume_stream_state.get("phase", "pretrain") == args.phase
        and int(resume_stream_state.get("seq_len", seq_len)) == seq_len
        and int(resume_stream_state.get("chunk_tokens", args.chunk_tokens)) == args.chunk_tokens
        and resume_stream_state.get("chunk_sha256")
    ):
        log(f"Restoring exact stream chunk_id={start_chunk_id} seq_offset={resume_stream_state['seq_offset']}...")
        cur_seqs, cur_chunk_start_cursors, cur_chunk_id, cur_chunk_sha = producer.next_chunk()
        if cur_chunk_sha != resume_stream_state["chunk_sha256"]:
            raise ValueError(
                f"Stream resume chunk hash mismatch chunk_id={cur_chunk_id}: "
                f"got {cur_chunk_sha} != expected {resume_stream_state['chunk_sha256']}"
            )
        cur_pos = int(resume_stream_state["seq_offset"])

    def cur_stream_state() -> dict[str, Any]:
        return {
            "chunk_id": cur_chunk_id,
            "seq_offset": cur_pos,
            "chunk_sha256": cur_chunk_sha,
            "chunk_start_cursors": cur_chunk_start_cursors,
            "seed": stream_seed,
            "phase": args.phase,
            "seq_len": seq_len,
            "chunk_tokens": args.chunk_tokens,
        }

    eval_hist: dict[str, Any] = {}
    step_times: list[float] = []
    cur_step = start_step
    last_tok_s = 0.0
    last_mfu = 0.0
    deadline = T0 + args.max_hours * 3600.0
    b_sh = NamedSharding(mesh, P(None, "fsdp", None))
    rep_path = Path(args.work_dir) / "ameli_zero_3b_report.json"

    def write_report() -> None:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps({
            "project": "Ameli-Zero-3B-A0.8B v0.1",
            "backend": f"jax_tpu_{n_devs}",
            "device_kind": dev_kind,
            "low_mem_single_chip": low_mem_single_chip,
            "source_sha256": src_sha256,
            "backbone_params": backbone_n,
            "mtp_params": mtp_n,
            "step": cur_step,
            "tokens_seen": tokens_seen,
            "tok_s": round(last_tok_s, 1),
            "mfu_pct": round(last_mfu, 2),
            "attn_backend": attn_backend,
            "eval_curves": eval_hist,
            "elapsed_sec": round(time.time() - T0, 1),
        }, indent=2) + "\n", encoding="utf-8")

    try:
        eval_hist[str(start_step)] = eval_all(start_step)
        write_report()
        for step in range(start_step + 1, args.max_steps + 1):
            if time.time() >= deadline:
                log(f"Reached wall-clock budget {args.max_hours}h at step={step - 1}; checkpointing cleanly.")
                save_resume(step - 1, tokens_seen, cur_stream_state())
                write_report()
                break
            if cur_seqs is None or cur_pos + args.global_batch_seqs > cur_seqs.shape[0]:
                cur_seqs, cur_chunk_start_cursors, cur_chunk_id, cur_chunk_sha = producer.next_chunk()
                cur_pos = 0

            b_np = cur_seqs[cur_pos : cur_pos + args.global_batch_seqs].astype(np.int32)
            cur_pos += args.global_batch_seqs
            b_dev = jax.device_put(b_np.reshape(grad_accum, args.microbatch_global, seq_len), b_sh)
            mult, gamma = lr_mult(step - 1)
            t_s = time.time()
            params, e_bias, muon_m, adam_m, adam_v, (ce1, ce2, rz, gn, ld) = train_step(
                params, e_bias, muon_m, adam_m, adam_v, b_dev,
                jnp.float32(args.lr_muon * mult), jnp.float32(args.lr_adam * mult),
                jnp.float32(step), jnp.float32(gamma),
            )
            c1f, c2f, rzf, gnf = float(ce1), float(ce2), float(rz), float(gn)
            dt = time.time() - t_s
            tokens_seen += tokens_per_step
            cur_step = step
            if step > start_step + 1:
                step_times.append(dt)
            assert math.isfinite(c1f) and math.isfinite(gnf), f"Non-finite at step {step}: {c1f}, {gnf}"

            avg_s = sum(step_times[-25:]) / len(step_times[-25:]) if step_times else dt
            last_tok_s = tokens_per_step / avg_s
            active_n = 766_069_504.0
            last_mfu = (6.0 * active_n * last_tok_s / peak_tflops) * 100.0
            if step <= start_step + 5 or step % 10 == 0:
                ld_np = np.asarray(jax.device_get(ld))
                ld_min, ld_max = float(ld_np.min()), float(ld_np.max())
                log(
                    f"step={step:5d} ce={c1f:.4f} mtp={c2f:.4f} rz={rzf:.2f} gn={gnf:.3f} "
                    f"load=[{ld_min:.4f},{ld_max:.4f}] tok/s={last_tok_s:,.0f} MFU={last_mfu:.2f}% dt={avg_s:.1f}s tok_seen={tokens_seen/1e6:.1f}M"
                )

            if step % args.eval_every == 0:
                eval_hist[str(step)] = eval_all(step)
                write_report()
            if step % args.save_every == 0:
                save_resume(step, tokens_seen, cur_stream_state())
                write_report()
        else:
            save_resume(args.max_steps, tokens_seen, cur_stream_state())
            write_report()
    finally:
        producer.stop()

    write_report()
    log(f"DONE Ameli-Zero-3B-A0.8B session: tokens_seen={tokens_seen:,}")


if __name__ == "__main__":
    main()
