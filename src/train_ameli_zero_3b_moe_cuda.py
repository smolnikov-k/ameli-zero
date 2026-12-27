#!/usr/bin/env python3
"""Ameli-Zero-3B-A0.8B v0.1: PyTorch CUDA cross-accelerator twin of
train_ameli_zero_3b_moe_tpu.py (100% bit-compatible state.safetensors format).

Runs on BOTH:
  - Colab L4 24GB (auto --cpu-offload when VRAM < 48 GiB: live BF16 weights+grads
    on GPU, fp32 master + Muon momentum + AdamW states in host RAM).
  - Big GPUs >= 48 GiB (A100-80GB / H100 / G4: full GPU-resident mode).

Six frontier methods (exact parity with TPU v5e-8 JAX trainer):
  1. Sovereign 49,152 RU+TT+EN+Code+Math Byte-Level BPE.
  2. Muon (Moonlight scaling 0.2 * sqrt(max(out, in)), 5-step NS5 in bf16) + AdamW.
  3. DeepSeek-V3 Aux-Loss-Free MoE load balancing (dynamic e_bias + 1e-3 router z-loss).
  4. Auxiliary Multi-Token Prediction (MTP-1, lambda=0.2).
  5. WSD (Warmup-Stable-Decay) schedule with resumable phase control.
  6. Blockwise int8 Muon momentum checkpointing (bidirectional TPU <-> GPU resume).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


# Exact Qwen3MoeForCausalLM geometry (identical to train_ameli_zero_3b_moe_tpu.py)
CFG_MOE = {
    "vocab_size": 49152,
    "hidden_size": 1536,
    "num_hidden_layers": 25,       # Layer 0 dense + 24 MoE layers
    "mlp_only_layers": [0],
    "decoder_sparse_step": 1,
    "num_attention_heads": 12,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 4864,
    "num_experts": 32,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
}

N_MOE_LAYERS = CFG_MOE["num_hidden_layers"] - len(CFG_MOE["mlp_only_layers"])  # 24
EOS_ID = 0
SEQ_LEN = 4096
CE_CHUNK_TOKENS = 1024
EXPERT_CAPACITY_FACTOR = 1.25
ROUTER_Z_LOSS_COEFF = 1e-3
LOGIT_Z_LOSS_COEFF = 1e-4
MTP_WEIGHT = 0.2
E_BIAS_GAMMA = 1e-3
NS_BATCH_SIZE = 64
EXPERT_4D_KEYS = frozenset({
    "moe_layers.e_gate_proj",
    "moe_layers.e_up_proj",
    "moe_layers.e_down_proj",
})

MUON_BETA = 0.95
MUON_WD = 0.1
ADAM_B1 = 0.9
ADAM_B2 = 0.95
ADAM_EPS = 1e-8
EMBED_WD = 0.1
CLIP_NORM = 1.0


# ---------------------------------------------------------------------------
# Blockwise int8 pack/unpack + zero-dependency Safetensors I/O (exact parity)
# ---------------------------------------------------------------------------
def quantize_int8_block(arr: np.ndarray, block: int = 128) -> tuple[np.ndarray, np.ndarray]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    orig_shape = f32.shape
    assert f32.size % block == 0, f"Size {f32.size} not divisible by {block}"
    blocks = f32.reshape(-1, block)
    mx = np.max(np.abs(blocks), axis=1)
    scales = (mx / 127.0).astype("<f2")
    safe = np.where(scales.astype(np.float32) > 0, scales.astype(np.float32), 1.0)[:, None]
    q = np.clip(np.rint(blocks / safe), -127, 127).astype(np.int8)
    return q.reshape(orig_shape), scales.reshape(orig_shape[:-1] + (orig_shape[-1] // block,))


def dequantize_int8_block(q_int8: np.ndarray, scales_fp16: np.ndarray, block: int = 128) -> np.ndarray:
    orig_shape = q_int8.shape
    qb = np.ascontiguousarray(q_int8, dtype=np.float32).reshape(-1, block)
    sb = np.ascontiguousarray(scales_fp16, dtype=np.float32).reshape(-1, 1)
    return (qb * sb).reshape(orig_shape)


def _to_bf16_bytes(np_arr: np.ndarray) -> tuple[bytes, list[int]]:
    if np_arr.dtype.itemsize == 2 and "bfloat" in str(np_arr.dtype).lower():
        return np.ascontiguousarray(np_arr).view("<u2").tobytes(), [int(s) for s in np_arr.shape]
    f32 = np.ascontiguousarray(np_arr, dtype="<f4")
    u32 = f32.view("<u4")
    l = (u32 >> np.uint32(16)) & np.uint32(1)
    bf = ((u32 + np.uint32(0x7FFF) + l) >> np.uint32(16)).astype("<u2")
    is_nan = np.isnan(f32)
    if np.any(is_nan):
        bf = np.where(is_nan, np.uint16(0x7FC0), bf)
    return bf.tobytes(), [int(s) for s in f32.shape]


def save_safetensors(path: Path, tensors: dict[str, tuple[Any, str]], metadata: dict[str, str] | None = None) -> int:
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


def load_safetensors_raw(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, np.ndarray] = {}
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


# Exact canonical key spec shared identically with TPU JAX trainer & HF exporter.
def canonical_param_specs(cfg: dict[str, Any] | None = None) -> list[tuple[str, tuple[int, ...], bool]]:
    c = cfg or CFG_MOE
    H = c["hidden_size"]
    Hq = c["num_attention_heads"]
    Hkv = c["num_key_value_heads"]
    D = c["head_dim"]
    F_d = c["intermediate_size"]
    E = c["num_experts"]
    Fe = c["moe_intermediate_size"]
    V = c["vocab_size"]
    nm = c["num_hidden_layers"] - len(c.get("mlp_only_layers", [0]))
    qd, kvd = Hq * D, Hkv * D
    specs: list[tuple[str, tuple[int, ...], bool]] = [
        ("embed_tokens", (V, H), False),
        ("final_norm", (H,), False),
        ("layer0.input_ln", (H,), False),
        ("layer0.post_ln", (H,), False),
        ("layer0.q_norm", (D,), False),
        ("layer0.k_norm", (D,), False),
        ("layer0.q_proj", (qd, H), True),
        ("layer0.k_proj", (kvd, H), True),
        ("layer0.v_proj", (kvd, H), True),
        ("layer0.o_proj", (H, qd), True),
        ("layer0.gate_proj", (F_d, H), True),
        ("layer0.up_proj", (F_d, H), True),
        ("layer0.down_proj", (H, F_d), True),
        ("moe_layers.input_ln", (nm, H), False),
        ("moe_layers.post_ln", (nm, H), False),
        ("moe_layers.q_norm", (nm, D), False),
        ("moe_layers.k_norm", (nm, D), False),
        ("moe_layers.q_proj", (nm, qd, H), True),
        ("moe_layers.k_proj", (nm, kvd, H), True),
        ("moe_layers.v_proj", (nm, kvd, H), True),
        ("moe_layers.o_proj", (nm, H, qd), True),
        ("moe_layers.router_w", (nm, E, H), False),
        ("moe_layers.e_gate_proj", (nm, E, Fe, H), True),
        ("moe_layers.e_up_proj", (nm, E, Fe, H), True),
        ("moe_layers.e_down_proj", (nm, E, H, Fe), True),
        ("mtp.h_norm", (H,), False),
        ("mtp.e_norm", (H,), False),
        ("mtp.eh_proj", (H, 2 * H), True),
        ("mtp.input_ln", (H,), False),
        ("mtp.post_ln", (H,), False),
        ("mtp.q_norm", (D,), False),
        ("mtp.k_norm", (D,), False),
        ("mtp.q_proj", (qd, H), True),
        ("mtp.k_proj", (kvd, H), True),
        ("mtp.v_proj", (kvd, H), True),
        ("mtp.o_proj", (H, qd), True),
        ("mtp.gate_proj", (F_d, H), True),
        ("mtp.up_proj", (F_d, H), True),
        ("mtp.down_proj", (H, F_d), True),
        ("mtp.out_norm", (H,), False),
    ]
    return specs


# ---------------------------------------------------------------------------
# Streaming background CPU pre-tokenizer (exact parity, supports .parquet/.jsonl)
# ---------------------------------------------------------------------------
UA = {"User-Agent": "ameli-zero-3b-moe-cuda/0.1"}


def hf_list_shards(repo: str, subdir: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}".rstrip("/")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            out = sorted([x for x in items if x.get("path", "").endswith((".parquet", ".jsonl"))], key=lambda x: x["path"])
            assert out, f"No parquet/jsonl at {repo}/{subdir}"
            return out
        except Exception:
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
        self.q: queue.Queue[tuple[np.ndarray, dict[str, dict[str, int]], int, str]] = queue.Queue(maxsize=3)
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

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        encs = self.tok.encode_batch(batch)
        buf: list[int] = []
        for e in encs:
            buf.extend(e.ids)
            buf.append(EOS_ID)
        return np.asarray(buf, dtype=np.uint16)

    def _read_source_tokens(self, alias: str, repo: str, subdir: str, skip0: int, target_tokens: int) -> np.ndarray:
        import pyarrow.parquet as pq

        if alias not in self.catalog:
            self.catalog[alias] = hf_list_shards(repo, subdir)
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
        chunks: list[np.ndarray] = []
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
                raw_lines: list[str] = []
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
                i = cur["row_off"]
                batch: list[str] = []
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
                        arr = self._encode_batch(batch)
                        chunks.append(arr)
                        total += arr.size
                        batch.clear()
                if batch and total < target_tokens:
                    arr = self._encode_batch(batch)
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
                    dest.unlink(missing_ok=True)
                continue

            pf = pq.ParquetFile(dest)
            cols = pf.schema_arrow.names
            tcol = "text" if "text" in cols else ("content" if "content" in cols else cols[0])
            if s_idx == 0 and cur["rg_idx"] == 0 and cur["row_off"] == 0:
                cur["skipped_valid"] = 0
            while cur["rg_idx"] < pf.num_row_groups and total < target_tokens:
                texts = pf.read_row_group(cur["rg_idx"], columns=[tcol]).column(0).to_pylist()
                i = cur["row_off"]
                batch = []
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
                        arr = self._encode_batch(batch)
                        chunks.append(arr)
                        total += arr.size
                        batch.clear()
                if batch and total < target_tokens:
                    arr = self._encode_batch(batch)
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
                if dest.exists() and len(files) > 1:
                    dest.unlink(missing_ok=True)

        if not chunks:
            return np.zeros((0, self.seq_len), dtype=np.uint16)
        cat = np.concatenate(chunks, axis=0)
        n_seqs = cat.size // self.seq_len
        return cat[: n_seqs * self.seq_len].reshape(n_seqs, self.seq_len)

    def _run(self) -> None:
        try:
            while not self.stop_evt.is_set():
                t_c = time.time()
                cid = self.chunk_id
                start_cursors = json.loads(json.dumps(self.cursors))
                parts = [self._read_source_tokens(a, r, s, sk, int(self.chunk_tokens * w)) for a, r, s, w, sk in self.active_sources]
                all_seqs = np.concatenate(parts, axis=0)
                all_seqs = all_seqs[np.random.default_rng(self.seed + cid).permutation(all_seqs.shape[0])]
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


def _newton_schulz_5_batched_impl(g3d, torch_mod):
    a, b, c = 3.4445, -4.7750, 2.0315
    xf = g3d.float()
    norms = xf.reshape(xf.shape[0], -1).norm(dim=1).view(-1, 1, 1) + 1e-7
    x = (xf / norms).to(torch_mod.bfloat16)
    tr = x.shape[1] > x.shape[2]
    if tr:
        x = x.transpose(1, 2)
    for _ in range(5):
        A = torch_mod.bmm(x, x.transpose(1, 2))
        x = a * x + torch_mod.bmm(b * A + c * torch_mod.bmm(A, A), x)
    if tr:
        x = x.transpose(1, 2)
    return x.float()


def _moe_dispatch_bmm_impl(r, w_router, wg_l, wu_l, wd_l, eb_row, E: int, K: int, cap: int, torch_mod, F_mod):
    N, H = r.shape
    M = N * K
    r_logits = F_mod.linear(r, w_router).float()
    r_z = torch_mod.logsumexp(r_logits, dim=-1).pow(2).mean()
    probs = torch_mod.softmax(r_logits, dim=-1)
    biased = probs + eb_row.detach()[None, :]
    _, top_idx = torch_mod.topk(biased, K, dim=-1)
    gate_w = torch_mod.gather(probs, -1, top_idx)
    gate_w = gate_w / (gate_w.sum(dim=-1, keepdim=True) + 1e-9)

    flat_e = top_idx.reshape(-1)
    flat_tok = torch_mod.arange(N, device=r.device).repeat_interleave(K)
    flat_w = gate_w.reshape(-1).to(r.dtype)
    order = torch_mod.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]

    ones = torch_mod.ones(M, device=r.device, dtype=torch_mod.int64)
    counts = torch_mod.zeros(E, device=r.device, dtype=torch_mod.int64).scatter_add(0, sorted_e, ones)
    actual_load = counts.float() / float(M)
    starts = torch_mod.cumsum(counts, dim=0) - counts
    pos_in_e = torch_mod.arange(M, device=r.device, dtype=torch_mod.int64) - starts[sorted_e]
    keep = pos_in_e < cap
    keep_dtype = keep.to(r.dtype)
    safe_slot = torch_mod.where(keep, pos_in_e, torch_mod.zeros_like(pos_in_e))
    flat_dst = sorted_e * cap + safe_slot

    x_tok = r.index_select(0, sorted_tok) * keep_dtype.unsqueeze(-1)
    x_in = torch_mod.zeros((E * cap, H), device=r.device, dtype=r.dtype).index_add(0, flat_dst, x_tok).view(E, cap, H)

    g = torch_mod.bmm(x_in, wg_l.transpose(1, 2))
    u = torch_mod.bmm(x_in, wu_l.transpose(1, 2))
    y_e = torch_mod.bmm(F_mod.silu(g) * u, wd_l.transpose(1, 2))

    y_flat = y_e.reshape(E * cap, H).index_select(0, flat_dst)
    y_weighted = y_flat * (sorted_w * keep_dtype).unsqueeze(-1)
    out = torch_mod.zeros_like(r).index_add(0, sorted_tok, y_weighted)
    return out, r_z, actual_load.detach()


def _torch_quantize_int8_block(t, torch_mod, block: int = 128):
    orig = t.shape
    b = t.float().reshape(-1, block)
    mx = b.abs().max(dim=1).values
    sc = (mx / 127.0).to(torch_mod.float16)
    safe = torch_mod.where(sc.float() > 0, sc.float(), torch_mod.ones_like(mx))[:, None]
    q = (b / safe).round().clamp(-127.0, 127.0).to(torch_mod.int8)
    return q.reshape(orig), sc.reshape(orig[:-1] + (orig[-1] // block,))


def _torch_dequantize_int8_block(q, sc, torch_mod, block: int = 128):
    orig = q.shape
    qb = q.reshape(-1, block).float()
    sb = sc.reshape(-1, 1).float()
    return (qb * sb).reshape(orig)


# ---------------------------------------------------------------------------
# Self-test mode (zero GPU needed; verifies key parity, int8, bmm/NS5 parity)
# ---------------------------------------------------------------------------
def run_cpu_self_test() -> None:
    specs = canonical_param_specs(CFG_MOE)
    backbone_n = sum(int(np.prod(sh)) for k, sh, _ in specs if not k.startswith("mtp."))
    mtp_n = sum(int(np.prod(sh)) for k, sh, _ in specs if k.startswith("mtp."))
    assert backbone_n == 2_974_370_560, f"Unexpected backbone count: {backbone_n}"
    assert mtp_n == 33_431_296, f"Unexpected MTP count: {mtp_n}"
    rng = np.random.default_rng(123)
    w = rng.standard_normal((2, 4, 256), dtype=np.float32) * 0.4
    q8, sc = quantize_int8_block(w, block=128)
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "rt.safetensors"
        save_safetensors(sp, {"p.x": (w, "F32"), "mm_q.x": (q8, "I8"), "mm_s.x": (sc, "F16")})
        ld = load_safetensors_raw(sp)
        rec = dequantize_int8_block(ld["mm_q.x"], ld["mm_s.x"], block=128)
        err = float(np.max(np.abs(w - rec)))
        assert err < 0.02
        assert float(np.max(np.abs(w - ld["p.x"]))) == 0.0

    torch_msg = "torch=skipped"
    try:
        import torch
        import torch.nn.functional as F

        gen = torch.Generator().manual_seed(42)
        N, H, E, K, Fe = 16, 32, 8, 2, 16
        r = torch.randn((N, H), generator=gen, dtype=torch.float32)
        wr = torch.randn((E, H), generator=gen, dtype=torch.float32) * 0.2
        wg = torch.randn((E, Fe, H), generator=gen, dtype=torch.float32) * 0.2
        wu = torch.randn((E, Fe, H), generator=gen, dtype=torch.float32) * 0.2
        wd = torch.randn((E, H, Fe), generator=gen, dtype=torch.float32) * 0.2
        eb = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.05

        out_bmm, rz_bmm, ld_bmm = _moe_dispatch_bmm_impl(r, wr, wg, wu, wd, eb, E, K, N * K, torch, F)

        # Reference serial per-expert loop.
        rl = F.linear(r, wr).float()
        rz_ref = torch.logsumexp(rl, dim=-1).pow(2).mean()
        pr = torch.softmax(rl, dim=-1)
        _, ti = torch.topk(pr + eb[None, :], K, dim=-1)
        gw = torch.gather(pr, -1, ti)
        gw = gw / (gw.sum(dim=-1, keepdim=True) + 1e-9)
        out_ref = torch.zeros_like(r)
        ld_ref = torch.zeros(E, dtype=torch.float32)
        for t_i in range(N):
            for k_i in range(K):
                e_i = int(ti[t_i, k_i].item())
                ld_ref[e_i] += 1.0 / float(N * K)
                xe = r[t_i : t_i + 1]
                ye = F.linear(F.silu(F.linear(xe, wg[e_i])) * F.linear(xe, wu[e_i]), wd[e_i])
                out_ref[t_i] += ye[0] * gw[t_i, k_i]

        moe_diff = float((out_bmm - out_ref).abs().max().item())
        rz_diff = float((rz_bmm - rz_ref).abs().item())
        ld_diff = float((ld_bmm - ld_ref).abs().max().item())
        assert moe_diff < 1e-4, f"MoE bmm parity diff={moe_diff}"
        assert rz_diff < 1e-5 and ld_diff < 1e-6

        # Batched NS5 parity (wide and tall matrices).
        ns_diffs = []
        for sh in ((6, 64, 128), (6, 128, 64)):
            g3 = torch.randn(sh, generator=gen, dtype=torch.float32)
            ob = _newton_schulz_5_batched_impl(g3, torch)
            os_l = []
            for idx in range(sh[0]):
                a, b, c = 3.4445, -4.7750, 2.0315
                xf = g3[idx].float()
                x = (xf / (xf.norm() + 1e-7)).to(torch.bfloat16)
                tr = x.shape[0] > x.shape[1]
                if tr:
                    x = x.T
                for _ in range(5):
                    A = x @ x.T
                    x = a * x + (b * A + c * (A @ A)) @ x
                if tr:
                    x = x.T
                os_l.append(x.float())
            ns_diffs.append(float((ob - torch.stack(os_l, dim=0)).abs().max().item()))
        ns_diff = max(ns_diffs)
        assert ns_diff < 1e-2, f"NS5 batch parity diff={ns_diff}"

        # Torch int8 block round-trip parity.
        tq, ts = _torch_quantize_int8_block(torch.from_numpy(w), torch, 128)
        trec = _torch_dequantize_int8_block(tq, ts, torch, 128)
        ti8_err = float((trec - torch.from_numpy(w)).abs().max().item())
        assert ti8_err < 0.02

        # GA=1 vs GA=4 parity check (guards against double inv_ga gradient division)
        w1 = torch.randn((32, 32), generator=gen, dtype=torch.float32, requires_grad=True)
        w4 = w1.detach().clone().requires_grad_(True)
        xb = torch.randn((4, 32), generator=gen, dtype=torch.float32)
        yb = torch.randn((4, 32), generator=gen, dtype=torch.float32)
        ((xb @ w1 - yb).pow(2).mean()).backward()
        for gi in range(4):
            (((xb[gi : gi + 1] @ w4 - yb[gi : gi + 1]).pow(2).mean()) * 0.25).backward()
        ga_diff = float((w4.grad - w1.grad).abs().max().item())
        gn1 = float(w1.grad.pow(2).sum().sqrt().item())
        gn4 = float(w4.grad.pow(2).sum().sqrt().item())
        assert ga_diff < 1e-5 and abs(gn4 - gn1) < 1e-5, f"GA parity failed: diff={ga_diff} gn1={gn1} gn4={gn4}"
        c1 = min(1.0, CLIP_NORM / (gn1 + 1e-6))
        c4 = min(1.0, CLIP_NORM / (gn4 + 1e-6))
        upd_diff = float(((w4.detach() - 1e-2 * w4.grad * c4) - (w1.detach() - 1e-2 * w1.grad * c1)).abs().max().item())
        assert upd_diff < 1e-4, f"GA update parity failed: {upd_diff}"
        torch_msg = f"moe_diff={moe_diff:.2e} ns_diff={ns_diff:.2e} ti8_err={ti8_err:.5f} ga_diff={ga_diff:.2e}"
    except ImportError:
        pass
    print(f"CUDA_SCRIPT_SELF_TEST_PASS backbone={backbone_n:,} mtp={mtp_n:,} n_keys={len(specs)} max_int8_err={err:.6f} {torch_msg}")


# ---------------------------------------------------------------------------
# PyTorch CUDA Model, Optimizer (Muon + AdamW, optional CPU offload), Loop
# ---------------------------------------------------------------------------
def train_main(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from tokenizers import Tokenizer

    assert torch.cuda.is_available(), "CUDA required for train_ameli_zero_3b_moe_cuda.py"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cpu_offload = args.cpu_offload if args.cpu_offload is not None else (vram_gb < 35.0)
    int8_muon_m = False
    if not cpu_offload:
        int8_muon_m = args.int8_muon_m if args.int8_muon_m is not None else (35.0 <= vram_gb < 52.0)
    log(f"CUDA READY: {gpu_name} ({vram_gb:.1f} GiB), torch={torch.__version__}, cpu_offload={cpu_offload}, int8_muon_m={int8_muon_m}")

    tok = Tokenizer.from_file(str(Path(args.tok_dir) / "tokenizer.json"))
    assert tok.get_vocab_size() == CFG_MOE["vocab_size"]

    seq_len = int(args.seq_len)
    rope_theta = float(args.rope_theta)
    run_cfg = dict(CFG_MOE)
    run_cfg["max_position_embeddings"] = seq_len
    run_cfg["rope_theta"] = rope_theta
    log(f"Phase={args.phase}, seq_len={seq_len}, rope_theta={rope_theta:.1f}")

    val_arrays: dict[str, np.ndarray] = {}
    for dom in ("ru", "tt", "en", "code", "math"):
        raw = np.fromfile(Path(args.val_dir) / f"val_{dom}.bin", dtype=np.uint16)
        val_arrays[dom] = raw[: (raw.size // seq_len) * seq_len].reshape(-1, seq_len)

    specs = canonical_param_specs(CFG_MOE)
    backbone_n = sum(int(np.prod(sh)) for k, sh, _ in specs if not k.startswith("mtp."))
    log(f"Exact backbone params: {backbone_n:,} ({backbone_n/1e9:.3f}B)")

    # Build fp32 master + optimizer states on CPU (safe for L4 24GB).
    rng = torch.Generator().manual_seed(20261227)
    std = 0.02
    res_std = std / math.sqrt(2.0 * CFG_MOE["num_hidden_layers"])
    master: dict[str, torch.Tensor] = {}
    muon_m: dict[str, torch.Tensor] = {}
    adam_m: dict[str, torch.Tensor] = {}
    adam_v: dict[str, torch.Tensor] = {}
    e_bias_cpu = np.zeros((N_MOE_LAYERS, CFG_MOE["num_experts"]), dtype=np.float32)

    start_step = 0
    tokens_seen = 0
    cursors: dict[str, Any] = {}
    resume_stream_state: dict[str, Any] | None = None
    resume_path = Path(args.resume_dir) if args.resume_dir else None
    if resume_path and (resume_path / "state.safetensors").exists():
        log(f"Resuming cross-accelerator state from {resume_path}...")
        meta = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(meta["step"])
        tokens_seen = int(meta["tokens_seen"])
        resume_stream_state = meta.get("stream_state")
        cursors = (resume_stream_state or {}).get("chunk_start_cursors") or meta.get("data_cursors", {})
        st = load_safetensors_raw(resume_path / "state.safetensors")
        e_bias_cpu = st["e_bias"].astype(np.float32)
        for name, shape, is_m in specs:
            master[name] = torch.from_numpy(st[f"p.{name}"].astype(np.float32))
            if is_m:
                rec = dequantize_int8_block(st[f"mm_q.{name}"], st[f"mm_s.{name}"])
                muon_m[name] = torch.from_numpy(rec).to(torch.bfloat16)
            else:
                adam_m[name] = torch.from_numpy(st[f"am.{name}"].astype(np.float32))
                adam_v[name] = torch.from_numpy(st[f"av.{name}"].astype(np.float32))
        log(f"Resumed cleanly at step={start_step}, tokens_seen={tokens_seen:,}")
    else:
        for name, shape, is_m in specs:
            if name.endswith(("_ln", "norm")):
                master[name] = torch.ones(shape, dtype=torch.float32)
            elif name.endswith(("o_proj", "down_proj")):
                master[name] = torch.randn(shape, generator=rng, dtype=torch.float32) * res_std
            else:
                master[name] = torch.randn(shape, generator=rng, dtype=torch.float32) * std
            if is_m:
                muon_m[name] = torch.zeros(shape, dtype=torch.bfloat16)
            else:
                adam_m[name] = torch.zeros(shape, dtype=torch.float32)
                adam_v[name] = torch.zeros(shape, dtype=torch.float32)

    # Live BF16 GPU params (autograd leaf tensors).
    gpu_p: dict[str, torch.Tensor] = {
        k: v.to(device=dev, dtype=torch.bfloat16).detach().requires_grad_(True)
        for k, v in master.items()
    }
    e_bias = torch.from_numpy(e_bias_cpu).to(device=dev, dtype=torch.float32)
    muon_m_i8: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if not cpu_offload:
        master = {k: v.to(dev) for k, v in master.items()}
        for k in list(muon_m.keys()):
            v = muon_m[k]
            if int8_muon_m and k in EXPERT_4D_KEYS:
                q8, sc = _torch_quantize_int8_block(v.to(dev), torch, 128)
                muon_m_i8[k] = (q8, sc)
                del muon_m[k]
            else:
                muon_m[k] = v.to(dev)
        adam_m = {k: v.to(dev) for k, v in adam_m.items()}
        adam_v = {k: v.to(dev) for k, v in adam_v.items()}
        log(f"Static GPU allocation (bf16 weights + fp32 master + optimizer states): {torch.cuda.memory_allocated(dev) / (1024**3):.2f} GiB")

    # Precompute split-half RoPE caches [1, 1, T, D].
    Hq_c = CFG_MOE["num_attention_heads"]
    Hkv_c = CFG_MOE["num_key_value_heads"]
    E_c = CFG_MOE["num_experts"]
    K_c = CFG_MOE["num_experts_per_tok"]
    eps_c = CFG_MOE["rms_norm_eps"]
    D = CFG_MOE["head_dim"]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / float(D)))
    freqs = torch.outer(torch.arange(seq_len, device=dev, dtype=torch.float32), inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    cos_t = emb_f.cos()[None, None, :, :]
    sin_t = emb_f.sin()[None, None, :, :]

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps_c) * w.float()).to(x.dtype)

    def apply_rope(x: torch.Tensor, ct: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        h = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., h:], xf[..., :h]], dim=-1)
        return (xf * ct + rot * st).to(x.dtype)

    def _gqa_attn_stateless(
        h: torch.Tensor,
        w_in: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_o: torch.Tensor,
        w_qn: torch.Tensor,
        w_kn: torch.Tensor,
        ct: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        r = rms_norm(h, w_in)
        q = F.linear(r, w_q).view(B, T, Hq_c, D).transpose(1, 2)
        k = F.linear(r, w_k).view(B, T, Hkv_c, D).transpose(1, 2)
        v = F.linear(r, w_v).view(B, T, Hkv_c, D).transpose(1, 2)
        q = apply_rope(rms_norm(q, w_qn), ct, st)
        k = apply_rope(rms_norm(k, w_kn), ct, st)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        ao = ao.transpose(1, 2).contiguous().view(B, T, Hq_c * D)
        return h + F.linear(ao, w_o)

    def _dense_layer_body_eager(
        h: torch.Tensor,
        w_in: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_o: torch.Tensor,
        w_qn: torch.Tensor,
        w_kn: torch.Tensor,
        w_post: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        ct: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        h = _gqa_attn_stateless(h, w_in, w_q, w_k, w_v, w_o, w_qn, w_kn, ct, st)
        r = rms_norm(h, w_post)
        return h + F.linear(F.silu(F.linear(r, wg)) * F.linear(r, wu), wd)

    def _moe_layer_body_eager(
        h: torch.Tensor,
        w_in: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_o: torch.Tensor,
        w_qn: torch.Tensor,
        w_kn: torch.Tensor,
        w_post: torch.Tensor,
        w_router: torch.Tensor,
        wg_l: torch.Tensor,
        wu_l: torch.Tensor,
        wd_l: torch.Tensor,
        eb_row: torch.Tensor,
        ct: torch.Tensor,
        st: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = _gqa_attn_stateless(h, w_in, w_q, w_k, w_v, w_o, w_qn, w_kn, ct, st)
        B, T, H = h.shape
        r = rms_norm(h, w_post).view(-1, H)
        raw_cap = math.ceil((B * T) * K_c * EXPERT_CAPACITY_FACTOR / E_c)
        cap = ((raw_cap + 63) // 64) * 64
        out, r_z, actual_load = _moe_dispatch_bmm_impl(r, w_router, wg_l, wu_l, wd_l, eb_row, E_c, K_c, cap, torch, F)
        return h + out.view(B, T, H), r_z, actual_load

    def _ce_chunk_eager(hc: torch.Tensor, tc: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(hc, emb).float()
        lse = torch.logsumexp(logits, dim=-1)
        tgt = logits.gather(-1, tc[:, None]).squeeze(-1)
        return (lse - tgt).sum(), lse.pow(2).sum()

    def _newton_schulz_5_batched_eager(g3d: torch.Tensor) -> torch.Tensor:
        return _newton_schulz_5_batched_impl(g3d, torch)

    use_compile = not args.no_compile
    if use_compile:
        log("Compiling stateless _moe_layer_body, _dense_layer_body, _ce_chunk_fn, and batched NS5 with torch.compile...")
        _moe_layer_body = torch.compile(_moe_layer_body_eager)
        _dense_layer_body = torch.compile(_dense_layer_body_eager)
        _ce_chunk_fn = torch.compile(_ce_chunk_eager, dynamic=True)
        ns5_batched = torch.compile(_newton_schulz_5_batched_eager, dynamic=True)
    else:
        _moe_layer_body = _moe_layer_body_eager
        _dense_layer_body = _dense_layer_body_eager
        _ce_chunk_fn = _ce_chunk_eager
        ns5_batched = _newton_schulz_5_batched_eager
    log(f"Compile={use_compile}, unckpt_every={args.unckpt_every}, ce_chunk={CE_CHUNK_TOKENS}, export_hf={not args.no_export_hf}")

    def chunked_ce_z(hidden: torch.Tensor, targets: torch.Tensor, valid_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        H = hidden.shape[-1]
        hs = hidden[:, :valid_len, :].reshape(-1, H)
        ts = targets[:, :valid_len].reshape(-1)
        n_tok = hs.shape[0]
        ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
        z_sum = torch.zeros((), device=dev, dtype=torch.float32)
        emb = gpu_p["embed_tokens"]
        for s in range(0, n_tok, CE_CHUNK_TOKENS):
            c_part, z_part = _ce_chunk_fn(hs[s : s + CE_CHUNK_TOKENS], ts[s : s + CE_CHUNK_TOKENS], emb)
            ce_sum = ce_sum + c_part
            z_sum = z_sum + z_part
        return ce_sum / float(n_tok), z_sum / float(n_tok)

    def forward_loss(seqs: torch.Tensor, use_mtp: bool = True):
        h = F.embedding(seqs, gpu_p["embed_tokens"])
        grad_on = torch.is_grad_enabled()
        l0_args = (
            gpu_p["layer0.input_ln"], gpu_p["layer0.q_proj"], gpu_p["layer0.k_proj"],
            gpu_p["layer0.v_proj"], gpu_p["layer0.o_proj"], gpu_p["layer0.q_norm"],
            gpu_p["layer0.k_norm"], gpu_p["layer0.post_ln"], gpu_p["layer0.gate_proj"],
            gpu_p["layer0.up_proj"], gpu_p["layer0.down_proj"],
        )
        if grad_on:
            h = checkpoint(_dense_layer_body, h, *l0_args, cos_t, sin_t, use_reentrant=False)
        else:
            h = _dense_layer_body(h, *l0_args, cos_t, sin_t)

        rz_acc = torch.zeros((), device=dev, dtype=torch.float32)
        loads = []
        for li in range(N_MOE_LAYERS):
            m_args = (
                gpu_p["moe_layers.input_ln"][li], gpu_p["moe_layers.q_proj"][li],
                gpu_p["moe_layers.k_proj"][li], gpu_p["moe_layers.v_proj"][li],
                gpu_p["moe_layers.o_proj"][li], gpu_p["moe_layers.q_norm"][li],
                gpu_p["moe_layers.k_norm"][li], gpu_p["moe_layers.post_ln"][li],
                gpu_p["moe_layers.router_w"][li], gpu_p["moe_layers.e_gate_proj"][li],
                gpu_p["moe_layers.e_up_proj"][li], gpu_p["moe_layers.e_down_proj"][li],
                e_bias[li],
            )
            use_ckpt = grad_on and not (args.unckpt_every > 0 and ((li + 1) % args.unckpt_every == 0))
            if use_ckpt:
                h, rz, ld = checkpoint(_moe_layer_body, h, *m_args, cos_t, sin_t, use_reentrant=False)
            else:
                h, rz, ld = _moe_layer_body(h, *m_args, cos_t, sin_t)
            rz_acc = rz_acc + rz
            loads.append(ld)
        rz_mean = rz_acc / float(N_MOE_LAYERS)
        load_mat = torch.stack(loads, dim=0)
        h_norm = rms_norm(h, gpu_p["final_norm"])
        tgt1 = seqs[:, 1:]
        ce1, z1 = chunked_ce_z(h_norm, tgt1, seq_len - 1)
        if use_mtp:
            emb_next = F.embedding(tgt1, gpu_p["embed_tokens"])
            cat = torch.cat([rms_norm(h[:, :-1, :], gpu_p["mtp.h_norm"]), rms_norm(emb_next, gpu_p["mtp.e_norm"])], dim=-1)
            cat_p = F.pad(cat, (0, 0, 0, 1))
            hm = F.linear(cat_p, gpu_p["mtp.eh_proj"])
            mtp_args = (
                gpu_p["mtp.input_ln"], gpu_p["mtp.q_proj"], gpu_p["mtp.k_proj"],
                gpu_p["mtp.v_proj"], gpu_p["mtp.o_proj"], gpu_p["mtp.q_norm"],
                gpu_p["mtp.k_norm"], gpu_p["mtp.post_ln"], gpu_p["mtp.gate_proj"],
                gpu_p["mtp.up_proj"], gpu_p["mtp.down_proj"],
            )
            hm = _dense_layer_body(hm, *mtp_args, cos_t, sin_t)
            hm = rms_norm(hm, gpu_p["mtp.out_norm"])
            ce2, _ = chunked_ce_z(hm, seqs[:, 2:], seq_len - 2)
        else:
            ce2 = torch.zeros((), device=dev, dtype=torch.float32)
        total = ce1 + MTP_WEIGHT * ce2 + LOGIT_Z_LOSS_COEFF * z1 + ROUTER_Z_LOSS_COEFF * rz_mean
        return total, ce1.detach(), ce2.detach(), rz_mean.detach(), load_mat

    @torch.no_grad()
    def optimizer_step(lr_m: float, lr_a: float, step_i: int, avg_load: torch.Tensor, gamma: float) -> float:
        # Gradients are already averaged by (tot * inv_ga).backward(); do NOT divide by grad_accum again.
        sq = torch.zeros((), device=dev, dtype=torch.float32)
        for p in gpu_p.values():
            if p.grad is not None:
                sq.add_(p.grad.float().pow(2).sum())
        gnorm = float(sq.sqrt().item())
        cscale = min(1.0, CLIP_NORM / (gnorm + 1e-6))
        bc1 = 1.0 - (ADAM_B1 ** step_i)
        bc2 = 1.0 - (ADAM_B2 ** step_i)

        for name, shape, is_m in specs:
            gp = gpu_p[name]
            if gp.grad is None:
                continue
            g_scale = cscale
            if is_m:
                adj = 0.2 * math.sqrt(float(max(shape[-2], shape[-1])))
                wd_fac = 1.0 - lr_m * MUON_WD
                step_alpha = -lr_m * adj
                if cpu_offload:
                    g_cpu = gp.grad.float().cpu() * g_scale
                    m_prev = muon_m[name].float()
                    m_new = (MUON_BETA * m_prev + (1.0 - MUON_BETA) * g_cpu).to(torch.bfloat16)
                    u = (MUON_BETA * m_new.float() + (1.0 - MUON_BETA) * g_cpu).to(torch.bfloat16)
                    u_flat = u.view(-1, shape[-2], shape[-1])
                    m_flat = master[name].view(-1, shape[-2], shape[-1])
                    for s in range(0, u_flat.shape[0], NS_BATCH_SIZE):
                        e = min(s + NS_BATCH_SIZE, u_flat.shape[0])
                        orth_c = ns5_batched(u_flat[s:e].to(dev)).cpu()
                        m_flat[s:e].mul_(wd_fac).add_(orth_c, alpha=step_alpha)
                    muon_m[name] = m_new
                    gp.copy_(master[name].to(torch.bfloat16))
                elif name in muon_m_i8:
                    q_all, s_all = muon_m_i8[name]
                    q_flat = q_all.view(-1, shape[-2], shape[-1])
                    s_flat = s_all.view(-1, shape[-2], shape[-1] // 128)
                    g_flat = gp.grad.view(-1, shape[-2], shape[-1])
                    m_flat = master[name].view(-1, shape[-2], shape[-1])
                    gp_flat = gp.view(-1, shape[-2], shape[-1])
                    for s in range(0, q_flat.shape[0], NS_BATCH_SIZE):
                        e = min(s + NS_BATCH_SIZE, q_flat.shape[0])
                        gc = g_flat[s:e].float() * g_scale
                        mp = _torch_dequantize_int8_block(q_flat[s:e], s_flat[s:e], torch, 128)
                        mn = MUON_BETA * mp + (1.0 - MUON_BETA) * gc
                        u = (MUON_BETA * mn + (1.0 - MUON_BETA) * gc).to(torch.bfloat16)
                        orth_c = ns5_batched(u)
                        m_flat[s:e].mul_(wd_fac).add_(orth_c, alpha=step_alpha)
                        gp_flat[s:e].copy_(m_flat[s:e].to(torch.bfloat16))
                        qc, sc = _torch_quantize_int8_block(mn, torch, 128)
                        q_flat[s:e].copy_(qc)
                        s_flat[s:e].copy_(sc)
                else:
                    g_flat = gp.grad.view(-1, shape[-2], shape[-1])
                    mm_flat = muon_m[name].view(-1, shape[-2], shape[-1])
                    m_flat = master[name].view(-1, shape[-2], shape[-1])
                    gp_flat = gp.view(-1, shape[-2], shape[-1])
                    for s in range(0, g_flat.shape[0], NS_BATCH_SIZE):
                        e = min(s + NS_BATCH_SIZE, g_flat.shape[0])
                        gc = g_flat[s:e].float() * g_scale
                        mn = (MUON_BETA * mm_flat[s:e].float() + (1.0 - MUON_BETA) * gc).to(torch.bfloat16)
                        u = (MUON_BETA * mn.float() + (1.0 - MUON_BETA) * gc).to(torch.bfloat16)
                        orth_c = ns5_batched(u)
                        m_flat[s:e].mul_(wd_fac).add_(orth_c, alpha=step_alpha)
                        mm_flat[s:e].copy_(mn)
                        gp_flat[s:e].copy_(m_flat[s:e].to(torch.bfloat16))
            else:
                wd = EMBED_WD if name == "embed_tokens" else 0.0
                if cpu_offload:
                    g_cpu = gp.grad.float().cpu() * g_scale
                    mn = adam_m[name].mul_(ADAM_B1).add_(g_cpu, alpha=1.0 - ADAM_B1)
                    vn = adam_v[name].mul_(ADAM_B2).addcmul_(g_cpu, g_cpu, value=1.0 - ADAM_B2)
                    master[name].mul_(1.0 - lr_a * wd).addcdiv_(mn / bc1, (vn / bc2).sqrt().add_(ADAM_EPS), value=-lr_a)
                    gp.copy_(master[name].to(torch.bfloat16))
                else:
                    g_gpu = gp.grad.float() * g_scale
                    mn = adam_m[name].mul_(ADAM_B1).add_(g_gpu, alpha=1.0 - ADAM_B1)
                    vn = adam_v[name].mul_(ADAM_B2).addcmul_(g_gpu, g_gpu, value=1.0 - ADAM_B2)
                    master[name].mul_(1.0 - lr_a * wd).addcdiv_(mn / bc1, (vn / bc2).sqrt().add_(ADAM_EPS), value=-lr_a)
                    gp.copy_(master[name].to(torch.bfloat16))
            gp.grad = None

        e_bias.add_(torch.sign((1.0 / float(E_c)) - avg_load), alpha=gamma)
        return gnorm

    src_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    @torch.no_grad()
    def save_resume(step_i: int, tok_seen: int, stream_st: dict[str, Any]) -> None:
        out_dir = Path(args.work_dir) / "resume_state"
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, tuple[Any, str]] = {"e_bias": (e_bias.cpu().numpy(), "F32")}
        for name, _, is_m in specs:
            tensors[f"p.{name}"] = (master[name].cpu().numpy(), "F32")
            if is_m:
                if name in muon_m_i8:
                    q8_t, sc_t = muon_m_i8[name]
                    tensors[f"mm_q.{name}"] = (q8_t.cpu().numpy(), "I8")
                    tensors[f"mm_s.{name}"] = (sc_t.cpu().numpy(), "F16")
                else:
                    q8, sc = quantize_int8_block(muon_m[name].float().cpu().numpy())
                    tensors[f"mm_q.{name}"] = (q8, "I8")
                    tensors[f"mm_s.{name}"] = (sc, "F16")
            else:
                tensors[f"am.{name}"] = (adam_m[name].cpu().numpy(), "F32")
                tensors[f"av.{name}"] = (adam_v[name].cpu().numpy(), "F32")
        free_b = shutil.disk_usage(out_dir).free
        est_b = sum(int(np.asarray(a).nbytes) for a, _ in tensors.values())
        if free_b < 2 * est_b:
            log(f"WARN low disk for atomic checkpoint: free={free_b / 1e9:.2f}GB < 2x est={est_b / 1e9:.2f}GB")
        sz = save_safetensors(out_dir / "state.safetensors", tensors, metadata={"format": "ameli_zero_moe_int8_v1"})
        (out_dir / "trainer_state.json").write_text(json.dumps({
            "project": "Ameli-Zero-3B-A0.8B",
            "backend": "pytorch_cuda",
            "grad_accum_recipe": "scaled_backward_once_v2",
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
        }, indent=2), encoding="utf-8")
        hf_msg = ""
        if not args.no_export_hf:
            try:
                script_dir = str(Path(__file__).resolve().parent)
                if script_dir not in sys.path:
                    sys.path.insert(0, script_dir)
                import export_qwen3_moe_hf as exp_mod

                hf_dir = Path(args.work_dir) / "hf_ckpt"
                er = exp_mod.export_checkpoint(out_dir / "state.safetensors", run_cfg, hf_dir, tok_dir=Path(args.tok_dir), export_mtp=True)
                hf_msg = f" hf={er['model_bytes'] / 1e9:.2f}GB ({er['keys']} keys)"
            except Exception as exc:
                log(f"WARN hf_ckpt export failed: {exc}")
        log(f"CHECKPOINT SAVED step={step_i} tokens={tok_seen:,} size={sz / 1e9:.2f} GB{hf_msg}")

    @torch.no_grad()
    def eval_all(step_i: int) -> dict[str, Any]:
        res = {}
        for dom in ("ru", "tt", "en", "code", "math"):
            arr = val_arrays[dom]
            n_u = min(args.eval_seqs, (arr.shape[0] // args.microbatch) * args.microbatch)
            losses = []
            for s in range(0, n_u, args.microbatch):
                seqs = torch.from_numpy(arr[s : s + args.microbatch].astype(np.int64)).to(dev)
                _, ce1, _, _, _ = forward_loss(seqs, use_mtp=False)
                losses.append(float(ce1.item()))
            m = sum(losses) / max(len(losses), 1)
            res[dom] = {"loss": round(m, 5), "ppl": round(math.exp(min(m, 20.0)), 3)}
        log(f"EVAL step={step_i}: " + " | ".join(f"{d}={v['loss']:.4f}" for d, v in res.items()))
        return res

    def lr_mult(step_i: int) -> tuple[float, float]:
        if step_i < args.warmup_steps:
            return float(step_i + 1) / float(max(args.warmup_steps, 1)), E_BIAS_GAMMA
        if args.decay_steps > 0 and step_i >= args.max_steps - args.decay_steps:
            rem = max(args.max_steps - step_i, 0)
            prog = 1.0 - float(rem) / float(args.decay_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)), 0.0
        return 1.0, E_BIAS_GAMMA

    grad_accum = args.global_batch_seqs // args.microbatch
    assert args.global_batch_seqs % args.microbatch == 0
    tokens_per_step = args.global_batch_seqs * seq_len
    inv_ga = 1.0 / float(grad_accum)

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
    deadline = T0 + args.max_hours * 3600.0
    rep_path = Path(args.work_dir) / "ameli_zero_3b_cuda_report.json"

    def write_report() -> None:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps({
            "project": "Ameli-Zero-3B-A0.8B v0.1",
            "backend": "pytorch_cuda",
            "grad_accum_recipe": "scaled_backward_once_v2",
            "source_sha256": src_sha256,
            "gpu_name": gpu_name,
            "vram_gib": round(vram_gb, 2),
            "cpu_offload": cpu_offload,
            "int8_muon_m": int8_muon_m,
            "compile": use_compile,
            "unckpt_every": args.unckpt_every,
            "step": cur_step,
            "tokens_seen": tokens_seen,
            "tok_s": round(last_tok_s, 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2),
            "eval_curves": eval_hist,
            "elapsed_sec": round(time.time() - T0, 1),
        }, indent=2) + "\n", encoding="utf-8")

    try:
        eval_hist[str(start_step)] = eval_all(start_step)
        write_report()
        for step in range(start_step + 1, args.max_steps + 1):
            if time.time() >= deadline:
                log(f"Wall-clock budget {args.max_hours}h hit at step={step - 1}; checkpointing cleanly.")
                save_resume(step - 1, tokens_seen, cur_stream_state())
                write_report()
                break
            if cur_seqs is None or cur_pos + args.global_batch_seqs > cur_seqs.shape[0]:
                cur_seqs, cur_chunk_start_cursors, cur_chunk_id, cur_chunk_sha = producer.next_chunk()
                cur_pos = 0

            b_np = cur_seqs[cur_pos : cur_pos + args.global_batch_seqs]
            cur_pos += args.global_batch_seqs
            t_s = time.time()
            ce1_s, ce2_s, rz_s = 0.0, 0.0, 0.0
            ld_sum = torch.zeros((N_MOE_LAYERS, CFG_MOE["num_experts"]), device=dev, dtype=torch.float32)

            for g_i in range(grad_accum):
                mb_np = b_np[g_i * args.microbatch : (g_i + 1) * args.microbatch]
                mb = torch.from_numpy(mb_np.astype(np.int64)).to(dev)
                tot, ce1, ce2, rz, ld = forward_loss(mb, use_mtp=True)
                (tot * inv_ga).backward()
                ce1_s += float(ce1.item())
                ce2_s += float(ce2.item())
                rz_s += float(rz.item())
                ld_sum.add_(ld)

            mult, gamma = lr_mult(step - 1)
            gnorm = optimizer_step(args.lr_muon * mult, args.lr_adam * mult, step, ld_sum * inv_ga, gamma)
            dt = time.time() - t_s
            tokens_seen += tokens_per_step
            cur_step = step
            if step > start_step + 1:
                step_times.append(dt)
            assert math.isfinite(ce1_s) and math.isfinite(gnorm), f"Non-finite at step {step}"

            avg_s = sum(step_times[-10:]) / len(step_times[-10:]) if step_times else dt
            last_tok_s = tokens_per_step / avg_s
            if step <= start_step + 5 or step % 5 == 0:
                peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
                log(f"step={step:5d} ce={ce1_s*inv_ga:.4f} mtp={ce2_s*inv_ga:.4f} rz={rz_s*inv_ga:.2f} gn={gnorm:.3f} tok/s={last_tok_s:,.0f} dt={avg_s:.1f}s peak={peak_gb:.2f}GiB tok_seen={tokens_seen/1e6:.1f}M")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true")
    ap.add_argument("--tok-dir", default="/content/ameli_zero/tokenizer")
    ap.add_argument("--val-dir", default="/content/ameli_zero/val_tokens")
    ap.add_argument("--resume-dir", default="")
    ap.add_argument("--work-dir", default="/content/ameli_zero_run")
    ap.add_argument("--cache-dir", default="/content/zero_stream")
    ap.add_argument("--cpu-offload", action="store_true", default=None)
    ap.add_argument("--int8-muon-m", action="store_true", default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-export-hf", action="store_true")
    ap.add_argument("--unckpt-every", type=int, default=0)
    ap.add_argument("--phase", choices=["pretrain", "anneal"], default="pretrain")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--rope-theta", type=float, default=CFG_MOE["rope_theta"])
    ap.add_argument("--global-batch-seqs", type=int, default=64)
    ap.add_argument("--microbatch", type=int, default=1)
    ap.add_argument("--eval-seqs", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--lr-muon", type=float, default=1e-3)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--chunk-tokens", type=int, default=50_000_000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=6.0)
    args = ap.parse_args()
    if args.cpu_self_test:
        run_cpu_self_test()
        return
    train_main(args)


if __name__ == "__main__":
    main()
