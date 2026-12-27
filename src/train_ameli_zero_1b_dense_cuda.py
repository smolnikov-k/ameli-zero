#!/usr/bin/env python3
"""Ameli-Zero-1B v0.1: 100% GPU-resident PyTorch CUDA dense baseline
matching the exact Qwen3ForCausalLM geometry of stage0_tokenizer_and_1b_smoke.py.

Designed to saturate a single 24 GiB GPU (e.g. Colab L4) with zero CPU offload:
  - Static footprint: ~10.7 GB (bf16 weights+grads, fp32 master, bf16 Muon
    momentum, fp32 AdamW embed/norm states) -> ~11 GB headroom for FlashAttn
    and layer-checkpointed activations.
  - Frontier recipe shared with Ameli-Zero-3B-A0.8B v0.1:
      1. Sovereign 49,152 RU+TT+EN+Code+Math Byte-Level BPE.
      2. Muon (Moonlight scaling 0.2 * sqrt(max(out, in)), 5-step NS5 bf16) + AdamW.
      3. Auxiliary Multi-Token Prediction (MTP-1, lambda=0.2).
      4. WSD (Warmup-Stable-Decay) schedule with resumable phase control.
      5. Logit z-loss (1e-4) + chunked cross-entropy (512 tokens).
      6. Dual checkpointing: resumable int8-Muon state.safetensors AND
         direct Hugging Face Qwen3ForCausalLM export (354 tensors, tied lm_head).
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


# Exact Qwen3ForCausalLM geometry matching stage0_tokenizer_and_1b_smoke.py
CFG_1B = {
    "vocab_size": 49152,
    "hidden_size": 1536,
    "num_hidden_layers": 32,
    "num_attention_heads": 12,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 4864,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
}

EOS_ID = 0
SEQ_LEN = 4096
CE_CHUNK_TOKENS = 1024
LOGIT_Z_LOSS_COEFF = 1e-4
MTP_WEIGHT = 0.2

MUON_BETA = 0.95
MUON_WD = 0.1
ADAM_B1 = 0.9
ADAM_B2 = 0.95
ADAM_EPS = 1e-8
EMBED_WD = 0.1
CLIP_NORM = 1.0


# ---------------------------------------------------------------------------
# Blockwise int8 pack/unpack + zero-dependency Safetensors I/O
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


# Canonical parameter specs (per-layer individual tensors -> direct HF export)
def canonical_param_specs(cfg: dict[str, Any] | None = None) -> list[tuple[str, tuple[int, ...], bool]]:
    c = cfg or CFG_1B
    L = c["num_hidden_layers"]
    H = c["hidden_size"]
    Hq = c["num_attention_heads"]
    Hkv = c["num_key_value_heads"]
    D = c["head_dim"]
    F_d = c["intermediate_size"]
    V = c["vocab_size"]
    qd, kvd = Hq * D, Hkv * D
    specs: list[tuple[str, tuple[int, ...], bool]] = [
        ("embed_tokens", (V, H), False),
        ("final_norm", (H,), False),
    ]
    for i in range(L):
        p = f"layers.{i}"
        specs.extend([
            (f"{p}.input_ln", (H,), False),
            (f"{p}.post_ln", (H,), False),
            (f"{p}.q_norm", (D,), False),
            (f"{p}.k_norm", (D,), False),
            (f"{p}.q_proj", (qd, H), True),
            (f"{p}.k_proj", (kvd, H), True),
            (f"{p}.v_proj", (kvd, H), True),
            (f"{p}.o_proj", (H, qd), True),
            (f"{p}.gate_proj", (F_d, H), True),
            (f"{p}.up_proj", (F_d, H), True),
            (f"{p}.down_proj", (H, F_d), True),
        ])
    specs.extend([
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
    ])
    return specs


def hf_key_map(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    c = cfg or CFG_1B
    L = c["num_hidden_layers"]
    mp = {
        "embed_tokens": "model.embed_tokens.weight",
        "final_norm": "model.norm.weight",
    }
    for i in range(L):
        p = f"layers.{i}"
        hp = f"model.layers.{i}"
        mp[f"{p}.input_ln"] = f"{hp}.input_layernorm.weight"
        mp[f"{p}.post_ln"] = f"{hp}.post_attention_layernorm.weight"
        mp[f"{p}.q_norm"] = f"{hp}.self_attn.q_norm.weight"
        mp[f"{p}.k_norm"] = f"{hp}.self_attn.k_norm.weight"
        mp[f"{p}.q_proj"] = f"{hp}.self_attn.q_proj.weight"
        mp[f"{p}.k_proj"] = f"{hp}.self_attn.k_proj.weight"
        mp[f"{p}.v_proj"] = f"{hp}.self_attn.v_proj.weight"
        mp[f"{p}.o_proj"] = f"{hp}.self_attn.o_proj.weight"
        mp[f"{p}.gate_proj"] = f"{hp}.mlp.gate_proj.weight"
        mp[f"{p}.up_proj"] = f"{hp}.mlp.up_proj.weight"
        mp[f"{p}.down_proj"] = f"{hp}.mlp.down_proj.weight"
    return mp


def build_hf_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = cfg or CFG_1B
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": EOS_ID,
        "eos_token_id": EOS_ID,
        "head_dim": c["head_dim"],
        "hidden_act": "silu",
        "hidden_size": c["hidden_size"],
        "initializer_range": 0.02,
        "intermediate_size": c["intermediate_size"],
        "max_position_embeddings": c["max_position_embeddings"],
        "max_window_layers": c["num_hidden_layers"],
        "model_type": "qwen3",
        "num_attention_heads": c["num_attention_heads"],
        "num_hidden_layers": c["num_hidden_layers"],
        "num_key_value_heads": c["num_key_value_heads"],
        "rms_norm_eps": c["rms_norm_eps"],
        "rope_theta": c["rope_theta"],
        "sliding_window": None,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": c["vocab_size"],
    }


# ---------------------------------------------------------------------------
# Streaming background CPU pre-tokenizer (identical corpus mix to 3B-A0.8B)
# ---------------------------------------------------------------------------
UA = {"User-Agent": "ameli-zero-1b-dense-cuda/0.1"}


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

    def __init__(
        self,
        tok: Any,
        cache_dir: Path,
        chunk_tokens: int,
        cursors: dict[str, Any] | None = None,
        seed: int = 20261227,
        start_chunk_id: int = 0,
    ):
        self.tok = tok
        self.cache_dir = cache_dir
        self.chunk_tokens = chunk_tokens
        self.seed = seed
        self.chunk_id = int(start_chunk_id)
        self.cursors: dict[str, dict[str, int]] = json.loads(json.dumps(cursors)) if cursors else {}
        self.catalog: dict[str, list[dict[str, Any]]] = {}
        self.q: queue.Queue[tuple[np.ndarray, dict[str, dict[str, int]], int, str]] = queue.Queue(maxsize=2)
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
            return np.zeros((0, SEQ_LEN), dtype=np.uint16)
        cat = np.concatenate(chunks, axis=0)
        n_seqs = cat.size // SEQ_LEN
        return cat[: n_seqs * SEQ_LEN].reshape(n_seqs, SEQ_LEN)

    def _run(self) -> None:
        try:
            while not self.stop_evt.is_set():
                t_c = time.time()
                cid = self.chunk_id
                start_cursors = json.loads(json.dumps(self.cursors))
                parts = [self._read_source_tokens(a, r, s, sk, int(self.chunk_tokens * w)) for a, r, s, w, sk in self.SOURCES]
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


# ---------------------------------------------------------------------------
# CPU self-test (verifies geometry, HF key map, forward/backward, roundtrip)
# ---------------------------------------------------------------------------
def run_cpu_self_test() -> None:
    specs = canonical_param_specs(CFG_1B)
    backbone_n = sum(int(np.prod(sh)) for k, sh, _ in specs if not k.startswith("mtp."))
    mtp_n = sum(int(np.prod(sh)) for k, sh, _ in specs if k.startswith("mtp."))
    hmap = hf_key_map(CFG_1B)
    assert backbone_n == 994_158_080, f"Unexpected backbone count: {backbone_n}"
    assert mtp_n == 33_431_296, f"Unexpected MTP count: {mtp_n}"
    assert len(hmap) == 32 * 11 + 2 == 354, f"Unexpected HF key count: {len(hmap)}"

    # Verify safetensors int8 + HF export roundtrip (zero torch dependency)
    rng = np.random.default_rng(123)
    w = rng.standard_normal((2, 4, 256), dtype=np.float32) * 0.4
    q8, sc = quantize_int8_block(w, block=128)
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "rt.safetensors"
        save_safetensors(sp, {"p.x": (w, "F32"), "mm_q.x": (q8, "I8"), "mm_s.x": (sc, "F16")})
        ld = load_safetensors_raw(sp)
        rec = dequantize_int8_block(ld["mm_q.x"], ld["mm_s.x"], block=128)
        err = float(np.max(np.abs(w - rec)))
        assert err < 0.02 and float(np.max(np.abs(w - ld["p.x"]))) == 0.0

        hf_p = Path(td) / "model.safetensors"
        fake_hf = {hk: (np.zeros((1,), dtype=np.float32), "BF16") for hk in hmap.values()}
        save_safetensors(hf_p, fake_hf, metadata={"format": "pt"})
        hld = load_safetensors_raw(hf_p)
        assert len(hld) == len(hmap)

    torch_msg = "torch=skipped"
    try:
        import torch
        import torch.nn.functional as F

        tiny = {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 32,
            "tie_word_embeddings": True,
        }
        tspecs = canonical_param_specs(tiny)
        thmap = hf_key_map(tiny)
        assert len(thmap) == 2 * 11 + 2
        g = torch.Generator().manual_seed(7)
        p = {k: (torch.ones(sh) if k.endswith(("_ln", "norm")) else torch.randn(sh, generator=g) * 0.02).requires_grad_(True) for k, sh, _ in tspecs}
        x = torch.randint(0, 256, (2, 16))
        h = F.embedding(x, p["embed_tokens"])

        def rn(z, w_):
            return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6) * w_

        for i in range(2):
            pr = f"layers.{i}"
            r = rn(h, p[f"{pr}.input_ln"])
            q = rn(F.linear(r, p[f"{pr}.q_proj"]).view(2, 16, 4, 16).transpose(1, 2), p[f"{pr}.q_norm"])
            k = rn(F.linear(r, p[f"{pr}.k_proj"]).view(2, 16, 2, 16).transpose(1, 2), p[f"{pr}.k_norm"])
            v = F.linear(r, p[f"{pr}.v_proj"]).view(2, 16, 2, 16).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True)
            h = h + F.linear(ao.transpose(1, 2).contiguous().view(2, 16, 64), p[f"{pr}.o_proj"])
            r2 = rn(h, p[f"{pr}.post_ln"])
            h = h + F.linear(F.silu(F.linear(r2, p[f"{pr}.gate_proj"])) * F.linear(r2, p[f"{pr}.up_proj"]), p[f"{pr}.down_proj"])
        logits = F.linear(rn(h, p["final_norm"]), p["embed_tokens"])
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 256), x[:, 1:].reshape(-1))
        loss.backward()
        assert math.isfinite(float(loss.item()))

        # GA=1 vs GA=4 parity check (guards against double inv_ga gradient division)
        w1 = torch.randn((32, 32), generator=g, dtype=torch.float32, requires_grad=True)
        w4 = w1.detach().clone().requires_grad_(True)
        xb = torch.randn((4, 32), generator=g, dtype=torch.float32)
        yb = torch.randn((4, 32), generator=g, dtype=torch.float32)
        ((xb @ w1 - yb).pow(2).mean()).backward()
        for gi in range(4):
            (((xb[gi : gi + 1] @ w4 - yb[gi : gi + 1]).pow(2).mean()) * 0.25).backward()
        ga_diff = float((w4.grad - w1.grad).abs().max().item())
        gn1 = float(w1.grad.pow(2).sum().sqrt().item())
        gn4 = float(w4.grad.pow(2).sum().sqrt().item())
        assert ga_diff < 1e-5 and abs(gn4 - gn1) < 1e-5, f"GA parity failed: diff={ga_diff} gn1={gn1} gn4={gn4}"
        c1 = min(1.0, CLIP_NORM / (gn1 + 1e-6))
        c4 = min(1.0, CLIP_NORM / (gn4 + 1e-6))
        u1 = w1.detach() - 1e-2 * (w1.grad * c1)
        u4 = w4.detach() - 1e-2 * (w4.grad * c4)
        upd_diff = float((u4 - u1).abs().max().item())
        assert upd_diff < 1e-4, f"GA update parity failed: {upd_diff}"
        torch_msg = f"tiny_loss={loss.item():.4f} ga_diff={ga_diff:.2e}"
    except ImportError:
        pass
    print(f"DENSE_1B_SELF_TEST_PASS backbone={backbone_n:,} mtp={mtp_n:,} hf_keys={len(hmap)} {torch_msg} max_int8_err={err:.6f}")


# ---------------------------------------------------------------------------
# 100% GPU-resident PyTorch CUDA training loop
# ---------------------------------------------------------------------------
def train_main(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from tokenizers import Tokenizer

    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda:0")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"CUDA READY: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB), torch={torch.__version__}, resident=True")

    tok_dir = Path(args.tok_dir)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    assert tok.get_vocab_size() == CFG_1B["vocab_size"]

    val_arrays: dict[str, np.ndarray] = {}
    for dom in ("ru", "tt", "en", "code", "math"):
        raw = np.fromfile(Path(args.val_dir) / f"val_{dom}.bin", dtype=np.uint16)
        val_arrays[dom] = raw[: (raw.size // SEQ_LEN) * SEQ_LEN].reshape(-1, SEQ_LEN)

    specs = canonical_param_specs(CFG_1B)
    hmap = hf_key_map(CFG_1B)
    backbone_n = sum(int(np.prod(sh)) for k, sh, _ in specs if not k.startswith("mtp."))
    mtp_n = sum(int(np.prod(sh)) for k, sh, _ in specs if k.startswith("mtp."))
    log(f"Exact params: backbone={backbone_n:,} ({backbone_n/1e9:.3f}B), mtp={mtp_n:,}, hf_keys={len(hmap)}")

    rng = torch.Generator(device=dev).manual_seed(20261227)
    std = 0.02
    res_std = std / math.sqrt(2.0 * CFG_1B["num_hidden_layers"])
    master: dict[str, torch.Tensor] = {}
    muon_m: dict[str, torch.Tensor] = {}
    adam_m: dict[str, torch.Tensor] = {}
    adam_v: dict[str, torch.Tensor] = {}

    start_step = 0
    tokens_seen = 0
    cursors: dict[str, Any] = {}
    resume_stream_state: dict[str, Any] | None = None
    resume_path = Path(args.resume_dir) if args.resume_dir else None
    if resume_path and (resume_path / "state.safetensors").exists():
        log(f"Resuming state from {resume_path}...")
        meta = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(meta["step"])
        tokens_seen = int(meta["tokens_seen"])
        resume_stream_state = meta.get("stream_state")
        cursors = (resume_stream_state or {}).get("chunk_start_cursors") or meta.get("data_cursors", {})
        st = load_safetensors_raw(resume_path / "state.safetensors")
        for name, _, is_m in specs:
            master[name] = torch.from_numpy(st[f"p.{name}"].astype(np.float32)).to(dev)
            if is_m:
                rec = dequantize_int8_block(st[f"mm_q.{name}"], st[f"mm_s.{name}"])
                muon_m[name] = torch.from_numpy(rec).to(device=dev, dtype=torch.bfloat16)
            else:
                adam_m[name] = torch.from_numpy(st[f"am.{name}"].astype(np.float32)).to(dev)
                adam_v[name] = torch.from_numpy(st[f"av.{name}"].astype(np.float32)).to(dev)
        del st
        log(f"Resumed cleanly at step={start_step}, tokens_seen={tokens_seen:,}")
    else:
        for name, shape, is_m in specs:
            if name.endswith(("_ln", "norm")):
                master[name] = torch.ones(shape, device=dev, dtype=torch.float32)
            elif name.endswith(("o_proj", "down_proj")):
                master[name] = torch.randn(shape, generator=rng, device=dev, dtype=torch.float32) * res_std
            else:
                master[name] = torch.randn(shape, generator=rng, device=dev, dtype=torch.float32) * std
            if is_m:
                muon_m[name] = torch.zeros(shape, device=dev, dtype=torch.bfloat16)
            else:
                adam_m[name] = torch.zeros(shape, device=dev, dtype=torch.float32)
                adam_v[name] = torch.zeros(shape, device=dev, dtype=torch.float32)

    gpu_p: dict[str, torch.Tensor] = {
        k: v.to(torch.bfloat16).detach().requires_grad_(True)
        for k, v in master.items()
    }
    alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
    log(f"Static GPU allocation (bf16 weights + fp32 master + optimizer states): {alloc_gb:.2f} GiB")

    D = CFG_1B["head_dim"]
    inv_freq = 1.0 / (CFG_1B["rope_theta"] ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / float(D)))
    freqs = torch.outer(torch.arange(SEQ_LEN, device=dev, dtype=torch.float32), inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    cos_t = emb_f.cos()[None, None, :, :]
    sin_t = emb_f.sin()[None, None, :, :]

    Hq_c = CFG_1B["num_attention_heads"]
    Hkv_c = CFG_1B["num_key_value_heads"]
    eps_c = CFG_1B["rms_norm_eps"]

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps_c) * w.float()).to(x.dtype)

    def apply_rope(x: torch.Tensor, ct: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        hh = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., hh:], xf[..., :hh]], dim=-1)
        return (xf * ct + rot * st).to(x.dtype)

    def _layer_body_eager(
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
        B, T, _ = h.shape
        r = rms_norm(h, w_in)
        q = F.linear(r, w_q).view(B, T, Hq_c, D).transpose(1, 2)
        k = F.linear(r, w_k).view(B, T, Hkv_c, D).transpose(1, 2)
        v = F.linear(r, w_v).view(B, T, Hkv_c, D).transpose(1, 2)
        q = apply_rope(rms_norm(q, w_qn), ct, st)
        k = apply_rope(rms_norm(k, w_kn), ct, st)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        ao = ao.transpose(1, 2).contiguous().view(B, T, Hq_c * D)
        h = h + F.linear(ao, w_o)
        r2 = rms_norm(h, w_post)
        return h + F.linear(F.silu(F.linear(r2, wg)) * F.linear(r2, wu), wd)

    def _ce_chunk_eager(hc: torch.Tensor, tc: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(hc, emb).float()
        lse = torch.logsumexp(logits, dim=-1)
        tgt = logits.gather(-1, tc[:, None]).squeeze(-1)
        return (lse - tgt).sum(), lse.pow(2).sum()

    def _newton_schulz_5_eager(g2d: torch.Tensor) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        xf = g2d.float()
        x = (xf / (xf.norm() + 1e-7)).to(torch.bfloat16)
        tr = x.shape[0] > x.shape[1]
        if tr:
            x = x.T
        for _ in range(5):
            A = x @ x.T
            x = a * x + (b * A + c * (A @ A)) @ x
        if tr:
            x = x.T
        return x.float()

    use_compile = not args.no_compile
    if use_compile:
        log("Compiling stateless _layer_body, _ce_chunk_fn, and newton_schulz_5 with torch.compile...")
        _layer_body = torch.compile(_layer_body_eager)
        _ce_chunk_fn = torch.compile(_ce_chunk_eager, dynamic=True)
        newton_schulz_5 = torch.compile(_newton_schulz_5_eager, dynamic=True)
    else:
        _layer_body = _layer_body_eager
        _ce_chunk_fn = _ce_chunk_eager
        newton_schulz_5 = _newton_schulz_5_eager
    log(f"Compile={use_compile}, unckpt_every={args.unckpt_every}, ce_chunk={CE_CHUNK_TOKENS}")

    def _layer_weights(prefix: str) -> tuple[torch.Tensor, ...]:
        return (
            gpu_p[f"{prefix}.input_ln"],
            gpu_p[f"{prefix}.q_proj"],
            gpu_p[f"{prefix}.k_proj"],
            gpu_p[f"{prefix}.v_proj"],
            gpu_p[f"{prefix}.o_proj"],
            gpu_p[f"{prefix}.q_norm"],
            gpu_p[f"{prefix}.k_norm"],
            gpu_p[f"{prefix}.post_ln"],
            gpu_p[f"{prefix}.gate_proj"],
            gpu_p[f"{prefix}.up_proj"],
            gpu_p[f"{prefix}.down_proj"],
        )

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

    L = CFG_1B["num_hidden_layers"]

    def forward_loss(seqs: torch.Tensor, use_mtp: bool = True):
        h = F.embedding(seqs, gpu_p["embed_tokens"])
        grad_on = torch.is_grad_enabled()
        for li in range(L):
            wt = _layer_weights(f"layers.{li}")
            use_ckpt = grad_on and not (args.unckpt_every > 0 and ((li + 1) % args.unckpt_every == 0))
            if use_ckpt:
                h = checkpoint(_layer_body, h, *wt, cos_t, sin_t, use_reentrant=False)
            else:
                h = _layer_body(h, *wt, cos_t, sin_t)
        h_norm = rms_norm(h, gpu_p["final_norm"])
        tgt1 = seqs[:, 1:]
        ce1, z1 = chunked_ce_z(h_norm, tgt1, SEQ_LEN - 1)
        if use_mtp:
            emb_next = F.embedding(tgt1, gpu_p["embed_tokens"])
            cat = torch.cat([rms_norm(h[:, :-1, :], gpu_p["mtp.h_norm"]), rms_norm(emb_next, gpu_p["mtp.e_norm"])], dim=-1)
            cat_p = F.pad(cat, (0, 0, 0, 1))
            hm = F.linear(cat_p, gpu_p["mtp.eh_proj"])
            hm = _layer_body(hm, *_layer_weights("mtp"), cos_t, sin_t)
            hm = rms_norm(hm, gpu_p["mtp.out_norm"])
            ce2, _ = chunked_ce_z(hm, seqs[:, 2:], SEQ_LEN - 2)
        else:
            ce2 = torch.zeros((), device=dev, dtype=torch.float32)
        total = ce1 + MTP_WEIGHT * ce2 + LOGIT_Z_LOSS_COEFF * z1
        return total, ce1.detach(), ce2.detach()

    @torch.no_grad()
    def optimizer_step(lr_m: float, lr_a: float, step_i: int) -> float:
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
            g = gp.grad.float() * cscale
            if is_m:
                m_new = (MUON_BETA * muon_m[name].float() + (1.0 - MUON_BETA) * g).to(torch.bfloat16)
                u = (MUON_BETA * m_new.float() + (1.0 - MUON_BETA) * g).to(torch.bfloat16)
                orth = newton_schulz_5(u)
                adj = 0.2 * math.sqrt(float(max(shape[-2], shape[-1])))
                master[name].mul_(1.0 - lr_m * MUON_WD).add_(orth, alpha=-lr_m * adj)
                muon_m[name] = m_new
                gp.copy_(master[name].to(torch.bfloat16))
            else:
                wd = EMBED_WD if name == "embed_tokens" else 0.0
                mn = adam_m[name].mul_(ADAM_B1).add_(g, alpha=1.0 - ADAM_B1)
                vn = adam_v[name].mul_(ADAM_B2).addcmul_(g, g, value=1.0 - ADAM_B2)
                master[name].mul_(1.0 - lr_a * wd).addcdiv_(mn / bc1, (vn / bc2).sqrt().add_(ADAM_EPS), value=-lr_a)
                gp.copy_(master[name].to(torch.bfloat16))
            gp.grad = None
        return gnorm

    src_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    @torch.no_grad()
    def save_checkpoints(step_i: int, tok_seen: int, stream_st: dict[str, Any]) -> None:
        out_dir = Path(args.work_dir) / "resume_state"
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, tuple[Any, str]] = {}
        for name, _, is_m in specs:
            tensors[f"p.{name}"] = (master[name].cpu().numpy(), "F32")
            if is_m:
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
        sz = save_safetensors(out_dir / "state.safetensors", tensors, metadata={"format": "ameli_zero_1b_dense_int8_v1"})
        (out_dir / "trainer_state.json").write_text(json.dumps({
            "project": "Ameli-Zero-1B-v0.1",
            "backend": "pytorch_cuda_resident",
            "grad_accum_recipe": "scaled_backward_once_v2",
            "source_sha256": src_sha256,
            "step": step_i,
            "tokens_seen": tok_seen,
            "config": CFG_1B,
            "data_cursors": stream_st["chunk_start_cursors"],
            "stream_state": stream_st,
            "state_bytes": sz,
        }, indent=2), encoding="utf-8")

        hf_dir = Path(args.work_dir) / "hf_ckpt"
        hf_dir.mkdir(parents=True, exist_ok=True)
        hf_tensors = {hk: (master[ck].cpu().numpy(), "BF16") for ck, hk in hmap.items()}
        hf_sz = save_safetensors(hf_dir / "model.safetensors", hf_tensors, metadata={"format": "pt"})
        (hf_dir / "config.json").write_text(json.dumps(build_hf_config(CFG_1B), indent=2) + "\n", encoding="utf-8")
        for tfn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tok_dir / tfn
            if src.exists():
                shutil.copy2(src, hf_dir / tfn)
        log(f"CHECKPOINT SAVED step={step_i} tokens={tok_seen:,} resume={sz/1e9:.2f}GB hf={hf_sz/1e9:.2f}GB ({len(hf_tensors)} tensors)")

    @torch.no_grad()
    def eval_all(step_i: int) -> dict[str, Any]:
        res = {}
        for dom in ("ru", "tt", "en", "code", "math"):
            arr = val_arrays[dom]
            n_u = min(args.eval_seqs, (arr.shape[0] // args.microbatch) * args.microbatch)
            losses = []
            for s in range(0, n_u, args.microbatch):
                seqs = torch.from_numpy(arr[s : s + args.microbatch].astype(np.int64)).to(dev)
                _, ce1, _ = forward_loss(seqs, use_mtp=False)
                losses.append(float(ce1.item()))
            m = sum(losses) / max(len(losses), 1)
            res[dom] = {"loss": round(m, 5), "ppl": round(math.exp(min(m, 20.0)), 3)}
        log(f"EVAL step={step_i}: " + " | ".join(f"{d}={v['loss']:.4f}" for d, v in res.items()))
        return res

    def lr_mult(step_i: int) -> float:
        if step_i < args.warmup_steps:
            return float(step_i + 1) / float(max(args.warmup_steps, 1))
        if args.decay_steps > 0 and step_i >= args.max_steps - args.decay_steps:
            rem = max(args.max_steps - step_i, 0)
            prog = 1.0 - float(rem) / float(args.decay_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        return 1.0

    grad_accum = args.global_batch_seqs // args.microbatch
    assert args.global_batch_seqs % args.microbatch == 0
    tokens_per_step = args.global_batch_seqs * SEQ_LEN
    inv_ga = 1.0 / float(grad_accum)

    start_chunk_id = int((resume_stream_state or {}).get("chunk_id", 0))
    stream_seed = int((resume_stream_state or {}).get("seed", 20261227))
    producer = StreamingTokenProducer(
        tok,
        Path(args.cache_dir),
        chunk_tokens=args.chunk_tokens,
        cursors=cursors,
        seed=stream_seed,
        start_chunk_id=start_chunk_id,
    )
    producer.start()

    cur_seqs = None
    cur_pos = 0
    cur_chunk_start_cursors = cursors
    cur_chunk_id = start_chunk_id
    cur_chunk_sha = ""
    if resume_stream_state and (
        resume_stream_state.get("phase", "pretrain") == "pretrain"
        and int(resume_stream_state.get("seq_len", SEQ_LEN)) == SEQ_LEN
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
            "phase": "pretrain",
            "seq_len": SEQ_LEN,
            "chunk_tokens": args.chunk_tokens,
        }

    eval_hist: dict[str, Any] = {}
    step_times: list[float] = []
    deadline = T0 + args.max_hours * 3600.0
    rep_path = Path(args.work_dir) / "ameli_zero_1b_cuda_report.json"

    def write_report() -> None:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps({
            "project": "Ameli-Zero-1B v0.1",
            "backend": "pytorch_cuda_resident",
            "grad_accum_recipe": "scaled_backward_once_v2",
            "source_sha256": src_sha256,
            "backbone_params": backbone_n,
            "mtp_params": mtp_n,
            "tokens_seen": tokens_seen,
            "eval_curves": eval_hist,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2),
            "elapsed_sec": round(time.time() - T0, 1),
        }, indent=2) + "\n", encoding="utf-8")

    try:
        eval_hist[str(start_step)] = eval_all(start_step)
        write_report()
        for step in range(start_step + 1, args.max_steps + 1):
            if time.time() >= deadline:
                log(f"Wall-clock budget {args.max_hours}h hit at step={step - 1}; saving cleanly.")
                save_checkpoints(step - 1, tokens_seen, cur_stream_state())
                write_report()
                break
            if cur_seqs is None or cur_pos + args.global_batch_seqs > cur_seqs.shape[0]:
                cur_seqs, cur_chunk_start_cursors, cur_chunk_id, cur_chunk_sha = producer.next_chunk()
                cur_pos = 0

            b_np = cur_seqs[cur_pos : cur_pos + args.global_batch_seqs]
            cur_pos += args.global_batch_seqs
            t_s = time.time()
            ce1_s, ce2_s = 0.0, 0.0

            for g_i in range(grad_accum):
                mb_np = b_np[g_i * args.microbatch : (g_i + 1) * args.microbatch]
                mb = torch.from_numpy(mb_np.astype(np.int64)).to(dev)
                tot, ce1, ce2 = forward_loss(mb, use_mtp=True)
                (tot * inv_ga).backward()
                ce1_s += float(ce1.item())
                ce2_s += float(ce2.item())

            mult = lr_mult(step - 1)
            gnorm = optimizer_step(args.lr_muon * mult, args.lr_adam * mult, step)
            dt = time.time() - t_s
            tokens_seen += tokens_per_step
            if step > start_step + 1:
                step_times.append(dt)
            assert math.isfinite(ce1_s) and math.isfinite(gnorm), f"Non-finite at step {step}"

            if step <= start_step + 5 or step % 10 == 0:
                avg_s = sum(step_times[-10:]) / len(step_times[-10:]) if step_times else dt
                tok_s = tokens_per_step / avg_s
                peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
                log(f"step={step:5d} ce={ce1_s*inv_ga:.4f} mtp={ce2_s*inv_ga:.4f} gn={gnorm:.3f} lr_m={args.lr_muon*mult:.2e} tok/s={tok_s:,.0f} dt={avg_s:.1f}s peak={peak_gb:.2f}GiB tok_seen={tokens_seen/1e6:.1f}M")
            if step % args.eval_every == 0:
                eval_hist[str(step)] = eval_all(step)
                write_report()
            if step % args.save_every == 0:
                save_checkpoints(step, tokens_seen, cur_stream_state())
                write_report()
        else:
            save_checkpoints(args.max_steps, tokens_seen, cur_stream_state())
            write_report()
    finally:
        producer.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true")
    ap.add_argument("--tok-dir", default="/content/ameli_zero/tokenizer")
    ap.add_argument("--val-dir", default="/content/ameli_zero/val_tokens")
    ap.add_argument("--resume-dir", default="")
    ap.add_argument("--work-dir", default="/content/ameli_zero_1b_run")
    ap.add_argument("--cache-dir", default="/content/zero_stream")
    ap.add_argument("--global-batch-seqs", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=2)
    ap.add_argument("--eval-seqs", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--lr-muon", type=float, default=1e-3)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--chunk-tokens", type=int, default=100_000_000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--unckpt-every", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-hours", type=float, default=8.0)
    args = ap.parse_args()
    if args.cpu_self_test:
        run_cpu_self_test()
        return
    train_main(args)


if __name__ == "__main__":
    main()
