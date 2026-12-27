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
CE_CHUNK_TOKENS = 512
ROUTER_Z_LOSS_COEFF = 1e-3
LOGIT_Z_LOSS_COEFF = 1e-4
MTP_WEIGHT = 0.2
E_BIAS_GAMMA = 1e-3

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

    def __init__(self, tok: Any, cache_dir: Path, chunk_tokens: int, cursors: dict[str, Any] | None = None, seed: int = 20261227):
        self.tok = tok
        self.cache_dir = cache_dir
        self.chunk_tokens = chunk_tokens
        self.seed = seed
        self.cursors: dict[str, dict[str, int]] = cursors or {}
        self.catalog: dict[str, list[dict[str, Any]]] = {}
        self.q: queue.Queue[tuple[np.ndarray, dict[str, dict[str, int]]]] = queue.Queue(maxsize=2)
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
        cur = self.cursors.setdefault(alias, {"shard_idx": 0, "rg_idx": 0, "row_off": 0, "epochs": 0})
        chunks: list[np.ndarray] = []
        total = 0

        while total < target_tokens and not self.stop_evt.is_set():
            s_idx = cur["shard_idx"] % len(files)
            item = files[s_idx]
            ext = ".jsonl" if item["path"].endswith(".jsonl") else ".parquet"
            dest = self.cache_dir / f"{alias}__{s_idx}{ext}"
            download_shard(repo, item["path"], dest, item.get("size"))

            if ext == ".jsonl":
                texts_all: list[str] = []
                with dest.open("r", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            o = json.loads(ln)
                        except Exception:
                            continue
                        tv = o.get("text") or o.get("content")
                        if tv and isinstance(tv, str) and len(tv) >= 20:
                            texts_all.append(tv)
                i = cur["row_off"]
                if s_idx == 0 and cur["epochs"] == 0 and i < skip0:
                    i = skip0
                batch: list[str] = []
                while i < len(texts_all) and total < target_tokens:
                    batch.append(texts_all[i])
                    i += 1
                    if len(batch) >= 2048:
                        arr = self._encode_batch(batch)
                        chunks.append(arr)
                        total += arr.size
                        batch.clear()
                if batch and total < target_tokens:
                    arr = self._encode_batch(batch)
                    chunks.append(arr)
                    total += arr.size
                if i < len(texts_all):
                    cur["row_off"] = i
                    continue
                cur["shard_idx"] = (cur["shard_idx"] + 1) % len(files)
                if cur["shard_idx"] == 0:
                    cur["epochs"] += 1
                cur["rg_idx"] = 0
                cur["row_off"] = 0
                if dest.exists() and len(files) > 1:
                    dest.unlink(missing_ok=True)
                continue

            pf = pq.ParquetFile(dest)
            cols = pf.schema_arrow.names
            tcol = "text" if "text" in cols else ("content" if "content" in cols else cols[0])
            while cur["rg_idx"] < pf.num_row_groups and total < target_tokens:
                texts = pf.read_row_group(cur["rg_idx"], columns=[tcol]).column(0).to_pylist()
                i = cur["row_off"]
                if s_idx == 0 and cur["rg_idx"] == 0 and cur["epochs"] == 0 and i < skip0:
                    i = skip0
                batch = []
                while i < len(texts) and total < target_tokens:
                    t = texts[i]
                    i += 1
                    if not t or not isinstance(t, str) or len(t) < 20:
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
                cur["shard_idx"] = (cur["shard_idx"] + 1) % len(files)
                if cur["shard_idx"] == 0:
                    cur["epochs"] += 1
                cur["rg_idx"] = 0
                cur["row_off"] = 0
                if dest.exists() and len(files) > 1:
                    dest.unlink(missing_ok=True)

        if not chunks:
            return np.zeros((0, SEQ_LEN), dtype=np.uint16)
        cat = np.concatenate(chunks, axis=0)
        n_seqs = cat.size // SEQ_LEN
        return cat[: n_seqs * SEQ_LEN].reshape(n_seqs, SEQ_LEN)

    def _run(self) -> None:
        chunk_id = 0
        try:
            while not self.stop_evt.is_set():
                t_c = time.time()
                parts = [self._read_source_tokens(a, r, s, sk, int(self.chunk_tokens * w)) for a, r, s, w, sk in self.SOURCES]
                all_seqs = np.concatenate(parts, axis=0)
                all_seqs = all_seqs[np.random.default_rng(self.seed + chunk_id).permutation(all_seqs.shape[0])]
                snap = json.loads(json.dumps(self.cursors))
                log(f"STREAM chunk={chunk_id} ready: {all_seqs.shape[0]} seqs ({all_seqs.size / 1e6:.1f}M tok) in {time.time() - t_c:.1f}s")
                chunk_id += 1
                while not self.stop_evt.is_set():
                    try:
                        self.q.put((all_seqs, snap), timeout=2.0)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self.err = exc


# ---------------------------------------------------------------------------
# Self-test mode (zero GPU needed; verifies key parity & int8 round-trip)
# ---------------------------------------------------------------------------
def run_cpu_self_test() -> None:
    specs = canonical_param_specs(CFG_MOE)
    backbone_n = sum(int(np.prod(sh)) for k, sh, _ in specs if not k.startswith("mtp."))
    mtp_n = sum(int(np.prod(sh)) for k, sh, _ in specs if k.startswith("mtp."))
    assert backbone_n == 2_974_370_560, f"Unexpected backbone count: {backbone_n}"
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
    print(f"CUDA_SCRIPT_SELF_TEST_PASS backbone={backbone_n:,} mtp={mtp_n:,} n_keys={len(specs)} max_int8_err={err:.6f}")


# ---------------------------------------------------------------------------
# PyTorch CUDA Model, Optimizer (Muon + AdamW, optional CPU offload), Loop
# ---------------------------------------------------------------------------
def train_main(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from tokenizers import Tokenizer

    assert torch.cuda.is_available(), "CUDA required for train_ameli_zero_3b_moe_cuda.py"
    dev = torch.device("cuda:0")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cpu_offload = args.cpu_offload if args.cpu_offload is not None else (vram_gb < 48.0)
    log(f"CUDA READY: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB), torch={torch.__version__}, cpu_offload={cpu_offload}")

    tok = Tokenizer.from_file(str(Path(args.tok_dir) / "tokenizer.json"))
    assert tok.get_vocab_size() == CFG_MOE["vocab_size"]

    val_arrays: dict[str, np.ndarray] = {}
    for dom in ("ru", "tt", "en", "code", "math"):
        raw = np.fromfile(Path(args.val_dir) / f"val_{dom}.bin", dtype=np.uint16)
        val_arrays[dom] = raw[: (raw.size // SEQ_LEN) * SEQ_LEN].reshape(-1, SEQ_LEN)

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
    resume_path = Path(args.resume_dir) if args.resume_dir else None
    if resume_path and (resume_path / "state.safetensors").exists():
        log(f"Resuming cross-accelerator state from {resume_path}...")
        meta = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(meta["step"])
        tokens_seen = int(meta["tokens_seen"])
        cursors = meta.get("data_cursors", {})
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
    if not cpu_offload:
        muon_m = {k: v.to(dev) for k, v in muon_m.items()}
        adam_m = {k: v.to(dev) for k, v in adam_m.items()}
        adam_v = {k: v.to(dev) for k, v in adam_v.items()}

    # Precompute split-half RoPE caches [T, D].
    D = CFG_MOE["head_dim"]
    inv_freq = 1.0 / (CFG_MOE["rope_theta"] ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / float(D)))
    freqs = torch.outer(torch.arange(SEQ_LEN, device=dev, dtype=torch.float32), inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    cos_t = emb_f.cos()[None, None, :, :]  # [1, 1, T, D]
    sin_t = emb_f.sin()[None, None, :, :]

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + CFG_MOE["rms_norm_eps"]) * w.float()).to(x.dtype)

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D]
        xf = x.float()
        h = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., h:], xf[..., :h]], dim=-1)
        return (xf * cos_t + rot * sin_t).to(x.dtype)

    def gqa_attn(h: torch.Tensor, w_in: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor, w_o: torch.Tensor, w_qn: torch.Tensor, w_kn: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        Hq, Hkv = CFG_MOE["num_attention_heads"], CFG_MOE["num_key_value_heads"]
        r = rms_norm(h, w_in)
        q = F.linear(r, w_q).view(B, T, Hq, D).transpose(1, 2)
        k = F.linear(r, w_k).view(B, T, Hkv, D).transpose(1, 2)
        v = F.linear(r, w_v).view(B, T, Hkv, D).transpose(1, 2)
        q = apply_rope(rms_norm(q, w_qn))
        k = apply_rope(rms_norm(k, w_kn))
        try:
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        except TypeError:
            rep = Hq // Hkv
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
        ao = ao.transpose(1, 2).contiguous().view(B, T, Hq * D)
        return h + F.linear(ao, w_o)

    def dense_mlp(h: torch.Tensor, w_post: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        r = rms_norm(h, w_post)
        return h + F.linear(F.silu(F.linear(r, wg)) * F.linear(r, wu), wd)

    def moe_layer_fwd(h: torch.Tensor, li: int, eb_row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = gqa_attn(
            h,
            gpu_p["moe_layers.input_ln"][li],
            gpu_p["moe_layers.q_proj"][li],
            gpu_p["moe_layers.k_proj"][li],
            gpu_p["moe_layers.v_proj"][li],
            gpu_p["moe_layers.o_proj"][li],
            gpu_p["moe_layers.q_norm"][li],
            gpu_p["moe_layers.k_norm"][li],
        )
        B, T, H = h.shape
        r = rms_norm(h, gpu_p["moe_layers.post_ln"][li]).view(-1, H)
        N = r.shape[0]
        E, K = CFG_MOE["num_experts"], CFG_MOE["num_experts_per_tok"]

        r_logits = F.linear(r, gpu_p["moe_layers.router_w"][li]).float()
        r_z = torch.logsumexp(r_logits, dim=-1).pow(2).mean()
        probs = torch.softmax(r_logits, dim=-1)
        biased = probs + eb_row.detach()[None, :]
        _, top_idx = torch.topk(biased, K, dim=-1)
        gate_w = torch.gather(probs, -1, top_idx)
        gate_w = gate_w / (gate_w.sum(dim=-1, keepdim=True) + 1e-9)

        # Dropless sorted dispatch over active experts (zero padding waste, zero dropped tokens).
        flat_e = top_idx.reshape(-1)
        flat_tok = torch.arange(N, device=dev).repeat_interleave(K)
        flat_w = gate_w.reshape(-1).to(torch.bfloat16)
        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        counts = torch.bincount(sorted_e, minlength=E)
        actual_load = counts.float() / float(N * K)

        out = torch.zeros_like(r)
        wg_l = gpu_p["moe_layers.e_gate_proj"][li]
        wu_l = gpu_p["moe_layers.e_up_proj"][li]
        wd_l = gpu_p["moe_layers.e_down_proj"][li]
        offsets = counts.tolist()
        pos = 0
        for e_id, cnt in enumerate(offsets):
            if cnt == 0:
                continue
            tok_ids = sorted_tok[pos : pos + cnt]
            wt = sorted_w[pos : pos + cnt, None]
            xe = r.index_select(0, tok_ids)
            ye = F.linear(F.silu(F.linear(xe, wg_l[e_id])) * F.linear(xe, wu_l[e_id]), wd_l[e_id])
            out.index_add_(0, tok_ids, ye * wt)
            pos += cnt
        return h + out.view(B, T, H), r_z, actual_load.detach()

    def chunked_ce_z(hidden: torch.Tensor, targets: torch.Tensor, valid_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H = hidden.shape
        hs = hidden[:, :valid_len, :].reshape(-1, H)
        ts = targets[:, :valid_len].reshape(-1)
        n_tok = hs.shape[0]
        ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
        z_sum = torch.zeros((), device=dev, dtype=torch.float32)
        emb = gpu_p["embed_tokens"]
        for s in range(0, n_tok, CE_CHUNK_TOKENS):
            hc = hs[s : s + CE_CHUNK_TOKENS]
            tc = ts[s : s + CE_CHUNK_TOKENS]
            logits = F.linear(hc, emb).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt = logits.gather(-1, tc[:, None]).squeeze(-1)
            ce_sum = ce_sum + (lse - tgt).sum()
            z_sum = z_sum + lse.pow(2).sum()
        return ce_sum / float(n_tok), z_sum / float(n_tok)

    def forward_loss(seqs: torch.Tensor, use_mtp: bool = True):
        h = F.embedding(seqs, gpu_p["embed_tokens"])
        h = checkpoint(
            lambda x: dense_mlp(
                gqa_attn(x, gpu_p["layer0.input_ln"], gpu_p["layer0.q_proj"], gpu_p["layer0.k_proj"], gpu_p["layer0.v_proj"], gpu_p["layer0.o_proj"], gpu_p["layer0.q_norm"], gpu_p["layer0.k_norm"]),
                gpu_p["layer0.post_ln"], gpu_p["layer0.gate_proj"], gpu_p["layer0.up_proj"], gpu_p["layer0.down_proj"],
            ),
            h, use_reentrant=False,
        )
        rz_acc = torch.zeros((), device=dev, dtype=torch.float32)
        loads = []
        for li in range(N_MOE_LAYERS):
            eb_row = e_bias[li]
            h, rz, ld = checkpoint(moe_layer_fwd, h, li, eb_row, use_reentrant=False)
            rz_acc = rz_acc + rz
            loads.append(ld)
        rz_mean = rz_acc / float(N_MOE_LAYERS)
        load_mat = torch.stack(loads, dim=0)
        h_norm = rms_norm(h, gpu_p["final_norm"])
        tgt1 = seqs[:, 1:]
        ce1, z1 = chunked_ce_z(h_norm, tgt1, SEQ_LEN - 1)
        if use_mtp:
            emb_next = F.embedding(tgt1, gpu_p["embed_tokens"])
            cat = torch.cat([rms_norm(h[:, :-1, :], gpu_p["mtp.h_norm"]), rms_norm(emb_next, gpu_p["mtp.e_norm"])], dim=-1)
            # Pad 1 trailing token back to SEQ_LEN for clean RoPE indexing.
            cat_p = F.pad(cat, (0, 0, 0, 1))
            hm = F.linear(cat_p, gpu_p["mtp.eh_proj"])
            hm = gqa_attn(hm, gpu_p["mtp.input_ln"], gpu_p["mtp.q_proj"], gpu_p["mtp.k_proj"], gpu_p["mtp.v_proj"], gpu_p["mtp.o_proj"], gpu_p["mtp.q_norm"], gpu_p["mtp.k_norm"])
            hm = dense_mlp(hm, gpu_p["mtp.post_ln"], gpu_p["mtp.gate_proj"], gpu_p["mtp.up_proj"], gpu_p["mtp.down_proj"])
            hm = rms_norm(hm, gpu_p["mtp.out_norm"])
            ce2, _ = chunked_ce_z(hm, seqs[:, 2:], SEQ_LEN - 2)
        else:
            ce2 = torch.zeros((), device=dev, dtype=torch.float32)
        total = ce1 + MTP_WEIGHT * ce2 + LOGIT_Z_LOSS_COEFF * z1 + ROUTER_Z_LOSS_COEFF * rz_mean
        return total, ce1.detach(), ce2.detach(), rz_mean.detach(), load_mat

    @torch.no_grad()
    def newton_schulz_5_gpu(g2d: torch.Tensor) -> torch.Tensor:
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

    @torch.no_grad()
    def optimizer_step(lr_m: float, lr_a: float, step_i: int, inv_ga: float, avg_load: torch.Tensor, gamma: float) -> float:
        # Global L2 norm
        sq = torch.zeros((), device=dev, dtype=torch.float32)
        for p in gpu_p.values():
            if p.grad is not None:
                sq = sq + (p.grad.float() * inv_ga).pow(2).sum()
        gnorm = float(sq.sqrt().item())
        cscale = min(1.0, CLIP_NORM / (gnorm + 1e-6))
        bc1 = 1.0 - (ADAM_B1 ** step_i)
        bc2 = 1.0 - (ADAM_B2 ** step_i)

        for name, shape, is_m in specs:
            gp = gpu_p[name]
            if gp.grad is None:
                continue
            g_gpu = gp.grad.float() * (inv_ga * cscale)
            if is_m:
                if cpu_offload:
                    g_cpu = g_gpu.cpu()
                    m_prev = muon_m[name].float()
                    m_new = (MUON_BETA * m_prev + (1.0 - MUON_BETA) * g_cpu).to(torch.bfloat16)
                    u = (MUON_BETA * m_new.float() + (1.0 - MUON_BETA) * g_cpu).to(torch.bfloat16)
                    # Run NS5 on GPU matrix-by-matrix (tiny VRAM, fast Tensor Cores).
                    u_flat = u.view(-1, shape[-2], shape[-1])
                    orth_flat = torch.empty_like(u_flat, dtype=torch.float32)
                    for idx in range(u_flat.shape[0]):
                        orth_flat[idx] = newton_schulz_5_gpu(u_flat[idx].to(dev)).cpu()
                    adj = 0.2 * math.sqrt(float(max(shape[-2], shape[-1])))
                    master[name].mul_(1.0 - lr_m * MUON_WD).add_(orth_flat.view(shape), alpha=-lr_m * adj)
                    muon_m[name] = m_new
                    gp.copy_(master[name].to(torch.bfloat16))
                else:
                    m_new = (MUON_BETA * muon_m[name].float() + (1.0 - MUON_BETA) * g_gpu).to(torch.bfloat16)
                    u = (MUON_BETA * m_new.float() + (1.0 - MUON_BETA) * g_gpu).to(torch.bfloat16)
                    u_flat = u.view(-1, shape[-2], shape[-1])
                    orth_flat = torch.stack([newton_schulz_5_gpu(u_flat[idx]) for idx in range(u_flat.shape[0])], dim=0)
                    adj = 0.2 * math.sqrt(float(max(shape[-2], shape[-1])))
                    master[name] = master[name].to(dev) if master[name].device != dev else master[name]
                    master[name].mul_(1.0 - lr_m * MUON_WD).add_(orth_flat.view(shape), alpha=-lr_m * adj)
                    muon_m[name] = m_new
                    gp.copy_(master[name].to(torch.bfloat16))
            else:
                wd = EMBED_WD if name == "embed_tokens" else 0.0
                if cpu_offload:
                    g_cpu = g_gpu.cpu()
                    mn = adam_m[name].mul_(ADAM_B1).add_(g_cpu, alpha=1.0 - ADAM_B1)
                    vn = adam_v[name].mul_(ADAM_B2).addcmul_(g_cpu, g_cpu, value=1.0 - ADAM_B2)
                    master[name].mul_(1.0 - lr_a * wd).addcdiv_(mn / bc1, (vn / bc2).sqrt().add_(ADAM_EPS), value=-lr_a)
                    gp.copy_(master[name].to(torch.bfloat16))
                else:
                    master[name] = master[name].to(dev) if master[name].device != dev else master[name]
                    mn = adam_m[name].mul_(ADAM_B1).add_(g_gpu, alpha=1.0 - ADAM_B1)
                    vn = adam_v[name].mul_(ADAM_B2).addcmul_(g_gpu, g_gpu, value=1.0 - ADAM_B2)
                    master[name].mul_(1.0 - lr_a * wd).addcdiv_(mn / bc1, (vn / bc2).sqrt().add_(ADAM_EPS), value=-lr_a)
                    gp.copy_(master[name].to(torch.bfloat16))
            gp.grad = None

        e_bias.add_(torch.sign((1.0 / float(CFG_MOE["num_experts"])) - avg_load), alpha=gamma)
        return gnorm

    @torch.no_grad()
    def save_resume(step_i: int, tok_seen: int, cur_snap: dict[str, Any]) -> None:
        out_dir = Path(args.work_dir) / "resume_state"
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, tuple[Any, str]] = {"e_bias": (e_bias.cpu().numpy(), "F32")}
        for name, _, is_m in specs:
            tensors[f"p.{name}"] = (master[name].cpu().numpy(), "F32")
            if is_m:
                q8, sc = quantize_int8_block(muon_m[name].float().cpu().numpy())
                tensors[f"mm_q.{name}"] = (q8, "I8")
                tensors[f"mm_s.{name}"] = (sc, "F16")
            else:
                tensors[f"am.{name}"] = (adam_m[name].cpu().numpy(), "F32")
                tensors[f"av.{name}"] = (adam_v[name].cpu().numpy(), "F32")
        sz = save_safetensors(out_dir / "state.safetensors", tensors, metadata={"format": "ameli_zero_moe_int8_v1"})
        (out_dir / "trainer_state.json").write_text(json.dumps({
            "project": "Ameli-Zero-3B-A0.8B",
            "backend": "pytorch_cuda",
            "step": step_i,
            "tokens_seen": tok_seen,
            "config": CFG_MOE,
            "data_cursors": cur_snap,
            "state_bytes": sz,
        }, indent=2), encoding="utf-8")
        log(f"CHECKPOINT SAVED step={step_i} tokens={tok_seen:,} size={sz / 1e9:.2f} GB")

    @torch.no_grad()
    def eval_all(step_i: int) -> dict[str, Any]:
        res = {}
        for dom in ("ru", "tt", "en", "code", "math"):
            arr = val_arrays[dom]
            n_u = min(args.eval_seqs, arr.shape[0])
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
    tokens_per_step = args.global_batch_seqs * SEQ_LEN
    inv_ga = 1.0 / float(grad_accum)

    producer = StreamingTokenProducer(tok, Path(args.cache_dir), chunk_tokens=args.chunk_tokens, cursors=cursors)
    producer.start()

    cur_seqs = None
    cur_pos = 0
    cur_cursors = cursors
    eval_hist: dict[str, Any] = {}
    step_times: list[float] = []
    deadline = T0 + args.max_hours * 3600.0

    try:
        eval_hist[str(start_step)] = eval_all(start_step)
        for step in range(start_step + 1, args.max_steps + 1):
            if time.time() >= deadline:
                log(f"Wall-clock budget {args.max_hours}h hit at step={step - 1}; checkpointing cleanly.")
                save_resume(step - 1, tokens_seen, cur_cursors)
                break
            if cur_seqs is None or cur_pos + args.global_batch_seqs > cur_seqs.shape[0]:
                cur_seqs, cur_cursors = producer.next_chunk()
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
            gnorm = optimizer_step(args.lr_muon * mult, args.lr_adam * mult, step, inv_ga, ld_sum * inv_ga, gamma)
            dt = time.time() - t_s
            tokens_seen += tokens_per_step
            if step > start_step + 1:
                step_times.append(dt)
            assert math.isfinite(ce1_s) and math.isfinite(gnorm), f"Non-finite at step {step}"

            if step == start_step + 1 or step % 5 == 0:
                avg_s = sum(step_times[-10:]) / len(step_times[-10:]) if step_times else dt
                tok_s = tokens_per_step / avg_s
                log(f"step={step:5d} ce={ce1_s*inv_ga:.4f} mtp={ce2_s*inv_ga:.4f} rz={rz_s*inv_ga:.2f} gn={gnorm:.3f} tok/s={tok_s:,.0f} dt={avg_s:.1f}s")
            if step % args.eval_every == 0:
                eval_hist[str(step)] = eval_all(step)
            if step % args.save_every == 0:
                save_resume(step, tokens_seen, cur_cursors)
        else:
            save_resume(args.max_steps, tokens_seen, cur_cursors)
    finally:
        producer.stop()

    (Path(args.work_dir) / "ameli_zero_3b_cuda_report.json").write_text(json.dumps({
        "project": "Ameli-Zero-3B-A0.8B v0.1",
        "backend": "pytorch_cuda",
        "cpu_offload": cpu_offload,
        "tokens_seen": tokens_seen,
        "eval_curves": eval_hist,
        "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true")
    ap.add_argument("--tok-dir", default="/content/ameli_zero/tokenizer")
    ap.add_argument("--val-dir", default="/content/ameli_zero/val_tokens")
    ap.add_argument("--resume-dir", default="")
    ap.add_argument("--work-dir", default="/content/ameli_zero_run")
    ap.add_argument("--cache-dir", default="/content/zero_stream")
    ap.add_argument("--cpu-offload", action="store_true", default=None)
    ap.add_argument("--global-batch-seqs", type=int, default=64)
    ap.add_argument("--microbatch", type=int, default=1)
    ap.add_argument("--eval-seqs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--decay-steps", type=int, default=0)
    ap.add_argument("--lr-muon", type=float, default=1e-3)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--chunk-tokens", type=int, default=100_000_000)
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
