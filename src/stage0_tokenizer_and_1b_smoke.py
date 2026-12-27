#!/usr/bin/env python3
"""Ameli-Origin-1B Stage 0: Sovereign RU+TT+EN+Code+Math BPE tokenizer
+ pure-JAX Qwen3-compatible 994.2M pretrain smoke on Kaggle TPU v5e-8.

Strictly avoids upgrading/installing jax, jaxlib, libtpu, flax, or optax
so Kaggle's preinstalled PJRT TPU stack stays intact.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Force Rayon threads for Rust tokenizers and deterministic logs.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

T0 = time.time()


def log(msg: str) -> None:
    dt = time.time() - T0
    print(f"[{dt:8.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: Environment check & safe package install (NEVER touch JAX stack)
# ---------------------------------------------------------------------------
def ensure_safe_packages() -> None:
    needed = []
    for mod, pkg in [
        ("tokenizers", "tokenizers"),
        ("pyarrow", "pyarrow"),
        ("safetensors", "safetensors"),
    ]:
        try:
            __import__(mod)
        except Exception:
            needed.append(pkg)
    if needed:
        log(f"Installing safe non-JAX packages: {needed}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *needed],
            check=True,
        )
    else:
        log("Safe non-JAX packages already installed.")


def print_env_and_assert_tpu() -> list[Any]:
    import jax

    cpus = os.cpu_count()
    ram_gib = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_gib = int(line.split()[1]) / (1024 * 1024)
                    break
    except Exception:
        pass
    tmp_free = shutil.disk_usage("/tmp").free / (1024**3)
    work_dir = Path("/kaggle/working")
    work_dir.mkdir(parents=True, exist_ok=True)
    work_free = shutil.disk_usage(work_dir).free / (1024**3)

    devs = jax.devices()
    log(
        f"ENV: cpus={cpus} ram={ram_gib:.1f}GiB tmp_free={tmp_free:.1f}GiB "
        f"work_free={work_free:.1f}GiB jax={jax.__version__} "
        f"platform={devs[0].platform if devs else 'NONE'} n_dev={len(devs)}"
    )
    log(f"DEVICES: {devs}")
    assert len(devs) == 8, f"Expected 8 TPU devices, got {len(devs)}: {devs}"
    assert devs[0].platform == "tpu", f"Expected TPU platform, got {devs[0].platform}"
    return devs


# ---------------------------------------------------------------------------
# Helpers: Zero-dependency atomic Safetensors writer (BF16/F32/I32)
# ---------------------------------------------------------------------------
def _f32_to_bf16_bytes(np_arr) -> tuple[bytes, list[int]]:
    import numpy as np

    if np_arr.dtype.itemsize == 2 and "bfloat" in str(np_arr.dtype).lower():
        u16 = np.ascontiguousarray(np_arr).view("<u2")
        return u16.tobytes(), [int(s) for s in np_arr.shape]
    f32 = np.ascontiguousarray(np_arr, dtype="<f4")
    u32 = f32.view("<u4")
    # IEEE round-to-nearest-even from fp32 to bf16 (matches hardware rounding).
    l = (u32 >> np.uint32(16)) & np.uint32(1)
    u32_rounded = u32 + np.uint32(0x7FFF) + l
    # Preserve NaN quiet bit cleanly.
    is_nan = np.isnan(f32)
    bf16_u16 = (u32_rounded >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        bf16_u16 = np.where(is_nan, np.uint16(0x7FC0), bf16_u16)
    return bf16_u16.tobytes(), [int(s) for s in f32.shape]


def save_safetensors(path: Path, tensors: dict[str, tuple[Any, str]], metadata: dict[str, str] | None = None) -> int:
    """Write a standard HuggingFace safetensors file directly from numpy/host arrays.

    tensors[name] = (array, dtype_tag) where dtype_tag in {"BF16", "F32"}.
    BF16 arrays are serialized on CPU as raw little-endian 16-bit bfloat16 payloads.
    """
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
            raw, shape = _f32_to_bf16_bytes(np_arr)
        elif dtag == "F32":
            f32 = np.ascontiguousarray(np_arr, dtype="<f4")
            raw = f32.tobytes()
            shape = [int(s) for s in f32.shape]
        else:
            raise ValueError(f"Unsupported dtype tag: {dtag}")
        end = offset + len(raw)
        header[name] = {"dtype": dtag, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad_len

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for ch in chunks:
            fh.write(ch)
    tmp.replace(path)
    return path.stat().st_size


# ---------------------------------------------------------------------------
# Stage 2: Parallel download of verified ungated HF parquet shards
# ---------------------------------------------------------------------------
UA = {"User-Agent": "ameli-origin-1b-s0/1.0"}


def http_get_json(url: str, timeout: int = 30, retries: int = 4) -> Any:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET JSON failed for {url}: {last_err}")


def hf_list_parquets(repo: str, subdir: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}".rstrip("/")
    items = http_get_json(url)
    shards = sorted(
        [x for x in items if x.get("path", "").endswith((".parquet", ".jsonl"))],
        key=lambda x: x["path"],
    )
    assert shards, f"No parquet/jsonl files found at {repo}/{subdir}"
    return shards


def download_file_atomic(url: str, dest: Path, expected_size: int | None = None, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_size is None or dest.stat().st_size == expected_size:
            return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while True:
                    buf = resp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            sz = tmp.stat().st_size
            if expected_size is not None and sz != expected_size:
                raise IOError(f"Size mismatch {sz} != {expected_size}")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def fetch_all_shards(raw_dir: Path) -> dict[str, list[Path]]:
    spec = [
        ("ru_train", "HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train", [0]),
        ("ru_val", "HuggingFaceFW/fineweb-2", "data/rus_Cyrl/test", [0]),
        ("ru_wiki", "wikimedia/wikipedia", "20231101.ru", [0]),
        ("tt_train", "HuggingFaceFW/fineweb-2", "data/tat_Cyrl/train", [0]),
        ("tt_val", "HuggingFaceFW/fineweb-2", "data/tat_Cyrl/test", [0]),
        ("tt_wiki", "wikimedia/wikipedia", "20231101.tt", [0]),
        ("en_edu", "HuggingFaceFW/fineweb-edu", "sample/10BT", [0]),
        ("en_cosmo", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", [0]),
        ("code_web", "OpenCoder-LLM/opc-fineweb-code-corpus", "data", [0]),
        ("code_algo", "OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", [0]),
        ("code_snip", "OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", [0]),
        ("math", "HuggingFaceTB/finemath", "finemath-4plus", [0, 1]),
    ]
    tasks: list[tuple[str, str, Path, int | None]] = []
    for name, repo, subdir, idxs in spec:
        files = hf_list_parquets(repo, subdir)
        for idx in idxs:
            if idx >= len(files):
                log(f"WARN: {name} missing shard {idx} (only {len(files)} available), skipping")
                continue
            item = files[idx]
            rel_path = item["path"]
            ext = ".jsonl" if rel_path.endswith(".jsonl") else ".parquet"
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
            dest = raw_dir / f"{name}__{idx}{ext}"
            tasks.append((name, url, dest, item.get("size")))

    log(f"Downloading {len(tasks)} verified ungated HF parquet shards in parallel...")
    out: dict[str, list[Path]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download_file_atomic, url, dest, sz): (name, dest) for name, url, dest, sz in tasks}
        for fut in as_completed(futs):
            name, dest = futs[fut]
            p = fut.result()
            out.setdefault(name, []).append(p)
            log(f"  OK {name:10s} -> {p.name} ({p.stat().st_size / 1e6:.1f} MB)")
    for k in out:
        out[k].sort()
    return out


def iter_parquet_texts(paths: list[Path], skip_first: int = 0, limit: int | None = None):
    import pyarrow.parquet as pq

    seen = 0
    yielded = 0
    for p in paths:
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    item = obj.get("text") or obj.get("content")
                    if not item or not isinstance(item, str):
                        continue
                    if seen < skip_first:
                        seen += 1
                        continue
                    seen += 1
                    yield item
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
            continue
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        tcol = "text" if "text" in cols else ("content" if "content" in cols else cols[0])
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=[tcol])
            col = tbl.column(0)
            for item in col.to_pylist():
                if not item or not isinstance(item, str):
                    continue
                if seen < skip_first:
                    seen += 1
                    continue
                seen += 1
                yield item
                yielded += 1
                if limit is not None and yielded >= limit:
                    return


def collect_docs_by_bytes(paths: list[Path], target_bytes: int, skip_first: int = 0, seed: int = 42) -> list[str]:
    docs: list[str] = []
    cur = 0
    # Cap individual doc contribution at 32 KB for balanced tokenizer sampling.
    for txt in iter_parquet_texts(paths, skip_first=skip_first):
        if len(txt) < 40:
            continue
        piece = txt[:16000]
        docs.append(piece)
        cur += len(piece.encode("utf-8", errors="ignore"))
        if cur >= target_bytes:
            break
    rng = random.Random(seed)
    rng.shuffle(docs)
    return docs


# ---------------------------------------------------------------------------
# Stage 3: Sovereign 49,152 Byte-Level BPE Tokenizer + Fertility Benchmark
# ---------------------------------------------------------------------------
VOCAB_SIZE = 49152  # 384 * 128, fits cleanly in uint16.
SPECIAL_TOKENS = [
    "<|endoftext|>",     # 0
    "<|im_start|>",      # 1
    "<|im_end|>",        # 2
    "<|pad|>",           # 3
    "<think>",           # 4
    "</think>",          # 5
    "<tool_call>",       # 6
    "</tool_call>",      # 7
    "<tool_response>",   # 8
    "</tool_response>",  # 9
] + [f"<|reserved_{i}|>" for i in range(10, 32)]
assert len(SPECIAL_TOKENS) == 32

EOS_ID = 0
IM_START_ID = 1
IM_END_ID = 2
PAD_ID = 3

PRETOK_REGEX = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)


def train_sovereign_tokenizer(shards: dict[str, list[Path]], out_dir: Path, val_holdout_docs: dict[str, int]) -> tuple[Any, dict[str, Any]]:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    log("Sampling ~250 MB balanced corpus for Ameli-Origin 49,152 BPE tokenizer...")
    # Strictly disjoint from validation splits:
    # ru_val/tt_val are separate official test files; en_edu/code_web/math skip first val_holdout_docs.
    parts = {
        "ru": (
            collect_docs_by_bytes(shards["ru_train"], 65_000_000, skip_first=0, seed=11)
            + collect_docs_by_bytes(shards["ru_wiki"], 15_000_000, skip_first=0, seed=12)
        ),
        "en": (
            collect_docs_by_bytes(shards["en_edu"], 40_000_000, skip_first=val_holdout_docs["en"], seed=13)
            + collect_docs_by_bytes(shards["en_cosmo"], 15_000_000, skip_first=0, seed=14)
        ),
        "code": (
            collect_docs_by_bytes(shards["code_web"], 22_000_000, skip_first=val_holdout_docs["code"], seed=15)
            + collect_docs_by_bytes(shards["code_algo"], 14_000_000, skip_first=0, seed=16)
            + collect_docs_by_bytes(shards["code_snip"], 14_000_000, skip_first=0, seed=17)
        ),
        "tt": (
            collect_docs_by_bytes(shards["tt_train"], 35_000_000, skip_first=0, seed=18)
            + collect_docs_by_bytes(shards["tt_wiki"], 10_000_000, skip_first=0, seed=19)
        ),
        "math": collect_docs_by_bytes(shards["math"], 20_000_000, skip_first=val_holdout_docs["math"], seed=20),
    }
    stats_mb = {}
    all_docs: list[str] = []
    for k, lst in parts.items():
        b = sum(len(x.encode("utf-8", errors="ignore")) for x in lst)
        stats_mb[k] = {"docs": len(lst), "mb": round(b / 1e6, 2)}
        all_docs.extend(lst)
    log(f"Tokenizer sample stats: {json.dumps(stats_mb)}")

    tok = Tokenizer(models.BPE())
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOK_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    t_tok = time.time()
    tok.train_from_iterator(all_docs, trainer=trainer)
    del all_docs, parts
    tok_sec = time.time() - t_tok
    assert tok.get_vocab_size() == VOCAB_SIZE, f"Expected {VOCAB_SIZE}, got {tok.get_vocab_size()}"
    for i, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == i, f"Special token {sp} got id {tok.token_to_id(sp)} != {i}"

    # Lossless round-trip check including Tatar Cyrillic extensions, code, math digits.
    tests = [
        "Привет, мир! Проверка кириллицы, ёжик и число 1234567890.",
        "Исәнмесез! Татар теле: Әә Өө Үү Җҗ Ңң Һһ. Яңа модель белән эшлибез!",
        "Hello world! Transformers with RoPE + SwiGLU achieve 3.14159 loss.",
        "def solve(xs: list[int]) -> int:\n    return sum(x * x for x in xs if x % 2 == 0)\n",
    ]
    for s in tests:
        ids = tok.encode(s).ids
        dec = tok.decode(ids, skip_special_tokens=False)
        assert dec == s, f"Round-trip mismatch:\nORIG: {s!r}\nDEC : {dec!r}"
    # Verify single-digit splitting for numbers.
    dig_ids = tok.encode("2026").ids
    assert len(dig_ids) == 4, f"Expected single-digit split for '2026', got {len(dig_ids)} tokens: {dig_ids}"
    log(f"Tokenizer trained in {tok_sec:.1f}s: vocab={VOCAB_SIZE}, lossless round-trip PASS, single-digit PASS.")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))

    chat_template = (
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
    )
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 4096,
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "clean_up_tokenization_spaces": False,
        "chat_template": chat_template,
        "added_tokens_decoder": {
            str(i): {
                "content": sp,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            }
            for i, sp in enumerate(SPECIAL_TOKENS)
        },
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    sp_map = {
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
        "additional_special_tokens": SPECIAL_TOKENS[1:],
    }
    (out_dir / "special_tokens_map.json").write_text(json.dumps(sp_map, indent=2, ensure_ascii=False), encoding="utf-8")

    # Fertility benchmark vs reference tokenizers on 2,000 held-out docs per domain.
    val_samples = {
        "ru": list(iter_parquet_texts(shards["ru_val"], limit=2000)),
        "tt": list(iter_parquet_texts(shards["tt_val"], limit=2000)),
        "en": list(iter_parquet_texts(shards["en_edu"], limit=2000)),
        "code": list(iter_parquet_texts(shards["code_web"], limit=2000)),
        "math": list(iter_parquet_texts(shards["math"], limit=2000)),
    }

    def score_tok(name: str, tk: Any) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for dom, docs in val_samples.items():
            # Trim huge docs so benchmark completes quickly and deterministically.
            clipped = [d[:4000] for d in docs if len(d) >= 20]
            encs = tk.encode_batch(clipped)
            n_tok = sum(len(e.ids) for e in encs)
            n_chr = sum(len(d) for d in clipped)
            n_byt = sum(len(d.encode("utf-8", errors="ignore")) for d in clipped)
            res[dom] = {
                "docs": len(clipped),
                "tokens": n_tok,
                "chars_per_tok": round(n_chr / max(n_tok, 1), 3),
                "bytes_per_tok": round(n_byt / max(n_tok, 1), 3),
            }
        log(f"Fertility [{name}]: " + " | ".join(f"{d}={v['chars_per_tok']}c/t ({v['bytes_per_tok']}b/t)" for d, v in res.items()))
        return res

    fert: dict[str, Any] = {"ameli_origin_49k": score_tok("ameli_origin_49k", tok)}
    for ref_name, repo in [("qwen3_151k", "Qwen/Qwen3-4B"), ("gpt2_50k", "openai-community/gpt2")]:
        try:
            ref_path = Path("/tmp") / f"{ref_name}_tokenizer.json"
            download_file_atomic(f"https://huggingface.co/{repo}/resolve/main/tokenizer.json", ref_path, retries=2)
            ref_tok = Tokenizer.from_file(str(ref_path))
            fert[ref_name] = score_tok(ref_name, ref_tok)
        except Exception as exc:
            log(f"WARN: reference tokenizer {ref_name} unavailable ({exc})")

    report = {
        "vocab_size": VOCAB_SIZE,
        "train_sec": round(tok_sec, 2),
        "sample_stats": stats_mb,
        "special_tokens": SPECIAL_TOKENS,
        "fertility": fert,
    }
    return tok, report


# ---------------------------------------------------------------------------
# Stage 4: Pre-tokenize frozen 5-domain val suite + mixed pilot train buffer
# ---------------------------------------------------------------------------
SEQ_LEN = 4096
VAL_SEQS_PER_DOM = 512  # 2,097,152 tokens per domain (~4 MB uint16 each)
VAL_TOKENS_PER_DOM = VAL_SEQS_PER_DOM * SEQ_LEN


def tokenize_to_u16(tok: Any, paths: list[Path], target_tokens: int, skip_first: int = 0, limit_docs: int | None = None):
    import numpy as np

    chunks: list[np.ndarray] = []
    total = 0
    batch: list[str] = []
    docs_used = 0
    for txt in iter_parquet_texts(paths, skip_first=skip_first, limit=limit_docs):
        if len(txt) < 20:
            continue
        batch.append(txt)
        docs_used += 1
        if len(batch) >= 2048:
            encs = tok.encode_batch(batch)
            buf: list[int] = []
            for e in encs:
                buf.extend(e.ids)
                buf.append(EOS_ID)
            arr = np.asarray(buf, dtype=np.uint16)
            chunks.append(arr)
            total += arr.size
            batch.clear()
            if total >= target_tokens:
                break
    if batch and total < target_tokens:
        encs = tok.encode_batch(batch)
        buf = []
        for e in encs:
            buf.extend(e.ids)
            buf.append(EOS_ID)
        arr = np.asarray(buf, dtype=np.uint16)
        chunks.append(arr)
        total += arr.size
    if not chunks:
        return np.zeros((0,), dtype=np.uint16), 0
    out = np.concatenate(chunks, axis=0)
    if out.size > target_tokens:
        out = out[:target_tokens]
    return out, docs_used


def build_val_and_pilot_tokens(
    tok: Any,
    shards: dict[str, list[Path]],
    val_dir: Path,
    pilot_path: Path,
    val_holdout_docs: dict[str, int],
    pilot_total_tokens: int = 240_000_000,
) -> dict[str, Any]:
    import numpy as np

    val_dir.mkdir(parents=True, exist_ok=True)
    val_specs = [
        ("ru", shards["ru_val"], 0, None),
        ("tt", shards["tt_val"], 0, None),
        ("en", shards["en_edu"], 0, val_holdout_docs["en"]),
        ("code", shards["code_web"], 0, val_holdout_docs["code"]),
        ("math", shards["math"], 0, val_holdout_docs["math"]),
    ]
    val_meta: dict[str, Any] = {}
    for dom, paths, skip_f, lim in val_specs:
        arr, n_docs = tokenize_to_u16(tok, paths, VAL_TOKENS_PER_DOM, skip_first=skip_f, limit_docs=lim)
        n_seqs = arr.size // SEQ_LEN
        arr = arr[: n_seqs * SEQ_LEN]
        out_p = val_dir / f"val_{dom}.bin"
        arr.tofile(out_p)
        val_meta[dom] = {"seqs": int(n_seqs), "tokens": int(arr.size), "docs": int(n_docs), "mb": round(out_p.stat().st_size / 1e6, 2)}
        log(f"  VAL val_{dom}.bin: {n_seqs} seqs ({arr.size / 1e6:.2f}M toks, {n_docs} docs)")

    # Mixed pilot training buffer (disjoint from all validation splits):
    # RU 32%, EN 25%, Code 23%, Math 12%, TT 8%
    mix_plan = [
        ("ru", shards["ru_train"], 0, 0.32),
        ("en_edu", shards["en_edu"], val_holdout_docs["en"], 0.17),
        ("en_cosmo", shards["en_cosmo"], 0, 0.08),
        ("code_web", shards["code_web"], val_holdout_docs["code"], 0.10),
        ("code_algo", shards["code_algo"], 0, 0.065),
        ("code_snip", shards["code_snip"], 0, 0.065),
        ("math", shards["math"], val_holdout_docs["math"], 0.12),
        ("tt", shards["tt_train"], 0, 0.08),
    ]
    blocks_list: list[np.ndarray] = []
    train_meta: dict[str, Any] = {}
    for name, paths, skip_f, frac in mix_plan:
        tgt = int(pilot_total_tokens * frac)
        arr, n_docs = tokenize_to_u16(tok, paths, tgt, skip_first=skip_f)
        n_seqs = arr.size // SEQ_LEN
        seqs = arr[: n_seqs * SEQ_LEN].reshape(n_seqs, SEQ_LEN)
        blocks_list.append(seqs)
        train_meta[name] = {"seqs": int(n_seqs), "tokens": int(n_seqs * SEQ_LEN), "docs": int(n_docs)}
        log(f"  TRN {name:10s}: {n_seqs:6d} seqs ({n_seqs * SEQ_LEN / 1e6:6.2f}M toks)")

    all_seqs = np.concatenate(blocks_list, axis=0)
    rng = np.random.default_rng(20261227)
    perm = rng.permutation(all_seqs.shape[0])
    all_seqs = all_seqs[perm]
    pilot_path.parent.mkdir(parents=True, exist_ok=True)
    all_seqs.tofile(pilot_path)
    log(f"Built shuffled pilot train buffer: {all_seqs.shape[0]} seqs ({all_seqs.size / 1e6:.2f}M toks, {pilot_path.stat().st_size / 1e6:.1f} MB)")
    return {"val": val_meta, "train": train_meta, "total_train_seqs": int(all_seqs.shape[0]), "total_train_tokens": int(all_seqs.size)}


# ---------------------------------------------------------------------------
# Stage 5: Exact Qwen3ForCausalLM-compatible 994.2M model in pure JAX
#          (Layer-axis NamedSharding FSDP + Muon + AdamW + WSD)
# ---------------------------------------------------------------------------
CFG = {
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

# Hyperparameters for Stage 0 smoke:
GLOBAL_BATCH_SEQS = 64          # 64 * 4096 = 262,144 tokens / step
MICROBATCH_GLOBAL = 16          # 2 seqs / chip
GRAD_ACCUM = GLOBAL_BATCH_SEQS // MICROBATCH_GLOBAL  # 4
TOTAL_STEPS = 500               # 131.072M tokens
WARMUP_STEPS = 200
LR_MUON_PEAK = 1e-3
LR_ADAM_PEAK = 3e-4
MUON_BETA = 0.95
MUON_WD = 0.1
ADAM_B1 = 0.9
ADAM_B2 = 0.95
ADAM_EPS = 1e-8
EMBED_WD = 0.1
CLIP_NORM = 1.0
Z_LOSS_COEFF = 1e-4
CE_CHUNK_TOKENS = 512           # Per-sequence chunk along T (4096 / 512 = 8 chunks)
EVAL_EVERY = {0, 100, 250, 500}
EVAL_SEQS = 64                  # 64 * 4096 = 262,144 tokens per domain per eval
MUON_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def build_rope_cache(seq_len: int, head_dim: int, theta: float):
    import jax.numpy as jnp

    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)  # [T, head_dim // 2]
    emb = jnp.concatenate([freqs, freqs], axis=-1)  # HF split-half convention [T, head_dim]
    return jnp.cos(emb), jnp.sin(emb)


def apply_hf_rope(x, cos, sin):
    """HuggingFace split-half RoPE: x [B, T, H, D], cos/sin [1, T, 1, D] in fp32."""
    import jax.numpy as jnp

    x_f = x.astype(jnp.float32)
    half = x_f.shape[-1] // 2
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    rot = jnp.concatenate([-x2, x1], axis=-1)
    out = x_f * cos + rot * sin
    return out.astype(x.dtype)


def rms_norm(x, w, eps: float):
    import jax.numpy as jnp

    x_f = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * inv_rms * w.astype(jnp.float32)).astype(x.dtype)


def chunked_causal_attention(q, k, v, q_chunk: int = 512):
    """Pure-JAX online-softmax causal GQA attention without [T, T] allocation.
    q: [B, T, Hq, D], k/v: [B, T, Hkv, D] in bf16.
    """
    import jax
    import jax.numpy as jnp

    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    rep = Hq // Hkv
    k_rep = jnp.repeat(k, rep, axis=2)  # [B, T, Hq, D]
    v_rep = jnp.repeat(v, rep, axis=2)
    scale = 1.0 / math.sqrt(float(D))

    # Permute to [B, Hq, T, D]
    qt = jnp.transpose(q, (0, 2, 1, 3))
    kt = jnp.transpose(k_rep, (0, 2, 1, 3))
    vt = jnp.transpose(v_rep, (0, 2, 1, 3))

    n_q = T // q_chunk
    if n_q == 0:
        q_chunk = T
        n_q = 1
    qt_c = qt.reshape(B, Hq, n_q, q_chunk, D)
    k_pos = jnp.arange(T)[None, :]  # [1, T]

    def body(_, qi_and_idx):
        qc, qi = qi_and_idx
        scores = jnp.einsum("bhqd,bhkd->bhqk", qc.astype(jnp.float32), kt.astype(jnp.float32)) * scale
        q_pos = qi * q_chunk + jnp.arange(q_chunk)[:, None]
        mask = k_pos <= q_pos
        scores = jnp.where(mask[None, None, :, :], scores, -1e30)
        m = jnp.max(scores, axis=-1, keepdims=True)
        p = jnp.exp(scores - m)
        p_sum = jnp.sum(p, axis=-1, keepdims=True)
        out = jnp.einsum("bhqk,bhkd->bhqd", (p / p_sum).astype(jnp.bfloat16), vt)
        return None, out

    _, outs = jax.lax.scan(body, None, (jnp.transpose(qt_c, (2, 0, 1, 3, 4)), jnp.arange(n_q)))
    # outs: [n_q, B, Hq, q_chunk, D]
    out = jnp.transpose(outs, (1, 2, 0, 3, 4)).reshape(B, Hq, T, D)
    return jnp.transpose(out, (0, 2, 1, 3))


def probe_attention_backend() -> str:
    import jax
    import jax.numpy as jnp

    @jax.jit
    def test_dpa_gqa(q, k, v):
        def loss_fn(qq, kk, vv):
            return jnp.sum(jax.nn.dot_product_attention(qq, kk, vv, is_causal=True).astype(jnp.float32))
        return jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)

    @jax.jit
    def test_dpa_mha(q, k, v):
        def loss_fn(qq, kk, vv):
            kr = jnp.repeat(kk, 3, axis=2)
            vr = jnp.repeat(vv, 3, axis=2)
            return jnp.sum(jax.nn.dot_product_attention(qq, kr, vr, is_causal=True).astype(jnp.float32))
        return jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(q, k, v)

    q = jnp.ones((1, 256, 12, 128), dtype=jnp.bfloat16) * 0.01
    k = jnp.ones((1, 256, 4, 128), dtype=jnp.bfloat16) * 0.01
    v = jnp.ones((1, 256, 4, 128), dtype=jnp.bfloat16) * 0.01

    if hasattr(jax.nn, "dot_product_attention"):
        try:
            val, grads = test_dpa_gqa(q, k, v)
            val.block_until_ready()
            if bool(jnp.isfinite(val)) and all(bool(jnp.all(jnp.isfinite(g))) for g in grads):
                log("Attention backend probe PASS: dpa_gqa (fwd+bwd finite)")
                return "dpa_gqa"
        except Exception as exc:
            log(f"Attention probe dpa_gqa failed: {exc}")
        try:
            val, grads = test_dpa_mha(q, k, v)
            val.block_until_ready()
            if bool(jnp.isfinite(val)) and all(bool(jnp.all(jnp.isfinite(g))) for g in grads):
                log("Attention backend probe PASS: dpa_mha (fwd+bwd finite)")
                return "dpa_mha"
        except Exception as exc:
            log(f"Attention probe dpa_mha failed: {exc}")
    log("Attention backend fallback: chunked_causal")
    return "chunked_causal"


def run_attention(q, k, v, backend: str):
    import jax
    import jax.numpy as jnp

    if backend == "dpa_gqa":
        return jax.nn.dot_product_attention(q, k, v, is_causal=True)
    if backend == "dpa_mha":
        rep = q.shape[2] // k.shape[2]
        return jax.nn.dot_product_attention(q, jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2), is_causal=True)
    return chunked_causal_attention(q, k, v, q_chunk=min(512, q.shape[1]))


def silu(x):
    import jax

    return jax.nn.silu(x)


def init_params(seed: int = 20261227) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(seed)
    L = CFG["num_hidden_layers"]
    H = CFG["hidden_size"]
    Hq = CFG["num_attention_heads"]
    Hkv = CFG["num_key_value_heads"]
    D = CFG["head_dim"]
    F = CFG["intermediate_size"]
    V = CFG["vocab_size"]
    q_dim = Hq * D
    kv_dim = Hkv * D
    std = 0.02
    res_std = std / math.sqrt(2.0 * L)

    def nrm(shape, s):
        nonlocal key
        key, sk = jax.random.split(key)
        return jax.random.normal(sk, shape, dtype=jnp.float32) * s

    params = {
        "embed_tokens": nrm((V, H), std),
        "final_norm": jnp.ones((H,), dtype=jnp.float32),
        "layers": {
            "input_ln": jnp.ones((L, H), dtype=jnp.float32),
            "post_ln": jnp.ones((L, H), dtype=jnp.float32),
            "q_norm": jnp.ones((L, D), dtype=jnp.float32),
            "k_norm": jnp.ones((L, D), dtype=jnp.float32),
            # Exact HuggingFace (out_dim, in_dim) orientation:
            "q_proj": nrm((L, q_dim, H), std),
            "k_proj": nrm((L, kv_dim, H), std),
            "v_proj": nrm((L, kv_dim, H), std),
            "o_proj": nrm((L, H, q_dim), res_std),
            "gate_proj": nrm((L, F, H), std),
            "up_proj": nrm((L, F, H), std),
            "down_proj": nrm((L, H, F), res_std),
        },
    }
    return params


def count_params(params: dict[str, Any]) -> int:
    import jax

    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def forward_hidden(params: dict[str, Any], input_ids, cos_t, sin_t, attn_backend: str):
    import jax
    import jax.numpy as jnp

    eps = CFG["rms_norm_eps"]
    Hq = CFG["num_attention_heads"]
    Hkv = CFG["num_key_value_heads"]
    D = CFG["head_dim"]

    embed_bf16 = params["embed_tokens"].astype(jnp.bfloat16)
    x = jnp.take(embed_bf16, input_ids, axis=0)  # [B, T, H]
    cos_b = cos_t[None, :, None, :]
    sin_b = sin_t[None, :, None, :]

    @jax.checkpoint
    def layer_fn(h, lw):
        # Attention block
        r = rms_norm(h, lw["input_ln"], eps)
        q = r @ lw["q_proj"].astype(jnp.bfloat16).T
        k = r @ lw["k_proj"].astype(jnp.bfloat16).T
        v = r @ lw["v_proj"].astype(jnp.bfloat16).T
        B, T, _ = q.shape
        q = q.reshape(B, T, Hq, D)
        k = k.reshape(B, T, Hkv, D)
        v = v.reshape(B, T, Hkv, D)
        # Qwen3: q_norm & k_norm BEFORE RoPE!
        q = rms_norm(q, lw["q_norm"], eps)
        k = rms_norm(k, lw["k_norm"], eps)
        q = apply_hf_rope(q, cos_b, sin_b)
        k = apply_hf_rope(k, cos_b, sin_b)
        ao = run_attention(q, k, v, attn_backend).reshape(B, T, Hq * D)
        h = h + (ao @ lw["o_proj"].astype(jnp.bfloat16).T)

        # SwiGLU MLP block
        r2 = rms_norm(h, lw["post_ln"], eps)
        gate = r2 @ lw["gate_proj"].astype(jnp.bfloat16).T
        up = r2 @ lw["up_proj"].astype(jnp.bfloat16).T
        mo = (silu(gate) * up) @ lw["down_proj"].astype(jnp.bfloat16).T
        h = h + mo
        return h, None

    x, _ = jax.lax.scan(layer_fn, x, params["layers"])
    x = rms_norm(x, params["final_norm"], eps)
    return x, embed_bf16


def newton_schulz_5(G):
    """5-step quintic Newton-Schulz orthogonalization in bf16 (Muon / Moonlight)."""
    import jax.numpy as jnp

    a, b, c = 3.4445, -4.7750, 2.0315
    X_f = G.astype(jnp.float32)
    norm = jnp.linalg.norm(X_f)
    X = (X_f / (norm + 1e-7)).astype(jnp.bfloat16)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(jnp.float32)


def get_lr_mult(step: int) -> float:
    # WSD: linear warmup 0 -> 1 over WARMUP_STEPS, then constant stable phase.
    if step < WARMUP_STEPS:
        return float(step + 1) / float(WARMUP_STEPS)
    return 1.0


def build_optimizer_state(params: dict[str, Any]):
    import jax.numpy as jnp

    muon_m = {k: jnp.zeros_like(params["layers"][k], dtype=jnp.bfloat16) for k in MUON_KEYS}
    adam_keys_layer = [k for k in params["layers"].keys() if k not in MUON_KEYS]
    adam_m = {
        "embed_tokens": jnp.zeros_like(params["embed_tokens"], dtype=jnp.float32),
        "final_norm": jnp.zeros_like(params["final_norm"], dtype=jnp.float32),
        "layers": {k: jnp.zeros_like(params["layers"][k], dtype=jnp.float32) for k in adam_keys_layer},
    }
    adam_v = {
        "embed_tokens": jnp.zeros_like(params["embed_tokens"], dtype=jnp.float32),
        "final_norm": jnp.zeros_like(params["final_norm"], dtype=jnp.float32),
        "layers": {k: jnp.zeros_like(params["layers"][k], dtype=jnp.float32) for k in adam_keys_layer},
    }
    return {"muon_m": muon_m, "adam_m": adam_m, "adam_v": adam_v}


def greedy_generate(params, tok, cos_t, sin_t, attn_backend: str, prompt: str, max_new: int = 48) -> str:
    """Tiny pure-JAX greedy generation sanity check using fixed 256-token window."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    win = 256
    # Use a short local CPU/single-device copy or jit on seq=256 (fast compile once).
    ids = tok.encode(prompt).ids[-200:]
    if not ids:
        ids = [EOS_ID]
    buf = np.full((1, win), PAD_ID, dtype=np.int32)
    cur_len = len(ids)
    buf[0, :cur_len] = ids
    cos_w = cos_t[:win]
    sin_w = sin_t[:win]

    # Simple compiled next-token logit fn on fixed window=256.
    @jax.jit
    def next_token_fn(p, inp, pos_idx):
        h, emb = forward_hidden(p, inp, cos_w, sin_w, attn_backend)
        h_last = h[0, pos_idx, :]  # [H]
        logits = (h_last @ emb.T).astype(jnp.float32)
        return jnp.argmax(logits)

    gen_ids: list[int] = []
    for _ in range(max_new):
        if cur_len >= win:
            break
        nxt = int(next_token_fn(params, jnp.asarray(buf), jnp.int32(cur_len - 1)))
        gen_ids.append(nxt)
        buf[0, cur_len] = nxt
        cur_len += 1
        if nxt == EOS_ID:
            break
    return tok.decode(gen_ids, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# Stage 6: Compile, Train 500 Steps, Eval 5 Domains, Export HF + Resume State
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_safe_packages()
    devs = print_env_and_assert_tpu()

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    work_dir = Path("/kaggle/working")
    raw_dir = Path("/tmp/raw_parquets")
    tok_dir = work_dir / "tokenizer"
    val_dir = work_dir / "val_tokens"
    pilot_bin = Path("/tmp/train_pilot.bin")
    ckpt_hf_dir = work_dir / "ckpt_hf"
    resume_dir = work_dir / "resume_state"

    val_holdout_docs = {"en": 6000, "code": 6000, "math": 6000}

    # --- Download shards ---
    shards = fetch_all_shards(raw_dir)

    # --- Train tokenizer & fertility benchmark ---
    tok, tok_report = train_sovereign_tokenizer(shards, tok_dir, val_holdout_docs)
    (work_dir / "tokenizer_report.json").write_text(json.dumps(tok_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Tokenize validation suite + pilot training buffer ---
    data_meta = build_val_and_pilot_tokens(
        tok, shards, val_dir, pilot_bin, val_holdout_docs, pilot_total_tokens=240_000_000
    )
    # Free raw parquets from /tmp to keep tidy.
    shutil.rmtree(raw_dir, ignore_errors=True)

    # Load frozen val arrays into numpy [n_seqs, SEQ_LEN].
    val_arrays: dict[str, np.ndarray] = {}
    for dom in ("ru", "tt", "en", "code", "math"):
        raw = np.fromfile(val_dir / f"val_{dom}.bin", dtype=np.uint16)
        n = raw.size // SEQ_LEN
        val_arrays[dom] = raw[: n * SEQ_LEN].reshape(n, SEQ_LEN)

    train_seqs = np.fromfile(pilot_bin, dtype=np.uint16).reshape(-1, SEQ_LEN)
    assert train_seqs.shape[0] >= TOTAL_STEPS * GLOBAL_BATCH_SEQS, (
        f"Need {TOTAL_STEPS * GLOBAL_BATCH_SEQS} train seqs, have {train_seqs.shape[0]}"
    )

    # --- Attention probe ---
    attn_backend = probe_attention_backend()

    # --- Mesh & Sharding ---
    mesh = Mesh(np.array(devs), ("fsdp",))
    sh_layer_3d = NamedSharding(mesh, P("fsdp", None, None))
    sh_layer_2d = NamedSharding(mesh, P("fsdp", None))
    sh_embed = NamedSharding(mesh, P("fsdp", None))
    sh_rep = NamedSharding(mesh, P())
    sh_batch = NamedSharding(mesh, P("fsdp", None))

    def shard_params_spec(p):
        return {
            "embed_tokens": sh_embed,
            "final_norm": sh_rep,
            "layers": {
                k: (sh_layer_3d if p["layers"][k].ndim == 3 else sh_layer_2d)
                for k in p["layers"].keys()
            },
        }

    log("Initializing Ameli-Origin-1B parameters (exact Qwen3 geometry)...")
    params_cpu = init_params(seed=20261227)
    n_params = count_params(params_cpu)
    log(f"Exact parameter count: {n_params:,} ({n_params / 1e6:.2f}M)")
    assert 990_000_000 <= n_params <= 1_000_000_000, f"Unexpected param count: {n_params}"

    opt_cpu = build_optimizer_state(params_cpu)
    p_sh = shard_params_spec(params_cpu)
    o_sh = {
        "muon_m": {k: sh_layer_3d for k in opt_cpu["muon_m"].keys()},
        "adam_m": shard_params_spec({
            "embed_tokens": opt_cpu["adam_m"]["embed_tokens"],
            "final_norm": opt_cpu["adam_m"]["final_norm"],
            "layers": opt_cpu["adam_m"]["layers"],
        }),
        "adam_v": shard_params_spec({
            "embed_tokens": opt_cpu["adam_v"]["embed_tokens"],
            "final_norm": opt_cpu["adam_v"]["final_norm"],
            "layers": opt_cpu["adam_v"]["layers"],
        }),
    }

    params = jax.device_put(params_cpu, p_sh)
    opt_state = jax.device_put(opt_cpu, o_sh)
    del params_cpu, opt_cpu

    cos_t, sin_t = build_rope_cache(SEQ_LEN, CFG["head_dim"], CFG["rope_theta"])
    cos_t = jax.device_put(cos_t, sh_rep)
    sin_t = jax.device_put(sin_t, sh_rep)

    def compute_loss_and_ce_shifted(p, seqs, cos_c, sin_c, backend):
        """Exact causal LM loss on seqs [B, 4096]: predicts seqs[:, t+1] from seqs[:, t],
        masking out the final position t=4095 cleanly while keeping T=4096 MXU-aligned.
        """
        hidden, embed_bf16 = forward_hidden(p, seqs, cos_c, sin_c, backend)
        B, T, H = hidden.shape
        tgt_all = jnp.roll(seqs, -1, axis=1)
        pos_valid = (jnp.arange(T) < (T - 1)).astype(jnp.float32)  # [T]
        n_chunks = T // CE_CHUNK_TOKENS
        h_chunks = jnp.transpose(hidden.reshape(B, n_chunks, CE_CHUNK_TOKENS, H), (1, 0, 2, 3))
        t_chunks = jnp.transpose(tgt_all.reshape(B, n_chunks, CE_CHUNK_TOKENS), (1, 0, 2))
        m_chunks = pos_valid.reshape(n_chunks, CE_CHUNK_TOKENS)

        @jax.checkpoint
        def ce_chunk(carry, htm):
            ce_sum, z_sum, m_sum = carry
            hc, tc, mc = htm
            logits = (hc @ embed_bf16.T).astype(jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt_logit = jnp.take_along_axis(logits, tc[..., None], axis=-1)[..., 0]
            ce = (lse - tgt_logit) * mc[None, :]
            z = (lse * lse) * mc[None, :]
            return (ce_sum + jnp.sum(ce), z_sum + jnp.sum(z), m_sum + jnp.sum(mc) * float(B)), None

        (ce_sum, z_sum, m_sum), _ = jax.lax.scan(
            ce_chunk,
            (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)),
            (h_chunks, t_chunks, m_chunks),
        )
        ce_loss = ce_sum / m_sum
        z_loss = z_sum / m_sum
        return ce_loss + Z_LOSS_COEFF * z_loss, (ce_loss, z_loss)

    # Override eval_mb_fn to ensure closure sees compute_loss_and_ce_shifted cleanly.
    @jax.jit
    def eval_batch(p, seqs_mb):
        _, (ce, z) = compute_loss_and_ce_shifted(p, seqs_mb, cos_t, sin_t, attn_backend)
        return ce, z

    def loss_fn_mb(p, seqs_mb):
        return compute_loss_and_ce_shifted(p, seqs_mb, cos_t, sin_t, attn_backend)

    # Build train_step with donate_argnums for low HBM overhead.
    @jax.jit
    def train_step(p, os_state, batch_seqs, lr_muon, lr_adam, adam_step_i):
        # batch_seqs: [GRAD_ACCUM, MICROBATCH_GLOBAL, SEQ_LEN] int32
        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, p)

        def accum_body(carry, mb):
            g_acc, ce_acc, z_acc = carry
            (_, (ce, z)), g = jax.value_and_grad(loss_fn_mb, has_aux=True)(p, mb)
            g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)
            return (g_acc, ce_acc + ce, z_acc + z), None

        (grads, ce_sum, z_sum), _ = jax.lax.scan(
            accum_body, (zero_grads, jnp.float32(0.0), jnp.float32(0.0)), batch_seqs
        )
        inv_ga = 1.0 / float(GRAD_ACCUM)
        grads = jax.tree_util.tree_map(lambda g: g * inv_ga, grads)
        ce_mean = ce_sum * inv_ga
        z_mean = z_sum * inv_ga

        # Global L2 gradient clipping.
        sq_norms = [jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)]
        gnorm = jnp.sqrt(sum(sq_norms) + 1e-12)
        clip_scale = jnp.minimum(1.0, CLIP_NORM / (gnorm + 1e-6))
        grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

        # Muon updates on stacked 2D layer matrices (vmap along sharded axis 0 -> zero comms!).
        new_layers = dict(p["layers"])
        new_muon_m = {}
        for k in MUON_KEYS:
            w = p["layers"][k]
            g = grads["layers"][k]
            m_prev = os_state["muon_m"][k]
            m_new = (MUON_BETA * m_prev.astype(jnp.float32) + (1.0 - MUON_BETA) * g).astype(jnp.bfloat16)
            u = (MUON_BETA * m_new.astype(jnp.float32) + (1.0 - MUON_BETA) * g).astype(jnp.bfloat16)
            orth = jax.vmap(newton_schulz_5)(u)
            adj = 0.2 * math.sqrt(float(max(w.shape[1], w.shape[2])))
            w_new = w * (1.0 - lr_muon * MUON_WD) - lr_muon * adj * orth
            new_layers[k] = w_new
            new_muon_m[k] = m_new

        # AdamW updates on tied embedding + 1D RMSNorms.
        bc1 = 1.0 - (ADAM_B1 ** adam_step_i)
        bc2 = 1.0 - (ADAM_B2 ** adam_step_i)

        def adamw_update(w, g, m, v, wd):
            m_n = ADAM_B1 * m + (1.0 - ADAM_B1) * g
            v_n = ADAM_B2 * v + (1.0 - ADAM_B2) * (g * g)
            m_hat = m_n / bc1
            v_hat = v_n / bc2
            w_n = w * (1.0 - lr_adam * wd) - lr_adam * m_hat / (jnp.sqrt(v_hat) + ADAM_EPS)
            return w_n, m_n, v_n

        new_emb, emb_m, emb_v = adamw_update(
            p["embed_tokens"], grads["embed_tokens"], os_state["adam_m"]["embed_tokens"], os_state["adam_v"]["embed_tokens"], EMBED_WD
        )
        new_fn, fn_m, fn_v = adamw_update(
            p["final_norm"], grads["final_norm"], os_state["adam_m"]["final_norm"], os_state["adam_v"]["final_norm"], 0.0
        )
        new_adm_m_l = {}
        new_adm_v_l = {}
        for k in os_state["adam_m"]["layers"].keys():
            wn, mn, vn = adamw_update(
                p["layers"][k], grads["layers"][k], os_state["adam_m"]["layers"][k], os_state["adam_v"]["layers"][k], 0.0
            )
            new_layers[k] = wn
            new_adm_m_l[k] = mn
            new_adm_v_l[k] = vn

        new_p = {"embed_tokens": new_emb, "final_norm": new_fn, "layers": new_layers}
        new_os = {
            "muon_m": new_muon_m,
            "adam_m": {"embed_tokens": emb_m, "final_norm": fn_m, "layers": new_adm_m_l},
            "adam_v": {"embed_tokens": emb_v, "final_norm": fn_v, "layers": new_adm_v_l},
        }
        return new_p, new_os, (ce_mean, z_mean, gnorm)

    def run_eval_all(p, step: int) -> dict[str, Any]:
        t_e = time.time()
        res: dict[str, Any] = {}
        for dom in ("ru", "tt", "en", "code", "math"):
            arr = val_arrays[dom]
            n_use = min(EVAL_SEQS, (arr.shape[0] // MICROBATCH_GLOBAL) * MICROBATCH_GLOBAL)
            losses = []
            for s in range(0, n_use, MICROBATCH_GLOBAL):
                mb = jax.device_put(arr[s : s + MICROBATCH_GLOBAL].astype(np.int32), sh_batch)
                ce, _ = eval_batch(p, mb)
                losses.append(float(ce))
            mean_ce = sum(losses) / max(len(losses), 1)
            assert math.isfinite(mean_ce), f"Non-finite val loss for {dom} at step {step}: {mean_ce}"
            res[dom] = {"loss": round(mean_ce, 5), "ppl": round(math.exp(min(mean_ce, 20.0)), 3), "seqs": n_use}
        dt = time.time() - t_e
        summary = " | ".join(f"{d}={v['loss']:.4f} (ppl {v['ppl']:.1f})" for d, v in res.items())
        log(f"EVAL step={step:4d} ({dt:.1f}s): {summary}")
        return res

    # Step 0 evaluation (also triggers eval compile).
    eval_curves: dict[str, Any] = {}
    eval_curves["0"] = run_eval_all(params, 0)

    # Training loop with compile timing & steady-state MFU calculation.
    tokens_per_step = GLOBAL_BATCH_SEQS * SEQ_LEN  # 262,144
    peak_flops_v5e8 = 8.0 * 197e12  # bf16 peak FLOP/s on TPU v5e-8
    step_times: list[float] = []
    train_log: list[dict[str, Any]] = []
    compile_sec = 0.0

    log(f"Starting {TOTAL_STEPS}-step smoke ({TOTAL_STEPS * tokens_per_step / 1e6:.2f}M tokens, bs={GLOBAL_BATCH_SEQS}x{SEQ_LEN})...")
    for step in range(1, TOTAL_STEPS + 1):
        start_idx = (step - 1) * GLOBAL_BATCH_SEQS
        b_np = train_seqs[start_idx : start_idx + GLOBAL_BATCH_SEQS].astype(np.int32)
        b_mb = b_np.reshape(GRAD_ACCUM, MICROBATCH_GLOBAL, SEQ_LEN)
        b_sh = NamedSharding(mesh, P(None, "fsdp", None))
        batch_dev = jax.device_put(b_mb, b_sh)

        mult = get_lr_mult(step - 1)
        lr_m = jnp.float32(LR_MUON_PEAK * mult)
        lr_a = jnp.float32(LR_ADAM_PEAK * mult)

        t_s = time.time()
        params, opt_state, (ce_val, z_val, gnorm_val) = train_step(
            params, opt_state, batch_dev, lr_m, lr_a, jnp.float32(step)
        )
        ce_f = float(ce_val)
        z_f = float(z_val)
        gn_f = float(gnorm_val)
        dt = time.time() - t_s

        if step == 1:
            compile_sec = dt
            log(f"Step 1 (incl. XLA compile): {dt:.1f}s loss={ce_f:.4f} z={z_f:.2f} gnorm={gn_f:.3f}")
        else:
            step_times.append(dt)

        assert math.isfinite(ce_f) and math.isfinite(gn_f), f"NaN/Inf at step {step}: loss={ce_f}, gnorm={gn_f}"

        if step == 1 or step % 25 == 0 or step == TOTAL_STEPS:
            recent = step_times[-25:] if step_times else [dt]
            avg_s = sum(recent) / len(recent)
            tok_s = tokens_per_step / avg_s
            mfu = (6.0 * n_params * tok_s / peak_flops_v5e8) * 100.0
            log(
                f"step={step:4d}/{TOTAL_STEPS} loss={ce_f:.4f} z={z_f:.1f} gnorm={gn_f:.3f} "
                f"lr_m={float(lr_m):.2e} dt={avg_s * 1000:.0f}ms tok/s={tok_s:,.0f} MFU={mfu:.2f}%"
            )
            train_log.append({
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "loss": round(ce_f, 5),
                "z_loss": round(z_f, 4),
                "gnorm": round(gn_f, 4),
                "ms_per_step": round(avg_s * 1000.0, 1),
                "tok_per_sec": round(tok_s, 1),
                "mfu_pct": round(mfu, 3),
            })

        if step in EVAL_EVERY:
            eval_curves[str(step)] = run_eval_all(params, step)

    # Verify strictly decreasing loss on all 5 domains (step 0 -> step 500).
    for dom in ("ru", "tt", "en", "code", "math"):
        l0 = eval_curves["0"][dom]["loss"]
        l_end = eval_curves[str(TOTAL_STEPS)][dom]["loss"]
        assert l_end < l0, f"Domain {dom} did not improve: {l0} -> {l_end}"
    log("All 5 validation domains strictly decreased from step 0 to step 500!")

    steady = step_times[5:] if len(step_times) > 5 else step_times
    avg_step_s = sum(steady) / max(len(steady), 1)
    steady_tok_s = tokens_per_step / avg_step_s
    steady_mfu = (6.0 * n_params * steady_tok_s / peak_flops_v5e8) * 100.0

    # --- Greedy generation sanity check ---
    log("Running 4-prompt pure-JAX greedy generation sanity check...")
    prompts = {
        "ru": "Столица России — это город",
        "tt": "Татарстан Республикасының башкаласы",
        "en": "The fundamental reason transformers scale well is",
        "code": "def fibonacci(n: int) -> int:\n    ",
    }
    gen_samples: dict[str, str] = {}
    for k, pr in prompts.items():
        try:
            gen_samples[k] = greedy_generate(params, tok, cos_t, sin_t, attn_backend, pr, max_new=40)
            log(f"  GEN[{k}]: {pr!r} -> {gen_samples[k]!r}")
        except Exception as exc:
            gen_samples[k] = f"ERR: {exc}"
            log(f"  GEN[{k}] error: {exc}")

    # --- Export HuggingFace Qwen3ForCausalLM checkpoint ---
    log("Exporting exact HuggingFace Qwen3ForCausalLM checkpoint (/kaggle/working/ckpt_hf/)...")
    ckpt_hf_dir.mkdir(parents=True, exist_ok=True)
    # Gather host copies once so export stays clean and fast.
    p_host = jax.device_get(params)

    hf_tensors: dict[str, tuple[Any, str]] = {
        "model.embed_tokens.weight": (p_host["embed_tokens"], "BF16"),
        "model.norm.weight": (p_host["final_norm"], "BF16"),
    }
    for i in range(CFG["num_hidden_layers"]):
        pfx = f"model.layers.{i}"
        hf_tensors[f"{pfx}.input_layernorm.weight"] = (p_host["layers"]["input_ln"][i], "BF16")
        hf_tensors[f"{pfx}.post_attention_layernorm.weight"] = (p_host["layers"]["post_ln"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.q_norm.weight"] = (p_host["layers"]["q_norm"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.k_norm.weight"] = (p_host["layers"]["k_norm"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.q_proj.weight"] = (p_host["layers"]["q_proj"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.k_proj.weight"] = (p_host["layers"]["k_proj"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.v_proj.weight"] = (p_host["layers"]["v_proj"][i], "BF16")
        hf_tensors[f"{pfx}.self_attn.o_proj.weight"] = (p_host["layers"]["o_proj"][i], "BF16")
        hf_tensors[f"{pfx}.mlp.gate_proj.weight"] = (p_host["layers"]["gate_proj"][i], "BF16")
        hf_tensors[f"{pfx}.mlp.up_proj.weight"] = (p_host["layers"]["up_proj"][i], "BF16")
        hf_tensors[f"{pfx}.mlp.down_proj.weight"] = (p_host["layers"]["down_proj"][i], "BF16")

    hf_bytes = save_safetensors(ckpt_hf_dir / "model.safetensors", hf_tensors, metadata={"format": "pt"})
    hf_cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": CFG["vocab_size"],
        "hidden_size": CFG["hidden_size"],
        "intermediate_size": CFG["intermediate_size"],
        "num_hidden_layers": CFG["num_hidden_layers"],
        "num_attention_heads": CFG["num_attention_heads"],
        "num_key_value_heads": CFG["num_key_value_heads"],
        "head_dim": CFG["head_dim"],
        "hidden_act": "silu",
        "max_position_embeddings": CFG["max_position_embeddings"],
        "rms_norm_eps": CFG["rms_norm_eps"],
        "rope_theta": CFG["rope_theta"],
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": EOS_ID,
        "eos_token_id": EOS_ID,
        "pad_token_id": PAD_ID,
    }
    (ckpt_hf_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    gen_cfg = {"bos_token_id": EOS_ID, "eos_token_id": [EOS_ID, IM_END_ID], "pad_token_id": PAD_ID}
    (ckpt_hf_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_hf_dir / fn)

    # Verify HF safetensors header readable via safetensors.safe_open.
    import safetensors

    with safetensors.safe_open(str(ckpt_hf_dir / "model.safetensors"), framework="numpy") as f:
        n_keys = len(list(f.keys()))
    log(f"HF checkpoint saved: {hf_bytes / 1e9:.3f} GB, keys={n_keys} (expected 354)")
    assert n_keys == 2 + 11 * CFG["num_hidden_layers"]

    # --- Export compact resume state ---
    log("Exporting compact resume state (/kaggle/working/resume_state/)...")
    resume_dir.mkdir(parents=True, exist_ok=True)
    os_host = jax.device_get(opt_state)
    rs_tensors: dict[str, tuple[Any, str]] = {
        "p.embed_tokens": (p_host["embed_tokens"], "F32"),
        "p.final_norm": (p_host["final_norm"], "F32"),
        "am.embed_tokens": (os_host["adam_m"]["embed_tokens"], "F32"),
        "am.final_norm": (os_host["adam_m"]["final_norm"], "F32"),
        "av.embed_tokens": (os_host["adam_v"]["embed_tokens"], "F32"),
        "av.final_norm": (os_host["adam_v"]["final_norm"], "F32"),
    }
    for k, v in p_host["layers"].items():
        rs_tensors[f"p.layers.{k}"] = (v, "F32")
    for k, v in os_host["muon_m"].items():
        rs_tensors[f"mm.{k}"] = (v, "BF16")
    for k, v in os_host["adam_m"]["layers"].items():
        rs_tensors[f"am.layers.{k}"] = (v, "F32")
        rs_tensors[f"av.layers.{k}"] = (os_host["adam_v"]["layers"][k], "F32")
    rs_bytes = save_safetensors(resume_dir / "state.safetensors", rs_tensors, metadata={"format": "ameli_origin_resume_v1"})

    tok_sha = hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode("utf-8")).hexdigest()
    trainer_state = {
        "step": TOTAL_STEPS,
        "tokens_seen": TOTAL_STEPS * tokens_per_step,
        "global_batch_seqs": GLOBAL_BATCH_SEQS,
        "microbatch_global": MICROBATCH_GLOBAL,
        "seq_len": SEQ_LEN,
        "config_sha256": cfg_sha,
        "tokenizer_sha256": tok_sha,
        "attn_backend": attn_backend,
        "lr_muon_peak": LR_MUON_PEAK,
        "lr_adam_peak": LR_ADAM_PEAK,
        "warmup_steps": WARMUP_STEPS,
        "data_cursors": {"pilot_seqs_consumed": TOTAL_STEPS * GLOBAL_BATCH_SEQS},
    }
    (resume_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2), encoding="utf-8")
    log(f"Resume state saved: {rs_bytes / 1e9:.3f} GB")

    # Disk usage check.
    total_work_bytes = sum(p.stat().st_size for p in work_dir.rglob("*") if p.is_file())
    log(f"Total /kaggle/working size: {total_work_bytes / 1e9:.3f} GB / 19.5 GB cap")

    # Final report.
    report = {
        "project": "Ameli-Origin-1B",
        "stage": "stage0_tokenizer_and_tpu_smoke",
        "config": CFG,
        "param_count": n_params,
        "attn_backend": attn_backend,
        "hyperparams": {
            "global_batch_seqs": GLOBAL_BATCH_SEQS,
            "microbatch_global": MICROBATCH_GLOBAL,
            "grad_accum": GRAD_ACCUM,
            "tokens_per_step": tokens_per_step,
            "total_steps": TOTAL_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "lr_muon_peak": LR_MUON_PEAK,
            "lr_adam_peak": LR_ADAM_PEAK,
            "muon_beta": MUON_BETA,
            "muon_wd": MUON_WD,
            "embed_wd": EMBED_WD,
            "z_loss_coeff": Z_LOSS_COEFF,
            "clip_norm": CLIP_NORM,
        },
        "perf": {
            "compile_sec": round(compile_sec, 2),
            "steady_ms_per_step": round(avg_step_s * 1000.0, 2),
            "steady_tok_per_sec": round(steady_tok_s, 1),
            "steady_mfu_pct": round(steady_mfu, 3),
            "projected_tokens_per_20h": round(steady_tok_s * 20 * 3600 / 1e9, 3),
            "projected_tokens_per_140h": round(steady_tok_s * 140 * 3600 / 1e9, 3),
        },
        "tokenizer_summary": tok_report,
        "data_meta": data_meta,
        "eval_curves": eval_curves,
        "train_log": train_log,
        "gen_samples": gen_samples,
        "artifacts": {
            "ckpt_hf_gb": round(hf_bytes / 1e9, 3),
            "resume_state_gb": round(rs_bytes / 1e9, 3),
            "total_working_gb": round(total_work_bytes / 1e9, 3),
            "tokenizer_sha256": tok_sha,
            "config_sha256": cfg_sha,
        },
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (work_dir / "stage0_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"STAGE 0 COMPLETE! steady={steady_tok_s:,.0f} tok/s ({steady_mfu:.2f}% MFU), "
        f"proj={report['perf']['projected_tokens_per_20h']}B/20h ({report['perf']['projected_tokens_per_140h']}B/140h), "
        f"elapsed={report['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
