#!/usr/bin/env python3
"""Standalone base-checkpoint evaluator for Ameli-Zero (Qwen3 / Qwen3Moe HF format).

Evaluates any exported HF checkpoint directory (model.safetensors + config.json + tokenizer):
  1. Exact 5-domain validation loss & perplexity on frozen val_{ru,tt,en,code,math}.bin.
  2. Deterministic greedy (temp=0.0, max_new_tokens=96) continuations on 10 curated
     multilingual probes (2 RU, 2 TT Cyrillic, 2 EN, 2 Python code, 2 Math).
  3. Structured JSON receipt (eval_base_<step>.json) for LAB_NOTEBOOK.md and Paper #3.

Includes --self-test for zero-GPU verification of schema, confidentiality, and serialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

DOMAINS = ("ru", "tt", "en", "code", "math")

# 10 fixed, non-sensitive base-completion probes for apples-to-apples checkpoint tracking.
PROBES: list[dict[str, str]] = [
    {
        "id": "ru_science",
        "domain": "ru",
        "prompt": "Фотосинтез в зеленых растениях происходит в хлоропластах и заключается в том, что",
    },
    {
        "id": "ru_history",
        "domain": "ru",
        "prompt": "Столицей Республики Татарстан является город Казань, расположенный на",
    },
    {
        "id": "tt_kazan",
        "domain": "tt",
        "prompt": "Казан - Татарстан Республикасының башкаласы, ул Идел елгасы",
    },
    {
        "id": "tt_edu",
        "domain": "tt",
        "prompt": "Китап уку кешенең фикерләү сәләтен үстерә, чөнки",
    },
    {
        "id": "en_science",
        "domain": "en",
        "prompt": "Water boils at 100 degrees Celsius at sea level because atmospheric pressure",
    },
    {
        "id": "en_cs",
        "domain": "en",
        "prompt": "A hash table achieves average O(1) lookup time by mapping keys to",
    },
    {
        "id": "code_fib",
        "domain": "code",
        "prompt": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n",
    },
    {
        "id": "code_bsearch",
        "domain": "code",
        "prompt": "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n",
    },
    {
        "id": "math_arith",
        "domain": "math",
        "prompt": "Question: If a train travels 120 km in 2 hours and then 180 km in 3 hours, what is its average speed?\nAnswer:",
    },
    {
        "id": "math_quad",
        "domain": "math",
        "prompt": "Solve for x: 2x + 7 = 19. Step by step:\n1.",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def build_receipt(
    ckpt_dir: Path,
    step: int,
    tokens_seen: int,
    val_metrics: dict[str, dict[str, float]],
    generations: list[dict[str, Any]],
    elapsed_sec: float,
    device_name: str,
) -> dict[str, Any]:
    ms = ckpt_dir / "model.safetensors"
    model_sha = sha256_file(ms) if ms.is_file() else ""
    mean_loss = sum(v["loss"] for v in val_metrics.values()) / max(len(val_metrics), 1)
    return {
        "project": "Ameli-Zero",
        "eval_type": "base_checkpoint_eval",
        "step": step,
        "tokens_seen": tokens_seen,
        "checkpoint_dir": str(ckpt_dir),
        "model_sha256": model_sha,
        "device": device_name,
        "val_mean_loss": round(mean_loss, 5),
        "val_mean_ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "val_domains": val_metrics,
        "probes": generations,
        "elapsed_sec": round(elapsed_sec, 1),
    }


def run_self_test() -> None:
    assert len(PROBES) == 10
    dom_counts: dict[str, int] = {}
    for pr in PROBES:
        assert pr["id"] and pr["domain"] in DOMAINS and len(pr["prompt"]) >= 20
        assert "\u2014" not in pr["prompt"] and "\u2013" not in pr["prompt"]
        dom_counts[pr["domain"]] = dom_counts.get(pr["domain"], 0) + 1
    assert dom_counts == {d: 2 for d in DOMAINS}, f"Unexpected domain balance: {dom_counts}"

    fake_val = {d: {"loss": 6.5, "ppl": round(math.exp(6.5), 3)} for d in DOMAINS}
    fake_gen = [{"id": PROBES[0]["id"], "domain": "ru", "prompt": PROBES[0]["prompt"], "completion": "test", "gen_tokens": 1}]
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "eval_base_0.json"
        rec = build_receipt(Path(td), 0, 0, fake_val, fake_gen, 0.1, "cpu-self-test")
        out.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["val_mean_loss"] == 6.5 and len(loaded["probes"]) == 1
    print(f"EVAL_BASE_SELF_TEST_PASS probes={len(PROBES)} domains={dom_counts}")


def eval_main(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)
    val_dir = Path(args.val_dir)
    out_path = Path(args.out) if args.out else ckpt_dir / f"eval_base_s{args.step}.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[eval] Loading {ckpt_dir} on {dev_name} ({dtype})...", flush=True)

    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=dtype).to(device)
    model.eval()

    val_metrics: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for dom in DOMAINS:
            vp = val_dir / f"val_{dom}.bin"
            raw = np.fromfile(vp, dtype=np.uint16)
            seqs = raw[: (raw.size // args.seq_len) * args.seq_len].reshape(-1, args.seq_len)
            n_u = min(args.eval_seqs, seqs.shape[0])
            losses: list[float] = []
            for s in range(0, n_u, args.batch_size):
                mb = torch.from_numpy(seqs[s : s + args.batch_size].astype(np.int64)).to(device)
                logits = model(input_ids=mb).logits
                shift_logits = logits[:, :-1, :].float().reshape(-1, logits.size(-1))
                shift_labels = mb[:, 1:].reshape(-1)
                loss = F.cross_entropy(shift_logits, shift_labels)
                losses.append(float(loss.item()))
            mean_l = sum(losses) / max(len(losses), 1)
            val_metrics[dom] = {"loss": round(mean_l, 5), "ppl": round(math.exp(min(mean_l, 20.0)), 3)}
            print(f"[eval] {dom}: loss={mean_l:.4f} ppl={val_metrics[dom]['ppl']:.2f}", flush=True)

    generations: list[dict[str, Any]] = []
    if not args.skip_probes:
        with torch.no_grad():
            for pr in PROBES:
                inp = tok(pr["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
                p_len = int(inp["input_ids"].shape[1])
                gen = model.generate(
                    **inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=3,
                    eos_token_id=0,
                )
                new_ids = gen[0, p_len:]
                comp = tok.decode(new_ids, skip_special_tokens=True)
                generations.append({
                    "id": pr["id"],
                    "domain": pr["domain"],
                    "prompt": pr["prompt"],
                    "completion": comp,
                    "gen_tokens": int(new_ids.numel()),
                })
                print(f"[probe:{pr['id']}] {comp[:140]!r}", flush=True)

    receipt = build_receipt(
        ckpt_dir=ckpt_dir,
        step=args.step,
        tokens_seen=args.tokens_seen,
        val_metrics=val_metrics,
        generations=generations,
        elapsed_sec=time.time() - t0,
        device_name=dev_name,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] SAVED {out_path} val_mean_loss={receipt['val_mean_loss']:.5f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--val-dir", default="/content/ameli_zero/val_tokens")
    ap.add_argument("--out", default="")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--tokens-seen", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--eval-seqs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--skip-probes", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.ckpt_dir, "--ckpt-dir required unless --self-test"
    eval_main(args)


if __name__ == "__main__":
    main()
