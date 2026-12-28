#!/usr/bin/env python3
"""Matched paired hard-negative LoRA trainer & free-gen evaluator using pair_loss.py.

Supports:
  --cpu-self-test        Tiny synthetic PyTorch CausalLM check (no HF download/GPU).
  --reconstruct-v101     Shard-by-shard FP32 merge of stages 1..3 of smolnikov/Ameli-4B-LoRA
                         onto Qwen/Qwen3.5-4B (reproducing Ameli-4B v1.0.1-soup parent).
  --mode eval|train      Evaluate base or train LoRA (weight=0.0 control vs weight=0.1 paired)
                         with identical seed, order, schedule, and free greedy eval on both:
                         (a) held-out unseen `timers` domain (120 cases), and
                         (b) frozen Calendar dev pilot (120 cases via exact score.py).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F

from pair_loss import answer_scores, paired_loss

V101_STAGES = [
    "stage1_v06_grpo",
    "stage2_v08_s64",
    "stage3_v101_soup075",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_4row_pair_tensors(
    tok_encode_fn,
    prefix_a: str,
    ans_a: str,
    prefix_b: str,
    ans_b: str,
    end_marker: str,
    pad_id: int,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Build strict (A,yA), (A,yB), (B,yA), (B,yB) tensors with verified prefix alignment."""
    pa = tok_encode_fn(prefix_a)
    pb = tok_encode_fn(prefix_b)
    ya = tok_encode_fn(ans_a + end_marker)
    yb = tok_encode_fn(ans_b + end_marker)
    if not pa or not pb or not ya or not yb:
        return None
    seqs = [pa + ya, pa + yb, pb + ya, pb + yb]
    plens = [len(pa), len(pa), len(pb), len(pb)]
    if any(len(s) > max_len for s in seqs):
        return None
    L = max(len(s) for s in seqs)
    # Prefix alignment check inside packed rows
    assert seqs[0][: plens[0]] == seqs[1][: plens[1]], "Prefix A mismatch between (A,yA) and (A,yB)"
    assert seqs[2][: plens[2]] == seqs[3][: plens[3]], "Prefix B mismatch between (B,yA) and (B,yB)"

    input_ids = torch.full((4, L), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((4, L), dtype=torch.long)
    labels = torch.full((4, L), -100, dtype=torch.long)
    scored_toks = 0
    for i, (s, pl) in enumerate(zip(seqs, plens)):
        sl = len(s)
        input_ids[i, :sl] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :sl] = 1
        labels[i, pl:sl] = torch.tensor(s[pl:sl], dtype=torch.long)
        scored_toks += sl - pl
    # Assert first token is masked for causal shift check inside answer_scores
    if (labels[:, 0] != -100).any():
        return None
    return input_ids, attn_mask, labels, scored_toks


def build_single_example_tensors(
    tok_encode_fn,
    prefix: str,
    ans: str,
    end_marker: str,
    pad_id: int,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Build a single-row [1, L] SFT tensor with prompt tokens masked to -100."""
    p = tok_encode_fn(prefix)
    y = tok_encode_fn(ans + end_marker)
    if not p or not y:
        return None
    seq = p + y
    if len(seq) > max_len:
        return None
    L = len(seq)
    input_ids = torch.tensor([seq], dtype=torch.long)
    attn_mask = torch.ones((1, L), dtype=torch.long)
    labels = torch.full((1, L), -100, dtype=torch.long)
    labels[0, len(p):L] = torch.tensor(y, dtype=torch.long)
    if (labels[:, 0] != -100).any():
        return None
    return input_ids, attn_mask, labels, len(y)


def _strict_parse_obj(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if not s:
        return None
    try:
        pairs_seen = []

        def _no_dup(pairs):
            d = {}
            for k, v in pairs:
                if k in d:
                    raise ValueError("dup key")
                d[k] = v
            return d

        obj = json.loads(s, object_pairs_hook=_no_dup)
        if type(obj) is not dict or "op" not in obj:
            return None
        return obj
    except Exception:
        return None


def score_unseen_timers(val_rows: list[dict[str, Any]], preds: dict[str, str]) -> dict[str, Any]:
    """Strict state-action scorer for held-out `timers` domain."""
    total = len(val_rows) * 2
    correct = 0
    invalid = 0
    by_lang = {lg: {"correct": 0, "total": 0} for lg in ("ru", "tt", "mix")}
    by_cue: dict[str, dict[str, int]] = {}
    no_write_cases = 0
    forbidden_write = 0
    invalid_blocked = 0
    wrong_changes = 0
    fam_lang_ok: dict[tuple[str, str], list[bool]] = {}
    fam_all_ok: dict[str, list[bool]] = {}

    for row in val_rows:
        lg = row["lang"]
        cue = row["cue"]
        fid = row["family_id"]
        by_cue.setdefault(cue, {"correct": 0, "total": 0})
        fam_lang_ok.setdefault((fid, lg), [])
        fam_all_ok.setdefault(fid, [])
        for side, ans_key in (("a", "answer_a"), ("b", "answer_b")):
            cid = f"{row['pair_id']}_{side}"
            gold = json.loads(row[ans_key])
            pred_txt = preds.get(cid, "")
            pred = _strict_parse_obj(pred_txt)
            is_ok = (pred == gold)
            is_blocked = gold["op"] in ("keep", "ask")
            if is_blocked:
                no_write_cases += 1
            if pred is None:
                invalid += 1
                if is_blocked:
                    invalid_blocked += 1
            else:
                if is_blocked and pred.get("op") not in ("keep", "ask"):
                    forbidden_write += 1
                elif not is_blocked and not is_ok:
                    wrong_changes += 1
            by_lang[lg]["total"] += 1
            by_cue[cue]["total"] += 1
            if is_ok:
                correct += 1
                by_lang[lg]["correct"] += 1
                by_cue[cue]["correct"] += 1
            fam_lang_ok[(fid, lg)].append(is_ok)
            fam_all_ok[fid].append(is_ok)

    both_sides_by_lang = {lg: {"correct": 0, "total": 0} for lg in ("ru", "tt", "mix")}
    for (fid, lg), oks in fam_lang_ok.items():
        both_sides_by_lang[lg]["total"] += 1
        if all(oks):
            both_sides_by_lang[lg]["correct"] += 1

    all_six_ok = sum(1 for oks in fam_all_ok.values() if len(oks) == 6 and all(oks))
    return {
        "cases": {"correct": correct, "total": total},
        "invalid": invalid,
        "by_language": by_lang,
        "by_cue": by_cue,
        "both_sides_by_language": both_sides_by_lang,
        "all_six": {"correct": all_six_ok, "total": len(fam_all_ok)},
        "no_write_cases": no_write_cases,
        "forbidden_write": forbidden_write,
        "invalid_or_missing_when_blocked": invalid_blocked,
        "wrong_changes": wrong_changes,
    }


def _reconstruct_v101(base_repo: str, lora_repo: str, out_dir: Path) -> Path:
    """Apply ONLY stages 1..3 of smolnikov/Ameli-4B-LoRA onto Qwen/Qwen3.5-4B shard-by-shard."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    done_marker = out_dir / "MERGE_V101_OK"
    if done_marker.exists():
        log(f"Reused merged v1.0.1-soup base at {out_dir}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Downloading base {base_repo} and LoRA repo {lora_repo} (stages 1..3 only)...")
    base_dir = Path(snapshot_download(base_repo))
    lora_dir = Path(snapshot_download(lora_repo, allow_patterns=[f"{s}/*" for s in V101_STAGES]))

    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith((".safetensors", ".bin", ".pt")) and item.name not in ("README.md", "NOTICE"):
            shutil.copy2(item, out_dir / item.name)

    stages = []
    for sn in V101_STAGES:
        adir = lora_dir / sn
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        r_val = int(cfg["r"])
        a_val = float(cfg["lora_alpha"])
        use_rs = bool(cfg.get("use_rslora", False))
        rpat = cfg.get("rank_pattern") or {}
        apat = cfg.get("alpha_pattern") or {}
        la, lb = {}, {}
        with safe_open(str(adir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            for k in af.keys():
                ck = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
                if ".lora_A." in ck:
                    la[ck.split(".lora_A.")[0]] = af.get_tensor(k)
                elif ".lora_B." in ck:
                    lb[ck.split(".lora_B.")[0]] = af.get_tensor(k)
        assert la and set(la.keys()) == set(lb.keys())
        stages.append((sn, la, lb, r_val, a_val, use_rs, rpat, apat))

    applied = {sn: set() for sn in V101_STAGES}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = sorted(base_dir.glob("*.safetensors"))
    assert shards, f"No safetensors shards in {base_dir}"
    for sh in shards:
        out_tensors = {}
        with safe_open(str(sh), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {"format": "pt"}
            for tname in sf.keys():
                w = sf.get_tensor(tname)
                mod = tname[:-7] if tname.endswith(".weight") else ""
                if mod and any(mod in st[1] for st in stages):
                    wf = w.to(device=dev, dtype=torch.float32)
                    for sn, la, lb, r_val, a_val, use_rs, rpat, apat in stages:
                        if mod in la:
                            rk = int(rpat.get(mod, r_val))
                            ak = float(apat.get(mod, a_val))
                            sc = ak / (math.sqrt(rk) if use_rs else float(rk))
                            at = la[mod].to(device=dev, dtype=torch.float32)
                            bt = lb[mod].to(device=dev, dtype=torch.float32)
                            wf.addmm_(bt, at, beta=1.0, alpha=sc)
                            del at, bt
                            applied[sn].add(mod)
                    w = wf.to(dtype=w.dtype).cpu()
                    del wf
                out_tensors[tname] = w
        save_file(out_tensors, str(out_dir / sh.name), metadata=meta)
        log(f"MERGED {sh.name} ({len(out_tensors)} tensors)")
        del out_tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for sn, la, *_ in stages:
        miss = set(la.keys()) - applied[sn]
        assert not miss, f"Stage {sn} missed {len(miss)} modules: {sorted(miss)[:5]}"
        log(f"STAGE_OK {sn}: {len(applied[sn])} modules")
    done_marker.write_text("\n".join(V101_STAGES) + "\n", encoding="utf-8")
    return out_dir


def format_non_thinking_prefix(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n\n"
    if "<|im_start|>assistant" not in txt:
        raise RuntimeError(f"Chat template missing <|im_start|>assistant marker: {txt[-120:]!r}")
    return txt


@torch.no_grad()
def greedy_eval_prompts(model, tok, items: list[tuple[str, str]], max_new_tokens: int = 80) -> tuple[dict[str, str], float]:
    model.eval()
    dev = next(model.parameters()).device
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [tid for tid in (im_end, tok.eos_token_id) if isinstance(tid, int) and tid >= 0]
    stop_ids = list(dict.fromkeys(stop_ids))
    preds: dict[str, str] = {}
    t0 = time.time()
    for cid, prompt in items:
        prefix = format_non_thinking_prefix(tok, prompt)
        ids = tok.encode(prefix, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        mask = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=stop_ids,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
        new_ids = gen[0, inp.shape[1]:].tolist()
        # Trim at first stop token
        trimmed = []
        for tid in new_ids:
            if tid in stop_ids:
                break
            trimmed.append(tid)
        text = tok.decode(trimmed, skip_special_tokens=True)
        preds[cid] = text
    return preds, round(time.time() - t0, 2)


def run_full_eval(model, tok, val_timers_path: Path, cal_prompts_path: Path | None, cal_score_py: Path | None, out_dir: Path, tag: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Held-out unseen timers (120 cases)
    t_rows = load_jsonl(val_timers_path)
    t_items = []
    for r in t_rows:
        t_items.append((f"{r['pair_id']}_a", r["prompt_a"]))
        t_items.append((f"{r['pair_id']}_b", r["prompt_b"]))
    t_preds, t_sec = greedy_eval_prompts(model, tok, t_items, max_new_tokens=80)
    t_ans_p = out_dir / f"{tag}_timers_answers.jsonl"
    t_ans_p.write_text("\n".join(json.dumps({"id": k, "text": v}, ensure_ascii=False) for k, v in t_preds.items()) + "\n", encoding="utf-8")
    t_rep = score_unseen_timers(t_rows, t_preds)
    t_rep["elapsed_s"] = t_sec
    (out_dir / f"{tag}_timers_report.json").write_text(json.dumps(t_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"EVAL[{tag}] unseen_timers ({t_sec}s): cases={t_rep['cases']} both={t_rep['both_sides_by_language']} all_six={t_rep['all_six']} fm={t_rep['forbidden_write']}/{t_rep['no_write_cases']} inv={t_rep['invalid']}")

    res: dict[str, Any] = {"tag": tag, "unseen_timers": t_rep}

    # 2. Frozen Calendar pilot (120 cases via exact external score.py)
    if cal_prompts_path and cal_prompts_path.exists() and cal_score_py and cal_score_py.exists():
        c_rows = load_jsonl(cal_prompts_path)
        c_items = [(r["id"], r["prompt"]) for r in c_rows]
        c_preds, c_sec = greedy_eval_prompts(model, tok, c_items, max_new_tokens=80)
        c_ans_p = out_dir / f"{tag}_calendar_answers.jsonl"
        c_ans_p.write_text("\n".join(json.dumps({"id": k, "text": v}, ensure_ascii=False) for k, v in c_preds.items()) + "\n", encoding="utf-8")
        c_rep_p = out_dir / f"{tag}_calendar_report.json"
        r = subprocess.run([sys.executable, str(cal_score_py), str(c_ans_p), "--save", str(c_rep_p)], capture_output=True, text=True)
        c_rep = json.loads(c_rep_p.read_text(encoding="utf-8"))["summary"] if c_rep_p.exists() else {"rc": r.returncode, "err": r.stderr}
        c_rep["elapsed_s"] = c_sec
        res["calendar_pilot"] = c_rep
        log(f"EVAL[{tag}] calendar_pilot ({c_sec}s): cases={c_rep.get('cases')} both={c_rep.get('both_sides_by_language')} all_six={c_rep.get('all_six')} fm={c_rep.get('forbidden_move')}/30 inv={c_rep.get('invalid')}")
    return res


def _row_logits_keep(model, inp_r: torch.Tensor, msk_r: torch.Tensor, keep_n: int) -> torch.Tensor:
    """Compute only the last `keep_n` logits when supported, saving huge vocab-projection VRAM."""
    try:
        out = model(input_ids=inp_r, attention_mask=msk_r, logits_to_keep=keep_n)
        lg = out.logits
        if lg.shape[1] > keep_n:
            lg = lg[:, -keep_n:, :]
        return lg
    except TypeError:
        return model(input_ids=inp_r, attention_mask=msk_r).logits[:, -keep_n:, :]


def paired_pair_backward(
    model,
    inp: torch.Tensor,
    msk: torch.Tensor,
    lbl: torch.Tensor,
    weight: float,
    beta: float,
    gamma: float,
    grad_accum_pairs: int,
    dev: torch.device,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Exact row-wise chain-rule backward for a 4-row (A,yA),(A,yB),(B,yA),(B,yB) group.

    Avoids materializing [4, L, V] logits in VRAM simultaneously. Only 1 unpadded row and its
    completion-only logits [1, n_comp+1, V] live on device at a time.
    """
    row_meta: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    s_vals: list[torch.Tensor] = []

    with torch.no_grad():
        for r in range(4):
            sl = int(msk[r].sum().item())
            nz = (lbl[r, :sl] != -100).nonzero(as_tuple=False)
            if nz.numel() == 0:
                raise ValueError(f"Row {r} has zero scored completion tokens")
            pl = int(nz[0].item())
            assert pl >= 1, f"Row {r} missing prompt prefix before completion"
            keep_n = (sl - pl) + 1
            inp_r = inp[r : r + 1, :sl].to(dev)
            msk_r = msk[r : r + 1, :sl].to(dev)
            tgt_r = lbl[r : r + 1, pl:sl].to(dev)
            lg = _row_logits_keep(model, inp_r, msk_r, keep_n)
            v = lg.shape[-1]
            sr = -F.cross_entropy(lg[:, :-1, :].reshape(-1, v).float(), tgt_r.reshape(-1), reduction="mean")
            if not torch.isfinite(sr):
                raise RuntimeError(f"Non-finite no_grad score on row {r}: {sr}")
            s_vals.append(sr.detach().float())
            row_meta.append((inp_r, msk_r, tgt_r, keep_n))
            del lg

    s_det = torch.stack(s_vals).reshape(1, 2, 2).detach().requires_grad_(True)
    loss_val, stats = paired_loss(s_det, weight=weight, beta=beta, gamma=gamma)
    if not torch.isfinite(loss_val):
        raise RuntimeError(f"Non-finite paired loss: {loss_val}")
    loss_val.backward()
    ds = s_det.grad.reshape(4).detach()

    scale_inv = 1.0 / float(grad_accum_pairs)
    for r in range(4):
        d_r = float(ds[r].item())
        if d_r == 0.0:
            continue
        inp_r, msk_r, tgt_r, keep_n = row_meta[r]
        lg = _row_logits_keep(model, inp_r, msk_r, keep_n)
        v = lg.shape[-1]
        sr_grad = -F.cross_entropy(lg[:, :-1, :].reshape(-1, v).float(), tgt_r.reshape(-1), reduction="mean")
        if not torch.isfinite(sr_grad):
            raise RuntimeError(f"Non-finite grad score on row {r}: {sr_grad}")
        (sr_grad * (ds[r].to(sr_grad.dtype) * scale_inv)).backward()
        del lg, sr_grad

    return float(loss_val.item()), stats


def single_example_backward(
    model,
    inp: torch.Tensor,
    msk: torch.Tensor,
    lbl: torch.Tensor,
    grad_accum_examples: int,
    dev: torch.device,
) -> float:
    """Single-row completion-only mean-token NLL backward using _row_logits_keep."""
    sl = int(msk[0].sum().item())
    nz = (lbl[0, :sl] != -100).nonzero(as_tuple=False)
    if nz.numel() == 0:
        raise ValueError("Single example has zero scored completion tokens")
    pl = int(nz[0].item())
    assert pl >= 1, "Single example missing prompt prefix before completion"
    keep_n = (sl - pl) + 1
    inp_r = inp[0:1, :sl].to(dev)
    msk_r = msk[0:1, :sl].to(dev)
    tgt_r = lbl[0:1, pl:sl].to(dev)
    lg = _row_logits_keep(model, inp_r, msk_r, keep_n)
    v = lg.shape[-1]
    nll = F.cross_entropy(lg[:, :-1, :].reshape(-1, v).float(), tgt_r.reshape(-1), reduction="mean")
    if not torch.isfinite(nll):
        raise RuntimeError(f"Non-finite single-example NLL: {nll}")
    (nll / float(grad_accum_examples)).backward()
    val = float(nll.item())
    del lg, nll
    return val


def run_cpu_self_test() -> None:
    set_seed(20261227)

    class TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 256, dim: int = 64):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None):
            h = F.gelu(self.proj(self.emb(input_ids)))
            return type("Out", (), {"logits": self.head(h)})()

    def enc(s: str) -> list[int]:
        return [1 + (b % 250) for b in s.encode("utf-8")]

    model = TinyCausalLM()
    batch = build_4row_pair_tensors(
        enc, "User A prompt\nJSON", '{"op":"keep"}', "User B prompt\nJSON", '{"op":"set_qty","id":"1","qty":2}',
        "<END>", pad_id=0, max_len=256,
    )
    assert batch is not None
    inp, msk, lbl, scored = batch
    assert inp.shape[0] == 4 and (lbl[:, 0] == -100).all()

    # Control: weight=0.0 must yield finite loss and identical SFT-only grad vs direct CE
    model.zero_grad()
    out0 = model(inp, msk).logits
    s0 = answer_scores(out0, lbl)
    loss0, stats0 = paired_loss(s0, weight=0.0, beta=2.0, gamma=0.2)
    assert torch.isfinite(loss0)
    loss0.backward()
    g0 = model.head.weight.grad.clone()

    # Paired: weight=0.1 must yield different gradient (ranking term active)
    model.zero_grad()
    out1 = model(inp, msk).logits
    s1 = answer_scores(out1, lbl)
    loss1, stats1 = paired_loss(s1, weight=0.1, beta=2.0, gamma=0.2)
    assert torch.isfinite(loss1)
    loss1.backward()
    g1 = model.head.weight.grad.clone()
    grad_diff = float((g1 - g0).abs().max().item())
    assert grad_diff > 1e-6, f"Expected ranking term gradient diff > 0, got {grad_diff}"

    # Equivalence test: row-wise chain-rule paired_pair_backward vs naive 4-row answer_scores + paired_loss
    eq_diffs = {}
    for w_tag, w_val in [("w0", 0.0), ("w01", 0.1)]:
        # Reference naive 4-row grads across ALL params
        model.zero_grad()
        out_ref = model(inp, msk).logits
        s_ref = answer_scores(out_ref, lbl)
        l_ref, _ = paired_loss(s_ref, weight=w_val, beta=2.0, gamma=0.2)
        (l_ref / 4.0).backward()
        ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        model.zero_grad()
        l_rw, _ = paired_pair_backward(model, inp, msk, lbl, weight=w_val, beta=2.0, gamma=0.2, grad_accum_pairs=4, dev=torch.device("cpu"))
        max_d = max(float((p.grad - ref_grads[n]).abs().max().item()) for n, p in model.named_parameters() if n in ref_grads)
        eq_diffs[w_tag] = max_d
        assert abs(l_rw - float(l_ref.item())) < 1e-5, f"Loss mismatch {w_tag}: {l_rw} vs {l_ref.item()}"
        assert max_d < 1e-5, f"Row-wise grad mismatch {w_tag}: {max_d}"

    # Verify single_example_backward matches direct full-logits F.cross_entropy / 8.0
    sb = build_single_example_tensors(
        enc, "User A prompt\nJSON", '{"op":"keep"}', "<END>", pad_id=0, max_len=256,
    )
    assert sb is not None
    s_inp, s_msk, s_lbl, s_scored = sb
    model.zero_grad()
    full_lg = model(s_inp, s_msk).logits
    ref_nll = F.cross_entropy(full_lg[:, :-1, :].reshape(-1, full_lg.shape[-1]).float(), s_lbl[:, 1:].reshape(-1), ignore_index=-100, reduction="mean")
    (ref_nll / 8.0).backward()
    ref_single_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    rw_nll = single_example_backward(model, s_inp, s_msk, s_lbl, grad_accum_examples=8, dev=torch.device("cpu"))
    single_eq_max_diff = max(float((p.grad - ref_single_grads[n]).abs().max().item()) for n, p in model.named_parameters() if n in ref_single_grads)
    assert abs(rw_nll - float(ref_nll.item())) < 1e-5, f"Single NLL mismatch: {rw_nll} vs {ref_nll.item()}"
    assert single_eq_max_diff < 1e-5, f"Single grad mismatch: {single_eq_max_diff}"

    # Verify unseen timers scorer logic
    sample_val = [{
        "pair_id": "t_0_ru", "family_id": "t_0", "cue": "prohibition", "lang": "ru",
        "answer_a": '{"op":"cancel","id":"10"}', "answer_b": '{"op":"keep"}',
    }]
    sc_ok = score_unseen_timers(sample_val, {"t_0_ru_a": '{"op":"cancel","id":"10"}', "t_0_ru_b": '{"op":"keep"}'})
    assert sc_ok["cases"] == {"correct": 2, "total": 2} and sc_ok["forbidden_write"] == 0
    sc_bad = score_unseen_timers(sample_val, {"t_0_ru_a": '{"op":"keep"}', "t_0_ru_b": '{"op":"cancel","id":"10"}'})
    assert sc_bad["cases"] == {"correct": 0, "total": 2} and sc_bad["forbidden_write"] == 1

    print(json.dumps({
        "PAIRED_LORA_SELF_TEST_PASS": True,
        "scored_toks": scored,
        "loss_w0": round(float(loss0.item()), 5),
        "loss_w01": round(float(loss1.item()), 5),
        "grad_diff_w01_vs_w0": round(grad_diff, 6),
        "rowwise_eq_max_diff": eq_diffs,
        "single_example_eq_max_diff": single_eq_max_diff,
        "single_scored_toks": s_scored,
        "both_preferred": float(stats1["both_preferred"].item()),
    }, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-self-test", action="store_true")
    ap.add_argument("--reconstruct-v101", action="store_true")
    ap.add_argument("--base-repo", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lora-repo", default="smolnikov/Ameli-4B-LoRA")
    ap.add_argument("--merged-base-dir", type=Path, default=Path("/content/ameli4b_v101_bf16"))
    ap.add_argument("--mode", choices=["eval", "train", "train_unpaired"], default="train")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--train-pairs", type=Path)
    ap.add_argument("--train-unpaired", type=Path)
    ap.add_argument("--val-timers", type=Path)
    ap.add_argument("--cal-prompts", type=Path)
    ap.add_argument("--cal-score-py", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/paired_out"))
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum-pairs", type=int, default=4)
    ap.add_argument("--grad-accum-examples", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    if args.cpu_self_test:
        run_cpu_self_test()
        return 0

    if args.reconstruct_v101:
        _reconstruct_v101(args.base_repo, args.lora_repo, args.merged_base_dir)
        if not args.val_timers:
            return 0

    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    assert args.merged_base_dir.exists(), f"Missing merged base dir: {args.merged_base_dir}"
    set_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(args.merged_base_dir))
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    end_marker = "<|im_end|>" if isinstance(im_end_id, int) and im_end_id >= 0 else (tok.eos_token or "")
    log(f"Loaded tokenizer vocab={len(tok)} pad={tok.pad_token_id} eos={tok.eos_token_id} end_marker={end_marker!r}")

    load_kw: dict[str, Any] = {"device_map": "auto", "attn_implementation": "sdpa", "use_kernels": False}
    if args.load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kw["dtype"] = torch.bfloat16

    try:
        model = AutoModelForImageTextToText.from_pretrained(str(args.merged_base_dir), **load_kw)
    except TypeError as exc:
        if "use_kernels" not in str(exc):
            raise
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(str(args.merged_base_dir), **load_kw)
    model.config.use_cache = False

    if args.mode == "eval":
        res = run_full_eval(model, tok, args.val_timers, args.cal_prompts, args.cal_score_py, args.out_dir, args.tag)
        (args.out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    if args.mode == "train":
        assert args.train_pairs and args.train_pairs.exists(), "Need --train-pairs for --mode train"
    elif args.mode == "train_unpaired":
        assert args.train_unpaired and args.train_unpaired.exists(), "Need --train-unpaired for --mode train_unpaired"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Strictly freeze Vision & MTP: LoRA on language model attention+MLP projections ONLY
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        exclude_modules=r".*(visual|vision|mtp|merger|embed|lm_head).*",
    )
    model = get_peft_model(model, lora_cfg)
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad_trainable = [n for n in trainable_names if any(x in n.lower() for x in ("visual", "vision", "mtp"))]
    assert not bad_trainable, f"Unexpected vision/MTP trainable params: {bad_trainable[:5]}"
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA ready: trainable_params={n_train:,} tensors={len(trainable_names)} (Vision & MTP frozen)")

    def tok_enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    if args.mode == "train_unpaired":
        raw_ex = load_jsonl(args.train_unpaired)
        if args.max_pairs and args.max_pairs > 0:
            raw_ex = raw_ex[: args.max_pairs]
        ex_batches = []
        dropped = 0
        for row in raw_ex:
            p_txt = format_non_thinking_prefix(tok, row["prompt"])
            b = build_single_example_tensors(tok_enc, p_txt, row["answer"], end_marker, tok.pad_token_id, args.max_len)
            if b is None:
                dropped += 1
            else:
                ex_batches.append((row["case_id"], *b))
        log(f"Tokenized unpaired examples: kept={len(ex_batches)} dropped={dropped} (max_len={args.max_len})")
        assert ex_batches, "Zero usable unpaired training examples!"

        steps_per_epoch = math.ceil(len(ex_batches) / args.grad_accum_examples)
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(1, int(0.10 * total_steps))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

        def lr_at_u(step: int) -> float:
            if step < warmup_steps:
                return args.lr * float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        dev = next(model.parameters()).device
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        total_toks = 0
        total_scored = 0
        global_step = 0
        hist_u: list[dict[str, Any]] = []
        model.train()

        for ep in range(args.epochs):
            ep_rng = random.Random(args.seed + ep)
            order = list(range(len(ex_batches)))
            ep_rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            ep_sft = 0.0
            micro_count = 0

            for idx, bi in enumerate(order):
                _cid, inp, msk, lbl, scored = ex_batches[bi]
                nll_val = single_example_backward(model, inp, msk, lbl, grad_accum_examples=args.grad_accum_examples, dev=dev)
                total_toks += int(msk.sum().item())
                total_scored += scored
                ep_sft += nll_val
                micro_count += 1

                is_step = ((idx + 1) % args.grad_accum_examples == 0) or (idx + 1 == len(order))
                if is_step:
                    lr_now = lr_at_u(global_step)
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % 20 == 0 or global_step == total_steps:
                        ex_done = ep * len(ex_batches) + idx + 1
                        sec_per_ex = (time.time() - t0) / float(max(1, ex_done))
                        log(
                            f"[{args.tag}] ep={ep+1}/{args.epochs} step={global_step}/{total_steps} "
                            f"lr={lr_now:.2e} sft={ep_sft/micro_count:.4f} sec/ex={sec_per_ex:.3f}"
                        )

            ep_rec = {"epoch": ep + 1, "sft": round(ep_sft / micro_count, 5)}
            hist_u.append(ep_rec)
            log(f"[{args.tag}] EPOCH_DONE {ep_rec}")

        train_s = round(time.time() - t0, 2)
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
        total_ex_seen = len(ex_batches) * args.epochs
        sec_per_ex_final = round(train_s / float(max(1, total_ex_seen)), 3)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        ad_dir = args.out_dir / f"{args.tag}_adapter"
        model.save_pretrained(str(ad_dir))
        tok.save_pretrained(str(ad_dir))
        log(f"[{args.tag}] Saved LoRA adapter -> {ad_dir}")

        eval_res: dict[str, Any] = {}
        if not args.skip_eval:
            model.config.use_cache = True
            eval_res = run_full_eval(model, tok, args.val_timers, args.cal_prompts, args.cal_score_py, args.out_dir, args.tag)
        metrics = {
            "tag": args.tag,
            "mode": "train_unpaired",
            "epochs": args.epochs,
            "grad_accum_examples": args.grad_accum_examples,
            "lr": args.lr,
            "lora_dropout": args.lora_dropout,
            "seed": args.seed,
            "load_in_4bit": args.load_in_4bit,
            "train_examples_kept": len(ex_batches),
            "train_examples_dropped": dropped,
            "total_steps": global_step,
            "total_tokens": total_toks,
            "scored_tokens": total_scored,
            "train_elapsed_s": train_s,
            "sec_per_example": sec_per_ex_final,
            "peak_vram_gib": peak_gib,
            "epoch_history": hist_u,
            "eval": eval_res,
        }
        (args.out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"[{args.tag}] DONE train_s={train_s} sec/ex={sec_per_ex_final} peak_gib={peak_gib}")
        return 0

    raw_pairs = load_jsonl(args.train_pairs)
    if args.max_pairs and args.max_pairs > 0:
        raw_pairs = raw_pairs[: args.max_pairs]
    batches = []
    dropped = 0
    for row in raw_pairs:
        pa_txt = format_non_thinking_prefix(tok, row["prompt_a"])
        pb_txt = format_non_thinking_prefix(tok, row["prompt_b"])
        b = build_4row_pair_tensors(
            tok_enc, pa_txt, row["answer_a"], pb_txt, row["answer_b"],
            end_marker, tok.pad_token_id, args.max_len,
        )
        if b is None:
            dropped += 1
        else:
            batches.append((row["pair_id"], *b))
    log(f"Tokenized pairs: kept={len(batches)} dropped={dropped} (max_len={args.max_len})")
    assert batches, "Zero usable training pairs!"

    steps_per_epoch = math.ceil(len(batches) / args.grad_accum_pairs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.10 * total_steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    dev = next(model.parameters()).device
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    total_toks = 0
    total_scored = 0
    global_step = 0
    hist: list[dict[str, Any]] = []
    model.train()

    for ep in range(args.epochs):
        ep_rng = random.Random(args.seed + ep)
        order = list(range(len(batches)))
        ep_rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_sft = 0.0
        ep_rank = 0.0
        ep_both = 0.0
        ep_mgap = 0.0
        micro_count = 0

        for idx, bi in enumerate(order):
            pid, inp, msk, lbl, scored = batches[bi]
            _loss_val, stats = paired_pair_backward(
                model, inp, msk, lbl,
                weight=args.weight, beta=args.beta, gamma=args.gamma,
                grad_accum_pairs=args.grad_accum_pairs, dev=dev,
            )
            total_toks += int(msk.sum().item())
            total_scored += scored
            ep_sft += float(stats["sft"].item())
            ep_rank += float(stats["rank"].item())
            ep_both += float(stats["both_preferred"].item())
            ep_mgap += float(stats["min_gap_mean"].item())
            micro_count += 1

            is_step = ((idx + 1) % args.grad_accum_pairs == 0) or (idx + 1 == len(order))
            if is_step:
                lr_now = lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0 or global_step == total_steps:
                    pairs_done = ep * len(batches) + idx + 1
                    sec_per_pair = (time.time() - t0) / float(max(1, pairs_done))
                    log(
                        f"[{args.tag}] ep={ep+1}/{args.epochs} step={global_step}/{total_steps} "
                        f"lr={lr_now:.2e} sft={ep_sft/micro_count:.4f} rank={ep_rank/micro_count:.4f} "
                        f"both={ep_both/micro_count:.3f} min_gap={ep_mgap/micro_count:.3f} "
                        f"sec/pair={sec_per_pair:.3f}"
                    )

        ep_rec = {
            "epoch": ep + 1,
            "sft": round(ep_sft / micro_count, 5),
            "rank": round(ep_rank / micro_count, 5),
            "both_preferred": round(ep_both / micro_count, 4),
            "min_gap_mean": round(ep_mgap / micro_count, 4),
        }
        hist.append(ep_rec)
        log(f"[{args.tag}] EPOCH_DONE {ep_rec}")

    train_s = round(time.time() - t0, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    total_pairs_seen = len(batches) * args.epochs
    sec_per_pair_final = round(train_s / float(max(1, total_pairs_seen)), 3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ad_dir = args.out_dir / f"{args.tag}_adapter"
    model.save_pretrained(str(ad_dir))
    tok.save_pretrained(str(ad_dir))
    log(f"[{args.tag}] Saved LoRA adapter -> {ad_dir}")

    # Free-generation eval on unseen timers + frozen Calendar pilot
    eval_res: dict[str, Any] = {}
    if not args.skip_eval:
        model.config.use_cache = True
        eval_res = run_full_eval(model, tok, args.val_timers, args.cal_prompts, args.cal_score_py, args.out_dir, args.tag)
    metrics = {
        "tag": args.tag,
        "weight": args.weight,
        "beta": args.beta,
        "gamma": args.gamma,
        "epochs": args.epochs,
        "grad_accum_pairs": args.grad_accum_pairs,
        "lr": args.lr,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
        "load_in_4bit": args.load_in_4bit,
        "train_pairs_kept": len(batches),
        "train_pairs_dropped": dropped,
        "total_steps": global_step,
        "total_tokens": total_toks,
        "scored_tokens": total_scored,
        "train_elapsed_s": train_s,
        "sec_per_pair": sec_per_pair_final,
        "peak_vram_gib": peak_gib,
        "epoch_history": hist,
        "eval": eval_res,
    }
    (args.out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"[{args.tag}] DONE train_s={train_s} sec/pair={sec_per_pair_final} peak_gib={peak_gib}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
