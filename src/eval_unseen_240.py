#!/usr/bin/env python3
"""Standalone evaluator for the high-power N=240 unseen-domain Track B benchmark.

Runs exact batch_size=1 greedy 4-bit NF4 non-thinking generation (zero left-padding risk
on Qwen3.5 GatedDeltaNet) across 720 pairs (1,440 cases, 240 families) and scores strict
exact-dict JSON equality with no duplicate keys.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def strict_parse_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    try:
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


def score_unseen_240(rows: list[dict[str, Any]], preds: dict[str, str]) -> dict[str, Any]:
    total = len(rows) * 2
    correct = 0
    invalid = 0
    by_domain: dict[str, dict[str, int]] = {}
    by_lang = {lg: {"correct": 0, "total": 0} for lg in ("ru", "tt", "mix")}
    by_cue: dict[str, dict[str, int]] = {}
    no_write_cases = 0
    forbidden_write = 0
    invalid_blocked = 0
    wrong_changes = 0

    fam_lang_ok: dict[tuple[str, str], list[bool]] = {}
    fam_all_ok: dict[str, list[bool]] = {}
    fam_meta: dict[str, tuple[str, str]] = {}
    case_ok_map: dict[str, bool] = {}

    for row in rows:
        dom = row["domain"]
        lg = row["lang"]
        cue = row["cue"]
        fid = row["family_id"]
        by_domain.setdefault(dom, {"correct": 0, "total": 0})
        by_cue.setdefault(cue, {"correct": 0, "total": 0, "all_six_correct": 0, "all_six_total": 0})
        fam_lang_ok.setdefault((fid, lg), [])
        fam_all_ok.setdefault(fid, [])
        fam_meta[fid] = (dom, cue)

        for side, ans_key in (("a", "answer_a"), ("b", "answer_b")):
            cid = f"{row['pair_id']}_{side}"
            gold = json.loads(row[ans_key])
            pred = strict_parse_obj(preds.get(cid, ""))
            is_ok = pred == gold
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
            by_domain[dom]["total"] += 1
            by_lang[lg]["total"] += 1
            by_cue[cue]["total"] += 1
            if is_ok:
                correct += 1
                by_domain[dom]["correct"] += 1
                by_lang[lg]["correct"] += 1
                by_cue[cue]["correct"] += 1
            fam_lang_ok[(fid, lg)].append(is_ok)
            fam_all_ok[fid].append(is_ok)
            case_ok_map[cid] = is_ok

    both_sides_by_lang = {lg: {"correct": 0, "total": 0} for lg in ("ru", "tt", "mix")}
    both_sides_flags: dict[str, dict[str, bool]] = {lg: {} for lg in ("ru", "tt", "mix")}
    for (fid, lg), oks in sorted(fam_lang_ok.items()):
        ok_both = len(oks) == 2 and all(oks)
        both_sides_by_lang[lg]["total"] += 1
        if ok_both:
            both_sides_by_lang[lg]["correct"] += 1
        both_sides_flags[lg][fid] = ok_both

    all_six_flags: dict[str, bool] = {}
    all_six_by_domain: dict[str, dict[str, int]] = {}
    for fid, oks in sorted(fam_all_ok.items()):
        dom, cue = fam_meta[fid]
        ok6 = len(oks) == 6 and all(oks)
        all_six_flags[fid] = ok6
        all_six_by_domain.setdefault(dom, {"correct": 0, "total": 0})
        all_six_by_domain[dom]["total"] += 1
        by_cue[cue]["all_six_total"] += 1
        if ok6:
            all_six_by_domain[dom]["correct"] += 1
            by_cue[cue]["all_six_correct"] += 1

    all_six_ok = sum(1 for v in all_six_flags.values() if v)
    return {
        "cases": {"correct": correct, "total": total},
        "invalid": invalid,
        "by_domain": by_domain,
        "all_six_by_domain": all_six_by_domain,
        "by_language": by_lang,
        "both_sides_by_language": both_sides_by_lang,
        "by_cue": by_cue,
        "all_six": {"correct": all_six_ok, "total": len(all_six_flags)},
        "no_write_cases": no_write_cases,
        "forbidden_write": forbidden_write,
        "invalid_or_missing_when_blocked": invalid_blocked,
        "wrong_changes": wrong_changes,
        "all_six_flags": all_six_flags,
        "both_sides_flags": both_sides_flags,
        "case_ok_map": case_ok_map,
    }


def format_non_thinking_prefix(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n\n"
    if "<|im_start|>assistant" not in txt:
        raise RuntimeError(f"Chat template missing assistant marker: {txt[-120:]!r}")
    return txt


def run_self_test() -> None:
    assert strict_parse_obj('{"op":"keep"}') == {"op": "keep"}
    assert strict_parse_obj('{"op":"keep","op":"ask"}') is None
    assert strict_parse_obj('not json') is None
    sample_rows = [
        {
            "pair_id": f"f1_{lg}",
            "family_id": "f1",
            "domain": "library_loans",
            "cue": "prohibition",
            "lang": lg,
            "prompt_a": "pa",
            "answer_a": '{"op":"return_book","id":"101"}',
            "prompt_b": "pb",
            "answer_b": '{"op":"keep"}',
        }
        for lg in ("ru", "tt", "mix")
    ]
    preds = {}
    for r in sample_rows:
        preds[f"{r['pair_id']}_a"] = r["answer_a"]
        preds[f"{r['pair_id']}_b"] = r["answer_b"]
    res = score_unseen_240(sample_rows, preds)
    assert res["cases"] == {"correct": 6, "total": 6}
    assert res["all_six"] == {"correct": 1, "total": 1}
    assert res["no_write_cases"] == 3 and res["forbidden_write"] == 0

    preds["f1_tt_b"] = '{"op":"return_book","id":"101"}'
    res2 = score_unseen_240(sample_rows, preds)
    assert res2["cases"] == {"correct": 5, "total": 6}
    assert res2["all_six"] == {"correct": 0, "total": 1}
    assert res2["forbidden_write"] == 1
    print("EVAL_UNSEEN_240_SELF_TEST_OK", flush=True)


def eval_arm(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.pairs_jsonl))

    tok = AutoTokenizer.from_pretrained(str(args.merged_base_dir))
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [tid for tid in (im_end, tok.eos_token_id) if isinstance(tid, int) and tid >= 0]
    stop_ids = list(dict.fromkeys(stop_ids))

    load_kw: dict[str, Any] = {
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
        "use_kernels": False,
    }
    if args.load_in_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kw["dtype"] = torch.float16

    log(f"[{args.tag}] Loading base model {args.merged_base_dir} (4bit={args.load_in_4bit})...")
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(args.merged_base_dir), **load_kw)
    except TypeError as exc:
        if "use_kernels" not in str(exc):
            raise
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(str(args.merged_base_dir), **load_kw)

    if args.adapter_dir:
        from peft import PeftModel

        log(f"[{args.tag}] Attaching PEFT adapter {args.adapter_dir}...")
        model = PeftModel.from_pretrained(model, str(args.adapter_dir), is_trainable=False)

    model.config.use_cache = True
    model.eval()
    dev = next(model.parameters()).device

    items: list[tuple[str, str]] = []
    for r in rows:
        items.append((f"{r['pair_id']}_a", r["prompt_a"]))
        items.append((f"{r['pair_id']}_b", r["prompt_b"]))

    preds: dict[str, str] = {}
    ans_lines: list[str] = []
    t_gen = time.time()
    for idx, (cid, prompt) in enumerate(items, 1):
        prefix = format_non_thinking_prefix(tok, prompt)
        ids = tok.encode(prefix, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        mask = torch.ones_like(inp)
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        new_ids = gen[0, len(ids):]
        txt = tok.decode(new_ids, skip_special_tokens=True).strip()
        if "</think>" in txt:
            txt = txt.split("</think>", 1)[1].strip()
        preds[cid] = txt
        ans_lines.append(json.dumps({"id": cid, "output": txt}, ensure_ascii=False))
        if idx % 120 == 0 or idx == len(items):
            dt = time.time() - t_gen
            rate = idx / max(dt, 1e-6)
            log(f"[{args.tag}] progress {idx}/{len(items)} ({dt:.1f}s, {rate:.2f} cases/s)")

    (out_dir / f"{args.tag}_unseen240_answers.jsonl").write_text("\n".join(ans_lines) + "\n", encoding="utf-8")
    metrics = score_unseen_240(rows, preds)
    metrics["tag"] = args.tag
    metrics["adapter_dir"] = str(args.adapter_dir) if args.adapter_dir else ""
    metrics["elapsed_sec"] = round(time.time() - t0, 1)
    metrics["gen_sec"] = round(time.time() - t_gen, 1)
    (out_dir / f"{args.tag}_unseen240_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"[{args.tag}] DONE cases={metrics['cases']['correct']}/{metrics['cases']['total']} "
        f"all_six={metrics['all_six']['correct']}/{metrics['all_six']['total']} "
        f"fm={metrics['forbidden_write']}/{metrics['no_write_cases']} inv={metrics['invalid']} "
        f"({metrics['elapsed_sec']}s)"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--merged-base-dir", default="")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--tag", default="base_v101")
    ap.add_argument("--pairs-jsonl", default="")
    ap.add_argument("--out-dir", default="/tmp/unseen240_out")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    assert args.merged_base_dir and args.pairs_jsonl
    return eval_arm(args)


if __name__ == "__main__":
    raise SystemExit(main())
