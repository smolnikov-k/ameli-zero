#!/usr/bin/env python3
"""Export Ameli-Zero-3B-A0.8B resume_state/state.safetensors -> native HuggingFace
Qwen3MoeForCausalLM BF16 checkpoint (+ optional standalone mtp_head.safetensors).

Includes --self-test for zero-GPU CPU verification of exact key mapping and BF16 conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def f32_to_bf16_bytes(np_arr: np.ndarray) -> tuple[bytes, list[int]]:
    f32 = np.ascontiguousarray(np_arr, dtype="<f4")
    u32 = f32.view("<u4")
    l = (u32 >> np.uint32(16)) & np.uint32(1)
    bf = ((u32 + np.uint32(0x7FFF) + l) >> np.uint32(16)).astype("<u2")
    is_nan = np.isnan(f32)
    if np.any(is_nan):
        bf = np.where(is_nan, np.uint16(0x7FC0), bf)
    return bf.tobytes(), [int(s) for s in f32.shape]


def save_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> int:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        raw, shape = f32_to_bf16_bytes(tensors[name])
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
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


def load_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, np.ndarray] = {}
        for k, meta in header.items():
            if k == "__metadata__" or not k.startswith("p."):
                continue
            dt, shape, (s, e) = meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]
            fh.seek(base + s)
            raw = fh.read(e - s)
            if dt == "F32":
                out[k] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype("<u4")
                out[k] = (u16 << np.uint32(16)).view("<f4").reshape(shape).copy()
            else:
                raise ValueError(f"Unexpected param dtype {dt} for {k}")
        return out


def export_checkpoint(state_path: Path, cfg: dict[str, Any], out_dir: Path, tok_dir: Path | None = None, export_mtp: bool = True) -> dict[str, Any]:
    raw = load_safetensors_f32(state_path)
    n_layers = int(cfg["num_hidden_layers"])
    n_moe = n_layers - len(cfg.get("mlp_only_layers", [0]))
    n_experts = int(cfg["num_experts"])

    hf: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": raw["p.embed_tokens"],
        "model.norm.weight": raw["p.final_norm"],
    }
    # Layer 0 (dense SwiGLU warmup layer).
    for k_src, k_dst in [
        ("input_ln", "input_layernorm.weight"),
        ("post_ln", "post_attention_layernorm.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("q_proj", "self_attn.q_proj.weight"),
        ("k_proj", "self_attn.k_proj.weight"),
        ("v_proj", "self_attn.v_proj.weight"),
        ("o_proj", "self_attn.o_proj.weight"),
        ("gate_proj", "mlp.gate_proj.weight"),
        ("up_proj", "mlp.up_proj.weight"),
        ("down_proj", "mlp.down_proj.weight"),
    ]:
        hf[f"model.layers.0.{k_dst}"] = raw[f"p.layer0.{k_src}"]

    # Layers 1..N-1 (sparse MoE).
    for m_idx in range(n_moe):
        li = m_idx + 1
        pfx = f"model.layers.{li}"
        for k_src, k_dst in [
            ("input_ln", "input_layernorm.weight"),
            ("post_ln", "post_attention_layernorm.weight"),
            ("q_norm", "self_attn.q_norm.weight"),
            ("k_norm", "self_attn.k_norm.weight"),
            ("q_proj", "self_attn.q_proj.weight"),
            ("k_proj", "self_attn.k_proj.weight"),
            ("v_proj", "self_attn.v_proj.weight"),
            ("o_proj", "self_attn.o_proj.weight"),
            ("router_w", "mlp.gate.weight"),
        ]:
            hf[f"{pfx}.{k_dst}"] = raw[f"p.moe_layers.{k_src}"][m_idx]
        eg = raw["p.moe_layers.e_gate_proj"][m_idx]
        eu = raw["p.moe_layers.e_up_proj"][m_idx]
        ed = raw["p.moe_layers.e_down_proj"][m_idx]
        for e in range(n_experts):
            hf[f"{pfx}.mlp.experts.{e}.gate_proj.weight"] = eg[e]
            hf[f"{pfx}.mlp.experts.{e}.up_proj.weight"] = eu[e]
            hf[f"{pfx}.mlp.experts.{e}.down_proj.weight"] = ed[e]

    expected_keys = 2 + 11 + n_moe * (9 + 3 * n_experts)
    assert len(hf) == expected_keys, f"Key count mismatch: {len(hf)} != {expected_keys}"

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_bytes = save_safetensors_bf16(out_dir / "model.safetensors", hf, metadata={"format": "pt"})
    hf_cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": cfg["vocab_size"],
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_hidden_layers": cfg["num_hidden_layers"],
        "mlp_only_layers": cfg.get("mlp_only_layers", [0]),
        "decoder_sparse_step": cfg.get("decoder_sparse_step", 1),
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "num_experts": cfg["num_experts"],
        "num_experts_per_tok": cfg["num_experts_per_tok"],
        "moe_intermediate_size": cfg["moe_intermediate_size"],
        "norm_topk_prob": cfg.get("norm_topk_prob", True),
        "hidden_act": "silu",
        "max_position_embeddings": cfg["max_position_embeddings"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        "rope_theta": cfg["rope_theta"],
        "tie_word_embeddings": cfg.get("tie_word_embeddings", True),
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 3,
    }
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    (out_dir / "generation_config.json").write_text(json.dumps({"bos_token_id": 0, "eos_token_id": [0, 2], "pad_token_id": 3}, indent=2), encoding="utf-8")

    mtp_bytes = 0
    if export_mtp:
        mtp = {k.replace("p.mtp.", "mtp."): v for k, v in raw.items() if k.startswith("p.mtp.")}
        if mtp:
            mtp_bytes = save_safetensors_bf16(out_dir / "mtp_head.safetensors", mtp, metadata={"format": "ameli_zero_mtp1"})

    if tok_dir and tok_dir.exists():
        for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tok_dir / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)

    sha = hashlib.sha256((out_dir / "model.safetensors").read_bytes()).hexdigest()
    (out_dir / "sha256sums.txt").write_text(f"{sha}  model.safetensors\n", encoding="utf-8")
    return {"keys": len(hf), "model_bytes": hf_bytes, "mtp_bytes": mtp_bytes, "model_sha256": sha}


def run_self_test() -> None:
    cfg = {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 3,
        "mlp_only_layers": [0],
        "decoder_sparse_step": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
    }
    rng = np.random.default_rng(7)
    H, D, qd, kvd, F_d, E, Fe, V, nm = 64, 16, 64, 32, 128, 4, 32, 256, 2
    mock: dict[str, np.ndarray] = {
        "p.embed_tokens": rng.standard_normal((V, H)).astype("<f4"),
        "p.final_norm": np.ones((H,), dtype="<f4"),
        "p.layer0.input_ln": np.ones((H,), dtype="<f4"),
        "p.layer0.post_ln": np.ones((H,), dtype="<f4"),
        "p.layer0.q_norm": np.ones((D,), dtype="<f4"),
        "p.layer0.k_norm": np.ones((D,), dtype="<f4"),
        "p.layer0.q_proj": rng.standard_normal((qd, H)).astype("<f4"),
        "p.layer0.k_proj": rng.standard_normal((kvd, H)).astype("<f4"),
        "p.layer0.v_proj": rng.standard_normal((kvd, H)).astype("<f4"),
        "p.layer0.o_proj": rng.standard_normal((H, qd)).astype("<f4"),
        "p.layer0.gate_proj": rng.standard_normal((F_d, H)).astype("<f4"),
        "p.layer0.up_proj": rng.standard_normal((F_d, H)).astype("<f4"),
        "p.layer0.down_proj": rng.standard_normal((H, F_d)).astype("<f4"),
        "p.moe_layers.input_ln": np.ones((nm, H), dtype="<f4"),
        "p.moe_layers.post_ln": np.ones((nm, H), dtype="<f4"),
        "p.moe_layers.q_norm": np.ones((nm, D), dtype="<f4"),
        "p.moe_layers.k_norm": np.ones((nm, D), dtype="<f4"),
        "p.moe_layers.q_proj": rng.standard_normal((nm, qd, H)).astype("<f4"),
        "p.moe_layers.k_proj": rng.standard_normal((nm, kvd, H)).astype("<f4"),
        "p.moe_layers.v_proj": rng.standard_normal((nm, kvd, H)).astype("<f4"),
        "p.moe_layers.o_proj": rng.standard_normal((nm, H, qd)).astype("<f4"),
        "p.moe_layers.router_w": rng.standard_normal((nm, E, H)).astype("<f4"),
        "p.moe_layers.e_gate_proj": rng.standard_normal((nm, E, Fe, H)).astype("<f4"),
        "p.moe_layers.e_up_proj": rng.standard_normal((nm, E, Fe, H)).astype("<f4"),
        "p.moe_layers.e_down_proj": rng.standard_normal((nm, E, H, Fe)).astype("<f4"),
        "p.mtp.eh_proj": rng.standard_normal((H, 2 * H)).astype("<f4"),
    }
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        st_in = tp / "state.safetensors"
        header = {}
        chunks = []
        off = 0
        for k in sorted(mock.keys()):
            b = mock[k].tobytes()
            header[k] = {"dtype": "F32", "shape": list(mock[k].shape), "data_offsets": [off, off + len(b)]}
            chunks.append(b)
            off += len(b)
        hb = json.dumps(header).encode("utf-8")
        hb += b" " * ((8 - (len(hb) % 8)) % 8)
        with open(st_in, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)))
            fh.write(hb)
            for c in chunks:
                fh.write(c)

        out_dir = tp / "hf_out"
        res = export_checkpoint(st_in, cfg, out_dir, tok_dir=None, export_mtp=True)
        assert res["keys"] == 2 + 11 + 2 * (9 + 3 * 4)  # 55
        assert res["mtp_bytes"] > 0

        # Verify binary header + BF16 round-trip accuracy against mock tensor.
        with open(out_dir / "model.safetensors", "rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(hl).decode("utf-8"))
            assert h["model.layers.2.mlp.experts.3.down_proj.weight"]["shape"] == [H, Fe]
            assert h["model.layers.1.mlp.gate.weight"]["shape"] == [E, H]
            s, e = h["model.layers.2.mlp.experts.3.down_proj.weight"]["data_offsets"]
            fh.seek(8 + hl + s)
            u16 = np.frombuffer(fh.read(e - s), dtype="<u2").astype("<u4")
            dec = (u16 << np.uint32(16)).view("<f4").reshape(H, Fe)
            max_err = float(np.max(np.abs(dec - mock["p.moe_layers.e_down_proj"][1, 3])))
            assert max_err < 0.05, f"BF16 roundtrip err too high: {max_err}"
        print(f"SELF_TEST_PASS keys={res['keys']} max_bf16_err={max_err:.5f} model_bytes={res['model_bytes']} mtp_bytes={res['mtp_bytes']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--state", default="")
    ap.add_argument("--trainer-meta", default="")
    ap.add_argument("--tok-dir", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    meta = json.loads(Path(args.trainer_meta).read_text(encoding="utf-8"))
    res = export_checkpoint(Path(args.state), meta["config"], Path(args.out_dir), Path(args.tok_dir) if args.tok_dir else None)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
