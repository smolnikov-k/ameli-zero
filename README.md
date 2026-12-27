# Ameli-Zero

**Ameli-Zero** is Smolnikov Research's open-weight, scientifically documented pretraining program for sovereign multilingual foundation models (`RU + TT + EN + Code + Math`) trained **100% from scratch** on heterogeneous commodity compute: free **Kaggle TPU `v5e-8`** (`v5litepod-8`, `1,576 TFLOPS bf16`, `128 GB HBM`, `20 h/week`) plus **Colab GPUs** (`L4` / `A100` / `H100`).

Every stage is reproducible, leak-free, logged with raw JSON receipts, and designed directly to support peer-reviewed manuscripts (PSTA and arXiv) alongside Hugging Face and GitHub releases.

## Core Strategy: Why `Ameli-Zero-3B-A0.8B` MoE + `Ameli-Zero-1B v0.1` Dense

Purely scaling dense parameters under a fixed free/low-budget compute envelope causes severe Chinchilla undertraining. Combining a **controlled dense baseline** with a **fine-grained sparse MoE flagship** gives both the strongest deployed model and a clean scientific comparison on identical tokenizer and data:

| Model | Architecture (HF native) | Total Params | Active Params / Token | Est. FLOPs / Token (`6*N_act`) | Q4_K_M Footprint | Role |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Ameli-Zero-1B v0.1`** | `Qwen3ForCausalLM` (dense) | `994.2M` | `994.2M` | `~5.96 GFLOPs` | `~0.62 GB` | Controlled iso-tokenizer, iso-data dense baseline (Stage 0 live on TPU `v5e-8`) |
| **`Ameli-Zero-3B-A0.8B v0.1`** | `Qwen3MoeForCausalLM` (32E top-6) | `~2,974.4M` | `~765.9M` | `~4.60 GFLOPs` | `~1.80 GB` | Flagship sparse MoE: ~3x knowledge capacity at ~23% fewer FLOPs/token vs 1B dense |
| *(Counterfactual)* `3B` Dense | Dense | `~3,000M` | `~3,000M` | `~18.0 GFLOPs` | `~1.80 GB` | Avoided: ~3.9x slower per token, severely undertrained at `10^20 - 4*10^20` FLOPs |

Benchmark reference point: **Nova-1B** (`Rover1218/nova-1b`, `969M` dense, English+code only, `~29B-34B` tokens over `~140 h` free Kaggle TPU `v5e-8`). **Ameli-Zero** extends this frontier to sovereign Cyrillic + Tatar + English + Code + Math with modern 2025/2026 training techniques (`Muon` + `Aux-Loss-Free MoE` + `MTP-1` + `WSD` + cross-accelerator TPU/GPU handoff).

## Six Frontier Methods

1. **Sovereign `49,152` RU+TT+EN+Code+Math Byte-Level BPE** (`uint16`-safe, `128`-aligned, explicit single-digit `\p{N}` splitting, 32 reserved ChatML / `<think>` / `<tool_call>` tokens).
2. **Muon (Moonlight scaling) + AdamW** (`0.2 * sqrt(max(out, in))`, 5-step quintic Newton-Schulz in `bf16`, layer-axis sharded `vmap` on TPU `v5e-8` with zero cross-chip communication during orthogonalization).
3. **DeepSeek-V3 Aux-Loss-Free MoE Load Balancing** (dynamic `e_bias` routing offset with unbiased renormalized softmax gating + `1e-3` router z-loss -> zero inference overhead, 100% native `Qwen3MoeForCausalLM`).
4. **Multi-Token Prediction (`MTP-1`)** (`lambda = 0.2` auxiliary `t+2` head for denser pretraining gradients and native speculative decoding readiness).
5. **WSD (Warmup-Stable-Decay) Schedule** with `4K -> 16K` YaRN context extension cooldown branches.
6. **Cross-Accelerator Safetensors Handoff** (`Kaggle TPU v5e-8` JAX <-> `Colab GPU` PyTorch/JAX) with blockwise `int8` Muon momentum state (`~15.4 GB` total resume checkpoint inside Kaggle's `19.5 GB` `/kaggle/working` cap).

## Roadmap

- **Stage 0 (ACTIVE - Free Kaggle TPU `v5e-8`, `0 CU`):** Download 12 verified ungated HF Parquet shards, train sovereign `49,152` BPE tokenizer + fertility benchmark vs `Qwen3-151K` & `GPT-2-50K`, freeze 5-domain validation suite (`val_ru`, `val_tt`, `val_en`, `val_code`, `val_math`), run `500`-step `Ameli-Zero-1B v0.1` smoke (`131.1M` tokens), measure steady `tok/s` & MFU %, export HF `model.safetensors` + resume state.
- **Stage 1 (Target through `2027-01-02`, `~20h` free TPU + Colab GPU handoff):** Launch `Ameli-Zero-3B-A0.8B v0.1` (`2.97B` total / `0.77B` active) with Aux-Loss-Free routing + `MTP-1` + blockwise `int8` Muon resume state; push first **`8B-12B` tokens** and open initial HF checkpoint.
- **Stage 2 (`30B-65B+` tokens):** Continual WSD pretraining across weekly free Kaggle TPU `v5e-8` slots + Colab GPUs, high-quality annealing cooldown (`4K -> 16K` YaRN), followed by Ameli SFT + verifiable RLVR (`SAPO+GDPO`).
- **Stage 3 (Research Publication - Paper #3):** Controlled scientific report comparing dense `1B` vs sparse `3B-A0.8B`, sovereign tokenizer fertility impact on Russian and low-resource Tatar, Muon + Aux-Loss-Free convergence dynamics, and cross-accelerator TPU/GPU reproducibility.

## Repository Layout

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - exact tensor shapes, param math, and frontier training algorithms.
- [docs/DATA_MIX_AND_TOKENIZER.md](docs/DATA_MIX_AND_TOKENIZER.md) - 12 verified ungated corpora, domain weights, anti-leak policy, and tokenizer design.
- [docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md) - dated experimental log and Paper #3 receipt schema.
- [src/stage0_tokenizer_and_1b_smoke.py](src/stage0_tokenizer_and_1b_smoke.py) - Stage 0 pure-JAX TPU `v5e-8` pipeline.
- [kaggle/stage0/kernel-metadata.json](kaggle/stage0/kernel-metadata.json) - private Kaggle TPU kernel descriptor.

## License & Attribution

Code and weights released under **Apache-2.0**. Strictly zero private, client, or confidential data enters any pretraining shard or checkpoint.
