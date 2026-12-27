# Ameli-Zero Lab Notebook

Permanent chronological research log for Smolnikov Research scientific manuscripts (Paper #3: sovereign multilingual pretraining from scratch on heterogeneous free TPU + Colab GPU compute).

---

## Entry #001 - 2026-12-27 04:20 MSK - Program Launch & Stage 0 (`Ameli-Zero-1B v0.1` + Path to `3B-A0.8B` MoE)

### Motivation & Reference Baseline
- Reference external result: **Nova-1B** (`Rover1218/nova-1b` / `Llama-Nova-1B-Chat`), `969M` dense parameters, custom `32,768` byte-level BPE (single-digit splitting), custom JAX trainer, `~29B-34B` tokens trained over `~140 h` on free Kaggle TPU `v5e-8` (English + code only).
- **Research Gap:** No fully open, end-to-end documented, reproducible `1B-3B` class model pretrained from scratch on free TPU + consumer Colab GPUs specifically targeting **Russian + low-resource Tatar Cyrillic + English + Code + Math** with modern 2025/2026 methods (`Muon`, `Aux-Loss-Free MoE`, `MTP-1`, `WSD`, cross-accelerator resume).

### Scaling Law Decision: Dense `1B` vs Dense `3B` vs Sparse MoE `3B-A0.8B`
- Available free weekly compute verified on Kaggle Lane 3: **`v5litepod-8`** (`8` chips x `16 GB HBM = 128 GB`, **`1,576 TFLOPS bf16` peak**, **`224` vCPU AMD EPYC 7B13**, **`377.84 GiB` RAM**, **`2.47 TB` `/tmp`**), **`19.99 h / 20.00 h`** free this week (reset `2027-01-02T00:00Z`).
- At `35%` estimated MFU, `1,576 TFLOPS * 0.35 = 551.6 TFLOPS` effective sustained throughput:
  - **`Ameli-Zero-1B` (`994.2M` dense):** `~92.5K tok/s` -> `~6.7B tok / 20h` (`~46.6B tok / 140h`).
  - **`Ameli-Zero-3B-A0.8B` (`2,974.4M` total / `766.1M` active MoE):** `~120K tok/s` (ideal lower compute) minus All-to-All overhead (`~85-110K tok/s` net est.) -> `~6.1-7.9B tok / 20h` (`~43-55B tok / 140h`) with **3x total knowledge capacity**!
  - *(Why NOT `3B` dense?)* `~30.6K tok/s` -> only `~2.2B tok / 20h` (`~15.4B tok / 140h`), severely Chinchilla-undertrained (`~5 tok/param`)!
- **Decision:** Run **both** models on the **exact same `49,152` sovereign tokenizer and frozen 5-domain validation suite**:
  - `Ameli-Zero-1B v0.1` (`Stage 0` smoke, `500` steps / `131.1M` tokens) proves pipeline, tokenizer fertility, TPU throughput/MFU, and establishes the iso-data dense baseline.
  - `Ameli-Zero-3B-A0.8B v0.1` (`Stage 1` main run) scales pretraining with DeepSeek-V3 Aux-Loss-Free routing, `MTP-1`, and blockwise `int8` Muon resume state across TPU `v5e-8` + Colab GPUs.

### Live Compute State at Launch (`2026-12-27 04:20 MSK`)
- **Lane 3 (Free Kaggle TPU `v5e-8`, `0 CU`):**
  - Kernel: `smolnikov/ameli-origin-1b-stage-0-tokenizer-and-tpu-smoke` (`is_private=true`, `enable_tpu=true`, `QUEUED`).
  - Note on naming: slug retained from initial Stage 0 push; artifacts, HF repos, and paper tables use the unified **`Ameli-Zero-1B v0.1`** and **`Ameli-Zero-3B-A0.8B v0.1`** naming.
  - Source copy: [src/stage0_tokenizer_and_1b_smoke.py](../src/stage0_tokenizer_and_1b_smoke.py).
  - Audit: `py_compile` PASS, PCRE confidentiality/secret audit CLEAN (`0` hits).
- **Lane 1 (Colab `L4`, `gpu-l4-s-ut-usw4a1-12khuz5mhxxip`, `us-west4`, `858.47 CU` remaining expiring `2026-12-31`):**
  - Broke 18-hour HTML `503` streak at `04:18 MSK`.
  - Currently running `W40 Hard Verifiable RLVR` (`pid=921`, `SAPO+GDPO` on `Ameli-4B v1.0.1-soup`) protected by hardened `colab_hb.py` (`3x` retry per beat).
  - **Policy:** never unassign this live VM after `W40`; chain `Ameli-Zero` GPU work directly onto it (or swap to `H100`/`A100` if allocated).
- **Lane 2 (Free Kaggle `2x T4`, `0 CU`):**
  - `W8` (`Ameli-Trajectory-4B Q8_0` vs `Ameli-Tatar-Omni-E4B Q4_K_M`): `RUNNING`.
  - `W45` (`SpamGuard 29M/118M` ONNX FP32/INT8 + `Ameli-Decision-0.6B v1.1` FP32): `QUEUED`.

### Paper #3 Receipt Schema (`stage0_report.json` -> `cc:33`)
Every completed stage exports a SHA-256 anchored JSON receipt containing:
- `project`, `stage`, `config`, `param_count`, `active_param_count`, `attn_backend`
- `hyperparams` (`global_batch_seqs`, `lr_muon_peak`, `lr_adam_peak`, `warmup_steps`, `wd`, `z_loss_coeff`, `mtp_weight`)
- `perf` (`compile_sec`, `steady_ms_per_step`, `steady_tok_per_sec`, `steady_mfu_pct`, `projected_tokens_per_20h`, `projected_tokens_per_140h`)
- `tokenizer_summary` (exact `chars_per_tok` and `bytes_per_tok` vs `Qwen3-151K` and `GPT-2-50K`)
- `eval_curves` (`loss` and `ppl` per domain at exact step checkpoints)
- `artifacts` (file sizes + `tokenizer_sha256` + `config_sha256`)

### Next Experiments Queued
1. ~~Collect Stage 0 `tokenizer_report.json`, tokenizer artifacts, and frozen `val_*.bin` suite.~~ DONE (see Entry #002).
2. Benchmark actual vs theoretical `MFU %` on TPU `v5e-8` for `Ameli-Zero-3B-A0.8B v0.1` Stage 1 and tune microbatch / remat policy.
3. Build PyTorch/JAX cross-accelerator resume harness for seamless Colab GPU continuation.

---

## Entry #002 - 2026-12-27 06:35 MSK - Sovereign `49,152` Tokenizer Breakthrough & Direct Launch of `Ameli-Zero-3B-A0.8B v0.1` Stage 1

### Tokenizer Fast-Track Results (`0 CU`, Kaggle CPU, `218.7s`, `train_sec=80.79s`)
- Kernel: `smolnikov/ameli-zero-stage-0-tokenizer-val` (`is_private=true`, `COMPLETE`).
- Early bug caught & fixed before wasting a TPU slot: `OpenCoder-LLM/opc-annealing-corpus/{algorithmic_corpus,synthetic_code_snippet}` store `.jsonl` shards rather than `.parquet`. Fixed across Stage 0 and 3B MoE streaming loaders (`3000189`).
- `tokenizer.json` SHA-256: `878f395ab91b6eebd5d31b17eb3490e8158c5194f894684d62d9598009b6042e`.
- Verified lossless round-trip across Russian, Tatar extended Cyrillic, English, Python code, and single-digit `\p{N}` splitting (`"2026"` -> `4` tokens).
- **Cross-Tokenizer Fertility Benchmark (`2,000` held-out docs; `1,744` Tatar):**
  - **Tatar (`TT`):** `Ameli-Zero 49K` **`4.169 c/t (7.613 b/t)`** vs `Qwen3-151K` `1.685 c/t` (**`2.47x` fewer tokens**) vs `GPT-2-50K` `0.852 c/t` (**`4.89x` fewer tokens**).
  - **Russian (`RU`):** `Ameli-Zero 49K` **`3.967 c/t (7.171 b/t)`** vs `Qwen3-151K` `2.905 c/t` (**`1.37x` fewer tokens**) vs `GPT-2-50K` `0.942 c/t` (**`4.21x` fewer tokens**).
  - **English (`EN`):** `4.347` vs `4.656` (`93.4%` parity).
  - **Code:** `4.203` vs `4.499` (`93.4%` parity).
  - **Math:** `3.318` vs `3.360` (`98.8%` parity).
- **Frozen 5-Domain Validation Suite (`512` seqs x `4,096` = `2,097,152` `uint16` tokens / `4,194,304` B each):**
  - `val_ru.bin`: `24ed818dc4e82ebebbfa17aadac553ce3224c8e1bf6081cb2e9d628c3f97c90c`
  - `val_tt.bin`: `a736155a577d1441a8ee336d3b234382b03e5d45361418f7126013a9bf91ab86`
  - `val_en.bin`: `27730523f838d96692e6ecb7dbb1036bf533a813856a56384198288ceefc70ca`
  - `val_code.bin`: `8bd33bc0ffb50d826fe048c85bedafe12d801f98e37dfda18257b07736874c9d`
  - `val_math.bin`: `1f1a6d222060299a307ec7e4ef5820973aca188a8b3acd2824cef047f4fe8f59`

### Stage 1 Promotion Decision
- Because our `49K` tokenizer + frozen val suite are already verified and mounted via `kernel_sources`, replaced the doomed queued v1 TPU smoke (old `.jsonl` bug) directly with flagship **`Ameli-Zero-3B-A0.8B v0.1`** Stage 1 (`smolnikov/ameli-zero-3b-moe-s1-tpu`, `2.974B` total / `766.1M` active, Muon Moonlight + AdamW, DeepSeek-V3 Aux-Loss-Free, `MTP-1`, WSD, blockwise `int8` Muon momentum resume state).
- Fixed 4 pre-launch audited bugs in `train_ameli_zero_3b_moe_tpu.py`: (1) `B, T = seqs.shape` unpack, (2) CPU-device parameter init (`377 GiB RAM`) before leaf-by-leaf TPU sharding to prevent chip-0 OOM, (3) auto-discovery of mounted `/kaggle/input/**/tokenizer.json`, (4) `max_steps=20000, max_hours=7.8` pacing + `--cpu-self-test` round-trip check (`PASS`).
