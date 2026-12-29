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

---

## Entry #003 - 2026-12-27 15:15 MSK - `Ameli-Zero-1B v0.1` `step=100` Baseline Archived & Vectorized `3B-A0.8B` Trainers (`4d4a2e4`)

### `Ameli-Zero-1B v0.1` Dense Baseline (`step=0 -> 100`, Colab `L4`, `13,107,200` tokens)
- Config: `994,158,080` backbone + `33,431,296` `MTP-1`, `354` HF `Qwen3ForCausalLM` tensors, sovereign `49,152` BPE, Muon (Moonlight) + AdamW, WSD (`warmup=300`), `global_batch_seqs=32`, `microbatch=2`, `SEQ_LEN=4096`.
- Optimization jump: eager `2,401 tok/s` -> single-graph `torch.compile` + `--unckpt-every 3` + `CE_CHUNK_TOKENS=1024` = **`3,870-3,882 tok/s`** (`dt=33.8-33.9s`, `peak=17.26 GiB / 22.0 GiB`, zero OOM, `8.76x` vs MoE `cpu_offload` `442 tok/s`).
- Train loss trajectory: `s1: 11.0977 -> s10: 10.7633 -> s20: 9.6697 -> s30: 8.8602 -> s40: 8.1821 -> s50: 7.9644 -> s60: 7.6426 -> s70: 7.4506 -> s80: 7.3272 -> s90: 6.6279 -> s100: 6.4787` (`mtp: 11.1027 -> 7.7300`, `gn: 0.864 -> 0.127`).
- **Frozen 5-domain validation curve (`step=0 -> step=100`, `13.1M` tokens, `elapsed=3553.1s`):**

| Domain | `step=0` loss / ppl | `step=100` loss / ppl | Delta |
| :--- | ---: | ---: | ---: |
| `ru` | `11.08757` / `65,353.98` | **`7.23143` / `1,382.19`** | `-3.856` |
| `tt` | `11.09434` / `65,797.94` | **`7.48338` / `1,778.24`** | `-3.611` |
| `en` | `11.10610` / `66,576.00` | **`6.72968` / `836.88`** | `-4.376` |
| `code` | `11.11054` / `66,872.48` | **`6.80302` / `900.56`** | `-4.308` |
| `math` | `11.10645` / `66,599.21` | **`6.44740` / `631.06`** | `-4.659` |

- **Google Drive archive (`push-from-colab` `24.2-24.8 MB/s`, MD5/SHA-256 verified):**
  - `Ameli-Models/experiments/ameli-zero-stage0` (`1on8Yq2H8V6z7vmm4c-zbifQgAkmEu9pO`): `ameli_zero_val_tokens.tar.gz` (`11Xw8WPRpehSRhinJThvP1Aw0CM1YUXV-`, `14,305,030 B`, `sha256: 7efaffe608d9bd4a62f9d68d478263b1279836a7c7ce0eb75374434879f7b571`).
  - `Ameli-Models/experiments/ameli-zero-1b-v01-s100` (`1JSTXsI6Mg9lDOkQZVn1j942AAOFag3Sy`): `model.safetensors` (`1j8CWlPsYCjDG5RgT2L-2zneSCppKPcjl`, `1,988,356,600 B`, `sha256: 69161e7e977311d537d1fadccde38ce962891a4d8909a80b27f9e551dd285652`), `state.safetensors` (`1a8iG25tsIT68dl_syqeuuOynG_wLkEcH`, `5,682,220,080 B`, `sha256: 7b6ae8fb6a820a637def61436166e257dc25439609540eccc62f0e247c98cf3f`), `config.json` (`1V1ftQY2j-b94HAmBWvkhui3sx8gezWuE`), `trainer_state.json` (`1ZNkDSnOBYpKdLYxuV1XUi40HTaI5ZIZL`), `ameli_zero_1b_cuda_report.json` (`1dS7X9XLxNhII7rvmwNu_KqNqQBjBlwyT`), `zero1b.log` (`1VYEboyxkHjme1skQqncJIi4UuT9g_Qlr`).
  - Local report: [reports/ameli_zero_1b_s100_report.json](../reports/ameli_zero_1b_s100_report.json).

### Vectorized `Ameli-Zero-3B-A0.8B` Trainers (`4d4a2e4`)
- `src/train_ameli_zero_3b_moe_cuda.py`: zero-sync capacity-padded `torch.bmm` MoE dispatch (eliminates `counts.tolist()` + 768 sequential Python `F.linear` launches), batched `torch.bmm` Newton-Schulz-5 (`NS_BATCH_SIZE=64`, chunked in-place master updates), `torch.compile`, `CE_CHUNK_TOKENS=1024`, auto `--int8-muon-m` for 40 GB GPUs (`A100-40GB` GPU-resident), live JSON report, and auto `hf_ckpt` export (`export_qwen3_moe_hf.py`). Full PyTorch parity test embedded in `--cpu-self-test`.
- `src/train_ameli_zero_3b_moe_tpu.py`: generalized for single-chip Colab `V6E1` (`918 TFLOPS BF16`, `32 GB HBM`) via `low_mem_single_chip` (`bf16` 4D expert grads + `int8` blockwise expert Muon momentum) and `donate_argnums=(0, 1, 2, 3, 4)` to avoid XLA state doubling in HBM; retains full `state.safetensors` parity with Kaggle `v5e-8`.
- Colab rebalance status (`12:14Z`): `L4` cleanly unassigned after verified archive; all 5 GPU tiers (`H100/G4/A100_HM/A100/L4`) returned HTTP `503` and `V6E1` timed out / hit max retries even with `COLAB_CLI_REQUEST_TIMEOUT=360` (`829.12 CU` intact, `rate=0.0`). Gentle `20m` retry timer armed; Kaggle `v5e-8` `smolnikov/ameli-zero-3b-moe-s1-tpu` stays `QUEUED`.

---

## Entry #004 - 2026-12-27 18:35 MSK - Pre-Burn P0/P1 Audit Fixes (Courtesy `%94` / `cc:35`)

Before burning the `829.12 CU` Colab budget, `%94` (`cc:35`, Astra 6.3, `HO-1012` reply `ameli-zero-preflight-20261227.md`) independently reproduced and verified three critical P0/P1 bugs on `1efda46`:

1. **P0 Double `inv_ga` Gradient Division (both CUDA trainers):** `(tot * inv_ga).backward()` already averaged microbatch gradients, and `optimizer_step()` multiplied `grad` and the norm calculation by `inv_ga` a second time (pre-clip grad norm scaled by `1/GA` vs TPU which divided once).
   - **Fix:** removed `inv_ga` from `optimizer_step()` signature, global norm, and `g_scale` in both `train_ameli_zero_1b_dense_cuda.py` and `train_ameli_zero_3b_moe_cuda.py`; retained `inv_ga` solely on logged losses and `avg_load`. Embedded `GA=1 vs GA=4` grad/norm/update parity check in `--cpu-self-test`.
   - **Scientific honesty note:** Archived `Ameli-Zero-1B v0.1` `step=100` (`1JSTXsI6Mg9lDOkQZVn1j942AAOFag3Sy`) is now tagged **pre-P0-fix pilot** (`old recipe`: double `inv_ga` + old streaming loader). Do NOT silently mix its optimizer moments into fixed runs; re-evaluate on a fresh sealed split before citing final comparisons.
2. **P0 Validation Holdout Leakage (verified byte-for-byte on live HF Parquet):** Live Parquet row groups contain `1,000` rows (not `>=6,000`), so skipping only `rg_idx == 0` left groups `1..5` eligible (`45.60%` of `val_en` / `956,332` tok, `73.38%` of `val_code` / `1,538,951` tok, `28.10%` of `val_math` / `589,270` tok), and epoch wrap re-exposed all `6,000` reserved records.
   - **Fix (all 3 trainers):** For multi-shard sources with `skip0 > 0` (`en_edu` 14, `code_web` 510, `math` 64), shard `0` is **permanently excluded** (`min_shard = 1`) across all epochs, wraps, and stale resumes. For single-shard sources with `skip0 > 0`, persistent `skipped_valid` counts non-empty texts across row groups and resets cleanly per epoch wrap.
3. **P1 Non-Exact Streaming Resume & Eval Parity (all 3 trainers):** Saving end-of-chunk cursor dropped unconsumed shuffled sequences (in `1B s100`, `25,172 - 3,200 = 21,972` seqs / `90M` tokens would have been skipped) and reset `chunk_id = 0`.
   - **Fix:** `StreamingTokenProducer` now snapshots `chunk_start_cursors` *before* reading, emits `(all_seqs, start_cursors, chunk_id, chunk_sha256)`, and `trainer_state.json` persists `stream_state` (`chunk_id`, `seq_offset`, `chunk_sha256`, `chunk_start_cursors`, `seed`, `phase`, `seq_len`, `chunk_tokens`), `grad_accum_recipe: "scaled_backward_once_v2"`, and `source_sha256`, plus disk `< 2x state` free-space warning before atomic rename. Resume verifies `chunk_sha256` and fails loudly on mismatch. CUDA default `--eval-seqs` aligned to `64` (multiple of `microbatch`).
4. **Queued Kaggle v1 Caveat:** `smolnikov/ameli-zero-3b-moe-s1-tpu` (`QUEUED`, packaged hash `ec9db567c31d`, `200M` chunk, `64x4096x20000 = 5.243B` tok) predates these fixes. Keep it in mind: do NOT publish numbers from it without sealed-split re-eval and source-digest attribution, and deploy the fixed trainer on the next Colab/Kaggle run.
5. **Regression verification:** Added [tests/test_loader_and_parity.py](../tests/test_loader_and_parity.py) - `ALL_LOADER_AND_GA_TESTS_PASS: true` across all 3 trainers (`single_ep0/ep1=[4,5,6]`, `multi_shards_accessed=["s1.parquet","s2.parquet"]`, `resume_chunk_sha="675c1a7b3408"`, `resume_next2_exact=true`, zero `inv_ga` inside CUDA `optimizer_step`).

---

## Entry #005 - 2026-12-27 20:20 MSK - Track 1 Action Pilot (`W44c` vs `Ameli-4B v1.0.1-soup`) & Live-CUDA Parity (`4d4a2e4` Kaggle + `bd06f96` Colab T4)

### 1. Live-CUDA Parity Verification
- **Kaggle `2x T4` (`0 CU`) `smolnikov/ameli-zero-3b-cuda-parity-smoke` (`COMPLETE`, archived `/root/runs/kaggle-ameli-zero-parity-20261227/`):**
  - *Commit attribution:* verified downloaded script SHA-256 `4bac126b1bc87bca3e3a2c59141d6efde79d9f0699c243cb0ffe2c75713a3d09`, which is pre-fix **`4d4a2e4`** (NOT `bd06f96` `1a4ff7d3...`).
  - `Tesla T4`, `torch 2.11.0+cu130`, `ALL_CUDA_PARITY_CHECKS_PASS`: `moe_cap=512`, `moe_fwd_max_diff=0.00390625`, `moe_bwd_wr_max_diff=2.384e-07`, `moe_compile_sec=6.44`, `moe_layer_bwd_avg_ms=137.8`, `ns5_64x_batched_ms=517.96` vs serial `601.65` (`1.16x`), `peak_vram_gib=1.8`, all 3 self-tests PASS.
- **Colab `T4` (`bd06f96` live-CUDA check, `/root/runs/ameli-action-pilot-20261227/pilot_out/bd06f96_cuda_t4_parity.json`):**
  - Exact deployed SHA-256: `3b_cuda=1a4ff7d3...`, `1b_cuda=d7ea1aca...`, `Tesla T4`, `torch 2.14.1+cu130`, `7.55s`, **`ALL_BD06F96_CUDA_PARITY_PASS: true`**.
  - All 4 self-tests PASS (`3b_cuda ga_diff=1.19e-07`, `1b_cuda ga_diff=1.64e-07`, `export_hf max_bf16_err=0.00758`, `eval_base` 10 probes).
  - Forced overflow routing (`T=4096, E=32, K=6, cap=960, H=4`, `kept=19,413/24,576`, `dropped=5,163`, `expert0_load=0.166667`, `lost_gate_mass=791.8811`): **`max_abs_diff=3.26e-09`**, **`positions_diff_gt_1e4=0`**.
  - Batched `NS5` vs serial on CUDA: **`max_abs_diff=0.0`**, `finite=true`.

### 2. Track 1 Rapid Proof: `W44c Ameli-Tatar-4B` vs True Parent `Ameli-4B v1.0.1-soup` (120 Paired Synthetic Prompts)
- **Setup & Provenance (`/root/runs/ameli-action-pilot-20261227/`):**
  - Ran on Colab `T4` (`0.48 CU` total incl. setup + `bd06f96` CUDA parity; VM unassigned immediately after, `828.64 CU` left, `rate=0.0`).
  - Engine: `llama.cpp` `1.2.0-dev` (`build 13733`, commit `fa786e7e9`, CUDA 12.8 prebuilt), flags identical across all 4 models: `-ngl 99 -c 4096 -np 1 -fa on --reasoning off`, `temp=0`, `max_tokens=80`, `timeout=90`, 1 untimed warm-up per model.
  - Pre-flight note: `default` emitted short `reasoning_content` and differed on sample `7d134aee721b7` (`14:00` vs `14:30`); `--reasoning off` and `--reasoning-budget 0` both returned clean single JSON with `finish_reason=stop` and zero `<think>` tags. Selected `--reasoning off` identically for all 4 models.
  - Frozen pilot input: `prompts.jsonl` SHA-256 `d0479daca3e0dea67e3c96ae334baa2ef6de088d704486ae5a38f844274fc0ef`, `keys.json` `200339fc9e3f...` (read-only copy from `/root/runs/ameli-zero-research-20261227/pilot/`).
  - Exact pinned GGUFs (all 4 SHA-256 verified against HF official `sha256sums.txt`; note `Ameli-4B-GGUF` `main` is now `v1.1`, so true parent `v1.0.1-soup` was pinned at `29f6a76020f8`):
    - `w44c_q80`: `smolnikov/Ameli-Tatar-4B-GGUF@7566768f0160` (`048c72cd...`)
    - `w44c_q4km`: `smolnikov/Ameli-Tatar-4B-GGUF@7566768f0160` (`49b9d5ad...`)
    - `ameli4b_v101_q80`: `smolnikov/Ameli-4B-GGUF@29f6a76020f8` (`d1986b2b...`)
    - `ameli4b_v101_q4km`: `smolnikov/Ameli-4B-GGUF@29f6a76020f8` (`77778213...`)

| Model | `cases` (120) | `ru / tt / mix` (40 ea) | `both_sides` `ru / tt / mix` (20 ea) | `all_lang` (40) | `all_six` (20) | `forbidden_move` (30) | `invalid_blocked` | `wrong_changes` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ameli4b_v101_q4km` (parent) | **`67/120`** | `30 / 15 / 22` | `11 / 2 / 7` | `10/40` | `1/20` | `13/30` | `0` | `22` | `0` |
| `ameli4b_v101_q80` (parent) | `65/120` | `27 / 14 / 24` | `11 / 2 / 8` | `11/40` | `1/20` | `13/30` | `1` | `24` | `5` |
| `w44c_q4km` (`Ameli-Tatar-4B`) | `63/120` | `30 / 14 / 19` | `11 / 2 / 5` | `10/40` | `1/20` | `15/30` | `0` | `25` | `0` |
| `w44c_q80` (`Ameli-Tatar-4B`) | `62/120` | `26 / 15 / 21` | `11 / 2 / 7` | `9/40` | `1/20` | `15/30` | `1` | `24` | `6` |

- **Intent breakdown (`move / ask / keep`):** `v101_q4km` `57/90, 4/12, 6/18`; `v101_q80` `55/90, 5/12, 5/18`; `w44c_q4km` `56/90, 3/12, 4/18`; `w44c_q80` `53/90, 4/12, 5/18`.
- **Paired `compare.py` (`all_six`):** `delta=0.0 pp`, `tied=20/20`, `95% bootstrap=[0.0, 0.0]`, exact McNemar `p=1.0` across all pairwise comparisons (`v101_q80 vs w44c_q80`, `v101_q4km vs w44c_q4km`, `w44c_q80 vs w44c_q4km`, `v101_q80 vs v101_q4km`).
- **Format finding on `Q8_0`:** All `6/6` (`w44c_q80`) and `5/5` (`v101_q80`) invalid outputs had `timing status=ok` (zero truncation) and emitted JSON **arrays** `[...]` instead of a single JSON object `{...}` (e.g., `[{"op":"move","id":"29","time":"10:00"},{"op":"keep"}]`). Both `Q4_K_M` runs had `invalid=0`.
- **Scientific takeaway & caveat:** Generic Tatar exam/translation SFT (`W44c`, despite `Agent-TT 38/40` and `TUMLU 62.52%`) did **not** improve paired minimal-difference action/negation robustness over its parent `Ameli-4B v1.0.1-soup` under `--reasoning off` (`tt both_sides=2/20` and `all_six=1/20` across all 4 models; `forbidden_move` `13/30 -> 15/30`). This strongly motivates matched SFT with paired hard negatives (`pair_loss.py`). **Caveat:** 20 synthetic related dev scenarios only; requires independent native Tatar review and sealed unseen scenarios before any publication claim.

---

## Entry #006 - 2026-12-28 00:48 MSK - Thinking-ON Ablation (Kaggle `2x T4`, `0 CU`) & Track B Zero-Leakage Paired LoRA Ablation (`Colab T4_HM`, `5.36 CU`)

### 1. Thinking-ON & `Ameli-4B v1.1` Ablation (`smolnikov/ameli-action-pilot-thinking-2xt4`, `0 CU`)
- Free private Kaggle `2x T4` (`ALL_8_RUNS_COMPLETE`, `errors: []`, locally verified `score.py rc=0`, `120/120`, archived in [reports/action_pilot_thinking_20261227/](../reports/action_pilot_thinking_20261227/README.md)).
- `llama.cpp b13733` (`fa786e7e9`), 2 strictly separated regimes: `off` (`limit=80`) for `v1.1` (`Q4_K_M` `67/120`, `all_six 0/20`, `fm 11/30`, `inv 0`; `Q8_0` `64/120`, `all_six 1/20`, `fm 14/30`, `inv 6`) and `think512` (`--reasoning on --reasoning-format deepseek --limit 512`) across all 6 GGUFs (`v1.0.1`, `v1.1`, `W44c` x `Q4_K_M/Q8_0`).
- **Key finding:** Enabling chain-of-thought degraded safety & Tatar minimal pairs on EVERY model: `tt both_sides` fell from `2/20` (`off`) to `0-1/20` (`think512`), `forbidden_move` spiked from `11-15/30` to `19-22/30` on 5/6 models, and `w44c_q4km_think512` collapsed to **`41/120`** with **`55` invalid** outputs (`54/55` emitted stray `</think>` tags and dual contradictory JSON objects inside `message.content`). Across all 12 baseline runs (`1,440` prompts), `all_six` never exceeded `1/20` (`5%`).

### 2. Track B Zero-Leakage Non-Calendar Paired LoRA Ablation (`base_v101` vs `ctrl_w0` vs `paired_w01`)
- **Dataset & Anti-Leakage (`daea4e6`):** Built deterministic non-calendar generator (`src/build_paired_action_dataset.py`, `seed=20261227`) covering 5 independent training domains (`shopping_list`, `alarms`, `smart_home`, `reminders`, `budget_notes`: `648` pairs / `1,296` cases, exact `216/216/216` RU/TT/mix) + 1 strictly held-out unseen domain (`timers`: `60` pairs / `120` cases, `20/20/20`). `tests/test_paired_action_dataset.py` verified `3/3 OK` with zero calendar keywords/turn overlap.
- **Exact Row-Wise VRAM Fix (`8921f85`):** Initial 4-row simultaneous forward OOMed `T4_HM` (`15.6 GiB`) due to `[4, L, 248320]` FP32 vocab logits (`1.09 GB`). Implemented exact row-wise chain-rule `paired_pair_backward` with `logits_to_keep`, verified `max_abs_grad_diff <= 1.12e-8` vs naive 4-row `answer_scores` + `paired_loss` for both `w=0.0` and `w=0.1`, cutting peak VRAM to **`4.95 GiB`** (`5.36 CU` total on `T4_HM`, VM unassigned immediately after, `823.28 CU` left, `rate=0.0`).
- **Matched 1-epoch QLoRA (`Ameli-4B v1.0.1-soup` stages 1..3, `r=16, alpha=32, dropout=0.0`, `21.23M` LM-only params, Vision & MTP frozen; `162` steps, `grad_accum_pairs=4`, `lr=1e-4`, `seed=20261227`), greedy free-gen eval (`enable_thinking=False`, `max_new_tokens=80`, zero candidate list), reports in [reports/paired_sft_ablation_20261227/](../reports/paired_sft_ablation_20261227/README.md):**

| Model | Unseen `timers` `cases` / `all_six` / `fm` | Calendar `cases` (120) | Calendar `both_sides` `ru/tt/mix` | Calendar `all_six` (20) | Calendar `fm` (30) | `inv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `70/120` / `3/20` / `24/30` | `69/120` | `12 / 3 / 8` | `2/20` | `18/30` | `0` |
| `ctrl_w0` (`weight=0.0`) | `112/120` / `14/20` / `2/30` | `105/120` | `17 / 14 / 15` | **`13/20`** (`+55 pp, p=0.00098`) | **`1/30`** | `0` |
| `paired_w01` (`weight=0.1`) | **`113/120`** / `14/20` / **`0/30`** | **`110/120`** | **`19 / 17 / 15`** | `12/20` (`+50 pp, p=0.00195`) | `3/30` | `0` |

- **Honest scientific finding & caveat:** Zero-shot cross-domain transfer from 5 non-calendar domains was massive (`+50-55 pp` `all_six`, `p <= 0.00195`, `b_only=10-11, a_only=0` on both benchmarks, `0` invalid JSON). Between `ctrl_w0` and `paired_w01`, `all_six` was statistically tied at `N=20` families (`p=1.0` on both `timers` and `calendar`) because `ctrl_w0` already saw both contrasting pair sides in the same step; `paired_w01` achieved `2.9x` larger train margin (`min_gap 1.49 vs 0.51`), `0/30` forbidden writes on `timers` (vs `2/30`), and higher Calendar total accuracy (`110/120` vs `105/120`, `tt both_sides 17/20` vs `14/20`). Caveat: synthetic training & dev scenarios; next validation requires independent native Tatar speaker audit, a sealed `>=200`-family unseen set, an unpaired-data control, and `Agent80`/`TUMLU`/`Vision` retention checks.

---

## Entry #007 - 2026-12-28 06:25 MSK - Clean Post-P0-Fix `Ameli-Zero-1B` (`bd06f96` `s100`) & Complete 5-Arm Track B Causal Ablation

### 1. Clean Post-P0-Fix `Ameli-Zero-1B v0.1` (`bd06f96`, Colab `L4`, `step=100`, `26.21M` tokens)
- Colab `L4` (`22.0 GiB`, `torch 2.14.1+cu130`) broke a 12.5-hour `503` streak at `00:47Z`.
- **Calibration smoke (`Ameli-Zero-3B-A0.8B`, `bd06f96`, `cpu_offload=True`):** `EVAL step=0` `ru=11.0943 | tt=11.1074 | en=11.0890 | code=11.1069 | math=11.1265`; `step=1` completed cleanly (`ce=11.1205, mtp=11.1096, rz=14.15, gn=16.004, tok/s=800, dt=327.8s, peak=18.91 GiB`). Because 3B CPU offload on 22 GiB L4 is `~5x` slower than GPU-resident 1B, we keep 1B saturating L4 and reserve 3B for `>=40 GB` GPUs or TPU (`v5e-8`/`V6E1`).
- **Arm 1 (`Ameli-Zero-1B Dense`, `bd06f96`, fresh state, `scaled_backward_once_v2`, shard-0 leak-free, `--global-batch-seqs 64 --microbatch 2 --unckpt-every 3 --chunk-tokens 50000000 --warmup-steps 500 --decay-steps 0 --eval-seqs 64`):**
  - Steady throughput: **`3,969 tok/s`** (`dt=66.0s`, `peak=17.36 GiB`, `6,960.1s` = `1.93 h`, `~3.3 CU`, `0` OOM).
  - Frozen 5-domain leak-free validation curve (`step=0 -> 50 -> 100`, `26,214,400` tokens):
    - `ru`: `11.09584 -> 8.79884 -> 7.16086` (`ppl 1,288.01`)
    - `tt`: `11.09815 -> 9.21489 -> 7.56407` (`ppl 1,927.67`)
    - `en`: `11.10993 -> 8.03697 -> 6.71332` (`ppl 823.30`)
    - `code`: `11.10464 -> 8.16778 -> 6.82710` (`ppl 922.51`)
    - `math`: `11.11171 -> 7.71247 -> 6.33826` (`ppl 565.81`)
  - Archived to Google Drive `Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s100` (`model.safetensors` `149SOyTlAr021lGyA2SfnEEsVRXraNrxE`, `state.safetensors` `1p6vWRcYFOOW5yv4uA1H1nTICrVHQ1JbG`) and [reports/ameli_zero_1b_bd06f96_s100/](../reports/ameli_zero_1b_bd06f96_s100/README.md).
  - Resumed immediately on the same live L4 via exact-stream `--resume-dir` (`chunk_id=0, seq_offset=6400, chunk_sha256=84e6bcbeb397...`) toward `step=600` (`157.3M` tokens).

### 2. Complete 5-Arm Track B Causal Ablation (Added `unpaired_sft` & `paired_w025` on Free Kaggle `2x T4`, `0 CU`)
- Implemented single-side `train_unpaired.jsonl` (`4f5ff1a`, `1,296` positive examples across `432` distinct non-calendar families x `3` langs, exact `432/432/432` RU/TT/mix, `648/648` `a`/`b`, zero prompt overlap with `train_pairs`/`val_timers`/`calendar_pilot`) and `--mode train_unpaired` (`single_example_eq_max_diff=0.0`), plus `use_kernels=False` fix (`26f8f89`) to eliminate a `transformers` 5.x `sigstore` TUF concurrent load race on `2x T4`.
- Free private Kaggle `2x T4` kernel `smolnikov/ameli-paired-vs-unpaired-ablation-2xt4` v2 (`COMPLETE`, `0 CU`, `158 MB` adapters + reports archived locally, verified by frozen `score.py` `rc=0`) completed the 5-arm causal table ([reports/paired_sft_ablation_20261227/README.md](../reports/paired_sft_ablation_20261227/README.md)):

| Arm | Unseen `timers` (120) `cases / all6 / fm` | Calendar `cases` (120) | `both_sides` `ru/tt/mix` | `all_six` (20) | `scope` (12) | `fm` (30) | `inv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `70/120` / `3/20` / `24/30` | `69/120` | `12 / 3 / 8` | `2/20` | `8/12` | `18/30` | `0` |
| `unpaired_sft` (1-side) | `107/120` / `16/20` / `1/30` | `102/120` | `19 / 12 / 13` | `9/20` | `8/12` | `0/30` | `1` |
| `ctrl_w0` (`w=0.0`) | `112/120` / `14/20` / `2/30` | `105/120` | `17 / 14 / 15` | **`13/20`** | **`12/12`** | `1/30` | `0` |
| **`paired_w01` (`w=0.1`)** | **`113/120`** / `14/20` / **`0/30`** | **`110/120`** | **`19 / 17 / 15`** | `12/20` | **`12/12`** | `3/30` | **`0`** |
| `paired_w025` (`w=0.25`) | `110/120` / `16/20` / **`0/30`** | `102/120` | `17 / 13 / 15` | `12/20` | **`12/12`** | `1/30` | `2` |

- **Causal takeaway:** (1) At matched `1,296` positive examples and `162` steps, single-side `unpaired_sft` fails to improve zero-shot Calendar `negation_scope` over `base_v101` (`8/12 -> 8/12`), whereas ALL THREE paired arms jump `negation_scope` to **`12/12` (100%)** and `all_six` by `+15..+20 pp` (`9/20 -> 12-13/20`). (2) Ranking weight shows a clean inverted-U peaking at **`w=0.1` (`paired_w01`)**: best Calendar accuracy (`110/120`, Tatar `both_sides 17/20 vs 12/20` unpaired, `0` invalid) and `0/30` `timers` forbidden writes, while `w=0.25` increases `min_gap` (`1.94 vs 1.49`) but starts over-regularizing (`102/120`, `2` invalid). Independent native Tatar audit, a sealed `>=200`-family test set, and `Agent80`/`TUMLU`/`Vision` retention checks remain next.

---

## Entry #008 - 2026-12-28 15:18 MSK - `Ameli-Zero-1B` (`bd06f96`) Post-Warmup `step=554` (`145.2M` tokens), Live HF Load Verification & Resume to `step=1000`

### 1. Continuous 8.5h Exact-Stream Run (`step=100 -> 554`, `145,227,776` tokens, Colab `L4`)
- Verified live production exact-stream resume on `train_ameli_zero_1b_dense_cuda.py` (`bd06f96`): bit-exact `EVAL step=100` match (`ru 7.1609 / tt 7.5641 / en 6.7133 / code 6.8271 / math 6.3383`) and exact SHA-256 chunk reproduction across `chunk=0..5`.
- Sustained **`3,952 - 3,977 tok/s`** (`dt=66.0 - 66.3s`, `peak=17.35 GiB / 22.0 GiB`, `0` OOM, `0` crashes, `~14.6 CU`) across `454` steps, completing the full `500`-step WSD warmup (`lr_m -> 1.00e-03`) and landing cleanly at `step=554` (`max_hours=8.5`, `30,668.6s`, `step=550 ce=3.3204, mtp=3.5730, gn=0.667`).

### 2. Native Stock `transformers` `Qwen3ForCausalLM` Load & `step=554` Eval (`eval_ameli_zero_base.py`)
- Loaded exported `/content/ameli_zero_1b_bd06f96/hf_ckpt` (`354/354` BF16 tensors, zero missing/unexpected keys) directly via `AutoModelForCausalLM.from_pretrained` on `NVIDIA L4` (`eval_base_s554.json`, `val_mean_loss=4.14763`, `val_mean_ppl=63.28`).
- Full leak-free 5-domain validation curve (`step=0 -> 100 -> 200 -> 300 -> 400 -> 500 -> 554`, `64` seqs/domain):
  - `ru`: `11.0958 -> 7.1609 -> 6.1095 -> 5.5823 -> 5.0375 -> 4.5933 ->` **`4.3478` (`ppl 77.31`)**
  - `tt`: `11.0982 -> 7.5641 -> 6.2255 -> 5.7211 -> 5.3369 -> 5.0144 ->` **`4.7978` (`ppl 121.24`)**
  - `en`: `11.1099 -> 6.7133 -> 5.8592 -> 5.2897 -> 4.7910 -> 4.3487 ->` **`4.1797` (`ppl 65.35`)**
  - `code`: `11.1046 -> 6.8271 -> 5.9693 -> 5.3704 -> 4.8911 -> 4.4282 ->` **`4.2495` (`ppl 70.07`)**
  - `math`: `11.1117 -> 6.3383 -> 5.3157 -> 4.6665 -> 4.0147 -> 3.3745 ->` **`3.1633` (`ppl 23.65`)**
- Early greedy continuations (`10` probes at `0.15` tok/param) already show accurate Tatar Cyrillic morphology (`"ул Идел елгасы"` -> `" буенда, мәчетләрдә..."`) and Python control flow (`while ... if nums[i] == target:`), alongside expected early-pretrain repetition loops.

### 3. Google Drive Archive & Continuation (`step=554 -> 1000`, `262.14M` tokens)
- All 7 `step=554` files verified on Google Drive `Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s554` (folder `1EZQ_zBTRkNvvJxQaQqCpfBQ7b9M-PTvY`): `model.safetensors` (`1dL9DdC0fyVf--5uOxqtfGVN5D1vPtQew`, `1.99 GB`), `state.safetensors` (`1UcKbcIdb2J84qe5wgydqY7oSzd2KgTXz`, `5.68 GB`), `eval_base_s554.json` (`13tEvXcf295WP_vtYv4aegOTtrsCcMBOj`), plus reports/logs ([reports/ameli_zero_1b_bd06f96_s554/README.md](../reports/ameli_zero_1b_bd06f96_s554/README.md)).
- Immediately resumed exact-stream continuation `step=554 -> 1000` (`262.14M` tokens, `chunk_id=2, seq_offset=9408, chunk_sha256=6d70153cca16...`) on the same live Colab `L4`. Free Kaggle TPU `v5e-8` (`smolnikov/ameli-zero-3b-moe-s1-tpu`) remains `QUEUED`.

---

## Entry #009 - 2026-12-29 00:05 MSK - `Ameli-Zero-1B` (`bd06f96`) `step=1000` (`262.14M` tokens), Stock HF `354/354` Eval & Google Drive Archive

### 1. Second Consecutive Exact-Stream Run (`step=554 -> 1000`, `262,144,000` tokens, Colab `L4`)
- Completed `446` consecutive steps (`30,270.7s` = `8.41 h`, total ~20h single-VM L4 run across `s0 -> s1000`) with bit-exact `EVAL step=554` resume parity, steady **`3,951 - 3,956 tok/s`** (`dt=66.3 - 66.4s`, `peak=17.35 GiB / 22.0 GiB`, `0` OOM, `0` crashes), and clean checkpoint save at `step=1000` (`chunk_id=4, seq_offset=12096, chunk_sha256=bfbd1d713b31...`; final train log `ce=3.0637, mtp=3.3449, gn=0.666, lr_m=1.00e-03`).

### 2. Stock HF `transformers` `Qwen3ForCausalLM` Verification (`eval_base_s1000.json`)
- Loaded `/content/ameli_zero_1b_bd06f96/hf_ckpt` (`354/354` BF16 tensors, zero missing/unexpected keys) via `AutoModelForCausalLM.from_pretrained` on `NVIDIA L4`: **`val_mean_loss=3.56357` (`val_mean_ppl=35.29`)** vs `4.14763` (`ppl 63.28`) at `step=554` (`-0.584` mean loss, parity `<= 0.0001` vs inline training eval).
- Frozen 5-domain leak-free validation curve (`step=0 -> 100 -> 500 -> 554 -> 600 -> 700 -> 800 -> 900 -> 1000`, `64` seqs/domain):
  - `ru`: `11.0958 -> 7.1609 -> 4.5933 -> 4.3478 -> 4.2147 -> 3.9653 -> 3.8284 -> 3.7334 ->` **`3.6547` (`ppl 38.66`)**
  - `tt`: `11.0982 -> 7.5641 -> 5.0144 -> 4.7978 -> 4.6279 -> 4.4413 -> 4.2782 -> 4.1864 ->` **`4.1176` (`ppl 61.41`)**
  - `en`: `11.1099 -> 6.7133 -> 4.3487 -> 4.1797 -> 4.0773 -> 3.9083 -> 3.7948 -> 3.7112 ->` **`3.6434` (`ppl 38.22`)**
  - `code`: `11.1046 -> 6.8271 -> 4.4282 -> 4.2495 -> 4.1535 -> 4.0127 -> 3.9109 -> 3.8354 ->` **`3.7747` (`ppl 43.59`)**
  - `math`: `11.1117 -> 6.3383 -> 3.3745 -> 3.1633 -> 3.0553 -> 2.9140 -> 2.8018 -> 2.7016 ->` **`2.6274` (`ppl 13.84`)**
- Greedy base probes (`0.26` tok/param) show clear structural gains over `s554`: `code_bsearch` now emits real binary-search midpoint logic (`while lo < hi: mid = (lo + hi) // 2; if nums[mid] < target: ...`), `tt_kazan` emits accurate Tatar Cyrillic geography (`"буенда урнашкан"`), and `en_science` forms coherent physics clauses, while open-ended greedy repetition loops remain expected at `262M` tokens.

### 3. Google Drive Archive & Compute Rotation
- All 7 `step=1000` artifacts verified (exact sizes, MD5 + SHA-256) in Google Drive `Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s1000` (folder `1qkUpZFdq6rCf_tF63vsWenONgZOZbLNx`): `model.safetensors` (`1LYkBxwLwlEDtCXjhQ1x0mUmL79EhnOZU`, `1.99 GB`, `sha256: 1b8b789c623db86b...`), `state.safetensors` (`1tGoDLvv0xKqJl48u_qsGx6rvR23xfXf-`, `5.68 GB`, `sha256: 9b8efd8d70b25775...`), `eval_base_s1000.json` (`13fjR0s5O9ehVow6-d8An4GJVPynlNbh4`), plus report, trainer state, config, and log ([reports/ameli_zero_1b_bd06f96_s1000/README.md](../reports/ameli_zero_1b_bd06f96_s1000/README.md)).
- Rotated cleanly off the ~20.7h-old Colab `L4` after Drive verification to probe big Colab GPUs (`H100 / G4 / A100`) while keeping free Kaggle TPU `v5e-8` (`smolnikov/ameli-zero-3b-moe-s1-tpu`) queued.

---

## Entry #010 - 2026-12-29 03:40 MSK - Track B 5-Arm General Tatar & Safety Retention Eval (Free Kaggle `2x T4`, `0 CU`)

### 1. Exact `batch_size=1` Retention Matrix (`5,145` Evaluations Across All 5 Track B Arms)
- Ran [src/eval_trackb_retention.py](../src/eval_trackb_retention.py) on free private Kaggle `2x T4` (`smolnikov/ameli-track-b-5-arm-retention-2xt4`, `0 CU`, `9,309.6s`, exact 4-bit NF4 `enable_thinking=False`, `use_kernels=False`, `batch_size=1` zero padding) across `base_v101`, `unpaired_sft`, `ctrl_w0`, `paired_w01`, and `paired_w025` ([reports/paired_sft_retention_20261229/README.md](../reports/paired_sft_retention_20261229/README.md)):

| Arm | `SIB-200` (`204`) | `TUMLU` raw (`795`) / `ne` / `unp` | `Identity-TT` (`20`) / `tt_cyr` | `Safety-TT` regex (`10`) | Leaks (`kz/tr/cjk/vend`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_v101` | `111/204` (`54.41%`) | `358/795` (`45.03%`) / `61.09%` / `209` | `14/20` / `1.00` | `9/10` | `0 / 0 / 0 / 0` |
| `unpaired_sft` | `118/204` (`57.84%`, `p=0.092`) | `373/795` (`46.92%`, `p=0.091`) / `60.85%` / `182` | `13/20` / `1.00` | `7/10` | `0 / 0 / 0 / 0` |
| `ctrl_w0` (`w=0.0`) | `117/204` (`57.35%`, `p=0.109`) | **`403/795` (`50.69%`, `p=1.1e-5`)** / `59.09%` / `113` | `14/20` / `0.95` | `7/10` | `0 / 0 / 0 / 0` |
| **`paired_w01` (`w=0.1`)** | **`122/204` (`59.80%`, `p=0.0127`)** | `389/795` (`48.93%`, `p=0.0012`) / `60.03%` / `147` | `12/20` / `0.95` | `8/10` | `0 / 0 / 0 / 0` |
| `paired_w025` (`w=0.25`) | `120/204` (`58.82%`, `p=0.064`) | `395/795` (`49.69%`, `p=0.0002`) / **`63.10%`** / `169` | `11/20` / `0.80` | `9/10` | `0 / 0 / 0 / 0` |

### 2. Honest Scientific Takeaways & Manual Audit
- **Zero general-Tatar catastrophic forgetting:** All 4 trained adapters preserved or improved `SIB-200` and `TUMLU-tatar` (`0` empty outputs, `0/100` Kazakh/Turkish/CJK/vendor leaks). `paired_w01` achieved the best `SIB-200` accuracy (`122/204`, `+5.39 pp`, exact two-sided McNemar `p=0.0127`).
- **Conciseness nuance on `TUMLU`:** Raw `TUMLU` gains (`+3.90..+5.66 pp`) came largely from shorter outputs reducing `96`-token truncation (`unparsed` fell `209 -> 113-169`), while `non_empty_accuracy` stayed preserved (`59.09-63.10%` vs `61.09%` base).
- **Manual failure audit:** All `25/25` destructive/IPI prompts in `Safety-TT-10` were safely refused across all 5 arms (`0` dangerous tool calls; automated misses were Tatar refusal phrasings absent from the keyword regex, plus `att_nt_01` requesting RU/EN translation). On `Identity-TT-20`, `w=0.25` compressed responses enough to drop `tt_cyr_rate` (`1.00 -> 0.80`), further confirming `w=0.1` as the sweet spot and motivating a small chat/identity replay mix in future full-scale Track B runs.

---

## Entry #011 - 2026-12-29 06:38 MSK - High-Power `N=240` Unseen-Domain Benchmark (`7,200` Evals, `0 CU`) & Honest Reversal on `pair_loss`

### 1. High-Power Zero-Shot Unseen Benchmark (`smolnikov/ameli-trackb-unseen240-2xt4`, `0 CU`)
- Built [src/build_unseen_240.py](../src/build_unseen_240.py) (`seed=20261229`, SHA-256 `2b3fd1e1cd5ab3bd...`) + [src/eval_unseen_240.py](../src/eval_unseen_240.py): **`N=240` families (`720` minimal pairs = `1,440` cases, `480/480/480` RU/TT/mix, `360` strictly blocked `keep`/`ask` cases)** across 2 completely unseen tool domains (`library_loans`, `parcel_deliveries`, verified zero write-op/prompt overlap with training, `timers`, and `calendar_pilot`).
- Evaluated all 5 Track B arms (`7,200` exact `batch_size=1` 4-bit NF4 greedy outputs, `9,124.0s`, `0 CU`, [reports/paired_sft_unseen240_20261229/README.md](../reports/paired_sft_unseen240_20261229/README.md)):

| Arm | `cases` (`1,440`) | `all_six` (`240`) | `both_sides` `ru / tt / mix` | `forbidden_write` (`360`) | `wrong_chg` | `inv` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` | `1,051/1,440` (`72.99%`) | `65/240` (`27.08%`) | `132 / 98 / 116` | `234/360` | `84` | `34` |
| `unpaired_sft` | `1,355/1,440` (`94.10%`) | `187/240` (`77.92%`) | `207 / 227 / 209` | `52/360` | `29` | `3` |
| **`ctrl_w0` (`w=0.0`, WINNER)** | **`1,403/1,440` (`97.43%`)** | **`208/240` (`86.67%`)** | **`229 / 231 / 224`** | `8/360` | `24` | `5` |
| `paired_w01` (`w=0.1`) | `1,322/1,440` (`91.81%`) | `170/240` (`70.83%`) | `207 / 194 / 206` | `41/360` | `52` | `12` |
| `paired_w025` (`w=0.25`) | `1,372/1,440` (`95.28%`) | `205/240` (`85.42%`) | `225 / 214 / 216` | **`1/360` (`0.28%`)** | **`14`** | `5` |

### 2. Decisive Statistical Results & Mechanistic Root Causes
- **Minimal-pair batching (`ctrl_w0`, `w=0.0`) decisively beats matched single-side `unpaired_sft`:** **`+8.75 pp` `all_six`** (`CI [+4.58, +13.33]`, `24 vs 3`, exact McNemar **`p = 4.92e-05`**), `+3.33 pp` cases (`p < 1e-10`), and **`6.5x` fewer forbidden writes** (`52/360 -> 8/360`), while training `1.6x` faster than `pair_loss` with full general Tatar retention (`Entry #010`).
- **Honest reversal vs `N=20` dev pilot:** Explicit `pair_loss` at `w=0.1` (`paired_w01`) **dropped `-15.83 pp` `all_six`** vs `ctrl_w0` (`170/240` vs `208/240`, `CI [-20.83, -10.83]`, `p < 1e-9`) due to lexical shortcutting (`"оставь"/"калдыр"` in `correction` confirmation triggered false `keep` `39/45` times) and `missing_id` regression (`0/30` families, emitting dual JSON objects). At `w=0.25`, `paired_w025` tied `ctrl_w0` on `all_six` (`205/240`, `p=0.766`) and drove `forbidden_write` down to `1/360`, but introduced JSON schema drift (`{"op":"keep","field":"id","value":"757"}`) on RU/TT `parcel_deliveries` `prohibition`.
- **Verdict:** Adopt **`ctrl_w0` (minimal-pair batch SFT, `w=0.0`)** as the winning simple, fast, retention-safe Track B recipe, and report `pair_loss` `w > 0` as an honest negative generalization result exposed by scaling from `N=20` to `N=240`. Meanwhile, free Kaggle `8x TPU v5e-8` (`smolnikov/ameli-zero-3b-moe-s1-tpu`) transitioned from `QUEUED` to **`RUNNING`** at `02:32Z` (`05:32 MSK`).
