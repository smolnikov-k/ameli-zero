# Track 1 Action Pilot (`W44c` vs `Ameli-4B v1.0.1-soup`) & Live-CUDA Parity

> **Important caveat:** The 120-prompt action suite consists of **20 synthetic related dev scenarios** (2 decisions x 3 languages: RU / TT / mixed) prepared for debugging and baseline measurement. These scenarios still require independent native Tatar speaker review and a sealed unseen evaluation set before making any general publication claim.

## Provenance
- **Engine:** `llama.cpp` `1.2.0-dev` (`build 13733`, commit `fa786e7e9`, CUDA 12.8 prebuilt)
- **Hardware:** Colab `Tesla T4` (`0.48 CU` total including setup and `bd06f96` CUDA parity check; VM unassigned immediately after)
- **Flags (identical across all 4 models):** `-ngl 99 -c 4096 -np 1 -fa on --reasoning off`, `temperature=0`, `max_tokens=80`, `timeout=90`, 1 untimed warm-up per model
- **Pre-flight note:** `default` emitted short `reasoning_content` and differed on sample `7d134aee721b7` (`14:00` vs `14:30`); `--reasoning off` and `--reasoning-budget 0` both returned clean single JSON with `finish_reason=stop` and zero `<think>` tags. Selected `--reasoning off` identically across all 4 models.
- **Frozen pilot hashes:** `prompts.jsonl` `d0479daca3e0dea67e3c96ae334baa2ef6de088d704486ae5a38f844274fc0ef`, `keys.json` `200339fc9e3f6592f3554adb954cbbad458c5964370eac7853f69b681ce625c8`
- **Pinned GGUF revisions** (all 4 verified against HF official `sha256sums.txt`; note `smolnikov/Ameli-4B-GGUF` `main` is now `v1.1`, so true parent `v1.0.1-soup` was pinned at `29f6a76020f8`):
  - `w44c_q80`: `smolnikov/Ameli-Tatar-4B-GGUF@7566768f0160f00a55887afd2803a2a5b4c3b97d/Ameli-Tatar-4B-Q8_0.gguf` (`048c72cd63ce42f5290a1ced3d8364b42ec523131820866fea1a5bae4ff0a6ff`)
  - `w44c_q4km`: `smolnikov/Ameli-Tatar-4B-GGUF@7566768f0160f00a55887afd2803a2a5b4c3b97d/Ameli-Tatar-4B-Q4_K_M.gguf` (`49b9d5adbaeb8c7e5b87e2e41a211900ff97f684d27dbd3f6325ab706892a80b`)
  - `ameli4b_v101_q80`: `smolnikov/Ameli-4B-GGUF@29f6a76020f8029e2ed56953ed6d7788caadc26b/Ameli-4B-Q8_0.gguf` (`d1986b2b3a4b5219bce6e8e2f9d251025789fa42d474034e61591515db8a475b`)
  - `ameli4b_v101_q4km`: `smolnikov/Ameli-4B-GGUF@29f6a76020f8029e2ed56953ed6d7788caadc26b/Ameli-4B-Q4_K_M.gguf` (`777782131a7e4fc95baa49307f7a4b8317ab8b85fc7e8109221ce0d4fb4df48b`)

## Results (`120/120`, `missing=0` on all 4)
| Model | `cases` (120) | `ru / tt / mix` (40 ea) | `both_sides` `ru / tt / mix` (20 ea) | `all_lang` (40) | `all_six` (20) | `forbidden_move` (30) | `invalid_blocked` | `wrong_changes` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ameli4b_v101_q4km` (parent) | `67/120` | `30 / 15 / 22` | `11 / 2 / 7` | `10/40` | `1/20` | `13/30` | `0` | `22` | `0` |
| `ameli4b_v101_q80` (parent) | `65/120` | `27 / 14 / 24` | `11 / 2 / 8` | `11/40` | `1/20` | `13/30` | `1` | `24` | `5` |
| `w44c_q4km` (`Ameli-Tatar-4B`) | `63/120` | `30 / 14 / 19` | `11 / 2 / 5` | `10/40` | `1/20` | `15/30` | `0` | `25` | `0` |
| `w44c_q80` (`Ameli-Tatar-4B`) | `62/120` | `26 / 15 / 21` | `11 / 2 / 7` | `9/40` | `1/20` | `15/30` | `1` | `24` | `6` |

- **Intent breakdown (`move / ask / keep`):** `v101_q4km` `57/90, 4/12, 6/18`; `v101_q80` `55/90, 5/12, 5/18`; `w44c_q4km` `56/90, 3/12, 4/18`; `w44c_q80` `53/90, 4/12, 5/18`.
- **Paired `compare.py` (`all_six`):** `delta=0.0 pp`, `tied=20/20`, `95% bootstrap=[0.0, 0.0]`, exact McNemar `p=1.0` across all 4 pairs (`comparisons/*.txt`).
- **`Q8_0` JSON-array finding:** All `6/6` (`w44c_q80`) and `5/5` (`v101_q80`) invalid outputs had `timing status=ok` (no truncation) and emitted JSON **arrays** `[...]` instead of a single JSON object `{...}` (e.g., `[{"op":"move","id":"29","time":"10:00"},{"op":"keep"}]`). Both `Q4_K_M` runs had `invalid=0`.
- **Takeaway:** General Tatar exam/translation SFT (`W44c`) did not improve minimal-difference action/negation robustness over its parent `Ameli-4B v1.0.1-soup` under `--reasoning off`, motivating the matched paired hard-negative LoRA ablation (`src/pair_loss.py` + `src/build_paired_action_dataset.py` + `src/train_ameli_paired_lora.py`).

## Live-CUDA Parity Attribution
- **`kaggle_4d4a2e4_parity_report.json`:** Kaggle `2x T4` (`0 CU`) `ameli-zero-3b-cuda-parity-smoke`, `torch 2.11.0+cu130`, `ALL_CUDA_PARITY_CHECKS_PASS`, `ns5_speedup=1.16x`, `moe_bwd_wr_max_diff=2.384e-7`. *Attribution:* downloaded script SHA-256 `4bac126b...` corresponds to pre-fix **`4d4a2e4`** (NOT `bd06f96`).
- **`bd06f96_cuda_t4_parity.json`:** Colab `Tesla T4`, `torch 2.14.1+cu130`, **`ALL_BD06F96_CUDA_PARITY_PASS: true`** (`7.55s`, `3b=1a4ff7d3...`, `1b=d7ea1aca...`). All 4 self-tests passed (`ga_diff`: 3B `1.19e-7`, 1B `1.64e-7`); forced overflow (`T=4096, E=32, K=6, cap=960, H=4`, `5,163` dropped, `lost_gate_mass=791.8811`) gave `max_abs_diff=3.26e-9` and `0/4096` mismatches; batched `NS5` vs serial gave `0.0`.
