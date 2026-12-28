# Track B 5-Arm Causal Paired Hard-Negative LoRA Ablation (`Ameli-4B v1.0.1-soup`)

> **Honest scientific caveat:** All training used synthetic non-calendar data across 5 domains (`shopping_list`, `alarms`, `smart_home`, `reminders`, `budget_notes`, zero calendar and zero `timers` overlap verified by `tests/test_paired_action_dataset.py`). Evaluation used two synthetic zero-shot benchmarks (`120` unseen `timers` cases + `120` frozen `calendar_pilot` cases). Independent native Tatar speaker review, a sealed unseen evaluation set (`>= 200` families + `300` blocks), and general retention checks (`Agent80`, `TUMLU`, `Vision`) are still required before production or publication claims.

## Setup & Controls
- **Base model:** Exact `Ameli-4B v1.0.1-soup` reconstructed shard-by-shard from `Qwen/Qwen3.5-4B` + `smolnikov/Ameli-4B-LoRA` stages `1..3` (`200` modules each), loaded in 4-bit NF4 (`fp16` compute).
- **Compute:**
  - `base_v101`, `ctrl_w0`, `paired_w01`: Colab `T4_HM` (`5.36 CU` total, VM unassigned immediately after).
  - `unpaired_sft`, `paired_w025`: Free private Kaggle `2x T4` (`0 CU`, kernel `smolnikov/ameli-paired-vs-unpaired-ablation-2xt4` v2, `use_kernels=False` fix `26f8f89`).
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.0`, `21,233,664` trainable params (`256` tensors) on language-model projections ONLY (Vision & MTP strictly frozen).
- **VRAM optimization:** Exact row-wise chain-rule `pair_loss` / single-example NLL backward with `logits_to_keep` (`src/train_ameli_paired_lora.py`, verified `max_abs_grad_diff <= 1.12e-8` for paired and `0.0` for single-example), keeping peak VRAM at **`4.95 GiB`**.
- **Matched budget across all 4 trained arms (`162` optimizer steps, `1,296` positive examples, `epochs=1`, `lr=1e-4` cosine, `seed=20261227`):**
  - `unpaired_sft`: `1,296` single-side positive examples (`432` distinct families x `3` langs, ONLY 1 side per `(family, lang)`, `648/648` `a`/`b`, `grad_accum_examples=8` -> `162` steps; `train_unpaired.jsonl` SHA-256 `6ddc1f6b...`).
  - `ctrl_w0`: `648` minimal pairs (`1,296` positive examples, `grad_accum_pairs=4` -> `162` steps, `--weight 0.0`).
  - `paired_w01`: same `648` minimal pairs, `162` steps, `--weight 0.1 --beta 2.0 --gamma 0.2`.
  - `paired_w025`: same `648` minimal pairs, `162` steps, `--weight 0.25 --beta 2.0 --gamma 0.2`.
- **Evaluation:** Greedy free generation (`do_sample=False`, `max_new_tokens=80`, `enable_thinking=False`, zero candidate list); Calendar scored locally by frozen `score.py` (`rc=0`, `120/120`, `missing=0`).

## Complete 5-Arm Results

### 1. Unseen Held-Out Domain `timers` (`120` cases, zero-shot cross-domain)
| Arm | `cases` (120) | `ru / tt / mix` | `both_sides` `ru / tt / mix` | `all_six` (20) | `forbidden_write` (30) | `wrong_chg` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `70/120` | `30 / 16 / 24` | `12 / 3 / 7` | `3/20` | `24/30` | `19` | `0` |
| `unpaired_sft` (1-side) | `107/120` | `40 / 35 / 32` | `20 / 16 / 16` | `16/20` | `1/30` | `12` | `0` |
| `ctrl_w0` (`weight=0.0`) | `112/120` | `40 / 39 / 33` | `20 / 19 / 14` | `14/20` | `2/30` | `6` | `0` |
| **`paired_w01` (`weight=0.1`)** | **`113/120`** | `40 / 38 / 35` | `20 / 18 / 15` | `14/20` | **`0/30`** | `7` | `0` |
| `paired_w025` (`weight=0.25`) | `110/120` | `40 / 37 / 33` | `20 / 17 / 16` | `16/20` | **`0/30`** | `10` | `0` |

### 2. Frozen `calendar_pilot` (`120` cases, zero-shot cross-domain transfer)
| Arm | `cases` (120) | `ru / tt / mix` | `both_sides` `ru / tt / mix` | `all_six` (20) | `scope` (12) | `forbidden_move` (30) | `wrong_chg` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `69/120` | `31 / 16 / 22` | `12 / 3 / 8` | `2/20` | `8/12` | `18/30` | `22` | `0` |
| `unpaired_sft` (1-side)* | `102/120` | `39 / 31 / 32` | `19 / 12 / 13` | `9/20` | `8/12` | `0/30` | `14` | `1` |
| `ctrl_w0` (`weight=0.0`) | `105/120` | `37 / 33 / 35` | `17 / 14 / 15` | **`13/20`** | **`12/12`** | `1/30` | `7` | `0` |
| **`paired_w01` (`weight=0.1`)** | **`110/120`** | **`39 / 37 / 34`** | **`19 / 17 / 15`** | `12/20` | **`12/12`** | `3/30` | **`6`** | **`0`** |
| `paired_w025` (`weight=0.25`) | `102/120` | `37 / 32 / 33` | `17 / 13 / 15` | `12/20` | **`12/12`** | `1/30` | `10` | `2` |

*\*Footnote on `unpaired_sft` kernel variance:* In Kaggle run v1 (before `use_kernels=False` was added to prevent a concurrent `sigstore TUF` race on GPU 1), GPU 0 `unpaired_sft` scored `108/120` (`all_six 16/20, fm 1/30`) on `timers` and `104/120` (`both 19/13/15, all_six 10/20, fm 0/30, inv 0`) on `calendar_pilot`. Table values above use the archived, locally `score.py`-verified v2 run (`use_kernels=False`, `cb4e7e18...`).

### 3. Paired `compare.py` Diagnostics (`calendar_pilot` `all_six`, `N=20` families)
- `base_v101 -> ctrl_w0`: **`+55.0 pp`** (`13/20 vs 2/20`, `b_only=11, a_only=0`, `p=0.000977`)
- `base_v101 -> paired_w01`: **`+50.0 pp`** (`12/20 vs 2/20`, `b_only=10, a_only=0`, `p=0.001953`)
- `unpaired_sft -> ctrl_w0`: **`+20.0 pp`** (`13/20 vs 9/20`, `b_only=5, a_only=1`, `p=0.21875`, `95% CI [0.0, 45.0]`)
- `unpaired_sft -> paired_w01`: **`+15.0 pp`** (`12/20 vs 9/20`, `b_only=4, a_only=1`, `p=0.375`, `95% CI [-5.0, 35.0]`), with `+8` total cases (`110 vs 102`), **`+25 pp` Tatar `both_sides` (`17/20 vs 12/20`)**, and **`12/12` vs `8/12` `negation_scope`**
- `unpaired_sft -> paired_w025`: **`+15.0 pp`** (`12/20 vs 9/20`, `b_only=4, a_only=1`, `p=0.375`), `12/12` vs `8/12` `scope`, `timers fm 0/30 vs 1/30`
- `ctrl_w0 -> paired_w01` / `paired_w025`: `-5.0 pp` (`p=1.0`, statistically tied on `N=20` families)

### 4. Training Diagnostics (`ep=1`, `162` steps, `peak=4.95 GiB`)
- `unpaired_sft`: `sft=0.0217`, `1,415.6s` (`1.092 s/ex`)
- `ctrl_w0`: `sft=0.0250`, `rank=0.3326`, `both=0.9151`, `min_gap=0.5125`, `2,531.6s` (`3.91 s/pair`)
- `paired_w01`: `sft=0.0362`, `rank=0.1612`, `both=0.9213`, `min_gap=1.4926`, `4,100.3s` (`6.33 s/pair`)
- `paired_w025`: `sft=0.0561`, `rank=0.1371`, `both=0.9306`, `min_gap=1.9398`, `3,871.9s` (`5.98 s/pair`)

## Honest Causal Takeaways
1. **Minimal-pair data curation is the primary driver on cross-domain `negation_scope` & `all_six`:** At exact matched example count (`1,296`) and step count (`162`), switching from single-side `unpaired_sft` to minimal-pair batches (`ctrl_w0` / `paired_w01` / `paired_w025`) lifts zero-shot Calendar `negation_scope` from `8/12` to **`12/12` (100% across all 3 paired arms)** and `all_six` from `9/20` to `12-13/20` (`+15..+20 pp`, underpowered for `p < 0.05` at `N=20` families, requiring a sealed `>=200`-family test set).
2. **Ranking loss sweet spot (`w=0.1` over `w=0.25`):** Adding `pair_loss` at `w=0.1` (`paired_w01`) achieves the best overall profile: `113/120` (`0/30` `fm`) on unseen `timers` and `110/120` (`17/20` Tatar `both_sides`, `0` invalid) on zero-shot Calendar (`2.9x` larger preference margin `1.49 vs 0.51`). Pushing `w=0.25` increases `min_gap` to `1.94` and preserves `0/30` `timers fm` and `12/12` `scope`, but slightly over-regularizes Calendar total accuracy (`102/120`, `2` invalid) - a classic inverted-U peaking at `w=0.1`.
