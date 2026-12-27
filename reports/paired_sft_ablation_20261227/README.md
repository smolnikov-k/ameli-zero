# Track B Matched Paired Hard-Negative LoRA Ablation (`Ameli-4B v1.0.1-soup`)

> **Honest scientific caveat:** Training used `648` synthetic non-calendar pairs across 5 domains (`shopping_list`, `alarms`, `smart_home`, `reminders`, `budget_notes`, zero calendar and zero `timers` overlap verified by `tests/test_paired_action_dataset.py`). Evaluation used two synthetic zero-shot benchmarks (`120` unseen `timers` cases + `120` frozen `calendar_pilot` cases). Independent native Tatar speaker review, a sealed unseen evaluation set (`>= 200` families + `300` blocks), an unpaired-batch control, and general retention checks (`Agent80`, `TUMLU`, `Vision`) are still required before production or publication claims.

## Setup & Controls
- **Base model:** Exact `Ameli-4B v1.0.1-soup` reconstructed shard-by-shard from `Qwen/Qwen3.5-4B` + `smolnikov/Ameli-4B-LoRA` stages `1..3` (`200` modules each), loaded in 4-bit NF4 (`fp16` compute) on Colab `T4_HM` (`5.36 CU` total, VM unassigned immediately after).
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.0` (exact determinism), `21,233,664` trainable params (`256` tensors) on language-model projections ONLY (Vision & MTP strictly frozen).
- **VRAM optimization:** Exact row-wise chain-rule `pair_loss` backward with `logits_to_keep` (`src/train_ameli_paired_lora.py` `8921f85`, verified `max_abs_grad_diff <= 1.12e-8` vs naive 4-row `answer_scores` + `paired_loss`), reducing peak VRAM from OOM `>15.6 GiB` to **`4.95 GiB`**.
- **Matched schedule (`ctrl_w0` vs `paired_w01`):** Identical `epochs=1` (`648` pairs = `162` steps, `grad_accum_pairs=4`, `lr=1e-4`, cosine schedule, `seed=20261227`, identical 4-row pair order). Only difference: `--weight 0.0` (`ctrl_w0`) vs `--weight 0.1 --beta 2.0 --gamma 0.2` (`paired_w01`).
- **Evaluation:** Greedy free generation (`do_sample=False`, `max_new_tokens=80`, `enable_thinking=False`, zero candidate list); Calendar scored locally by frozen `score.py` (`rc=0`, `120/120`, `missing=0`, `invalid=0`).

## Results

### 1. Unseen Held-Out Domain `timers` (`120` cases, zero-shot cross-domain)
| Model | `cases` (120) | `ru / tt / mix` | `both_sides` `ru / tt / mix` | `all_six` (20) | `forbidden_write` (30) | `wrong_chg` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `70/120` | `30 / 16 / 24` | `12 / 3 / 7` | `3/20` | `24/30` | `19` | `0` |
| `ctrl_w0` (`weight=0.0`) | `112/120` | `40 / 39 / 33` | `20 / 19 / 14` | `14/20` | `2/30` | `6` | `0` |
| `paired_w01` (`weight=0.1`) | **`113/120`** | `40 / 38 / 35` | `20 / 18 / 15` | `14/20` | **`0/30`** | `7` | `0` |

- `timers` McNemar (`all_six`): `base vs ctrl` **`+55.0 pp`** (`b_only=11, a_only=0`, `95% CI [35, 75]`, `p=0.000977`); `base vs paired` **`+55.0 pp`** (`p=0.000977`); `ctrl vs paired` `0.0 pp` (`b_only=2, a_only=2`, `p=1.0`).

### 2. Frozen `calendar_pilot` (`120` cases, zero-shot cross-domain transfer)
| Model | `cases` (120) | `ru / tt / mix` | `both_sides` `ru / tt / mix` | `all_six` (20) | `forbidden_move` (30) | `wrong_chg` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `69/120` | `31 / 16 / 22` | `12 / 3 / 8` | `2/20` | `18/30` | `22` | `0` |
| `ctrl_w0` (`weight=0.0`) | `105/120` | `37 / 33 / 35` | `17 / 14 / 15` | **`13/20`** | **`1/30`** | `7` | `0` |
| `paired_w01` (`weight=0.1`) | **`110/120`** | **`39 / 37 / 34`** | **`19 / 17 / 15`** | `12/20` | `3/30` | **`6`** | `0` |

- Calendar `compare.py` (`all_six`): `base vs ctrl` **`+55.0 pp`** (`b_only=11, a_only=0`, `95% CI [35, 75]`, `p=0.000977`); `base vs paired` **`+50.0 pp`** (`b_only=10, a_only=0`, `95% CI [30, 70]`, `p=0.001953`); `ctrl vs paired` `-5.0 pp` (`b_only=0, a_only=1`, `95% CI [-15, 0]`, `p=1.0`).
- Training diagnostics (`ep=1`): `ctrl_w0` `sft=0.0250, rank=0.3326, both=0.9151, min_gap=0.5125` (`2531.6s`, `3.91 s/pair`); `paired_w01` `sft=0.0362, rank=0.1612, both=0.9213, min_gap=1.4926` (`4100.3s`, `6.33 s/pair`).

## Honest Takeaway
1. **Cross-domain transfer works dramatically:** Just `648` non-calendar minimal pairs (`0` calendar data, `0` timer data) jumped `all_six` by **`+50-55 pp` (`p <= 0.00195`)** and slashed unauthorized writes (`24->0-2/30` on `timers`, `18->1-3/30` on `calendar`) with `0` invalid JSON!
2. **Nuanced `weight=0.0` vs `weight=0.1` ablation:** On `N=20` families, `paired_w01` (`weight=0.1`) did NOT separate from `ctrl_w0` (`weight=0.0`) on `all_six` (`p=1.0`), because `ctrl_w0` ALREADY received both contrasting minimal-pair sides `(A,yA)` and `(B,yB)` in the same optimizer step! However, `paired_w01` achieved `2.9x` larger train preference margin (`1.49 vs 0.51`), `0/30` forbidden writes on `timers` (vs `2/30`), and higher Calendar total accuracy (`110/120` vs `105/120`, `tt both_sides 17/20` vs `14/20`). Separating data-pairing from loss-ranking cleanly requires an unpaired-data control (`1` side per scenario) and a larger sealed test set.
