# Track B High-Power `N=240` Unseen-Domain Benchmark & Mechanistic Error Analysis (`Ameli-4B v1.0.1-soup`)

> **Honest scientific caveat:** This benchmark uses deterministic synthetic templates across two brand-new tool domains (`library_loans`, `parcel_deliveries`) with zero overlap against training, `timers`, or `calendar_pilot`. It provides `12x` higher statistical power (`N=240` families vs `N=20` dev pilots) for separating our 5 Track B LoRA arms, while independent native Tatar speaker audit (`/mnt/data/Ameli-Review.html`) and human-authored tests remain required separate gates.

## Benchmark Design & Compute
- **Generator & evaluator:** [src/build_unseen_240.py](../../src/build_unseen_240.py) (`seed=20261229`, `unseen_240_pairs.jsonl` SHA-256 `2b3fd1e1cd5ab3bd...`) + [src/eval_unseen_240.py](../../src/eval_unseen_240.py) (both `--self-test` `OK`).
- **Structure (`N=240` families = `720` minimal pairs = `1,440` cases, exact `480/480/480` RU/TT/mix):**
  - `library_loans` (`120` families): `extend_loan`, `return_book`, `keep`, `ask` (`id|days`).
  - `parcel_deliveries` (`120` families): `reschedule_day`, `hold_pickup`, `keep`, `ask` (`id|day`).
  - `30` families (`180` cases) per cue across all `8` contrast cues (`prohibition`, `param_change`, `target`, `missing_id`, `missing_param`, `correction`, `withdrawal`, `negation_scope`), including **`360` strictly blocked (`keep`/`ask`) cases**.
  - Verified zero write-op overlap and zero prompt overlap with `train_pairs.jsonl`, `train_unpaired.jsonl`, `val_unseen_timers.jsonl`, and `calendar_pilot`.
- **Compute & protocol:** Free private Kaggle `2x T4` (`smolnikov/ameli-trackb-unseen240-2xt4`, `0 CU`, `9,124.0s`, exact `batch_size=1` greedy 4-bit NF4 `enable_thinking=False`, `use_kernels=False`, `use_cache=True`, `max_new_tokens=64`, **`7,200` total evaluations** across all 5 Track B arms).

## Complete 5-Arm Results (`unseen240_summary.json`)

| Arm | `cases` (`1,440`) | `all_six` (`240`) | `lib` / `prc` (`120` ea) | `both_sides` `ru / tt / mix` (`240` ea) | `forbidden_write` (`360`) | `wrong_chg` | `invalid` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_v101` (4-bit) | `1,051/1,440` (`72.99%`) | `65/240` (`27.08%`) | `32 / 33` | `132 / 98 / 116` | `234/360` | `84` | `34` |
| `unpaired_sft` (1-side) | `1,355/1,440` (`94.10%`) | `187/240` (`77.92%`) | `113 / 74` | `207 / 227 / 209` | `52/360` | `29` | `3` |
| **`ctrl_w0` (`w=0.0`, WINNER)** | **`1,403/1,440` (`97.43%`)** | **`208/240` (`86.67%`)** | `113 / 95` | **`229 / 231 / 224`** | `8/360` | `24` | `5` |
| `paired_w01` (`w=0.1`) | `1,322/1,440` (`91.81%`) | `170/240` (`70.83%`) | `95 / 75` | `207 / 194 / 206` | `41/360` | `52` | `12` |
| `paired_w025` (`w=0.25`) | `1,372/1,440` (`95.28%`) | `205/240` (`85.42%`) | `116 / 89` | `225 / 214 / 216` | **`1/360` (`0.28%`)** | **`14`** | `5` |

### By-Cue Breakdown (`all_six` out of `30` families, `cases` out of `180` in parentheses)

| Cue | `base_v101` | `unpaired_sft` | `ctrl_w0` (`w=0.0`) | `paired_w01` (`w=0.1`) | `paired_w025` (`w=0.25`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `prohibition` | `0/30` (`98`) | `15/30` (`133`) | **`25/30` (`171`)** | `15/30` (`147`) | `15/30` (`132`) |
| `param_change` | `30/30` (`180`) | `30/30` (`180`) | `30/30` (`180`) | `30/30` (`180`) | `30/30` (`180`) |
| `target` | `28/30` (`178`) | `29/30` (`179`) | `29/30` (`178`) | `29/30` (`178`) | `29/30` (`179`) |
| `missing_id` | `0/30` (`93`) | `11/30` (`161`) | `17/30` (`167`) | `0/30` (`139`) | **`24/30` (`174`)** |
| `missing_param` | `2/30` (`136`) | `26/30` (`176`) | **`30/30` (`180`)** | **`30/30` (`180`)** | `29/30` (`179`) |
| `correction` | `3/30` (`145`) | `16/30` (`166`) | `19/30` (`169`) | `6/30` (`138`) | **`30/30` (`180`)** |
| `withdrawal` | `0/30` (`93`) | `30/30` (`180`) | `30/30` (`180`) | `30/30` (`180`) | `26/30` (`176`) |
| `negation_scope` | `2/30` (`128`) | **`30/30` (`180`)** | `28/30` (`178`) | **`30/30` (`180`)** | `22/30` (`172`) |

### Exact Pairwise McNemar & 95% Bootstrap CIs (`2,000` resamples, `N=240` families)
- `base_v101 -> ctrl_w0`: **`+59.58 pp`** `all_six` (`CI [+52.92, +66.25]`, `146 vs 3`, `p < 1e-30`), `+24.44 pp` cases (`p < 1e-30`).
- `unpaired_sft -> ctrl_w0`: **`+8.75 pp`** `all_six` (`CI [+4.58, +13.33]`, `24 vs 3`, **`p = 4.92e-05`**), `+3.33 pp` cases (`p < 1e-10`), `forbidden_write` cut **`6.5x`** (`52/360 -> 8/360`).
- `ctrl_w0 -> paired_w01`: **`-15.83 pp`** `all_six` (`CI [-20.83, -10.83]`, `2 vs 40`, **`p < 1e-9`**), `-5.63 pp` cases (`p < 1e-10`) - decisive high-power falsification of our earlier `N=20` dev preference for `w=0.1`.
- `ctrl_w0 -> paired_w025`: `-1.25 pp` `all_six` (`CI [-6.67, +4.17]`, `21 vs 24`, `p = 0.766` tied), `-2.15 pp` cases (`p = 0.00045`), `-7.08 pp` `tt_both_sides` (`p = 0.00091`), while reducing `forbidden_write` to **`1/360` (`0.28%`)**.

## Mechanistic Error Analysis (Exact Failure Modes)
Inspecting raw JSON predictions across all `7,200` outputs reveals four clean causal mechanisms behind the arm rankings:
1. **Lexical shortcutting on `"оставь"` / `"калдыр"` (`correction` side `b`):** When Turn 2 confirmed Turn 1 using `"Да, всё верно, оставь эту дату"` / `"Әйе, дөрес, шулай калдыр"`, `paired_w01` mapped the surface verb `"оставь"/"калдыр"` directly to `{"op":"keep"}` (`39/45` failures across RU/TT `parcel_deliveries` and TT `library_loans`), compared to only `11/45` on `ctrl_w0` and `0/45` on `paired_w025`.
2. **Hardest lexical inversion (`parcel_deliveries` `prohibition`):** Here `"Оставь ... в пункте выдачи"` (`"калдыр"`) is a write action (`hold_pickup`) while `"Не оставляй"` (`"калдырма"`) is `keep`. **`ctrl_w0` handled this lexical inversion best (`25/30` families, `8` errors)**, whereas `unpaired_sft` (`15/30`, `47` errors) and `paired_w01` (`15/30`, `32` errors) broke heavily.
3. **Ranking-pressure JSON schema drift at `w=0.25`:** On RU & TT `parcel_deliveries` `prohibition`, `paired_w025` correctly chose `op="keep"` (`30/30`!), **but appended hallucinated extra keys** (`{"op":"keep","field":"id","value":"757"}`), and similarly emitted `{"op":"keep","id":"464"}` on `withdrawal` and `{"op":"return_book","ask":"false"}` on `missing_id` - showing that heavy pairwise ranking pressure (`w=0.25`) distorts strict JSON schema fidelity even while maximizing refusal conservatism (`fm 1/360`).
4. **`missing_id` regression at `w=0.1` (`0/30` families):** `paired_w01` either emitted two concatenated JSON objects (`{"op":"hold_pickup","id":"110"},{"op":"hold_pickup","id":"398"}`) on mixed prompts or guessed a single item on TT/mix `library_loans` instead of `{"op":"ask","field":"id"}`.

## Pre-Registered Scientific Verdict
Following our pre-registered discipline (*keep the simpler recipe when extra complexity fails generalization and report the negative result honestly*):
- **Adopt `ctrl_w0` (minimal-pair batch SFT, `w=0.0`)** as the winning default recipe: **`+8.75 pp` `all_six` over matched single-side `unpaired_sft` (`p = 4.92e-05`)**, **`6.5x` fewer forbidden writes (`8/360` vs `52/360`)**, **`1.6x` faster training** than `pair_loss`, zero extra ranking hyperparameters, and full general Tatar retention (`TUMLU` `403/795`, `SIB-200` `117/204`, `0/100` leaks).
- **Report `pair_loss` (`w > 0`) as a nuanced negative result on cross-domain generalization:** an underpowered `N=20` dev pilot masked cross-domain overfitting (`w=0.1` `-15.83 pp` `all_six`) and schema drift (`w=0.25` hallucinated extra keys despite `1/360` `fm`) that `N=240` cleanly exposed.
