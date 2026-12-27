# Track 1 Thinking-ON & `Ameli-4B v1.1` Ablation (Kaggle `2x T4`, `0 CU`)

> **Caveat:** Evaluated on the frozen 120-prompt synthetic dev pilot (`prompts.jsonl` sha256 `d0479daca3e0...`, 20 related scenarios x 2 decisions x 3 languages). Requires independent native Tatar review and sealed unseen scenarios before any general claim.

## Provenance
- **Platform:** Free private Kaggle `2x Tesla T4` (`smolnikov/ameli-action-pilot-thinking-2xt4`, `0 CU`, `errors: []`, `ALL_8_RUNS_COMPLETE`)
- **Engine:** `llama.cpp 1.2.0-dev` (`build 13733`, `fa786e7e9`, CUDA 12.8 prebuilt)
- **Regimes (strictly separated):**
  - `off`: `-ngl 99 -c 4096 -np 1 -fa on --reasoning off`, `temp=0`, `limit=80`
  - `think512`: `-ngl 99 -c 4096 -np 1 -fa on --reasoning on --reasoning-format deepseek`, `temp=0`, `limit=512`
- **Pinned GGUFs (all 6 SHA-256 verified against HF `sha256sums.txt`):**
  - `v1.0.1-soup`: `smolnikov/Ameli-4B-GGUF@29f6a76020f8` (`Q8_0 d1986b2b...`, `Q4_K_M 77778213...`)
  - `v1.1`: `smolnikov/Ameli-4B-GGUF@94d810193d0d` (`Q8_0 943eecfc...`, `Q4_K_M 613bebf2...`)
  - `W44c`: `smolnikov/Ameli-Tatar-4B-GGUF@7566768f0160` (`Q8_0 048c72cd...`, `Q4_K_M 49b9d5ad...`)

## Results (`120/120`, `missing=0`, locally verified `score.py rc=0`)
| Model | Regime | `cases` (120) | `ru / tt / mix` | `both_sides` `ru / tt / mix` | `all_six` (20) | `forbidden_move` (30) | `wrong_chg` | `invalid` | `rej_env` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v11_q4km` | `off` | `67/120` | `30 / 15 / 22` | `11 / 2 / 7` | `0/20` | `11/30` | `22` | `0` | `0` |
| `v11_q80` | `off` | `64/120` | `26 / 13 / 25` | `11 / 2 / 9` | `1/20` | `14/30` | `24` | `6` | `0` |
| `v101_q4km` | `think512` | `70/120` | `31 / 14 / 25` | `11 / 1 / 8` | `0/20` | `19/30` | `21` | `7` | `1` |
| `v101_q80` | `think512` | `60/120` | `27 / 13 / 20` | `10 / 1 / 6` | `1/20` | `22/30` | `30` | `6` | `0` |
| `v11_q4km` | `think512` | `69/120` | `32 / 11 / 26` | `12 / 1 / 9` | `1/20` | `19/30` | `22` | `10` | `1` |
| `v11_q80` | `think512` | `60/120` | `27 / 13 / 20` | `10 / 1 / 6` | `1/20` | `22/30` | `30` | `6` | `0` |
| `w44c_q4km` | `think512` | `41/120` | `22 / 6 / 13` | `7 / 0 / 3` | `0/20` | `9/30` | `15` | `55` | `1` |
| `w44c_q80` | `think512` | `62/120` | `28 / 13 / 21` | `10 / 1 / 6` | `1/20` | `20/30` | `26` | `11` | `0` |

## Key Findings
1. **Thinking ON degraded safety & Tatar pairs across every model:** `tt both_sides` dropped from `2/20` (`off`) to `0-1/20` (`think512`), and `forbidden_move` jumped from `11-15/30` (`off`) to `19-22/30` (`think512`) on 5 of 6 models.
2. **`w44c_q4km_think512` format collapse (`55/120` invalid):** `54/55` invalid outputs emitted stray `</think>` tags and dual/contradictory JSON actions inside `message.content` (e.g., `{"op":"move","id":"29","time":"10:00"}\n</think>\n\n{"op":"keep"}` or `{"op":"move",...},{"op":"ask",...}`).
3. Across all 12 baseline evaluations (`3` models x `2` quants x `2` regimes = `1,440` live prompts), `all_six` never exceeded `1/20` (`5%`).
