# `Ameli-Zero-1B v0.1` Clean Post-P0-Fix Baseline (`bd06f96`, `step=100`, `26.21M` tokens)

Clean from-scratch dense baseline (`994,158,080` backbone + `33,431,296` `MTP-1`, `354` HF `Qwen3ForCausalLM` tensors, sovereign `49,152` BPE) trained on live Colab `L4` (`22.0 GiB`, `torch 2.14.1+cu130`, `100%` GPU-resident) with **fresh state** and all P0/P1 audit fixes (`bd06f96`):
- Single `inv_ga` gradient scaling (`scaled_backward_once_v2`)
- Zero validation leakage (shard `0` permanently excluded for multi-shard `en_edu`, `code_web`, `math`)
- Exact stream-state checkpointing (`chunk_id=0`, `seq_offset=6400`, `chunk_sha256=84e6bcbeb397...`)
- Matched global batch & chunk protocol (`--global-batch-seqs 64 --microbatch 2 --unckpt-every 3 --chunk-tokens 50000000 --warmup-steps 500 --decay-steps 0 --lr-muon 1e-3 --lr-adam 3e-4 --eval-seqs 64`)

## Throughput & Resource Footprint (Colab `L4`)
- Steady throughput: **`3,969 tok/s`** (`dt=66.0s` per `262,144`-token step, `peak=17.36 GiB / 22.0 GiB`, `0` OOM)
- Total elapsed (`step=0 -> 100`, `26,214,400` tokens): **`6,960.1s`** (`1.93 h`, `~3.3 CU`)
- Train metrics at `step=100`: `ce=6.5220`, `mtp=8.4542`, `gn=1.934`, `lr_m=2.00e-04`

## Frozen 5-Domain Leak-Free Validation Curve (`step=0 -> 50 -> 100`)

| Domain | `step=0` loss / ppl | `step=50` loss / ppl (`13.1M`) | `step=100` loss / ppl (`26.2M`) | Delta (`0 -> 100`) |
| :--- | ---: | ---: | ---: | ---: |
| `ru` | `11.09584` / `65,896.40` | `8.79884` / `6,626.56` | **`7.16086` / `1,288.01`** | `-3.935` |
| `tt` | `11.09815` / `66,049.03` | `9.21489` / `10,045.61` | **`7.56407` / `1,927.67`** | `-3.534` |
| `en` | `11.10993` / `66,831.59` | `8.03697` / `3,093.21` | **`6.71332` / `823.30`** | `-4.397` |
| `code` | `11.10464` / `66,478.77` | `8.16778` / `3,525.52` | **`6.82710` / `922.51`** | `-4.278` |
| `math` | `11.11171` / `66,950.63` | `7.71247` / `2,236.05` | **`6.33826` / `565.81`** | `-4.773` |

## Google Drive Archive (`Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s100`)
- `model.safetensors` (`1.99 GB`, `354` BF16 HF tensors): `149SOyTlAr021lGyA2SfnEEsVRXraNrxE` (`sha256: 042407839fff7dc8...`)
- `state.safetensors` (`5.68 GB`, int8 Muon resume state): `1p6vWRcYFOOW5yv4uA1H1nTICrVHQ1JbG` (`sha256: 8cc725bec306d214...`)
- `config.json`: `1Tf5q5QOaRyRmmdimnKt2NwbyXF6CtLVs`
- `trainer_state.json`: `1RauAIT2APoLRgJl0aKfQZy5DI9w3LEr1`
- `ameli_zero_1b_cuda_report.json`: `1rWk-7AQ8uEdsODfGntJo--kzpBbkVHLZ`
- `zero1b_bd06f96.log`: `1ubosDEzHAqHN4E2fKYmzKmDaVK-YxCHa`

## `Ameli-Zero-3B-A0.8B` (`bd06f96`) L4 Calibration Smoke (`3b_l4_smoke_report.json`)
- Before Arm 1, ran a bounded calibration smoke of `train_ameli_zero_3b_moe_cuda.py` (`bd06f96`, `2.974B` total / `766.1M` active, `cpu_offload=True`, `--global-batch-seqs 64 --microbatch 1 --unckpt-every 0`) on the same live `L4`:
  - `EVAL step=0`: `ru=11.0943 | tt=11.1074 | en=11.0890 | code=11.1069 | math=11.1265`
  - `step=1`: `ce=11.1205`, `mtp=11.1096`, `rz=14.15`, `gn=16.004`, `tok/s=800`, `dt=327.8s`, `peak=18.91 GiB / 22.0 GiB` (no crash; `~5x` slower than GPU-resident `1B` on 22 GiB L4 due to host-RAM offload of 3B fp32 master + optimizer states).
- Engineering conclusion: Keep `1B Dense` (`3,969 tok/s`) saturating `L4`, and reserve `3B-A0.8B` pretraining for GPU-resident `>= 40 GB` GPUs (`A100`/`H100`/`G4`) or TPU (`v5e-8`/`V6E1`).
