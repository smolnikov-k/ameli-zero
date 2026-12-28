# `Ameli-Zero-1B v0.1` Post-Warmup Milestone (`bd06f96`, `step=554`, `145.23M` tokens)

Clean leak-free continuation of `Ameli-Zero-1B v0.1` (`994,158,080` backbone + `33,431,296` `MTP-1`, `354` HF `Qwen3ForCausalLM` tensors, sovereign `49,152` BPE) on live Colab `L4` (`22.0 GiB`, `torch 2.14.1+cu130`, `100%` GPU-resident) via exact-stream resume (`step=100 -> 554`, `max_hours=8.5`, `30,668.6s`, `~14.6 CU`).

## Throughput & Exact-Stream Resume Verification
- Resumed from `step=100` (`26,214,400` tokens) with bit-exact `EVAL step=100` parity (`ru=7.1609 | tt=7.5641 | en=6.7133 | code=6.8271 | math=6.3383`) and exact chunk SHA-256 verification (`chunk=0..3`).
- Steady throughput across `454` consecutive steps: **`3,952 - 3,977 tok/s`** (`dt=66.0 - 66.3s` per `262,144`-token step, `peak=17.35 GiB / 22.0 GiB`, `0` OOM, `0` crashes).
- Completed full `500`-step WSD warmup (`lr_m` reached peak `1.00e-03`) and saved cleanly at `step=554` (`145,227,776` tokens; `chunk_id=2`, `seq_offset=9408`, `chunk_sha256=6d70153cca16...`).
- Last logged training step (`step=550`): `ce=3.3204`, `mtp=3.5730`, `gn=0.667`, `lr_m=1.00e-03`.

## Frozen 5-Domain Leak-Free Validation Curve (`step=0 -> 554`, `64` seqs/domain)

| Step | Tokens Seen | `ru` loss (ppl) | `tt` loss (ppl) | `en` loss (ppl) | `code` loss (ppl) | `math` loss (ppl) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.0M` | `11.0958` (`65,896`) | `11.0982` (`66,049`) | `11.1099` (`66,832`) | `11.1046` (`66,479`) | `11.1117` (`66,951`) |
| `50` | `13.1M` | `8.7988` (`6,627`) | `9.2149` (`10,046`) | `8.0370` (`3,093`) | `8.1678` (`3,526`) | `7.7125` (`2,236`) |
| `100` | `26.2M` | `7.1609` (`1,288`) | `7.5641` (`1,928`) | `6.7133` (`823`) | `6.8271` (`923`) | `6.3383` (`566`) |
| `200` | `52.4M` | `6.1095` (`450`) | `6.2255` (`505`) | `5.8592` (`350`) | `5.9693` (`391`) | `5.3157` (`204`) |
| `300` | `78.6M` | `5.5823` (`266`) | `5.7211` (`305`) | `5.2897` (`198`) | `5.3704` (`215`) | `4.6665` (`106`) |
| `400` | `104.9M` | `5.0375` (`154`) | `5.3369` (`208`) | `4.7910` (`120`) | `4.8911` (`133`) | `4.0147` (`55`) |
| `500` | `131.1M` | `4.5933` (`98.8`) | `5.0144` (`150.6`) | `4.3487` (`77.4`) | `4.4282` (`83.8`) | `3.3745` (`29.2`) |
| **`554`* (`HF`)** | **`145.2M`** | **`4.3478` (`77.3`)** | **`4.7978` (`121.2`)** | **`4.1797` (`65.4`)** | **`4.2495` (`70.1`)** | **`3.1633` (`23.7`)** |

*\*`step=554` evaluated directly via stock Hugging Face `transformers` `AutoModelForCausalLM.from_pretrained` (`eval_ameli_zero_base.py`, `354/354` tensors loaded cleanly in `bf16`, `val_mean_loss=4.14763`, `val_mean_ppl=63.28`).*

## Live Greedy Base-Model Probes (`step=554`, `145.2M` tok, `temp=0`, `eval_base_s554.json`)
At `0.15` tokens/param (`145.2M` tok), greedy decoding still exhibits early-pretrain repetition loops, while already showing domain-aligned syntax across all 5 domains:
- `tt_kazan`: `"Казан - Татарстан Республикасының башкаласы, ул Идел елгасы"` -> `" буенда, мәчетләрдә..."` (accurate Tatar Cyrillic morphology `"буенда"` = "along the Volga")
- `code_bsearch`: `"def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n"` -> `"    while k >= 0:\n        if nums[i] == target:\n            continue..."` (valid Python control flow & indentation)
- `ru_science`: coherent Russian scientific clause structure (`"в ней содержится ... В этом случае, если..."`)

## Google Drive Archive (`Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s554`, folder `1EZQ_zBTRkNvvJxQaQqCpfBQ7b9M-PTvY`)
- `model.safetensors` (`1.99 GB`, `354` BF16 HF tensors): `1dL9DdC0fyVf--5uOxqtfGVN5D1vPtQew` (`sha256: 48758fc374d9e55e...`)
- `state.safetensors` (`5.68 GB`, int8 Muon resume state): `1UcKbcIdb2J84qe5wgydqY7oSzd2KgTXz` (`sha256: 29f1c6b5031b4b5d...`)
- `eval_base_s554.json`: `13tEvXcf295WP_vtYv4aegOTtrsCcMBOj`
- `ameli_zero_1b_cuda_report.json`: `1EKKIL_J6FqLxGNTu3ikW14mt8bODqaiP`
- `trainer_state.json`: `1YSW6eltMTKd6M-5DPBtE_nWQPZC61gFp`
- `config.json`: `1IUuJKcaJJfikZkKipKAglSYmHSJJx7YJ`
- `zero1b_bd06f96_s100_554.log`: `1Ro8klcRGhMSPQ6djvMfY90fwFU25TwQX`
