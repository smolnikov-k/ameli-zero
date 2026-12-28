# `Ameli-Zero-1B v0.1` 262M-Token Milestone (`bd06f96`, `step=1000`, `262.14M` tokens)

Clean leak-free continuation of `Ameli-Zero-1B v0.1` (`994,158,080` backbone + `33,431,296` `MTP-1`, `354` HF `Qwen3ForCausalLM` tensors, sovereign `49,152` BPE) on live Colab `L4` (`22.0 GiB`, `torch 2.14.1+cu130`, `100%` GPU-resident) via second consecutive exact-stream resume (`step=554 -> 1000`, `446` steps, `30,270.7s` = `8.41 h`).

## Throughput & Second Exact-Stream Resume Verification
- Resumed from `step=554` (`145,227,776` tokens) with bit-exact `EVAL step=554` parity (`ru=4.3477 | tt=4.7977 | en=4.1796 | code=4.2495 | math=3.1632`) and exact chunk SHA-256 verification across stream chunks.
- Steady throughput across `446` consecutive steps: **`3,951 - 3,956 tok/s`** (`dt=66.3 - 66.4s` per `262,144`-token step, `peak=17.35 GiB / 22.0 GiB`, `0` OOM, `0` crashes).
- Landed cleanly at **`step=1000`** (`262,144,000` tokens; `chunk_id=4`, `seq_offset=12096`, `chunk_sha256=bfbd1d713b31...`).
- Final logged training step (`step=1000`): `ce=3.0637`, `mtp=3.3449`, `gn=0.666`, `lr_m=1.00e-03`.

## Frozen 5-Domain Leak-Free Validation Curve (`step=0 -> 1000`, `64` seqs/domain)

| Step | Tokens Seen | `ru` loss (ppl) | `tt` loss (ppl) | `en` loss (ppl) | `code` loss (ppl) | `math` loss (ppl) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.0M` | `11.0958` (`65,896`) | `11.0982` (`66,049`) | `11.1099` (`66,832`) | `11.1046` (`66,479`) | `11.1117` (`66,951`) |
| `50` | `13.1M` | `8.7988` (`6,627`) | `9.2149` (`10,046`) | `8.0370` (`3,093`) | `8.1678` (`3,526`) | `7.7125` (`2,236`) |
| `100` | `26.2M` | `7.1609` (`1,288`) | `7.5641` (`1,928`) | `6.7133` (`823`) | `6.8271` (`923`) | `6.3383` (`566`) |
| `200` | `52.4M` | `6.1095` (`450`) | `6.2255` (`505`) | `5.8592` (`350`) | `5.9693` (`391`) | `5.3157` (`204`) |
| `300` | `78.6M` | `5.5823` (`266`) | `5.7211` (`305`) | `5.2897` (`198`) | `5.3704` (`215`) | `4.6665` (`106`) |
| `400` | `104.9M` | `5.0375` (`154`) | `5.3369` (`208`) | `4.7910` (`120`) | `4.8911` (`133`) | `4.0147` (`55`) |
| `500` | `131.1M` | `4.5933` (`98.8`) | `5.0144` (`150.6`) | `4.3487` (`77.4`) | `4.4282` (`83.8`) | `3.3745` (`29.2`) |
| `554`* (`HF`) | `145.2M` | `4.3478` (`77.3`) | `4.7978` (`121.2`) | `4.1797` (`65.4`) | `4.2495` (`70.1`) | `3.1633` (`23.7`) |
| `600` | `157.3M` | `4.2147` (`67.7`) | `4.6279` (`102.3`) | `4.0773` (`59.0`) | `4.1535` (`63.7`) | `3.0553` (`21.2`) |
| `700` | `183.5M` | `3.9653` (`52.7`) | `4.4413` (`84.9`) | `3.9083` (`49.8`) | `4.0127` (`55.3`) | `2.9140` (`18.4`) |
| `800` | `209.7M` | `3.8284` (`46.0`) | `4.2782` (`72.1`) | `3.7948` (`44.5`) | `3.9109` (`49.9`) | `2.8018` (`16.5`) |
| `900` | `235.9M` | `3.7334` (`41.8`) | `4.1864` (`65.8`) | `3.7112` (`40.9`) | `3.8354` (`46.3`) | `2.7016` (`14.9`) |
| **`1000`* (`HF`)** | **`262.1M`** | **`3.6547` (`38.7`)** | **`4.1176` (`61.4`)** | **`3.6434` (`38.2`)** | **`3.7747` (`43.6`)** | **`2.6274` (`13.8`)** |

*\*`step=554` (`val_mean_loss=4.14763`, `val_mean_ppl=63.28`) and `step=1000` (`val_mean_loss=3.56357`, `val_mean_ppl=35.29`, `-0.584` mean loss) evaluated directly via stock Hugging Face `transformers` `AutoModelForCausalLM.from_pretrained` (`eval_ameli_zero_base.py`, `354/354` tensors loaded cleanly in `bf16`, parity within `<= 0.0001` vs inline training eval).*

## Live Greedy Base-Model Probes (`step=1000`, `262.1M` tok, `temp=0`, `eval_base_s1000.json`)
At `0.26` tokens/param (`262.1M` tok), greedy decoding still exhibits early-pretrain repetition loops on open-ended prose, while showing clear structural gains over `step=554`:
- `code_bsearch`: jumped from a stub loop at `s554` to genuine binary-search midpoint logic (`while lo < hi: mid = (lo + hi) // 2; if nums[mid] < target: left = mid + 1; else: right = mid; return left`).
- `tt_kazan`: `"Казан - Татарстан Республикасының башкаласы, ул Идел елгасы"` -> `" буенда урнашкан"` (grammatically and geographically accurate Tatar Cyrillic phrase "is located along the Volga river", before falling into a digit repetition loop).
- `en_science`: coherent English physics clause (`"is not directly proportional to temperature. The temperature of the gas is 100 degrees Fahrenheit."`).

## Google Drive Archive (`Ameli-Models/experiments/ameli-zero-1b-v01-bd06f96-s1000`, folder `1qkUpZFdq6rCf_tF63vsWenONgZOZbLNx`)
- `model.safetensors` (`1.99 GB`, `354` BF16 HF tensors): `1LYkBxwLwlEDtCXjhQ1x0mUmL79EhnOZU` (`sha256: 1b8b789c623db86b...`)
- `state.safetensors` (`5.68 GB`, int8 Muon resume state): `1tGoDLvv0xKqJl48u_qsGx6rvR23xfXf-` (`sha256: 9b8efd8d70b25775...`)
- `eval_base_s1000.json`: `13fjR0s5O9ehVow6-d8An4GJVPynlNbh4`
- `ameli_zero_1b_cuda_report.json`: `1bS43KaTwWTFOEabAT0821jy-hRJKrrDK`
- `trainer_state.json`: `1WMnqBOQUAy5n43Yap6Zq5vuH8USM7dd_`
- `config.json`: `1rdU86-YW3mBLZ3yYRQ2bJwZbzn7Y7ZEL`
- `zero1b_bd06f96_s554_1000.log`: `1fEbk5een2VwlfT7GEXV_PcIuGMP1QQaZ`
