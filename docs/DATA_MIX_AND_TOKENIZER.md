# Ameli-Zero Data Mix & Sovereign Tokenizer

## 1. Verified Ungated Parquet Sources (Stage 0)

Every dataset below is public, ungated, API-verified to contain a raw `"text"` column, and downloaded directly from Hugging Face Parquet shards into ephemeral `/tmp/raw_parquets/` (`2.47 TB` free on Kaggle TPU `v5litepod-8`).

| Alias | Hugging Face Repo | Subset / Split | Approx. Full Size | Role |
| :--- | :--- | :--- | ---: | :--- |
| `ru_train` | `HuggingFaceFW/fineweb-2` | `data/rus_Cyrl/train` (440 shards) | `1,987.55 GB` | Russian web pretrain |
| `ru_val` | `HuggingFaceFW/fineweb-2` | `data/rus_Cyrl/test` (1 shard) | official test | Frozen Russian val |
| `ru_wiki` | `wikimedia/wikipedia` | `20231101.ru` (21 shards) | `4.88 GB` | Russian encyclopedia |
| `tt_train` | `HuggingFaceFW/fineweb-2` | `data/tat_Cyrl/train` (1 shard) | `0.51 GB` | Tatar Cyrillic pretrain |
| `tt_val` | `HuggingFaceFW/fineweb-2` | `data/tat_Cyrl/test` (1 shard) | official test | Frozen Tatar val |
| `tt_wiki` | `wikimedia/wikipedia` | `20231101.tt` (2 shards) | `0.13 GB` | Tatar encyclopedia |
| `en_edu` | `HuggingFaceFW/fineweb-edu` | `sample/10BT` (14 shards) | `28.52 GB` | Educational English |
| `en_cosmo` | `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` (104 shards) | `122.36 GB` | Synthetic textbooks |
| `code_web` | `OpenCoder-LLM/opc-fineweb-code-corpus` | `data` (510 shards) | `147.95 GB` | Filtered code web |
| `code_algo` | `OpenCoder-LLM/opc-annealing-corpus` | `algorithmic_corpus` | ungated | Algorithmic code |
| `code_snip` | `OpenCoder-LLM/opc-annealing-corpus` | `synthetic_code_snippet` | ungated | Clean code snippets |
| `math` | `HuggingFaceTB/finemath` | `finemath-4plus` (64 shards) | `18.37 GB` | High-quality math |

## 2. Domain Weights

| Domain | Tokenizer Training (`~250 MB` UTF-8) | Pretraining Mix (Stage 0 Pilot `240M` tok) |
| :--- | ---: | ---: |
| **Russian (`RU`)** | `80 MB` (`32%`) | `32%` |
| **English (`EN`)** | `55 MB` (`22%`) | `25%` (`17%` FineWeb-Edu + `8%` Cosmopedia-v2) |
| **Code** | `50 MB` (`20%`) | `23%` (`10%` opc-web + `6.5%` algo + `6.5%` snippets) |
| **Math** | `20 MB` (`8%`) | `12%` (`finemath-4plus`) |
| **Tatar (`TT`)** | `45 MB` (`18%`, oversampled) | `8%` (`fineweb-2 tat_Cyrl`) |

### Deliberate Tatar Oversampling in Tokenizer
Low-resource agglutinative Turkic languages in Cyrillic (`Әә Өө Үү Җҗ Ңң Һһ`) suffer extreme fragmentation under English-centric or general multilingual tokenizers. Oversampling Tatar to `18%` of the `250 MB` BPE corpus reserves dedicated Cyrillic-Tatar morphological subwords inside the compact `49,152` vocabulary, reducing sequence lengths and improving effective context window and generation speed.

## 3. Strict Zero-Leak Validation Policy

- `val_ru.bin` and `val_tt.bin` are built **exclusively** from the official `HuggingFaceFW/fineweb-2` `test` splits.
- For `en_edu`, `code_web`, and `math`, the **first `6,000` documents** of shard `0` are strictly reserved for validation (`val_en.bin`, `val_code.bin`, `val_math.bin`) and skipped by BOTH tokenizer training and pretraining buffers.
- Target validation size: `512` sequences x `4,096` tokens = `2,097,152` tokens (`4 MB` `uint16`) per domain (`20 MB` total), frozen across ALL future `Ameli-Zero` stages and model architectures for exact apples-to-apples comparisons.
- All documents append `<|endoftext|>` (`EOS_ID = 0`).

## 4. Tokenizer Integrity & Fertility Protocol

Mandatory Stage 0 automated assertions:
1. `vocab_size == 49,152` and exact ID mapping for special tokens `0..31`.
2. Lossless round-trip (`decode(encode(x)) == x`) across Russian, Tatar extended Cyrillic (`Әә Өө Үү Җҗ Ңң Һһ`), English, Python code, and numeric strings.
3. Single-digit `\p{N}` splitting (`len(encode("2026")) == 4`).
4. Cross-tokenizer fertility comparison (`chars/token` and `bytes/token` on `2,000` held-out docs per domain) against **`Qwen/Qwen3-4B` (`151K`)** and **`openai-community/gpt2` (`50K`)**, recorded in `tokenizer_report.json`.

## 5. Confidentiality & Safety Gate

Zero private, customer, corporate, or internal datasets are used. All source URLs are public, ungated, permissive open research corpora. Every Kaggle kernel enforces `"is_private": "true"` until audited release.
