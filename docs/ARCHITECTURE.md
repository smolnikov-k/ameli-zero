# Ameli-Zero Architecture & Training Specification

All dimensions are multiples of `128` to maximize TPU `v5e` MXU utilization (`128x128` systolic array) and NVIDIA Tensor Core throughput. Both models use exact Hugging Face weight orientations `(out_dim, in_dim)` and split-half RoPE with **QK-Norm before RoPE**, so exported `model.safetensors` files load natively in `transformers`, `vLLM`, and `llama.cpp` with zero permutation.

## 1. Exact Model Geometries

### 1.1 `Ameli-Zero-1B v0.1` (`Qwen3ForCausalLM` - Dense Baseline)

| Hyperparameter | Value | Notes |
| :--- | ---: | :--- |
| `vocab_size` | `49,152` | `384 * 128`, fits in `uint16` |
| `hidden_size` (`H`) | `1,536` | `12 * 128` |
| `num_hidden_layers` (`L`) | `32` | `4` complete layers per chip on TPU `v5e-8` |
| `num_attention_heads` (`Hq`) | `12` | `q_dim = 1,536` |
| `num_key_value_heads` (`Hkv`) | `4` | `kv_dim = 512` (GQA 3:1) |
| `head_dim` (`D`) | `128` | `q_norm` and `k_norm` applied per head before RoPE |
| `intermediate_size` (`F`) | `4,864` | `38 * 128` (SwiGLU) |
| `rms_norm_eps` | `1e-6` | Computed in `fp32` |
| `rope_theta` | `1,000,000.0` | HF split-half (`[:64]`, `[64:]`) |
| `max_position_embeddings` | `4,096` | Stage 2 YaRN cooldown extends to `16,384` |
| `tie_word_embeddings` | `True` | `embed_tokens` tied with `lm_head` |

Exact parameter count:
- Per layer: `q(2,359,296) + k(786,432) + v(786,432) + o(2,359,296) + gate(7,471,104) + up(7,471,104) + down(7,471,104) + norms(3,328) = 28,708,096`
- 32 layers: `918,659,072`
- Tied `embed_tokens`: `49,152 * 1,536 = 75,497,472`
- `final_norm`: `1,536`
- **Total: `994,158,080` (`994.16M`) parameters**

### 1.2 `Ameli-Zero-3B-A0.8B v0.1` (`Qwen3MoeForCausalLM` - Flagship Sparse MoE)

| Hyperparameter | Value | Notes |
| :--- | ---: | :--- |
| `vocab_size` | `49,152` | Identical tokenizer to `1B` for controlled science |
| `hidden_size` (`H`) | `1,536` | Identical residual width |
| `num_hidden_layers` (`L`) | `25` | Layer `0` dense (`mlp_only_layers=[0]`), layers `1..24` MoE |
| `decoder_sparse_step` | `1` | Every layer `>= 1` uses sparse MoE (`24` MoE layers = `3/chip` on `v5e-8`) |
| `num_attention_heads` (`Hq`) | `12` | `q_dim = 1,536` |
| `num_key_value_heads` (`Hkv`) | `4` | `kv_dim = 512` (GQA 3:1) |
| `head_dim` (`D`) | `128` | `q_norm` and `k_norm` before split-half RoPE |
| `intermediate_size` (layer 0) | `4,864` | Dense warmup FFN layer `0` |
| `num_experts` (`E`) | `32` | Fine-grained experts per MoE layer |
| `num_experts_per_tok` (`K`) | `6` | Top-6 routing per token |
| `moe_intermediate_size` (`F_e`) | `768` | `6 * 128` (SwiGLU per expert) |
| `norm_topk_prob` | `True` | Renormalize top-K unbiased softmax weights |
| `tie_word_embeddings` | `True` | Tied `embed_tokens` / `lm_head` |

Exact parameter count:
- Shared embeddings + `final_norm`: `75,499,008` (`75.50M`)
- Attention + norms per layer (`25` layers): `6,294,784 * 25 = 157,369,600` (`157.37M`)
- Layer `0` dense SwiGLU (`3 * 1536 * 4864`): `22,413,312` (`22.41M`)
- One expert SwiGLU (`3 * 1536 * 768`): `3,538,944` (`3.54M`)
- Router per MoE layer (`32 * 1536`): `49,152`
- Total MoE FFN (`24 * (32 * 3,538,944 + 49,152)`): `2,719,088,640` (`2,719.09M`)
- **Total params: `2,974,370,560` (`2,974.37M`, `~2.97B`)**
- Active MoE FFN per token (`24 * (6 * 3,538,944 + 49,152)`): `510,787,584` (`510.79M`)
- **Active params per token: `766,069,504` (`766.07M`, `~0.77B`)**

At `2.97B` total / `0.77B` active, `Ameli-Zero-3B-A0.8B` holds **2.99x** the total parameters of `Ameli-Zero-1B` while consuming **22.9% fewer FLOPs per token**!

*(Note: verify `tie_word_embeddings=True` support in target `llama.cpp` `qwen3moe` converter during Stage 1 smoke; if untied `lm_head` is required, add `+75.5M` -> `3.05B` total / `0.84B` active with identical routing math.)*

## 2. Six Frontier Training Methods

### 2.1 Sovereign `49,152` Byte-Level BPE
- Lossless byte-level fallback (`normalizer = None`, `ByteLevel` pre-tokenizer & decoder).
- Qwen2/GPT-4 regex with **isolated single-digit `\p{N}`** splitting for clean arithmetic tokenization.
- Special tokens `0..31`: `<|endoftext|>` (`0`), `<|im_start|>` (`1`), `<|im_end|>` (`2`), `<|pad|>` (`3`), `<think>`/`</think>` (`4`/`5`), `<tool_call>`/`</tool_call>` (`6`/`7`), `<tool_response>`/`</tool_response>` (`8`/`9`), `<|reserved_10|>`..`<|reserved_31|>`.

### 2.2 Muon (Moonlight Scaling) + AdamW
- **2D Transformer linear matrices** (`q, k, v, o, gate, up, down`; in MoE also expert `gate, up, down` matrices): updated by **Muon** with Nesterov momentum (`beta = 0.95`, stored in `bf16` for `1B` or blockwise `int8` for `3B-A0.8B`), 5-step quintic Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315` in `bf16`), Moonlight RMS-matching scale:
  ```text
  adj = 0.2 * sqrt(max(out_dim, in_dim))
  W <- W * (1 - lr_muon * wd) - lr_muon * adj * NS5(U)
  ```
- On TPU `v5e-8`, stacked layer tensors `(L, ...)` are sharded along axis `0` (`PartitionSpec('fsdp', ...)`), so `jax.vmap(newton_schulz_5)` executes **purely locally per chip** with zero cross-chip communication!
- **Embeddings, 1D RMSNorms, and MoE routers**: updated by `fp32` **AdamW** (`beta1=0.9, beta2=0.95, eps=1e-8`, `wd=0.1` on embeddings, `wd=0.0` on norms/routers).

### 2.3 DeepSeek-V3 Aux-Loss-Free Load Balancing (`Ameli-Zero-3B-A0.8B`)
Instead of a gradient-polluting auxiliary balance loss:
1. Compute unbiased affinities `s = softmax(router_logits, axis=-1)` in `fp32`.
2. Select top-`K` experts using biased scores `s_biased = s + e_bias` (`e_bias` is non-differentiable per-layer vector of shape `[E]`).
3. Gate expert outputs using the **unbiased** weights at those selected indices, renormalized to sum to `1.0`.
4. After each step, update `e_bias += gamma * sign(target_load - actual_load)` (`gamma = 1e-3`, zeroed during final cooldown).
5. Apply light router z-loss `1e-3 * mean(logsumexp(router_logits)^2)` for numerical stability.

At inference time, `e_bias` can be dropped or fused cleanly without adding any custom op, maintaining native `Qwen3MoeForCausalLM` compatibility.

### 2.4 Multi-Token Prediction (`MTP-1`)
During pretraining, an auxiliary lightweight prediction block (`1` transformer layer + RMSNorm projecting `[h_t, emb(x_{t+1})]` -> `h'_{t+1}`) predicts `x_{t+2}` with weight `lambda_mtp = 0.2`:
```text
L_total = L_ce(t+1) + 0.2 * L_ce_mtp(t+2) + 1e-4 * L_z_logit (+ 1e-3 * L_z_router for MoE)
```
This increases gradient density per token and prepares native `MTP` speculative decoding weights.

### 2.5 WSD (Warmup-Stable-Decay) & `4K -> 16K` YaRN Cooldown
- **Warmup:** linear ramp over `200` (`1B` smoke) to `2,000` (`3B-A0.8B`) steps.
- **Stable:** constant peak LR allowing seamless checkpoint branching and continual token ingestion across weekly TPU sessions without re-warming.
- **Decay (Cooldown):** sharp cosine/linear decay over final `10-15%` of tokens on higher-quality filtered data (textbooks, math, code, curated RU/TT), optionally branching into `16K` context via YaRN RoPE scaling.

### 2.6 Cross-Accelerator Safetensors Handoff & Blockwise `int8` State
Kaggle `/kaggle/working` enforces a `19.5 GB` output cap. For `Ameli-Zero-3B-A0.8B` (`2.97B` params):
- `fp32` master weights: `~11.90 GB`
- Blockwise `int8` Muon momentum (`group=128` + `fp16` scales): `~2.90 GB` (vs `5.8 GB` in `bf16` or `11.6 GB` in `fp32`!)
- `fp32` AdamW `m, v` (embed + norms + routers only): `~0.61 GB`
- **Total portable resume state: `~15.41 GB`** (fits safely inside `19.5 GB`!)
- Portable HF `BF16` inference export: **`~5.95 GB`**.

Using raw standard `.safetensors` headers + JSON cursor manifests allows resuming **identically** between Kaggle TPU `v5e-8` (JAX) and Colab GPUs (`L4`/`A100`/`H100`).
