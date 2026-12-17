# KK-Beacon (KKK): O(1) Four-Echelon Memory Architecture for Hybrid Transformers

Reference PyTorch implementation and formal specification of **KK-Beacon** — an $O(1)$ memory and compute attention extension designed for hybrid architectures (`LiquidAI/LFM3-1.7B`).

## Architecture Overview

Instead of quadratic KV-cache growth over long contexts, KK-Beacon routes information across **four specialized memory echelons** unified per reading head (`16` heads, `head_dim = 128`, `GQA = 4:1`) **prior to** `gate_proj` and the shared `o_proj` bottleneck:

1. **Harbor (Гавань):** Non-decaying ($\gamma = 1.0$) 2nd-order triangular polynomial accumulator (`poly_dim = 96` $\rightarrow$ `4656` channels) dedicated to `system` directives and tool schemas.
2. **Fairway (Фарватер):** Native sliding-window `SDPA` (`n_ctx = 4096`, `--keep 0`) preserving exact local syntax and immediate dialogue context.
3. **Beacons (Маяки):** Discrete queue of `64` coherent `64`-token `FP32` KV anchors (`4096` KV total) selected via `SCORE_WIN = 32` angular novelty, `1D NMS`, and adaptive `Top-K Softmax` ($K(T_{\mathrm{sys}}) = \mathrm{clamp}(\lceil 160 \cdot T_{\mathrm{sys}} \rceil, 1, 64)$).
4. **Ocean (Океан):** Adaptive-decay 2nd-order triangular polynomial accumulator (`4656` channels, `4785` orthogonal channels per KV head) capturing long-horizon conversational flow.

## Repository Structure

* `ARCHITECTURE_SPECIFICATION.md` — Complete mathematical formulation, tensor shapes, GGUF schema, and C++/CUDA porting blueprint.
* `kkk_core/` — Modular reference PyTorch package (`config.py`, `poly_memory.py`, `beacon_queue.py`, `attention_wrapper.py`).
* `eval_kkk_benchmark.py` — Unit tests (`--unit`), cross-lingual Harbor recall (`--test1`), and multi-needle long-distance (`32K+`) benchmarks (`--test2`).
* `build_distill_cache.py` — Offline multilingual distillation cache generator with strict language and fact verification.
* `train_kkk_self_distill.py` — Two-phase `FP32` self-distillation trainer (`37,056` trainable parameters; base model weights frozen).
* `convert_kkk_to_gguf.py` — GGUF model exporter injecting `KKK` metadata and tensors into base `LFM3` GGUF files.

## Quick Start

```bash
# 1. Run modular unit tests (VocabRouter, Triangular PolyAccumulator, BeaconQueue)
python3 eval_kkk_benchmark.py --unit

# 2. Run cross-lingual Harbor & single-needle benchmark
python3 eval_kkk_benchmark.py --device auto --test1 --ctx 8192 --weights weights/lfm3_kkk_heads_best.pt

# 3. Run 32K+ multi-needle recall & memory benchmark
python3 eval_kkk_benchmark.py --device auto --test2 --ctx 32768 --weights weights/lfm3_kkk_heads_best.pt
```
