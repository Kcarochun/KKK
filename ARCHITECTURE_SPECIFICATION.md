# KKK Architecture Specification (v3.1 — Hybrid Tail-SDPA Beacons + Per-Head Poly Gates)

## 1. Overview
KKK augments global attention layers (`2, 6, 10, 14, 18, 22`) of `LiquidAI/LFM3-1.7B` with a multi-scale memory hierarchy while keeping `O(1)` memory growth over long contexts:
- **Farwater + Tail Beacons (`SDPA`):** local causal window (`fw`) concatenated with native token-level `K/V` slots from `BeaconQueue` (`read_tail_kv`), executed via `F.scaled_dot_product_attention(..., enable_gqa=True)` with deferred rotation (`60` Group A + `4` Group B) prior to new window/generation steps.
- **Harbor & Ocean (`PolyAccumulator`, `FP32`):** 2nd-order triangular polynomial accumulators (`poly_dim = 96 -> 4656` upper-triangular quadratic channels) for non-decaying system/tool context (`Harbor`) and adaptive-decay long-horizon user context (`Ocean`).
- **Pre-`o_proj` Per-Head Fusion:** `head_out = out_sdpa + sigmoid(harbor_gate) * out_harbor + sigmoid(ocean_gate) * out_ocean` (`[B, T, 16, 128]`), passed once through `gate_proj` and `o_proj`.

## 2. Precision Policy
- **CPU Training & Memory State:** strictly `FP32` (`BeaconQueue`, `Harbor`, `Ocean`, and `train_kkk_self_distill.py` use `torch.float32`; no `FP16`/`BF16` or software quantization).
- **CUDA Inference (`RTX 3050 Mobile`, `sm_86`):** base layers run in `BF16` (`torch.bfloat16`) with `PYTORCH_ALLOC_CONF=expandable_segments:True` and `n_batch = 128`; memory accumulators stay in `FP32` (`memory_on_cpu = True`, `~144.2 MiB` RAM).

## 3. Trainable Parameters (`37,056` total, `144.75 KB` in `FP32`)
Per global layer (`6` layers):
- `kk_compress.weight`: `[96, 64]` (`6,144` params)
- `ocean_gate`: `[16]` (`16` params)
- `harbor_gate`: `[16]` (`16` params)
