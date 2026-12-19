# KKK — Hybrid O(1) Long-Context Memory for LFM3

Hybrid attention architecture combining **native token-level Beacons in the SDPA tail** with **FP32 2nd-order triangular polynomial accumulators (Harbor & Ocean)** gated per reading head (`[16]`) prior to `gate_proj` and `o_proj`.

## Key Results (`LiquidAI/LFM3-1.7B`, CUDA BF16 + CPU FP32 Memory)
- **8K Cross-Lingual Harbor + Needle (`Test 1`):** `PASS` (`Harbor RU: PASS`, `Beacon: PASS`, `Peak VRAM: 3433.6 MB`).
- **32K 3-Needle Recall (`Test 2`):** `PASS` across all 3 needles (`~2K`, `~14K`, `~26K`), `Peak VRAM: 3433.8 MB` (`+0.2 MB` over `8K`).

## Quick Start
```bash
# 1. Unit tests
python3 eval_kkk_benchmark.py --unit

# 2. 8K & 32K benchmarks on CUDA
PYTORCH_ALLOC_CONF=expandable_segments:True python3 eval_kkk_benchmark.py \
  --device cuda --test1 --test2 --ctx 8192 --weights weights/lfm3_kkk_clean_best.pt
```
