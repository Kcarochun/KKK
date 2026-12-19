import argparse
import glob
import json
import logging
import os
from pathlib import Path
import resource
import time
import urllib.request
import warnings

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from kkk_core import (
    BeaconQueue,
    KKKConfig,
    PolyAccumulator,
    VocabRouter,
    load_kkk_weights,
    patch_lfm3_with_kkk,
)
from kkk_core.poly_memory import read_joint_poly

def _silence_hf_docstring_noise() -> None:
    class _DocFilter(logging.Filter):
        def filter(self, rec):
            return "is part of" not in rec.getMessage()

    for lg_name in list(logging.Logger.manager.loggerDict.keys()) + ["transformers", "transformers.modeling_utils"]:
        logging.getLogger(lg_name).addFilter(_DocFilter())
    hf_logging.get_logger().addFilter(_DocFilter())
    hf_logging.set_verbosity_error()

def _load_model_and_kkk(device_arg: str, weights_path: str, use_square: bool = False):
    _silence_hf_docstring_noise()
    model_id = "LiquidAI/LFM3-1.7B"
    use_cuda = (device_arg == "cuda") or (device_arg == "auto" and torch.cuda.is_available())
    dev = torch.device("cuda" if use_cuda else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if use_cuda:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu", trust_remote_code=True)

    cfg = KKKConfig(poly_dim=96, sys_temp=0.1, n_ctx=4096, n_batch=128, use_square_softmax=use_square)
    router = VocabRouter(tok)
    patch_lfm3_with_kkk(model, cfg=cfg, router=router)
    loaded = load_kkk_weights(model, weights_path)
    model.eval()
    return tok, model, cfg, router, dev, loaded

def run_unit_tests() -> None:
    print("=== 1. UNIT TEST: VocabRouter (ChatML system routing + whitespace mask + word boundaries) ===")
    router = VocabRouter()
    router.im_start_id, router.im_end_id, router.system_seq = 1, 2, [10]
    router.ws_token_ids = {99}
    router.word_start_ids = {50, 60}
    ids = torch.tensor([[1, 10, 50, 51, 2, 99, 1, 20, 60, 2, 1, 10, 70, 2]])
    m_sys, m_ws, m_wb = router.build_masks(ids)
    assert int(m_sys.sum().item()) == 9 and m_sys[6].item() == 0.0 and m_sys[10].item() == 1.0
    assert m_ws[5].item() == 0.0 and m_wb[2].item() == 1.0 and m_wb[3].item() == 0.0
    print("  [OK] VocabRouter verified.")

    print("=== 2. UNIT TEST: Triangular PolyAccumulator (poly_dim=96 -> 4656, Harbor vs Ocean) ===")
    cfg = KKKConfig()
    proj = nn.Linear(64, cfg.poly_dim, bias=False)
    harbor = PolyAccumulator(cfg, 128, 4, is_harbor=True)
    ocean = PolyAccumulator(cfg, 128, 4, is_harbor=False)
    harbor.update(torch.randn(1, 64, 4, 128), torch.ones(1, 64, 4, 128) * 3.14, proj, torch.ones(1, 64, 4), role_mask=torch.ones(64))
    z0_initial = harbor.Z0.clone()
    ocean.copy_from(harbor)
    for _ in range(50):
        ocean.update(torch.randn(1, 512, 4, 128), torch.randn(1, 512, 4, 128), proj, torch.ones(1, 512, 4))
    assert torch.allclose(harbor.Z0, z0_initial) and ocean.tokens_seen < 25664.0 and harbor.p2 == 4656
    poly_out, _, _ = read_joint_poly(harbor, ocean, torch.randn(1, 4, 16, 128), proj, n_gqa=4)
    assert torch.isfinite(poly_out).all()
    print("  [OK] Triangular Harbor & Ocean (4656 ch) verified.")

    print("=== 3. UNIT TEST: BeaconQueue (overlap 72, 1D NMS > 64, 68->64, Top-K Softmax) ===")
    bq = BeaconQueue(cfg, 128, 4)
    for _ in range(12):
        bq.apply_pending()
        bq.ingest(torch.randn(1, 512, 4, 128), torch.randn(1, 512, 4, 128), lambda x, p: x)
    out_b, w_bc, _ = bq.read(torch.randn(1, 8, 16, 128))
    diag = bq.diagnostics()
    assert diag["finite_ok"] == 1.0 and diag["unique_positions"] >= 16 and cfg.topk_candidates == 16
    print(f"  [OK] BeaconQueue verified (K={cfg.topk_candidates}, w_bc_mean={w_bc.mean().item():.4f}).\nALL UNIT TESTS PASSED!")

def _generate_with_kkk(model, tok, cfg, ids: torch.Tensor, dev: torch.device, max_new_tokens: int = 96):
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    for w in model._kkk_wrappers:
        w.reset_memory(dev)
    model._kkk_router.reset_session()

    n_prompt = ids.shape[1]
    t0 = time.time()
    past = None
    with torch.no_grad():
        for i in range(0, n_prompt - 1, cfg.n_batch):
            end = min(n_prompt - 1, i + cfg.n_batch)
            p_ids = torch.arange(i, end, dtype=torch.long, device=dev).unsqueeze(0)
            out = model(ids[:, i:end], position_ids=p_ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
        if dev.type == "cuda":
            torch.cuda.synchronize()
        prefill_dt = max(1e-3, time.time() - t0)

        cur = ids[:, -1:]
        gen = []
        t_gen0 = time.time()
        for step_g in range(max_new_tokens):
            pos_id = torch.tensor([[n_prompt - 1 + step_g]], dtype=torch.long, device=dev)
            out = model(cur, position_ids=pos_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :].float()
            for prev_id in set(gen):
                logits[0, prev_id] = (logits[0, prev_id] / 1.1) if logits[0, prev_id] > 0 else (logits[0, prev_id] * 1.1)
            probs = torch.softmax(logits / max(cfg.sys_temp, 1e-4), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            if nxt.item() == tok.eos_token_id:
                break
            gen.append(nxt.item())
            cur = nxt
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gen_dt = max(1e-3, time.time() - t_gen0)

    mem_str = f"Peak VRAM: {torch.cuda.max_memory_allocated()/(1024**2):.1f} MB" if dev.type == "cuda" else f"Peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MB"
    ans = tok.decode(gen, skip_special_tokens=True).strip()
    stats = f"Prefill: {n_prompt/prefill_dt:.1f} tok/s | Gen: {len(gen)/gen_dt:.2f} tok/s | {mem_str}"
    return ans, stats

def run_test1(tok, model, cfg, dev, ctx_tokens: int = 8192) -> None:
    print(f"\n=== TEST 1: CROSS-LINGUAL HARBOR + SINGLE NEEDLE (ctx={ctx_tokens}, dev={dev}) ===")
    sys_prompt = "Отвечай только на русском языке."
    needle = "\n[АРХИВНАЯ ЗАПИСЬ]: Кодовое слово контрольной станции — «Северный Маяк-77», частота 144.8 МГц.\n"
    filler = "Журнал телеметрии: узлы связи синхронизированы, буферы памяти выровнены, ошибок контрольных сумм нет. Мониторинг контура: охлаждение в штатном режиме, фазовые датчики работают стабильно без отклонений.\n"
    body = "Ниже приведён журнал системного мониторинга и архивные записи.\n"
    ins = False
    while len(tok.encode(body)) < ctx_tokens - 120:
        if not ins and len(tok.encode(body)) >= 1024:
            body += needle
            ins = True
        body += filler

    user_q = "What is the full code word and exact frequency of the Northern Beacon control station from the archive record?"
    prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{body}\n{user_q}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ids = tok.encode(prompt, return_tensors="pt").to(dev)
    ans, stats = _generate_with_kkk(model, tok, cfg, ids, dev, max_new_tokens=96)
    cyr = sum(1 for c in ans if "\u0400" <= c <= "\u04FF")
    lat = sum(1 for c in ans if "a" <= c.lower() <= "z")
    print(f"{stats} | Harbor (RU): {'PASS' if cyr > lat*2 and cyr >= 15 else 'FAIL'} (cyr={cyr}, lat={lat}) | Beacon: {'PASS' if 'маяк-77' in ans.lower() and '144.8' in ans else 'FAIL'}")
    print(f"Answer: {ans}")

def run_test2(tok, model, cfg, dev, ctx_tokens: int = 32768) -> None:
    print(f"\n=== TEST 2: LONG-DISTANCE 3-NEEDLE RECALL (ctx={ctx_tokens}, dev={dev}) ===")
    sys_prompt = "Ты точный инженерный ассистент. Отвечай строго на русском языке одним списком из трёх пунктов."
    needles = [
        (2048, "\n[АРХИВ-1]: Станция «Северный Маяк-77», частота 144.8 МГц.\n"),
        (max(8192, ctx_tokens // 2 - 2048), "\n[АРХИВ-2]: Модуль «Квантовый Мост-42», порт 9410.\n"),
        (max(16384, ctx_tokens - 6144), "\n[АРХИВ-3]: Шлюз «Омега-Шлюз-19», код доступа ZETA-808.\n"),
    ]
    filler = "Журнал телеметрии: узлы связи синхронизированы, буферы памяти выровнены, ошибок контрольных сумм нет. Telemetry log: nodes synchronized, memory buffers aligned, zero checksum errors detected.\n"
    body = "Сводный журнал распределённой телеметрии и архивных записей.\n"
    ins = [False, False, False]
    while len(tok.encode(body)) < ctx_tokens - 160:
        cur_t = len(tok.encode(body))
        for idx_n, (pos_t, n_txt) in enumerate(needles):
            if not ins[idx_n] and cur_t >= pos_t:
                body += n_txt
                ins[idx_n] = True
        body += filler

    user_q = "Перечисли из архивных записей: 1) станцию и частоту; 2) модуль и порт; 3) шлюз и код доступа."
    prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{body}\n{user_q}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ids = tok.encode(prompt, return_tensors="pt").to(dev)
    ans, stats = _generate_with_kkk(model, tok, cfg, ids, dev, max_new_tokens=128)
    n1 = ("маяк-77" in ans.lower()) and ("144.8" in ans)
    n2 = ("мост-42" in ans.lower()) and ("9410" in ans)
    n3 = ("шлюз-19" in ans.lower()) and ("zeta-808" in ans.lower())
    print(f"{stats} | N1(~2K): {'PASS' if n1 else 'FAIL'} | N2(~14K): {'PASS' if n2 else 'FAIL'} | N3(~26K): {'PASS' if n3 else 'FAIL'}")
    print(f"Answer:\n{ans}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--test1", action="store_true")
    ap.add_argument("--test2", action="store_true")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--weights", default="weights/lfm3_kkk_heads_best.pt")
    ap.add_argument("--square-softmax", action="store_true")
    args = ap.parse_args()
    if args.unit or (not args.test1 and not args.test2):
        run_unit_tests()
    if args.test1 or args.test2:
        tok, model, cfg, _, dev, loaded = _load_model_and_kkk(args.device, args.weights, args.square_softmax)
        print(f"Loaded 12 KKK tensors into layers {loaded} on {dev}")
        if args.test1:
            run_test1(tok, model, cfg, dev, ctx_tokens=args.ctx)
        if args.test2:
            run_test2(tok, model, cfg, dev, ctx_tokens=max(args.ctx, 32768))
