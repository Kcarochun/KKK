import argparse
import json
import logging
import os
import random
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.CRITICAL)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from kkk_core import KKKConfig, VocabRouter, patch_lfm3_with_kkk

hf_logging.set_verbosity_error()


def load_distill_cache(cache_path: str) -> List[dict]:
    rows: List[dict] = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"Кэш дистилляции пуст: {cache_path}")
    return rows


def split_session_tokens(tokenizer, rec: dict, max_hist_tokens: int = 8192) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Разделяет сессию на:
      1) hist_ids [1, T_hist]: system + вся многоязычная история до последнего вопроса (для Фазы 1: Гавань + Маяки + Океан);
      2) target_ids [1, T_tgt] и ans_start: последний вопрос + эталонный ответ Учителя (для Фазы 2 с градиентами).
    """
    msgs = rec["messages"]
    target_ans = rec["teacher_answer"]
    last_content = msgs[-1]["content"]
    if "\n" in last_content and len(last_content) > 600:
        doc_part, q_only = last_content.rsplit("\n", 1)
        hist_msgs = msgs[:-1] + [{"role": "user", "content": doc_part}]
        last_user = [{"role": "user", "content": q_only}]
    else:
        hist_msgs = msgs[:-1]
        last_user = [msgs[-1]]

    hist_txt = tokenizer.apply_chat_template(hist_msgs, tokenize=False, add_generation_prompt=False)
    q_prompt_txt = tokenizer.apply_chat_template(last_user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full_q_ans_txt = q_prompt_txt + target_ans + (tokenizer.eos_token or "")

    hist_ids = tokenizer(hist_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if hist_ids.shape[1] > max_hist_tokens:
        # Сохраняем начало (system + стартовые факты) и хвост истории
        head_len = min(2048, max_hist_tokens // 3)
        tail_len = max_hist_tokens - head_len
        hist_ids = torch.cat([hist_ids[:, :head_len], hist_ids[:, -tail_len:]], dim=1)

    q_ids = tokenizer(q_prompt_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    qa_ids = tokenizer(full_q_ans_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ans_start = max(1, q_ids.shape[1])
    return hist_ids, qa_ids, ans_start


def compute_isometric_loss(wrappers: List[nn.Module], poly_dim: int, nope_dim: int = 64) -> torch.Tensor:
    """L_ortho = sum_l || W_l^T W_l - (poly_dim / nope_dim) * I_64 ||_F^2."""
    target_scale = 1.0
    eye = torch.eye(nope_dim, dtype=torch.float32, device=wrappers[0].kk_compress.weight.device) * target_scale
    reg = torch.tensor(0.0, dtype=torch.float32, device=eye.device)
    for w in wrappers:
        mat = w.kk_compress.weight.float()  # [poly_dim, 64]
        gram = torch.matmul(mat.t(), mat)
        reg = reg + (gram - eye).pow(2).mean()
    return reg


def main() -> None:
    ap = argparse.ArgumentParser(description="Двухфазная FP32-самодистилляция KKK-Attention по оффлайн-кэшу")
    ap.add_argument("--cache", default="weights/distill_cache.jsonl", help="Путь к кэшу Учителя")
    ap.add_argument("--init_ckpt", default="weights/lfm3_kkk_heads.pt", help="Стартовые веса [96, 64]")
    ap.add_argument("--out_ckpt", default="weights/lfm3_kkk_heads_best.pt", help="Путь к лучшему чекпоинту")
    ap.add_argument("--save_every", type=int, default=5, help="Период сохранения last-чекпоинта")
    ap.add_argument("--hours", type=float, default=48.0, help="Длительность обучения в часах")
    ap.add_argument("--resume", action="store_true", help="Продолжить с lfm3_kkk_heads_last.pt")
    ap.add_argument("--max_hist", type=int, default=6144, help="Макс. длина предыстории на Фазе 1")
    ap.add_argument("--lr", type=float, default=5e-4, help="Шаг обучения для kk_compress")
    ap.add_argument("--ortho_weight", type=float, default=0.01, help="Вес изометрической регуляризации")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 16) - 2), help="Потоки CPU")
    ap.add_argument("--dry_run", action="store_true", help="Тестовый прогон на 2 шагах для проверки градиентов")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model_id = "LiquidAI/LFM3-1.7B"
    print(f"=== ДВУХФАЗНАЯ FP32-САМОДИСТИЛЛЯЦИЯ KKK (poly_dim=96, threads={args.threads}) ===")

    rows = load_distill_cache(args.cache)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu", trust_remote_code=True)
    model.gradient_checkpointing_enable()

    cfg = KKKConfig(poly_dim=96, sys_temp=0.1, n_ctx=4096, n_batch=512, memory_on_cpu=False)
    router = VocabRouter(tok)
    patched = patch_lfm3_with_kkk(model, cfg=cfg, router=router)

    if os.path.exists(args.init_ckpt):
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        for il in patched:
            w = model.model.layers[il].self_attn
            w.kk_compress.weight.data.copy_(ckpt["layers"][il]["kk_compress"].float())
            og = ckpt["layers"][il]["ocean_gate"].float().reshape(-1)
            w.ocean_gate.data.fill_(float(og.item())) if og.numel() == 1 else w.ocean_gate.data.copy_(og)
            if "harbor_gate" in ckpt["layers"][il]:
                w.harbor_gate.data.copy_(ckpt["layers"][il]["harbor_gate"].float())
        print(f"Загружены стартовые веса из {args.init_ckpt} (слои={patched})")

    for p in model.parameters():
        p.requires_grad = False
    proj_params, gate_params = [], []
    for il in patched:
        w = model.model.layers[il].self_attn
        w.kk_compress.weight.requires_grad = True
        w.ocean_gate.requires_grad = True
        w.harbor_gate.requires_grad = True
        proj_params.append(w.kk_compress.weight)
        gate_params.extend([w.ocean_gate, w.harbor_gate])

    opt = torch.optim.AdamW([
        {"params": proj_params, "lr": args.lr},
        {"params": gate_params, "lr": args.lr * 12.0},
    ], weight_decay=1e-4)

    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    et_tok = end_think_ids[-1] if end_think_ids else None
    t0 = time.time()
    deadline = t0 + args.hours * 3600.0
    step = 0
    ep = 0
    ema_loss = None
    best_ema = 1e9

    last_path = Path(args.out_ckpt).with_name("lfm3_kkk_heads_last.pt")
    if args.resume and last_path.exists():
        r_ckpt = torch.load(str(last_path), map_location="cpu", weights_only=True)
        for il in patched:
            w = model.model.layers[il].self_attn
            w.kk_compress.weight.data.copy_(r_ckpt["layers"][il]["kk_compress"].float())
            w.ocean_gate.data.copy_(r_ckpt["layers"][il]["ocean_gate"].float())
        if "optimizer" in r_ckpt:
            opt.load_state_dict(r_ckpt["optimizer"])
        step = int(r_ckpt.get("step", 0))
        ep = int(r_ckpt.get("epoch", 0))
        ema_loss = r_ckpt.get("ema_loss", None)
        best_ema = float(r_ckpt.get("best_ema", ema_loss or 1e9))
        print(f"Возобновлено обучение с шага {step} (epoch={ep}, ema_loss={ema_loss:.4f})")

    while time.time() < deadline:
        ep += 1
        random.shuffle(rows)
        for rec in rows:
            if time.time() >= deadline:
                break
            step += 1
            hist_ids, qa_ids, ans_start = split_session_tokens(tok, rec, max_hist_tokens=args.max_hist)
            t_hist = hist_ids.shape[1]
            t_qa = qa_ids.shape[1]
            if t_qa <= ans_start + 2:
                continue

            # Временно снижаем порог активации на Фазе 2 до фактической длины предыстории, если она < 3584,
            # чтобы на каждой сессии гарантированно обучались все 3 дальних эшелона (Гавань + Маяки + Океан)
            orig_n_ctx = cfg.n_ctx
            if t_hist < cfg.activation_z0 + 64:
                cfg.n_ctx = max(cfg.n_batch + 64, t_hist)

            # ФАЗА 1 (no_grad): Наполнение Гавани, Маяков и Океана многоязычной историей; Фарватер затем очищается
            model.eval()
            for w in model._kkk_wrappers:
                w.reset_memory(torch.device("cpu"))
            router.reset_session()
            with torch.no_grad():
                for b_start in range(0, t_hist, cfg.n_batch):
                    b_end = min(t_hist, b_start + cfg.n_batch)
                    p_ids = torch.arange(b_start, b_end, dtype=torch.long).unsqueeze(0)
                    model.model(hist_ids[:, b_start:b_end], position_ids=p_ids, use_cache=False)

            # ФАЗА 2 (с градиентами): Исключаем system-блок из локального Фарватера (system живёт только в Гавани!)
            sys_end_pos = 0
            if router.im_end_id is not None:
                ends = (hist_ids[0] == router.im_end_id).nonzero(as_tuple=True)[0]
                if len(ends) > 0:
                    sys_end_pos = int(ends[0].item()) + 1
            non_sys_hist = hist_ids[:, sys_end_pos:]
            fw_tail_len = min(non_sys_hist.shape[1], 2560)
            fw_tail = non_sys_hist[:, non_sys_hist.shape[1] - fw_tail_len :]
            p2_ids = torch.cat([fw_tail, qa_ids], dim=1)
            p2_pos = torch.arange(t_hist - fw_tail_len, t_hist + t_qa, dtype=torch.long).unsqueeze(0)

            model.train()
            opt.zero_grad()
            hidden = model.model(p2_ids, position_ids=p2_pos, use_cache=False).last_hidden_state[:, fw_tail_len:, :]
            ans_hidden = hidden[:, ans_start - 1 : -1, :]
            shift_logits = model.lm_head(ans_hidden).float().reshape(-1, model.config.vocab_size)
            shift_labels = qa_ids[:, ans_start:].reshape(-1)

            tok_losses = F.cross_entropy(shift_logits, shift_labels, reduction="none")
            weights = torch.ones_like(tok_losses)
            if et_tok is not None:
                matches = (shift_labels == et_tok).nonzero(as_tuple=True)[0]
                if len(matches) > 0:
                    p_et = int(matches[0].item())
                    weights[max(0, p_et - 1) : min(len(weights), p_et + 32)] = 5.0
                else:
                    weights[: min(len(weights), 32)] = 5.0
            else:
                weights[: min(len(weights), 32)] = 5.0

            ce_loss = (tok_losses * weights).sum() / weights.sum()
            ortho_loss = compute_isometric_loss(model._kkk_wrappers, cfg.poly_dim, cfg.nope_dim)
            total_loss = ce_loss + args.ortho_weight * ortho_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(proj_params + gate_params, 1.0)
            opt.step()
            cfg.n_ctx = orig_n_ctx

            lv = float(ce_loss.item())
            ema_loss = lv if ema_loss is None else (0.94 * ema_loss + 0.06 * lv)
            gates = [round(float(torch.sigmoid(model.model.layers[i].self_attn.ocean_gate.detach()).mean()), 3) for i in patched]

            ckpt_payload = {
                "poly_dim": 96,
                "triangular": True,
                "patched_layers": patched,
                "step": step,
                "epoch": ep,
                "ema_loss": ema_loss,
                "best_ema": best_ema,
                "optimizer": opt.state_dict(),
                "layers": {
                    i: {
                        "kk_compress": model.model.layers[i].self_attn.kk_compress.weight.detach().cpu(),
                        "ocean_gate": model.model.layers[i].self_attn.ocean_gate.detach().cpu(),
                        "harbor_gate": model.model.layers[i].self_attn.harbor_gate.detach().cpu(),
                    }
                    for i in patched
                },
            }
            if ema_loss < best_ema or args.dry_run:
                best_ema = ema_loss
                torch.save(ckpt_payload, args.out_ckpt)
            if step % args.save_every == 0 or args.dry_run:
                torch.save(ckpt_payload, str(last_path))

            print(
                f"[{(time.time()-t0)/3600:.2f}h/{args.hours:.0f}h | Ep {ep} | Step {step:04d} | cls={rec.get('task_class', 0)} | hist={t_hist} | ans={t_qa - ans_start}] "
                f"ce={lv:.4f} | ema={ema_loss:.4f} | ortho={float(ortho_loss.detach()):.4f} | gates={gates} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )
            if args.dry_run and step >= 2:
                print("[DRY-RUN] 2 шага дистилляции и обратного распространения прошли успешно!")
                return

    print(f"=== ДИСТИЛЛЯЦИЯ ЗАВЕРШЕНА! Лучший ema_loss={best_ema:.4f} -> {args.out_ckpt} ===")


if __name__ == "__main__":
    main()
