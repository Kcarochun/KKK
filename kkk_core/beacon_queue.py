import math
from typing import Callable, Dict, Optional
import torch
import torch.nn.functional as F
from .config import KKKConfig
from .poly_memory import extract_nope64


class BeaconQueue:
    """Дискретная очередь 64 связных Маяков (64x64=4096 KV) с перекрытием 72 и 1D NMS."""

    def __init__(self, cfg: KKKConfig, head_dim: int, n_kv_heads: int):
        self.cfg = cfg
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        self.Z1_64: Optional[torch.Tensor] = None
        self.beacon_k: Optional[torch.Tensor] = None
        self.beacon_v: Optional[torch.Tensor] = None
        self.beacon_krep: Optional[torch.Tensor] = None
        self.beacon_prom: Optional[torch.Tensor] = None
        self.red_vec: Optional[torch.Tensor] = None
        self.slot_pos: Optional[torch.Tensor] = None
        self.tail_k: Optional[torch.Tensor] = None
        self.tail_v: Optional[torch.Tensor] = None
        self.tail_kn: Optional[torch.Tensor] = None
        self.tail_valid: Optional[torch.Tensor] = None
        self.tail_wb: Optional[torch.Tensor] = None
        self.is_seeded: bool = False
        self.total_stream_seen: float = 0.0
        self.pending_candidates: Optional[tuple] = None

    def reset(self, device: torch.device) -> None:
        m, l_tok = self.cfg.beacon_queue_slots, self.cfg.beacon_token_len
        ov, h_kv, d = self.cfg.beacon_stream_overlap, self.n_kv_heads, self.head_dim
        self.Z1_64 = torch.zeros((h_kv, self.cfg.nope_dim), dtype=torch.float32, device=device)
        self.beacon_k = torch.zeros((m, l_tok, h_kv, d), dtype=torch.float32, device=device)
        self.beacon_v = torch.zeros((m, l_tok, h_kv, d), dtype=torch.float32, device=device)
        self.beacon_krep = torch.zeros((m, h_kv * self.cfg.nope_dim), dtype=torch.float32, device=device)
        self.beacon_prom = torch.zeros((m,), dtype=torch.float32, device=device)
        self.red_vec = torch.zeros((m,), dtype=torch.float32, device=device)
        self.slot_pos = torch.full((m,), -1, dtype=torch.long, device=device)
        self.tail_k = torch.zeros((ov, h_kv, d), dtype=torch.float32, device=device)
        self.tail_v = torch.zeros((ov, h_kv, d), dtype=torch.float32, device=device)
        self.tail_kn = torch.zeros((ov, h_kv, self.cfg.nope_dim), dtype=torch.float32, device=device)
        self.tail_valid = torch.zeros((ov,), dtype=torch.float32, device=device)
        self.tail_wb = torch.zeros((ov,), dtype=torch.float32, device=device)
        self.is_seeded = False
        self.total_stream_seen = 0.0
        self.pending_candidates = None

    def _ensure(self, device: torch.device) -> None:
        if self.beacon_k is None or self.beacon_k.device != device:
            self.reset(device)

    @torch.no_grad()
    def ingest(
        self,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        m_sys: Optional[torch.Tensor] = None,
        m_ws: Optional[torch.Tensor] = None,
        m_wb: Optional[torch.Tensor] = None,
        ocean_res: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Обновляет фон Z1_64, отбирает до 4 кандидатов (SCORE_WIN=32) и возвращает w_nov [1, T, H_kv]."""
        dev = k_nope.device
        self._ensure(dev)
        _, t_len, h_kv, d = k_nope.shape
        kn64 = extract_nope64(k_nope).squeeze(0)  # [T, H_kv, 64]

        user_m = (1.0 - m_sys.to(dev)) if m_sys is not None else torch.ones((t_len,), device=dev)
        ws_m = m_ws.to(dev) if m_ws is not None else torch.ones((t_len,), device=dev)
        wb_m = m_wb.to(dev) if m_wb is not None else torch.ones((t_len,), device=dev)
        imp_mask = user_m * ws_m

        self.Z1_64.mul_(self.cfg.bg64_ema_decay).add_((kn64 * user_m.view(t_len, 1, 1)).sum(dim=0))
        bg_dir = F.normalize(self.Z1_64, p=2, dim=-1, eps=1e-6)
        cos_sim = torch.einsum("thc,hc->th", kn64, bg_dir)
        nov = torch.clamp(1.0 - cos_sim, self.cfg.novelty_min, self.cfg.novelty_max)
        if ocean_res is not None:
            excess_oc = torch.clamp(ocean_res.to(dev).float() - 1.0, min=0.0, max=3.0).unsqueeze(-1)
            nov = nov / (1.0 + excess_oc)
        w_nov = nov * nov

        if t_len >= self.cfg.beacon_token_len:
            self._select_and_rotate(k_nope.squeeze(0), v.squeeze(0), kn64, imp_mask, wb_m, bg_dir, rope_fn)

        ov = self.cfg.beacon_stream_overlap
        if t_len >= ov:
            self.tail_k.copy_(k_nope[0, -ov:].to(torch.float32))
            self.tail_v.copy_(v[0, -ov:].to(torch.float32))
            self.tail_kn.copy_(kn64[-ov:])
            self.tail_valid.copy_(imp_mask[-ov:])
            self.tail_wb.copy_(wb_m[-ov:])
        self.total_stream_seen += float(t_len)
        return w_nov.unsqueeze(0)

    def _align_word_boundary(self, start_idx: int, st_wb: torch.Tensor, min_idx: int, max_idx: int) -> int:
        for delta in (0, -1, -2, -3, -4):
            cand = start_idx + delta
            if min_idx <= cand <= max_idx and st_wb[cand].item() > 0.5:
                return cand
        return start_idx

    @torch.no_grad()
    def apply_pending(self) -> bool:
        """Применяет отложенных 4 кандидатов предыдущего окна перед новым окном (60 Group A + 4 Group B)."""
        if self.pending_candidates is None:
            return False
        a_ck, a_cv, a_rep, c_scores, a_pos, span_len = self.pending_candidates
        self.pending_candidates = None
        dev = a_ck.device
        self._ensure(dev)
        h_kv = self.n_kv_heads
        m_slots = self.cfg.beacon_queue_slots
        n_new = a_ck.shape[0]

        if not self.is_seeded:
            self.beacon_k[:n_new].copy_(a_ck)
            self.beacon_v[:n_new].copy_(a_cv)
            self.beacon_krep[:n_new].copy_(a_rep)
            self.beacon_prom.zero_()
            self.beacon_prom[:n_new].copy_(c_scores)
            self.slot_pos[:n_new].copy_(a_pos)
            self.is_seeded = True
        else:
            tau = self.cfg.ocean_tau_base + self.cfg.ocean_tau_slope * max(self.total_stream_seen, float(span_len))
            decay = math.exp(-float(span_len) / tau)
            prom_d = self.beacon_prom * decay
            gbias = torch.where(torch.arange(m_slots, device=dev) < self.cfg.beacon_group_a_size, self.cfg.beacon_group_a_bias, 0.0)
            sc_64 = torch.where(
                self.slot_pos >= 0,
                prom_d - self.cfg.beacon_redundancy_weight * (self.red_vec / float(m_slots)) + gbias,
                torch.tensor(-1e9, device=dev),
            )
            keep_a = m_slots - n_new  # 60 слотов Group A
            top_a = torch.topk(sc_64, k=keep_a).indices

            self.beacon_k.copy_(torch.cat([self.beacon_k[top_a], a_ck], dim=0))
            self.beacon_v.copy_(torch.cat([self.beacon_v[top_a], a_cv], dim=0))
            self.beacon_krep.copy_(torch.cat([self.beacon_krep[top_a], a_rep], dim=0))
            self.beacon_prom.copy_(torch.cat([prom_d[top_a], c_scores], dim=0))
            self.slot_pos.copy_(torch.cat([self.slot_pos[top_a], a_pos], dim=0))

        sim_mat = torch.matmul(self.beacon_krep, self.beacon_krep.t()) / float(h_kv)
        self.red_vec.copy_(sim_mat.sum(dim=-1))
        return True

    def _select_and_rotate(
        self,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
        kn_cur: torch.Tensor,
        imp_cur: torch.Tensor,
        wb_cur: torch.Tensor,
        bg_dir: torch.Tensor,
        rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        """Отбирает 4 кандидата из текущего окна и ставит в отложенный буфер до следующего окна."""
        dev = k_cur.device
        t_len, h_kv, d = k_cur.shape
        ov, l_tok, w_sz = self.cfg.beacon_stream_overlap, self.cfg.beacon_token_len, self.cfg.beacon_score_win
        st_k = torch.cat([self.tail_k.float(), k_cur.float()], dim=0)
        st_v = torch.cat([self.tail_v.float(), v_cur.float()], dim=0)
        st_kn = torch.cat([self.tail_kn, kn_cur], dim=0)
        st_m = torch.cat([self.tail_valid, imp_cur], dim=0)
        st_wb = torch.cat([self.tail_wb, wb_cur], dim=0)
        t_s = ov + t_len

        cs = torch.einsum("thc,hc->th", st_kn, bg_dir)
        nv = torch.clamp(1.0 - cs, self.cfg.novelty_min, self.cfg.novelty_max)
        imp_1d = (nv * nv).sum(dim=-1) * st_m

        lo_bound = ov if (not self.is_seeded and self.pending_candidates is None) else self.cfg.beacon_edge_left
        hi_bound = (t_s - l_tok) if (not self.is_seeded and self.pending_candidates is None) else (self.cfg.beacon_edge_left + t_len - 1)
        if hi_bound < lo_bound:
            return

        n_starts = hi_bound - lo_bound + 1
        win_sc = F.avg_pool1d(imp_1d[lo_bound : hi_bound + w_sz].view(1, 1, -1), w_sz, stride=1).view(-1) * float(w_sz)
        cur_sc = win_sc.clone()
        pos_grid = torch.arange(n_starts, device=dev, dtype=torch.float32)

        c_rel, c_sc = [], []
        for _ in range(self.cfg.beacon_batch_candidates):
            idx = int(torch.argmax(cur_sc).item())
            c_rel.append(idx + lo_bound)
            c_sc.append(float(win_sc[idx].item()))
            cur_sc = cur_sc.masked_fill((pos_grid - float(idx)).abs() < self.cfg.beacon_nms_radius, -1e9)

        c_scores = torch.tensor(c_sc, dtype=torch.float32, device=dev)
        offsets = torch.arange(l_tok, dtype=torch.long, device=dev).unsqueeze(0)
        anc = torch.arange(self.cfg.beacon_anchor_pos, self.cfg.beacon_anchor_pos + l_tok, device=dev).expand(4, l_tok)

        al_starts = [self._align_word_boundary(c_rel[k], st_wb, lo_bound, t_s - l_tok) for k in range(4)]
        a_st_t = torch.tensor(al_starts, dtype=torch.long, device=dev)
        a_idx = a_st_t.unsqueeze(1) + offsets
        a_ck = rope_fn(st_k[a_idx], anc).to(torch.float32)
        a_cv = st_v[a_idx].to(torch.float32)
        a_rep = F.normalize(st_kn[a_idx].sum(dim=1), p=2, dim=-1, eps=1e-6).reshape(4, -1)
        a_pos = a_st_t - ov + int(self.total_stream_seen)

        self.pending_candidates = (a_ck, a_cv, a_rep, c_scores, a_pos, t_len)

    def read_tail_kv(self, t_len: int, device: torch.device) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Возвращает (k_tail [1, N_b, H_kv, D], v_tail [1, N_b, H_kv, D]) активных маяков для хвоста SDPA."""
        if t_len < self.cfg.beacon_token_len and self.pending_candidates is not None:
            self.apply_pending()
        if not self.is_seeded or self.slot_pos is None:
            return None
        valid_slots = (self.slot_pos >= 0).nonzero(as_tuple=True)[0]
        if valid_slots.numel() == 0:
            return None
        bk = self.beacon_k[valid_slots].reshape(1, -1, self.n_kv_heads, self.head_dim).to(device)
        bv = self.beacon_v[valid_slots].reshape(1, -1, self.n_kv_heads, self.head_dim).to(device)
        return bk, bv

    def read(self, q_roped: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (out_b [B, T, H, D], lse_bc [B, T, H], b_probs [B, H, T, 4096])."""
        dev = q_roped.device
        self._ensure(dev)
        bsz, t_len, n_heads, d = q_roped.shape
        n_kv = self.n_kv_heads
        n_gqa = n_heads // n_kv
        m_slots, l_tok = self.cfg.beacon_queue_slots, self.cfg.beacon_token_len
        tot_kv = m_slots * l_tok

        if t_len < l_tok and self.pending_candidates is not None:
            self.apply_pending()

        if not self.is_seeded:
            z_out = torch.zeros_like(q_roped)
            z_lse = torch.full((bsz, t_len, n_heads), -1e9, dtype=torch.float32, device=dev)
            z_p = torch.zeros((bsz, n_heads, t_len, tot_kv), dtype=torch.float32, device=dev)
            return z_out, z_lse, z_p

        bk = self.beacon_k.reshape(tot_kv, n_kv, d).float()
        bv = self.beacon_v.reshape(tot_kv, n_kv, d).float()
        q_g = q_roped.float().view(bsz, t_len, n_kv, n_gqa, d)

        raw_qk = torch.einsum("btkgd,skd->bkgts", q_g, bk) * (1.0 / math.sqrt(d))
        if t_len > 1:
            raw_qk = raw_qk - raw_qk.mean(dim=-2, keepdim=True)

        valid_q = self.slot_pos >= 0
        gbias = torch.where(torch.arange(m_slots, device=dev) < self.cfg.beacon_group_a_size, self.cfg.beacon_group_a_bias, 0.0)
        u_sc = self.beacon_prom - self.cfg.beacon_redundancy_weight * (self.red_vec / float(m_slots)) + gbias
        if valid_q.any():
            u_act = u_sc[valid_q]
            u_span = torch.clamp(u_act.max() - u_act.min(), min=1e-3)
            u_norm = torch.where(valid_q, (u_sc - u_act.min()) / u_span, torch.zeros_like(u_sc))
            u_mean = u_norm[valid_q].mean()
            slot_sc = torch.where(valid_q, (u_norm - u_mean) * self.cfg.sys_temp, torch.zeros_like(u_sc))
        else:
            slot_sc = torch.zeros_like(u_sc)
        prior = slot_sc.unsqueeze(1).expand(m_slots, l_tok).reshape(1, 1, 1, 1, tot_kv)

        valid_tok = (self.slot_pos >= 0).unsqueeze(1).expand(m_slots, l_tok).reshape(1, 1, 1, 1, tot_kv)
        s_unit = torch.where(valid_tok, raw_qk + prior, torch.tensor(-1e9, device=dev))
        b_scores = s_unit * self.cfg.inv_temp
        k_top = min(self.cfg.topk_candidates, tot_kv)
        top_vals, top_idx = torch.topk(b_scores, k=k_top, dim=-1)
        top_probs = torch.softmax(top_vals, dim=-1)
        b_probs = torch.zeros_like(b_scores).scatter_(-1, top_idx, top_probs)
        out_b = torch.einsum("bkgts,skd->btkgd", b_probs, bv).reshape(bsz, t_len, n_heads, d)
        lse_bc = torch.logsumexp(top_vals, dim=-1).permute(0, 3, 1, 2).reshape(bsz, t_len, n_heads)
        b_probs_out = b_probs.reshape(bsz, n_heads, t_len, tot_kv)
        return out_b, lse_bc, b_probs_out

    def diagnostics(self) -> Dict[str, float]:
        if self.beacon_k is None or self.beacon_prom is None:
            return {"seeded": 0.0, "finite_ok": 1.0}
        if not self.is_seeded:
            finite_ok = bool(torch.isfinite(self.beacon_k).all())
            return {"seeded": 0.0, "finite_ok": 1.0 if finite_ok else 0.0, "unique_positions": 1.0}
        finite_ok = bool(torch.isfinite(self.beacon_k).all() and torch.isfinite(self.beacon_prom).all())
        return {
            "seeded": 1.0,
            "finite_ok": 1.0 if finite_ok else 0.0,
            "total_stream_seen": float(self.total_stream_seen),
            "prom_min": float(self.beacon_prom.min().item()),
            "prom_max": float(self.beacon_prom.max().item()),
            "red_mean": float(self.red_vec.mean().item()),
            "unique_positions": float(torch.unique(self.slot_pos).numel()),
        }

if __name__ == "__main__":
    cfg = KKKConfig()
    bq = BeaconQueue(cfg, head_dim=128, n_kv_heads=4)
    identity_rope = lambda x, pos: x
    k_stream = torch.randn(1, 512, 4, 128)
    v_stream = torch.randn(1, 512, 4, 128)
    w_nov = bq.ingest(k_stream, v_stream, identity_rope)
    out_b, w_bc, probs = bq.read(torch.randn(1, 8, 16, 128))
    assert torch.isfinite(out_b).all() and torch.isfinite(w_bc).all(), "Non-finite output in BeaconQueue self-test"
    print("SELF-TEST beacon_queue.py PASSED:", {"queue": bq.diagnostics(), "w_bc_mean": float(w_bc.mean()), "out_rms": float(out_b.pow(2).mean().sqrt())})
