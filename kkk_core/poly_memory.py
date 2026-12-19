import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import KKKConfig


def extract_nope64(x: torch.Tensor) -> torch.Tensor:
    """Извлекает 64D NoPE-каналы ([32:64, 96:128]) строго до RoPE и выполняет L2-нормировку."""
    lo = x[..., 32:64]
    hi = x[..., 96:128]
    cat = torch.cat([lo, hi], dim=-1)
    return F.normalize(cat.float(), p=2, dim=-1, eps=1e-5)


def compute_tri_quad(x: torch.Tensor, tri_i: torch.Tensor, tri_j: torch.Tensor, tri_scale: torch.Tensor) -> torch.Tensor:
    """Верхнетреугольное квадратичное отображение P -> P*(P+1)/2 с весом sqrt(2) на внедиагональных членах."""
    prod = x[..., tri_i] * x[..., tri_j]
    return prod * tri_scale.view(1, 1, 1, -1)


class PolyAccumulator:
    """Полиномиальный аккумулятор 2-го порядка в FP32 для Гавани (decay=1.0) и Океана (адаптивный decay)."""

    def __init__(self, cfg: KKKConfig, head_dim: int, n_kv_heads: int, is_harbor: bool = False):
        self.cfg = cfg
        self.head_dim = head_dim
        self.n_kv_heads = n_kv_heads
        self.poly_dim = cfg.poly_dim
        self.p2 = (self.poly_dim * (self.poly_dim + 1)) // 2
        self.is_harbor = is_harbor

        self.M0: Optional[torch.Tensor] = None
        self.M1: Optional[torch.Tensor] = None
        self.M2: Optional[torch.Tensor] = None
        self.Z0: Optional[torch.Tensor] = None
        self.tokens_seen: float = 0.0
        self.Z1: Optional[torch.Tensor] = None
        self.Z2: Optional[torch.Tensor] = None
        self.total_seen: float = 0.0

    def reset(self, device: torch.device) -> None:
        h, d, p2 = self.n_kv_heads, self.head_dim, self.p2
        self.M0 = torch.zeros((h, d), dtype=torch.float32, device=device)
        self.M1 = torch.zeros((h, d, d), dtype=torch.float32, device=device)
        self.M2 = torch.zeros((h, p2, d), dtype=torch.float32, device=device)
        self.Z0 = torch.zeros((h,), dtype=torch.float32, device=device)
        self.tokens_seen = 0.0
        self.Z1 = torch.zeros((h, d), dtype=torch.float32, device=device)
        self.Z2 = torch.zeros((h, p2), dtype=torch.float32, device=device)
        self.total_seen = 0.0

    def _ensure(self, device: torch.device) -> None:
        if self.M0 is None or self.M0.device != device:
            self.reset(device)
        if not hasattr(self, "_tri_i") or self._tri_i.device != device:
            ti, tj = torch.triu_indices(self.poly_dim, self.poly_dim, device=device)
            self._tri_i = ti
            self._tri_j = tj
            self._tri_scale = torch.where(ti == tj, 1.0, math.sqrt(2.0)).to(torch.float32)

    def copy_from(self, other: "PolyAccumulator") -> None:
        if other.M0 is None or other.tokens_seen <= 1e-6:
            return
        self._ensure(other.M0.device)
        self.M0.copy_(other.M0)
        self.M1.copy_(other.M1)
        self.M2.copy_(other.M2)
        self.Z0.copy_(other.Z0)
        self.Z1.copy_(other.Z1)
        self.Z2.copy_(other.Z2)
        self.tokens_seen = float(other.tokens_seen)

    @torch.no_grad()
    def prepare_features(self, k_nope: torch.Tensor, kk_compress: nn.Linear):
        self._ensure(k_nope.device)
        kn64 = extract_nope64(k_nope)
        k_sub = kk_compress(kn64.to(kk_compress.weight.dtype)).float()
        k_quad = compute_tri_quad(k_sub, self._tri_i, self._tri_j, self._tri_scale)
        kn_full = F.normalize(k_nope.float(), p=2, dim=-1, eps=1e-5)
        return kn_full, k_quad

    @torch.no_grad()
    def resonance_from_features(self, kn_full: torch.Tensor, k_quad: torch.Tensor) -> torch.Tensor:
        t_len = kn_full.shape[1]
        dev = kn_full.device
        self._ensure(dev)
        if self.tokens_seen <= 1.0:
            return torch.ones((t_len,), dtype=torch.float32, device=dev)
        z1_r = torch.einsum("bthd,hd->bth", kn_full * (1.0 / math.sqrt(self.head_dim)), self.Z1)
        z2_r = torch.einsum("bthp,hp->bth", k_quad * (0.5 / float(self.poly_dim)), self.Z2)
        den_r = z1_r + z2_r + self.Z0.view(1, 1, -1)
        return (den_r / torch.clamp(self.Z0.view(1, 1, -1), min=1e-4))[0].mean(dim=-1)

    @torch.no_grad()
    def update(
        self,
        k_nope: torch.Tensor,
        v: torch.Tensor,
        kk_compress: nn.Linear,
        w_nov: torch.Tensor,
        role_mask: Optional[torch.Tensor] = None,
        precomputed: Optional[tuple] = None,
    ) -> None:
        """
        k_nope: [B, T, H_kv, D], v: [B, T, H_kv, D],
        w_nov: [B, T, H_kv] (квадрат угловой новизны), role_mask: [T] (m_sys или 1 - m_sys).
        """
        self._ensure(k_nope.device)
        bsz, t_len, _, _ = k_nope.shape
        if t_len == 0:
            return

        w = w_nov.float()
        if role_mask is not None:
            w = w * role_mask.view(1, t_len, 1).to(w.device)

        eff_tokens = float(role_mask.sum().item()) if role_mask is not None else float(t_len)
        if eff_tokens <= 0.0:
            return

        if precomputed is not None:
            kn_full, k_quad = precomputed
        else:
            kn_full, k_quad = self.prepare_features(k_nope, kk_compress)
        vf = v.float()

        if self.is_harbor:
            decay = 1.0
        else:
            seen_eff = self.total_seen + eff_tokens
            tau = self.cfg.ocean_tau_base + self.cfg.ocean_tau_slope * seen_eff
            decay = math.exp(-eff_tokens / tau)
            self.total_seen = seen_eff

        self.M0.mul_(decay).add_(torch.einsum("bth,bthd->hd", w, vf))
        self.Z1.mul_(decay).add_(torch.einsum("bth,bthd->hd", w, kn_full))
        self.Z2.mul_(decay).add_(torch.einsum("bth,bthp->hp", w, k_quad))
        self.M1.mul_(decay).add_(torch.einsum("bth,bthk,bthv->hkv", w, kn_full, vf))
        self.M2.mul_(decay).add_(torch.einsum("bth,bthp,bthv->hpv", w, k_quad, vf))
        self.Z0.mul_(decay).add_(w.sum(dim=(0, 1)))
        self.tokens_seen = self.tokens_seen * decay + eff_tokens

    def diagnostics(self) -> Dict[str, float]:
        if self.M0 is None:
            return {"initialized": 0.0}
        tensors = [self.M0, self.M1, self.M2, self.Z1, self.Z2]
        finite_ok = all(bool(torch.isfinite(t).all().item()) for t in tensors)
        return {
            "initialized": 1.0,
            "is_harbor": 1.0 if self.is_harbor else 0.0,
            "finite_ok": 1.0 if finite_ok else 0.0,
            "Z0_weight_sum": float(self.Z0.mean().item()),
            "tokens_seen": float(self.tokens_seen),
            "total_seen": float(self.total_seen),
            "M0_abs_max": float(self.M0.abs().max().item()),
            "M1_abs_max": float(self.M1.abs().max().item()),
            "M2_abs_max": float(self.M2.abs().max().item()),
        }


def read_poly_single(
    acc: PolyAccumulator,
    q_nope: torch.Tensor,
    kk_compress: nn.Linear,
    n_gqa: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Читает один полиномиальный аккумулятор (Гавань или Океан) -> (out [B, T, H, D], rel_res [B, T, H])."""
    bsz, t_len, n_heads, head_dim = q_nope.shape
    n_kv = n_heads // n_gqa
    dev = q_nope.device
    acc._ensure(dev)
    if acc.tokens_seen <= 1e-6:
        return (
            torch.zeros((bsz, t_len, n_heads, head_dim), dtype=torch.float32, device=dev),
            torch.zeros((bsz, t_len, n_heads), dtype=torch.float32, device=dev),
        )
    qn64 = extract_nope64(q_nope)
    q_sub = kk_compress(qn64.to(kk_compress.weight.dtype)).float()
    q_quad = compute_tri_quad(q_sub, acc._tri_i, acc._tri_j, acc._tri_scale)
    qn_full = F.normalize(q_nope.float(), p=2, dim=-1, eps=1e-5)

    qn_g = qn_full.view(bsz, t_len, n_kv, n_gqa, head_dim) * (1.0 / math.sqrt(head_dim))
    qq_g = q_quad.view(bsz, t_len, n_kv, n_gqa, acc.p2) * (0.5 / float(acc.poly_dim))

    o1 = torch.einsum("btkgd,hdv->btkgv", qn_g, acc.M1)
    o2 = torch.einsum("btkgp,hpv->btkgv", qq_g, acc.M2)
    m0_v = acc.M0.view(1, 1, n_kv, 1, head_dim)
    acc.last_assoc_ratio = float(((o1 + o2).pow(2).mean().sqrt() / torch.clamp(m0_v.pow(2).mean().sqrt(), min=1e-6)).item())
    num = o1 + o2 + m0_v
    z1 = torch.einsum("btkgd,hd->btkg", qn_g, acc.Z1)
    z2 = torch.einsum("btkgp,hp->btkg", qq_g, acc.Z2)
    den = z1 + z2 + acc.Z0.view(1, 1, n_kv, 1)
    out = num / torch.clamp(den, min=1e-4).unsqueeze(-1)
    rel_res = torch.clamp(den / torch.clamp(acc.Z0.view(1, 1, n_kv, 1), min=1e-4), min=1e-4)
    return out.reshape(bsz, t_len, n_heads, head_dim), rel_res.reshape(bsz, t_len, n_heads)


def read_joint_poly(
    harbor: PolyAccumulator,
    ocean: PolyAccumulator,
    q_nope: torch.Tensor,
    kk_compress: nn.Linear,
    n_gqa: int,
) -> torch.Tensor:
    """Совместное нормированное чтение Гавани и Океана: (num_H + num_S) / (Z_H + Z_S)."""
    bsz, t_len, n_heads, head_dim = q_nope.shape
    n_kv = n_heads // n_gqa
    dev = q_nope.device
    harbor._ensure(dev)
    ocean._ensure(dev)

    qn64 = extract_nope64(q_nope)
    q_sub = kk_compress(qn64.to(kk_compress.weight.dtype)).float()
    q_quad = compute_tri_quad(q_sub, harbor._tri_i, harbor._tri_j, harbor._tri_scale)
    qn_full = F.normalize(q_nope.float(), p=2, dim=-1, eps=1e-5)

    qn_g = qn_full.view(bsz, t_len, n_kv, n_gqa, head_dim) * (1.0 / math.sqrt(head_dim))
    qq_g = q_quad.view(bsz, t_len, n_kv, n_gqa, harbor.p2) * (0.5 / float(harbor.poly_dim))

    def _query_one(acc: PolyAccumulator):
        if acc.tokens_seen <= 1e-6:
            z_zero = torch.zeros((bsz, t_len, n_kv, n_gqa), dtype=torch.float32, device=dev)
            n_zero = torch.zeros((bsz, t_len, n_kv, n_gqa, head_dim), dtype=torch.float32, device=dev)
            return n_zero, z_zero
        o1 = torch.einsum("btkgd,hdv->btkgv", qn_g, acc.M1)
        o2 = torch.einsum("btkgp,hpv->btkgv", qq_g, acc.M2)
        m0_v = acc.M0.view(1, 1, n_kv, 1, head_dim)
        acc.last_assoc_ratio = float(((o1 + o2).pow(2).mean().sqrt() / torch.clamp(m0_v.pow(2).mean().sqrt(), min=1e-6)).item())
        num = o1 + o2 + m0_v
        z1 = torch.einsum("btkgd,hd->btkg", qn_g, acc.Z1)
        z2 = torch.einsum("btkgp,hp->btkg", qq_g, acc.Z2)
        den = z1 + z2 + acc.Z0.view(1, 1, n_kv, 1)
        return num, den

    num_h, den_h = _query_one(harbor)
    num_s, den_s = _query_one(ocean)
    has_h = harbor.tokens_seen > 1e-6
    has_s = ocean.tokens_seen > 1e-6
    out_h = (num_h / torch.clamp(den_h, min=1e-4).unsqueeze(-1)) if has_h else num_h
    out_s = (num_s / torch.clamp(den_s, min=1e-4).unsqueeze(-1)) if has_s else num_s
    if has_h and has_s:
        r_h = torch.clamp(den_h / torch.clamp(harbor.Z0.view(1, 1, n_kv, 1), min=1e-4), min=1e-4)
        r_s = torch.clamp(den_s / torch.clamp(ocean.Z0.view(1, 1, n_kv, 1), min=1e-4), min=1e-4)
        w_h = (r_h / (r_h + r_s)).unsqueeze(-1)
        out = w_h * out_h + (1.0 - w_h) * out_s
    elif has_h:
        out = out_h
    else:
        out = out_s
    rms_h = float(out_h.pow(2).mean().sqrt().item()) if has_h else 0.0
    rms_s = float(out_s.pow(2).mean().sqrt().item()) if has_s else 0.0
    return out.reshape(bsz, t_len, n_heads, head_dim), rms_h, rms_s


if __name__ == "__main__":
    cfg = KKKConfig()
    proj = nn.Linear(64, cfg.poly_dim, bias=False)
    h_acc = PolyAccumulator(cfg, head_dim=128, n_kv_heads=4, is_harbor=True)
    o_acc = PolyAccumulator(cfg, head_dim=128, n_kv_heads=4, is_harbor=False)
    k = torch.randn(1, 32, 4, 128)
    v = torch.randn(1, 32, 4, 128)
    w = torch.ones(1, 32, 4)
    m_sys = torch.tensor([1.0] * 16 + [0.0] * 16)
    h_acc.update(k, v, proj, w, role_mask=m_sys)
    o_acc.update(k, v, proj, w, role_mask=1.0 - m_sys)
    out, rms_h, rms_s = read_joint_poly(h_acc, o_acc, torch.randn(1, 4, 16, 128), proj, n_gqa=4)
    assert torch.isfinite(out).all(), "Non-finite output in PolyAccumulator self-test"
    print("SELF-TEST poly_memory.py PASSED:", {"harbor": h_acc.diagnostics(), "ocean": o_acc.diagnostics(), "out_rms": float(out.pow(2).mean().sqrt())})
