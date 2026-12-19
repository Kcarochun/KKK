import math
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import KKKConfig, VocabRouter
from .poly_memory import PolyAccumulator, read_joint_poly, read_poly_single
from .beacon_queue import BeaconQueue

class Lfm3KKKAttentionWrapper(nn.Module):
    """Оркестратор 4-компонентной памяти (Гавань + Фарватер + Маяки + Океан) для глобальных слоёв LFM3."""

    def __init__(self, orig_attn: nn.Module, layer_idx: int, cfg: KKKConfig, router: VocabRouter):
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.router = router

        self.head_dim = getattr(orig_attn, "head_dim", 128)
        self.n_heads = getattr(orig_attn, "num_heads", 16)
        self.n_kv_heads = getattr(orig_attn, "num_key_value_heads", 4)
        self.n_gqa = self.n_heads // self.n_kv_heads

        self.kk_compress = nn.Linear(cfg.nope_dim, cfg.poly_dim, bias=False)
        nn.init.orthogonal_(self.kk_compress.weight)
        self.ocean_gate = nn.Parameter(torch.full((self.n_heads,), -2.2, dtype=torch.float32))
        self.harbor_gate = nn.Parameter(torch.full((self.n_heads,), -1.0, dtype=torch.float32))

        self.harbor = PolyAccumulator(cfg, self.head_dim, self.n_kv_heads, is_harbor=True)
        self.ocean = PolyAccumulator(cfg, self.head_dim, self.n_kv_heads, is_harbor=False)
        self.beacons = BeaconQueue(cfg, self.head_dim, self.n_kv_heads)
        self.last_diag: Dict[str, float] = {}

    @property
    def mem_device(self) -> torch.device:
        return torch.device("cpu") if self.cfg.memory_on_cpu else self.ocean_gate.device

    def reset_memory(self, device: Optional[torch.device] = None) -> None:
        dev = torch.device("cpu") if self.cfg.memory_on_cpu else (device or self.ocean_gate.device)
        self.harbor.reset(dev)
        self.ocean.reset(dev)
        self.beacons.reset(dev)
        self.last_diag.clear()

    def _apply_rope_chunk(self, k_raw: torch.Tensor, pos: torch.Tensor, rotary_emb) -> torch.Tensor:
        """Применяет нативный RoPE модели LFM3 к ключу k_raw [C, L, H_kv, D] на позициях pos [C, L]."""
        c_num, l_tok, h_kv, d = k_raw.shape
        x = k_raw.transpose(1, 2)  # [C, H_kv, L, D]
        cos, sin = rotary_emb(x, pos)
        half = d // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return ((x * cos.unsqueeze(1)) + (rot * sin.unsqueeze(1))).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        bsz, t_len, _ = hidden_states.shape
        dev = hidden_states.device
        in_dtype = hidden_states.dtype

        if cache_position is not None and int(cache_position[0].item()) == 0:
            self.reset_memory(dev)

        # 1. Штатные проекции и RMSNorm модели LFM3 до применения RoPE
        q = self.orig_attn.q_proj(hidden_states).view(bsz, t_len, self.n_heads, self.head_dim)
        k = self.orig_attn.k_proj(hidden_states).view(bsz, t_len, self.n_kv_heads, self.head_dim)
        v = self.orig_attn.v_proj(hidden_states).view(bsz, t_len, self.n_kv_heads, self.head_dim)
        q_nope = self.orig_attn.q_norm(q)
        k_nope = self.orig_attn.k_norm(k)

        # 2. Локальный эшелон: Фарватер (через штатный forward Lfm3Attention)
        fw_out, attn_weights = self.orig_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )

        # 3. Обновление Гавани, Маяков и Океана (только в режиме инференса / накопления)
        masks = getattr(self, "_batch_masks", (None, None, None))
        m_sys, m_ws, m_wb = masks if len(masks) == 3 else (masks[0], masks[1], None)
        rotary_emb = getattr(self.orig_attn, "rotary_emb", None)
        rope_fn = (lambda x, p: self._apply_rope_chunk(x, p, rotary_emb)) if rotary_emb is not None else (lambda x, p: x)

        mdev = self.mem_device
        if self.kk_compress.weight.device != mdev:
            self.kk_compress.to(mdev)

        if not self.training:
            self.beacons.apply_pending()

        if t_len > 1 and not self.training:
            kn_m = k_nope.to(mdev)
            v_m = v.to(mdev)
            ms_m = m_sys.to(mdev) if m_sys is not None else None
            mw_m = m_ws.to(mdev) if m_ws is not None else None
            mb_m = m_wb.to(mdev) if m_wb is not None else None
            rope_m = (lambda x, p: self._apply_rope_chunk(x.to(dev), p.to(dev), rotary_emb).to(mdev)) if rotary_emb is not None else (lambda x, p: x)
            feats = self.ocean.prepare_features(kn_m, self.kk_compress)
            cur_oc_res = self.ocean.resonance_from_features(*feats)
            w_nov = self.beacons.ingest(kn_m, v_m, rope_m, m_sys=ms_m, m_ws=mw_m, m_wb=mb_m, ocean_res=cur_oc_res)
            self.harbor.update(kn_m, v_m, self.kk_compress, w_nov, role_mask=ms_m, precomputed=feats)
            if self.ocean.tokens_seen <= 1e-6 and self.harbor.tokens_seen > 1e-6:
                self.ocean.copy_from(self.harbor)
            user_m = (1.0 - ms_m) if ms_m is not None else None
            self.ocean.update(kn_m, v_m, self.kk_compress, w_nov, role_mask=user_m, precomputed=feats)

        # 4. Чтение дальних эшелонов при достижении порога ACTIVATION_Z0 (всё в [B, T, 16, 128] ДО gate_proj и o_proj)
        z0_tot = self.harbor.tokens_seen + self.ocean.tokens_seen
        if z0_tot < self.cfg.activation_z0:
            self.last_diag = {"active": 0.0, "z0_tot": z0_tot}
            return fw_out, attn_weights

        if position_embeddings is not None:
            cos, sin = position_embeddings
            half = self.head_dim // 2
            q_rot = torch.cat([-q_nope[..., half:], q_nope[..., :half]], dim=-1)
            k_rot = torch.cat([-k_nope[..., half:], k_nope[..., :half]], dim=-1)
            q_roped = q_nope * cos.unsqueeze(2) + q_rot * sin.unsqueeze(2)
            k_roped = k_nope * cos.unsqueeze(2) + k_rot * sin.unsqueeze(2)
        else:
            q_roped, k_roped = q_nope, k_nope

        cache_obj = past_key_values
        if cache_obj is not None and hasattr(cache_obj, "layers") and self.layer_idx < len(cache_obj.layers):
            k_cache = cache_obj.layers[self.layer_idx].keys
            v_cache = cache_obj.layers[self.layer_idx].values
            k_all = k_cache.transpose(1, 2) if (k_cache is not None and k_cache.numel() > 0) else k_roped
            v_all = v_cache.transpose(1, 2) if (v_cache is not None and v_cache.numel() > 0) else v
        else:
            k_all, v_all = k_roped, v

        q_g = q_roped.float().view(bsz, t_len, self.n_kv_heads, self.n_gqa, self.head_dim)
        fw_raw = torch.einsum("btkgd,bskd->bkgts", q_g, k_all.float()) * (1.0 / math.sqrt(self.head_dim))
        if t_len > 1 and fw_raw.shape[-1] >= t_len:
            s_tot = fw_raw.shape[-1]
            c_mask = torch.triu(torch.ones((t_len, s_tot), dtype=torch.bool, device=dev), diagonal=s_tot - t_len + 1)
            fw_raw = fw_raw.masked_fill(c_mask.view(1, 1, 1, t_len, s_tot), -1e9)
        fw_scaled = fw_raw * self.cfg.inv_temp
        lse_fw = torch.logsumexp(fw_scaled, dim=-1).permute(0, 3, 1, 2).reshape(bsz, t_len, self.n_heads)
        fw_probs = torch.softmax(fw_scaled, dim=-1)
        out_fw = torch.einsum("bkgts,bskd->btkgd", fw_probs, v_all.float()).reshape(bsz, t_len, self.n_heads, self.head_dim)

        out_bc_m, lse_bc_m, b_probs = self.beacons.read(q_roped.to(mdev))
        out_oc_m, rel_oc_m = read_poly_single(self.ocean, q_nope.to(mdev), self.kk_compress, self.n_gqa)
        out_hb_m, _ = read_poly_single(self.harbor, q_nope.to(mdev), self.kk_compress, self.n_gqa)

        out_bc, lse_bc, out_oc, out_hb = out_bc_m.to(dev), lse_bc_m.to(dev), out_oc_m.to(dev), out_hb_m.to(dev)
        b_oc = self.ocean_gate.float().view(1, 1, self.n_heads)
        lse_oc = torch.log(rel_oc_m.to(dev).clamp_min(1e-4)) * self.cfg.inv_temp + b_oc
        if self.ocean.tokens_seen <= 1e-6:
            lse_oc = torch.full_like(lse_fw, -1e9)

        weights_3 = torch.softmax(torch.stack([lse_fw, lse_bc, lse_oc], dim=-1), dim=-1)
        g_hb_h = torch.sigmoid(self.harbor_gate.float()).view(1, 1, self.n_heads, 1)
        head_out = weights_3[..., 0:1] * out_fw + weights_3[..., 1:2] * out_bc + weights_3[..., 2:3] * out_oc + g_hb_h * out_hb

        g_proj = torch.sigmoid(self.orig_attn.gate_proj(hidden_states)).view(bsz, t_len, self.n_heads, 1)
        final_out = self.orig_attn.o_proj((head_out.to(in_dtype) * g_proj).reshape(bsz, t_len, -1))

        self.last_diag = {
            "active": 1.0,
            "z0_harbor": self.harbor.tokens_seen,
            "z0_ocean": self.ocean.tokens_seen,
            "w_fw_mean": float(weights_3[..., 0].mean().item()),
            "w_bc_mean": float(weights_3[..., 1].mean().item()),
            "w_oc_mean": float(weights_3[..., 2].mean().item()),
            "harbor_gate": float(g_hb_h.mean().item()),
            "top_slot": float(b_probs[:, :, -1, :].mean(dim=(0, 1)).view(self.cfg.beacon_queue_slots, self.cfg.beacon_token_len).sum(dim=-1).argmax().item()),
            "top_prob": float(b_probs[:, :, -1, :].mean(dim=(0, 1)).view(self.cfg.beacon_queue_slots, self.cfg.beacon_token_len).sum(dim=-1).max().item()),
            "last_bprobs": b_probs[:, :, -1, :].mean(dim=(0, 1)).view(self.cfg.beacon_queue_slots, self.cfg.beacon_token_len).sum(dim=-1).detach().cpu(),
        }
        return final_out, attn_weights

def patch_lfm3_with_kkk(model: nn.Module, cfg: Optional[KKKConfig] = None, router: Optional[VocabRouter] = None) -> List[int]:
    """Подключает Lfm3KKKAttentionWrapper ко всем глобальным слоям LFM3 и регистрирует хук маршрутизации токенов."""
    cfg = cfg or KKKConfig()
    router = router or VocabRouter()
    patched: List[int] = []
    wrappers: List[Lfm3KKKAttentionWrapper] = []

    layer_types = getattr(getattr(model, "config", None), "layer_types", None)
    for il, layer in enumerate(model.model.layers):
        attn = getattr(layer, "self_attn", None)
        is_full = (layer_types[il] == "full_attention") if (layer_types is not None and il < len(layer_types)) else (getattr(layer, "layer_type", "") == "full_attention")
        if attn is not None and is_full:
            layer_dev = next(attn.parameters()).device
            wrap = Lfm3KKKAttentionWrapper(attn, il, cfg, router).to(layer_dev)
            layer.self_attn = wrap
            patched.append(il)
            wrappers.append(wrap)

    def _pre_hook(module, args, kwargs):
        inp_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        if inp_ids is not None:
            pos_ids = kwargs.get("position_ids", None)
            if pos_ids is not None and int(pos_ids.reshape(-1)[0].item()) == 0:
                router.reset_session()
            masks = router.build_masks(inp_ids)
            for w in wrappers:
                w._batch_masks = masks

    def _post_hook(module, args, kwargs, output):
        cache_obj = kwargs.get("past_key_values", None)
        if cache_obj is None and hasattr(output, "past_key_values"):
            cache_obj = output.past_key_values
        if cache_obj is not None and hasattr(cache_obj, "layers"):
            for il in patched:
                if il < len(cache_obj.layers):
                    l_c = cache_obj.layers[il]
                    if getattr(l_c, "keys", None) is not None and l_c.keys.shape[2] > cfg.n_ctx:
                        l_c.keys = l_c.keys[:, :, -cfg.n_ctx:].contiguous()
                        l_c.values = l_c.values[:, :, -cfg.n_ctx:].contiguous()

    model.model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    model.model.register_forward_hook(_post_hook, with_kwargs=True)
    model._kkk_wrappers = wrappers  # type: ignore[attr-defined]
    model._kkk_router = router      # type: ignore[attr-defined]
    return patched


def load_kkk_weights(model: nn.Module, weights_path: str, gguf_py_dir: Optional[str] = None) -> List[int]:
    """Универсальный загрузчик весов KKK из .pt чекпоинта или .gguf файла в пропатченную модель LFM3."""
    wrappers: List[Lfm3KKKAttentionWrapper] = getattr(model, "_kkk_wrappers", [])
    if not wrappers:
        raise RuntimeError("Модель не пропатчена: сначала вызовите patch_lfm3_with_kkk(model).")
    dev = next(model.parameters()).device
    loaded: List[int] = []

    def _copy_gate(param: nn.Parameter, src: torch.Tensor) -> None:
        s = src.float().to(dev).reshape(-1)
        if s.numel() == 1 and param.numel() > 1:
            param.data.fill_(float(s.item()))
        else:
            param.data.copy_(s.view_as(param))

    if weights_path.endswith(".gguf"):
        import sys
        if gguf_py_dir and gguf_py_dir not in sys.path:
            sys.path.insert(0, gguf_py_dir)
        from gguf import GGUFReader
        reader = GGUFReader(weights_path, mode="r")
        t_map = {t.name: torch.tensor(t.data.copy(), dtype=torch.float32) for t in reader.tensors if "attn_kk_" in t.name or "attn_ocean_" in t.name or "attn_harbor_" in t.name}
        for w in wrappers:
            il = w.layer_idx
            w.kk_compress.weight.data.copy_(t_map[f"blk.{il}.attn_kk_compress.weight"].to(w.mem_device))
            _copy_gate(w.ocean_gate, t_map[f"blk.{il}.attn_ocean_gate"])
            if f"blk.{il}.attn_harbor_gate" in t_map:
                _copy_gate(w.harbor_gate, t_map[f"blk.{il}.attn_harbor_gate"])
            loaded.append(il)
    else:
        ckpt = torch.load(weights_path, map_location=dev, weights_only=True)
        for w in wrappers:
            il = w.layer_idx
            w.kk_compress.weight.data.copy_(ckpt["layers"][il]["kk_compress"].float().to(w.mem_device))
            _copy_gate(w.ocean_gate, ckpt["layers"][il]["ocean_gate"])
            if "harbor_gate" in ckpt["layers"][il]:
                _copy_gate(w.harbor_gate, ckpt["layers"][il]["harbor_gate"])
            loaded.append(il)
    return loaded
