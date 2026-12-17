import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple
import torch


@dataclass
class KKKConfig:
    # 1. Геометрия Гавани и Фарватера (n_ctx и n_batch задаются при запуске; системные промпты в Гавани, --keep 0)
    n_ctx: int = 4096
    n_batch: int = 512
    nope_dim: int = 64
    poly_dim: int = 96

    # 2. Геометрия Маяка (16 голова + 48 хвост = 64) и перекрытия (72 = 64 + 8)
    beacon_head_len: int = 16
    beacon_tail_len: int = 48
    beacon_edge_left: int = 8
    beacon_score_win: int = 32
    beacon_anchor_pos: int = 0

    # 3. Геометрия очереди Маяков и 4-кандидатного турнира (64 + 4 -> 64)
    beacon_queue_slots: int = 64
    beacon_group_a_size: int = 60
    beacon_group_b_size: int = 4
    beacon_batch_candidates: int = 4
    beacon_nms_radius: float = 64.5
    beacon_redundancy_weight: float = 25.0
    beacon_group_a_bias: float = 0.15

    # 4. Временные шкалы, пороги активации и динамическая температура
    bg64_ema_decay: float = 0.98
    novelty_min: float = 0.02
    novelty_max: float = 1.50
    ocean_tau_base: float = 120000.0
    ocean_tau_slope: float = 0.45
    sys_temp: float = 0.1
    use_square_softmax: bool = False
    memory_on_cpu: bool = True

    @property
    def beacon_token_len(self) -> int:
        return self.beacon_head_len + self.beacon_tail_len  # 64

    @property
    def beacon_stream_overlap(self) -> int:
        return self.beacon_token_len + self.beacon_edge_left  # 72

    @property
    def min_stream_tokens(self) -> int:
        return self.beacon_stream_overlap + self.beacon_token_len  # 136

    @property
    def total_beacon_kv(self) -> int:
        return self.beacon_queue_slots * self.beacon_token_len  # 4096

    @property
    def activation_z0(self) -> float:
        return max(0.0, float(self.n_ctx - self.n_batch))

    @property
    def inv_temp(self) -> float:
        return 1.0 / max(0.05, self.sys_temp)

    @property
    def topk_candidates(self) -> int:
        k_val = int(math.ceil(160.0 * max(0.0, float(self.sys_temp))))
        return max(1, min(self.beacon_token_len, k_val))


class VocabRouter:
    """Динамически извлекает из словаря токены разметки (\n/\r/\t) и теги ChatML system."""

    def __init__(self, tokenizer=None):
        self.ws_token_ids: Set[int] = set()
        self.word_start_ids: Set[int] = set()
        self.im_start_id: Optional[int] = None
        self.im_end_id: Optional[int] = None
        self.system_seq: List[int] = []
        self._in_system: bool = False
        self._pending_start: bool = False
        self._role_buf: List[int] = []
        if tokenizer is not None:
            self.bind_tokenizer(tokenizer)

    def bind_tokenizer(self, tokenizer) -> None:
        self.ws_token_ids.clear()
        self.word_start_ids.clear()
        vocab_sz = getattr(tokenizer, "vocab_size", len(tokenizer))
        for tid in range(vocab_sz):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            if not piece:
                continue
            if all(ch in "\n\r\t" for ch in piece):
                self.ws_token_ids.add(tid)
            if piece[0] in (" ", "\u2581", "\n", "\r", "\t", "[", "«", '"'):
                self.word_start_ids.add(tid)

        s_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
        e_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(s_ids) == 1:
            self.im_start_id = int(s_ids[0])
        if len(e_ids) == 1:
            self.im_end_id = int(e_ids[0])
        self.system_seq = [int(x) for x in tokenizer.encode("system", add_special_tokens=False)]

    def reset_session(self) -> None:
        self._in_system = False
        self._pending_start = False
        self._role_buf.clear()

    def build_masks(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Возвращает (m_sys, m_ws, m_wb) формы [T] на устройстве token_ids."""
        flat = token_ids.reshape(-1).tolist()
        t_len = len(flat)
        m_sys = [0.0] * t_len
        m_ws = [1.0] * t_len
        role_len = len(self.system_seq)

        for idx, tid in enumerate(flat):
            if tid in self.ws_token_ids:
                m_ws[idx] = 0.0

            if self.im_start_id is not None and tid == self.im_start_id:
                self._pending_start = True
                self._in_system = False
                self._role_buf.clear()
                m_sys[idx] = 1.0
                continue

            if self._pending_start:
                self._role_buf.append(tid)
                if len(self._role_buf) == role_len:
                    if self._role_buf == self.system_seq:
                        self._in_system = True
                        for back in range(role_len):
                            m_sys[idx - back] = 1.0
                    else:
                        if idx - role_len >= 0:
                            m_sys[idx - role_len] = 0.0
                    self._pending_start = False
                    self._role_buf.clear()
                continue

            if self._in_system:
                m_sys[idx] = 1.0
                if self.im_end_id is not None and tid == self.im_end_id:
                    self._in_system = False

        dev = token_ids.device
        m_wb = [1.0 if tid in self.word_start_ids else 0.0 for tid in flat]
        return (
            torch.tensor(m_sys, dtype=torch.float32, device=dev),
            torch.tensor(m_ws, dtype=torch.float32, device=dev),
            torch.tensor(m_wb, dtype=torch.float32, device=dev),
        )
