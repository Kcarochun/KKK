from .config import KKKConfig, VocabRouter
from .poly_memory import PolyAccumulator, extract_nope64
from .beacon_queue import BeaconQueue
from .attention_wrapper import Lfm3KKKAttentionWrapper, patch_lfm3_with_kkk, load_kkk_weights

__version__ = "2.1.0"
__all__ = [
    "KKKConfig",
    "VocabRouter",
    "PolyAccumulator",
    "extract_nope64",
    "BeaconQueue",
    "Lfm3KKKAttentionWrapper",
    "patch_lfm3_with_kkk",
    "load_kkk_weights",
]
