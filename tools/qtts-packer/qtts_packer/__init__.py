"""Offline packer for canonical device-independent `.qtts` (`QTTS0001` v1) containers."""

from .format import (
    QTTS_FLAG_ENCODER_STRIPPED,
    QTTS_FLAG_HAS_PREFIX_KV,
    QTTS_FLAG_VOCAB_PRUNED,
    QTTS_MAGIC,
    QTTS_VERSION,
    QuantDType,
    TensorModule,
)
from .packer import PackConfig, PackReport, pack_qwen3_tts
from .voxcpm15 import (
    VoxCpm15PackConfig,
    fold_audiovae_state_dict,
    fold_weight_norm,
    pack_voxcpm15,
)

__all__ = [
    "QTTS_MAGIC",
    "QTTS_VERSION",
    "QTTS_FLAG_ENCODER_STRIPPED",
    "QTTS_FLAG_VOCAB_PRUNED",
    "QTTS_FLAG_HAS_PREFIX_KV",
    "QuantDType",
    "TensorModule",
    "PackConfig",
    "PackReport",
    "pack_qwen3_tts",
    "VoxCpm15PackConfig",
    "fold_weight_norm",
    "fold_audiovae_state_dict",
    "pack_voxcpm15",
]
