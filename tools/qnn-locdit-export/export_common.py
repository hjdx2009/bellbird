"""Shared numerical and ONNX packing helpers for VoxCPM2 QNN exporters."""
from __future__ import annotations

import math
import os
from typing import Any, Sequence, Tuple

import numpy as np


def default_voxcpm2_hf_dir() -> str:
    """Default VoxCPM2 HuggingFace weights directory (overridable via VOXCPM2_HF_DIR)."""
    return os.environ.get("VOXCPM2_HF_DIR", "./voxcpm2-hf")


def pack_int4_bytes(arr_i8: np.ndarray) -> bytes:
    """Pack signed INT4 values [-8, 7] into ONNX opset-21 little-endian nibble pairs."""
    flat = (arr_i8.astype(np.int8).ravel() & 0x0F).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


def make_int4_initializer(name: str, arr_i8: np.ndarray) -> Any:
    """Build an ONNX opset-21 INT4 TensorProto initializer from signed int8 values in [-8, 7]."""
    import onnx
    from onnx import TensorProto

    t = onnx.TensorProto()
    t.name = name
    t.data_type = TensorProto.INT4
    t.dims.extend(int(d) for d in arr_i8.shape)
    t.raw_data = pack_int4_bytes(arr_i8)
    return t


def build_longrope_tables(
    head_dim: int,
    seq_len: int,
    rope_theta: float,
    max_pos: int,
    orig_max_pos: int,
    short_factor: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact MiniCPMLongRoPE cos/sin of shape [1, 1, seq_len, head_dim] (float32)."""
    half = head_dim // 2
    scale = float(max_pos) / float(max(orig_max_pos, 2))
    scaling_factor = math.sqrt(1.0 + math.log(scale) / math.log(float(max(orig_max_pos, 2))))
    inv_freq = 1.0 / (
        float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    )
    ext = np.array(short_factor[:half], dtype=np.float64)
    t = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(t, 1.0 / ext) * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = (np.cos(emb) * scaling_factor).astype(np.float32).reshape(1, 1, seq_len, head_dim)
    sin = (np.sin(emb) * scaling_factor).astype(np.float32).reshape(1, 1, seq_len, head_dim)
    return cos, sin
