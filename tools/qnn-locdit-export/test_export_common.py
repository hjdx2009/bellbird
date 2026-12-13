"""Unit tests for shared QNN exporter helpers in export_common.py."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from export_common import (
    build_longrope_tables,
    default_voxcpm2_hf_dir,
    make_int4_initializer,
    pack_int4_bytes,
)


def test_default_voxcpm2_hf_dir_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOXCPM2_HF_DIR", raising=False)
    assert default_voxcpm2_hf_dir() == "./voxcpm2-hf"
    monkeypatch.setenv("VOXCPM2_HF_DIR", "/custom/models/voxcpm2")
    assert default_voxcpm2_hf_dir() == "/custom/models/voxcpm2"


def test_build_longrope_tables_shape_and_identities() -> None:
    head_dim = 128
    seq_len = 16
    max_pos = 131072
    orig_max_pos = 32768
    short_factor = [1.0 + 0.05 * i for i in range(head_dim // 2)]

    cos, sin = build_longrope_tables(
        head_dim=head_dim,
        seq_len=seq_len,
        rope_theta=10000.0,
        max_pos=max_pos,
        orig_max_pos=orig_max_pos,
        short_factor=short_factor,
    )

    assert cos.shape == (1, 1, seq_len, head_dim)
    assert sin.shape == (1, 1, seq_len, head_dim)
    assert cos.dtype == np.float32
    assert sin.dtype == np.float32
    assert np.all(np.isfinite(cos))
    assert np.all(np.isfinite(sin))

    expected_scale = math.sqrt(1.0 + math.log(max_pos / orig_max_pos) / math.log(orig_max_pos))
    # Position 0 has angle 0 => cos = scaling_factor, sin = 0
    np.testing.assert_allclose(cos[0, 0, 0, :], expected_scale, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sin[0, 0, 0, :], 0.0, atol=1e-7)

    # First and second halves repeat identical frequencies
    half = head_dim // 2
    np.testing.assert_array_equal(cos[..., :half], cos[..., half:])
    np.testing.assert_array_equal(sin[..., :half], sin[..., half:])

    # cos^2 + sin^2 == scaling_factor^2 everywhere
    np.testing.assert_allclose(cos**2 + sin**2, expected_scale**2, rtol=1e-5, atol=1e-5)


def test_pack_int4_bytes_even_and_odd() -> None:
    # Even count: [-8, 7, -1, 0] -> nibbles [0x8, 0x7, 0xF, 0x0] -> bytes [0x78, 0x0F]
    arr_even = np.array([[-8, 7], [-1, 0]], dtype=np.int8)
    assert pack_int4_bytes(arr_even) == bytes([0x78, 0x0F])

    # Odd count: [3, -2, 5] -> nibbles [0x3, 0xE, 0x5, 0x0] -> bytes [0xE3, 0x05]
    arr_odd = np.array([3, -2, 5], dtype=np.int8)
    assert pack_int4_bytes(arr_odd) == bytes([0xE3, 0x05])


def test_make_int4_initializer_tensor_proto() -> None:
    onnx = pytest.importorskip("onnx")

    arr = np.array([[-8, 7, -1], [0, 3, -2]], dtype=np.int8)
    proto = make_int4_initializer("w_q", arr)
    assert proto.name == "w_q"
    assert proto.data_type == onnx.TensorProto.INT4
    assert list(proto.dims) == [2, 3]
    assert proto.raw_data == bytes([0x78, 0x0F, 0xE3])

    odd_arr = np.array([5, -4, 7], dtype=np.int8)
    odd_proto = make_int4_initializer("w_odd", odd_arr)
    assert list(odd_proto.dims) == [3]
    assert odd_proto.raw_data == bytes([0xC5, 0x07])
