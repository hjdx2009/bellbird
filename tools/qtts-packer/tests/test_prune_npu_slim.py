"""Unit tests for tools/qtts-packer/prune_npu_slim.py."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

PACKER_DIR = Path(__file__).resolve().parent.parent
if str(PACKER_DIR) not in sys.path:
    sys.path.insert(0, str(PACKER_DIR))

from prune_npu_slim import prune_qtts_for_full_npu  # noqa: E402
from qtts_packer.format import (  # noqa: E402
    QuantDType,
    TensorBlob,
    TensorModule,
    inspect_qtts_container,
    write_qtts_container,
)


def _make_blob(name: str, shape: tuple[int, ...], payload: bytes) -> TensorBlob:
    return TensorBlob(
        name=name,
        module=TensorModule.TALKER,
        dtype=QuantDType.F16,
        group_size=0,
        shape=shape,
        payload=payload,
    )


def test_prune_qtts_for_full_npu_strips_only_npu_offloaded_prefixes(tmp_path: Path) -> None:
    src = tmp_path / "voxcpm2_full.qtts"
    dst = tmp_path / "voxcpm2_slim.qtts"

    embed = np.arange(16, dtype=np.float16).tobytes()
    vae_enc = np.arange(8, dtype=np.float16).tobytes()
    vae_dec = np.arange(12, dtype=np.float16).tobytes()
    stop_w = np.arange(8, dtype=np.float16).tobytes()
    dup = bytes(range(64))

    tensors = [
        _make_blob("base_lm.embed_tokens.weight", (4, 4), embed),
        _make_blob("base_lm.layers.0.self_attn.q_proj.weight", (8, 4), dup),
        _make_blob("base_lm.norm.weight", (32,), dup),
        _make_blob("residual_lm.layers.0.mlp.gate_proj.weight", (8, 4), dup),
        _make_blob("feat_encoder.in_proj.weight", (8, 4), dup),
        _make_blob("enc_to_lm_proj.weight", (8, 4), dup),
        _make_blob("feat_decoder.estimator.layers.0.weight", (8, 4), dup),
        _make_blob("audio_vae.encoder.block.0.weight", (8,), vae_enc),
        _make_blob("audio_vae.decoder.block.0.weight", (12,), vae_dec),
        _make_blob("stop_proj.weight", (8,), stop_w),
    ]
    meta = {
        "model_id": "openbmb/VoxCPM2",
        "model_config": {"architecture": "voxcpm2", "patch_size": 4},
    }
    write_qtts_container(src, meta, tensors, vocab=None, prefix_kvs=[], flags=0)

    res = prune_qtts_for_full_npu(src, dst)
    assert res["src_tensors"] == 10
    assert res["pruned_tensors"] == 6
    assert res["kept_tensors"] == 4
    assert res["dst_bytes"] < res["src_bytes"]

    rb = inspect_qtts_container(dst)
    assert rb.metadata["model_config"]["npu_only"] is True
    assert set(rb.tensors.keys()) == {
        "base_lm.embed_tokens.weight",
        "audio_vae.encoder.block.0.weight",
        "audio_vae.decoder.block.0.weight",
        "stop_proj.weight",
    }
    assert rb.model_fingerprint.hex() == res["fingerprint"]

    # Independently verify header CRC32 and 64-byte payload alignment
    raw = dst.read_bytes()
    expected_crc = struct.unpack_from("<I", raw, 100)[0]
    assert (zlib.crc32(raw[:100]) & 0xFFFFFFFF) == expected_crc
    for tinfo in rb.tensors.values():
        assert tinfo["data_offset"] % 64 == 0
    assert raw[
        rb.tensors["base_lm.embed_tokens.weight"]["data_offset"] :
        rb.tensors["base_lm.embed_tokens.weight"]["data_offset"] + len(embed)
    ] == embed


def test_prune_rejects_missing_embed_tokens(tmp_path: Path) -> None:
    src = tmp_path / "broken.qtts"
    dst = tmp_path / "out.qtts"
    write_qtts_container(
        src,
        {"model_id": "broken"},
        [_make_blob("base_lm.layers.0.weight", (8, 4), bytes(64))],
        vocab=None,
        prefix_kvs=[],
        flags=0,
    )
    with pytest.raises(ValueError, match="base_lm.embed_tokens.weight"):
        prune_qtts_for_full_npu(src, dst)


def test_prune_quantize_embed_q8_matches_canonical_q8(tmp_path: Path) -> None:
    from qtts_packer.quant import dequantize_q8_0_g32

    src = tmp_path / "full.qtts"
    dst = tmp_path / "slim_q8.qtts"
    rng = np.random.default_rng(7)
    emb_f16 = rng.normal(0.0, 0.25, size=(8, 64)).astype(np.float16)
    write_qtts_container(
        src,
        {"model_id": "openbmb/VoxCPM2", "model_config": {"architecture": "voxcpm2"}},
        [
            _make_blob("base_lm.embed_tokens.weight", (8, 64), emb_f16.tobytes()),
            _make_blob("base_lm.layers.0.weight", (8, 64), bytes(64)),
        ],
        vocab=None,
        prefix_kvs=[],
        flags=0,
    )
    res = prune_qtts_for_full_npu(src, dst, quantize_embed_q8=True)
    assert res["embed_quantized_q8"] is True
    rb = inspect_qtts_container(dst)
    tinfo = rb.tensors["base_lm.embed_tokens.weight"]
    assert tinfo["dtype"] == int(QuantDType.Q8_0G32)
    assert tinfo["group_size"] == 32
    raw = dst.read_bytes()
    payload = raw[tinfo["data_offset"] : tinfo["data_offset"] + tinfo["data_len"]]
    rec = dequantize_q8_0_g32(payload, 8, 64, group_size=32)
    ref = emb_f16.astype(np.float32)
    sqnr_db = 10.0 * np.log10(np.sum(ref**2) / np.sum((ref - rec) ** 2))
    assert sqnr_db > 40.0
