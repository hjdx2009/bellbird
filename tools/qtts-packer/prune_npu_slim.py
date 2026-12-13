#!/usr/bin/env python3
"""Create a Full-NPU-only slim VoxCPM2 `.qtts` container by stripping redundant CPU weights.

In Bellbird's Full-NPU execution profile (`ExecutionProfile::FullAccel`), five precompiled
NPU subgraphs own `base_lm` (28L), `residual_lm` (8L), `feat_encoder` (+ `enc_to_lm_proj`),
and `feat_decoder` (`LocDiT`). Keeping CPU copies of those weights inside `voxcpm2.qtts`
duplicates ~1.41 GiB on disk and forces an unused `.repack` cache build on-device.

This tool streams a canonical QTTS v1 container into a slim NPU-only `.qtts` (~490 MiB):
- Preserves `base_lm.embed_tokens.*`, full 48 kHz `audio_vae.*` (both encoder for zero-shot
  voice cloning and decoder), `fsq_layer.*`, `lm_to_dit_proj.*`, `res_to_dit_proj.*`,
  `fusion_concat_proj.*`, `stop_proj.*`, `stop_head.*`, Section 2 (`vocab` + tokenizer),
  and Section 3 (`prefix_kv`).
- Strips ONLY the 6 Full-NPU-offloaded prefixes.
- Stamps `model_config.npu_only = true`, recomputes canonical 128-bit SHA-256 fingerprint
  and header IEEE CRC32, and writes atomically with zero third-party dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

QTTS_MAGIC = b"QTTS0001"
QTTS_VERSION = 1
QTTS_HEADER_LEN = 128
DTYPE_F16 = 1
DTYPE_Q8_0G32 = 3

FULL_NPU_PRUNE_PREFIXES: tuple[str, ...] = (
    "base_lm.layers.",
    "base_lm.norm.",
    "residual_lm.",
    "feat_encoder.",
    "enc_to_lm_proj.",
    "feat_decoder.",
)

REQUIRED_KEPT_TENSORS: tuple[str, ...] = (
    "base_lm.embed_tokens.weight",
)


def align_up(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def is_pruned_tensor(name: str, prefixes: tuple[str, ...] = FULL_NPU_PRUNE_PREFIXES) -> bool:
    return any(name.startswith(p) for p in prefixes)


def _quantize_f16_embed_to_q8_g32(raw_f16: bytes, rows: int, dim: int, group_size: int = 32) -> bytes:
    """Convert an F16 [rows, dim] embedding tensor into canonical Q8_0_G32 bytes."""
    import numpy as np

    w_f32 = np.frombuffer(raw_f16, dtype="<f2").reshape(rows, dim).astype(np.float32)
    blocks = w_f32.reshape(rows, dim // group_size, group_size)
    amax = np.max(np.abs(blocks), axis=-1)
    scales_f32 = amax / np.float32(127.0)
    # IEEE round-to-nearest-even F32 -> BF16 uint16 (matches qtts_packer.quant.f32_to_bf16_u16)
    bits = np.ascontiguousarray(scales_f32, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    scales_bf16 = ((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    scales_eff = (scales_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)[..., None]

    inv_scales = np.where(scales_eff != 0.0, 1.0 / scales_eff, 0.0).astype(np.float32)
    q_i8 = np.clip(np.rint(blocks * inv_scales), -127, 127).astype(np.int8).reshape(rows, dim)

    scales_bytes = scales_bf16.astype("<u2").tobytes()
    pad_len = align_up(len(scales_bytes), 64) - len(scales_bytes)
    return scales_bytes + (b"\x00" * pad_len) + q_i8.tobytes()


def prune_qtts_for_full_npu(
    src_path: Path,
    dst_path: Path,
    *,
    prefixes: tuple[str, ...] = FULL_NPU_PRUNE_PREFIXES,
    quantize_embed_q8: bool = False,
    chunk_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    """Stream-prune a VoxCPM2 `.qtts` container into a Full-NPU-only slim `.qtts`."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source .qtts not found: {src_path}")

    with open(src_path, "rb") as fin:
        hdr = fin.read(QTTS_HEADER_LEN)
        if len(hdr) != QTTS_HEADER_LEN or hdr[:8] != QTTS_MAGIC:
            raise ValueError(f"{src_path}: invalid QTTS magic/header")
        version, flags = struct.unpack_from("<II", hdr, 8)
        if version != QTTS_VERSION:
            raise ValueError(f"{src_path}: unsupported QTTS version {version}")
        expected_crc = struct.unpack_from("<I", hdr, 100)[0]
        actual_crc = zlib.crc32(hdr[:100]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"{src_path}: header CRC32 mismatch (0x{actual_crc:08x} != 0x{expected_crc:08x})"
            )

        (
            meta_off,
            meta_len,
            vocab_off,
            vocab_len,
            prefix_off,
            prefix_len,
            index_off,
            index_len,
            tensor_count,
        ) = struct.unpack_from("<QQQQQQQQI", hdr, 32)

        # Section 1: metadata JSON
        fin.seek(meta_off)
        meta_raw = fin.read(meta_len)
        metadata: dict[str, Any] = json.loads(meta_raw.decode("utf-8"))

        # Section 2: vocab
        if vocab_len > 0:
            fin.seek(vocab_off)
            vocab_bytes = fin.read(vocab_len)
        else:
            vocab_bytes = b""

        # Section 3: prefix_kv index + payload descriptors
        prefix_entries: list[tuple[bytes, tuple[int, ...], int, int, int, int]] = []
        if prefix_len > 0:
            fin.seek(prefix_off)
            pbytes = fin.read(prefix_len)
            vcount = struct.unpack_from("<I", pbytes, 0)[0]
            pos = 8
            for _ in range(vcount):
                vid_len = struct.unpack_from("<I", pbytes, pos)[0]
                pos += 4
                vid_bytes = pbytes[pos : pos + vid_len]
                pos += vid_len
                vals = struct.unpack_from("<IIIIHHQQQQ", pbytes, pos)
                pos += 52
                k_off, k_len, v_off, v_len = vals[6], vals[7], vals[8], vals[9]
                prefix_entries.append((vid_bytes, vals[:6], k_off, k_len, v_off, v_len))

        # Section 4: tensor index
        fin.seek(index_off)
        ibytes = fin.read(index_len)
        pos = 0
        # Each entry: (name, name_bytes, head8, src_off_or_None, d_len, override_bytes_or_None)
        kept_tensors: list[tuple[str, bytes, tuple[int, ...], int | None, int, bytes | None]] = []
        pruned_count = 0
        pruned_bytes = 0
        embed_quantized = False
        for _ in range(tensor_count):
            nlen = struct.unpack_from("<I", ibytes, pos)[0]
            pos += 4
            name_bytes = ibytes[pos : pos + nlen]
            name = name_bytes.decode("utf-8")
            pos += nlen
            fields = struct.unpack_from("<HHHHQQQQQQ", ibytes, pos)
            pos += 56
            d_off, d_len = fields[8], fields[9]
            if is_pruned_tensor(name, prefixes):
                pruned_count += 1
                pruned_bytes += d_len
            elif (
                quantize_embed_q8
                and name == "base_lm.embed_tokens.weight"
                and fields[1] == DTYPE_F16
                and fields[3] == 2
                and fields[5] > 0
                and (fields[5] % 32) == 0
            ):
                rows, dim = int(fields[4]), int(fields[5])
                fin.seek(d_off)
                raw_f16 = fin.read(d_len)
                q8_bytes = _quantize_f16_embed_to_q8_g32(raw_f16, rows, dim, group_size=32)
                new_head8 = (fields[0], DTYPE_Q8_0G32, 32, fields[3], fields[4], fields[5], fields[6], fields[7])
                kept_tensors.append((name, name_bytes, new_head8, None, len(q8_bytes), q8_bytes))
                embed_quantized = True
            else:
                kept_tensors.append((name, name_bytes, fields[:8], d_off, d_len, None))

        kept_names = {t[0] for t in kept_tensors}
        for req in REQUIRED_KEPT_TENSORS:
            if req not in kept_names:
                raise ValueError(f"Required CPU tensor missing after pruning: {req}")

        # Stamp slim metadata
        model_cfg = metadata.get("model_config")
        if not isinstance(model_cfg, dict):
            model_cfg = {}
            metadata["model_config"] = model_cfg
        model_cfg["npu_only"] = True
        metadata["npu_slim_pruned_prefixes"] = list(prefixes)
        new_meta_bytes = json.dumps(
            metadata, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        # Compute new 64B-aligned layout
        new_meta_off = align_up(QTTS_HEADER_LEN, 64)
        new_vocab_off = align_up(new_meta_off + len(new_meta_bytes), 64)
        new_prefix_off = align_up(new_vocab_off + len(vocab_bytes), 64)

        new_prefix_len = 8 if prefix_entries else 0
        for vid_bytes, *_ in prefix_entries:
            new_prefix_len += 4 + len(vid_bytes) + 52

        new_index_off = align_up(new_prefix_off + new_prefix_len, 64)
        new_index_len = sum(4 + len(t[1]) + 56 for t in kept_tensors)

        cursor = align_up(new_index_off + new_index_len, 64)

        # Build new prefix_kv index and payload copy plan
        prefix_index_parts: list[bytes] = []
        # (src_off_or_None, dst_off, length, override_bytes_or_None)
        copy_plan: list[tuple[int | None, int, int, bytes | None]] = []
        if prefix_entries:
            prefix_index_parts.append(struct.pack("<II", len(prefix_entries), 0))
            for vid_bytes, head6, src_k_off, k_len, src_v_off, v_len in prefix_entries:
                dst_k_off = align_up(cursor, 64)
                copy_plan.append((src_k_off, dst_k_off, k_len, None))
                dst_v_off = align_up(dst_k_off + k_len, 64)
                copy_plan.append((src_v_off, dst_v_off, v_len, None))
                cursor = align_up(dst_v_off + v_len, 64)
                prefix_index_parts.append(
                    struct.pack("<I", len(vid_bytes))
                    + vid_bytes
                    + struct.pack(
                        "<IIIIHHQQQQ",
                        *head6,
                        dst_k_off,
                        k_len,
                        dst_v_off,
                        v_len,
                    )
                )
        new_prefix_index_bytes = b"".join(prefix_index_parts)
        assert len(new_prefix_index_bytes) == new_prefix_len

        # Build new tensor index and append payload copy plan
        tensor_index_parts: list[bytes] = []
        for _name, name_bytes, head8, src_off, d_len, override_bytes in kept_tensors:
            dst_off = align_up(cursor, 64)
            copy_plan.append((src_off, dst_off, d_len, override_bytes))
            cursor = align_up(dst_off + d_len, 64)
            tensor_index_parts.append(
                struct.pack("<I", len(name_bytes))
                + name_bytes
                + struct.pack("<HHHHQQQQQQ", *head8, dst_off, d_len)
            )
        new_tensor_index_bytes = b"".join(tensor_index_parts)
        assert len(new_tensor_index_bytes) == new_index_len

        # Stream-write & hash atomically
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(
            dir=dst_path.parent,
            prefix=f".{dst_path.name}.",
            suffix=".tmp",
            delete=False,
        )
        tmp_path = Path(tmp.name)
        try:
            with tmp as fout:
                # Reserve 128-byte header slot
                fout.write(b"\x00" * QTTS_HEADER_LEN)

                def write_at(off: int, data: bytes) -> None:
                    cur = fout.tell()
                    if off > cur:
                        fout.write(b"\x00" * (off - cur))
                    elif off < cur:
                        fout.seek(off)
                    fout.write(data)

                fp_hash = hashlib.sha256()
                write_at(new_meta_off, new_meta_bytes)
                fp_hash.update(new_meta_bytes)

                if vocab_bytes:
                    write_at(new_vocab_off, vocab_bytes)
                    fp_hash.update(vocab_bytes)

                if new_prefix_index_bytes:
                    write_at(new_prefix_off, new_prefix_index_bytes)
                    fp_hash.update(new_prefix_index_bytes)

                write_at(new_index_off, new_tensor_index_bytes)
                fp_hash.update(new_tensor_index_bytes)

                for src_off, dst_off, length, override_bytes in copy_plan:
                    cur = fout.tell()
                    if dst_off > cur:
                        fout.write(b"\x00" * (dst_off - cur))
                    if override_bytes is not None:
                        fout.write(override_bytes)
                        fp_hash.update(override_bytes)
                    else:
                        assert src_off is not None
                        fin.seek(src_off)
                        rem = length
                        while rem > 0:
                            buf = fin.read(min(rem, chunk_bytes))
                            if not buf:
                                raise IOError(f"Unexpected EOF reading {src_path} at offset {src_off}")
                            fout.write(buf)
                            fp_hash.update(buf)
                            rem -= len(buf)

                fingerprint = fp_hash.digest()[:16]
                hdr_prefix = struct.pack(
                    "<8sII16sQQQQQQQQI",
                    QTTS_MAGIC,
                    QTTS_VERSION,
                    flags,
                    fingerprint,
                    new_meta_off,
                    len(new_meta_bytes),
                    new_vocab_off if vocab_bytes else 0,
                    len(vocab_bytes),
                    new_prefix_off if new_prefix_index_bytes else 0,
                    len(new_prefix_index_bytes),
                    new_index_off,
                    len(new_tensor_index_bytes),
                    len(kept_tensors),
                )
                assert len(hdr_prefix) == 100
                crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
                header = hdr_prefix + struct.pack("<I24s", crc, b"\x00" * 24)
                fout.seek(0)
                fout.write(header)
                fout.flush()
                os.fsync(fout.fileno())
            os.replace(tmp_path, dst_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return {
        "src_path": str(src_path),
        "dst_path": str(dst_path),
        "src_bytes": src_path.stat().st_size,
        "dst_bytes": dst_path.stat().st_size,
        "saved_bytes": src_path.stat().st_size - dst_path.stat().st_size,
        "src_tensors": tensor_count,
        "kept_tensors": len(kept_tensors),
        "pruned_tensors": pruned_count,
        "pruned_payload_bytes": pruned_bytes,
        "embed_quantized_q8": embed_quantized,
        "fingerprint": fingerprint.hex(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Strip Full-NPU-duplicated CPU weights from a VoxCPM2 .qtts container."
    )
    ap.add_argument("--input", "-i", type=Path, required=True, help="Source VoxCPM2 .qtts")
    ap.add_argument("--output", "-o", type=Path, required=True, help="Output slim NPU-only .qtts")
    ap.add_argument(
        "--quantize-embed-q8",
        action="store_true",
        help="Quantize F16 base_lm.embed_tokens.weight to canonical Q8_0_G32 (~135 MiB smaller).",
    )
    ap.add_argument("--json", action="store_true", help="Print summary as JSON")
    args = ap.parse_args(argv)

    summary = prune_qtts_for_full_npu(
        args.input, args.output, quantize_embed_q8=args.quantize_embed_q8
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Pruned {summary['pruned_tensors']}/{summary['src_tensors']} tensors "
            f"({summary['src_bytes']/1024/1024:.1f} MiB -> {summary['dst_bytes']/1024/1024:.1f} MiB, "
            f"saved {summary['saved_bytes']/1024/1024:.1f} MiB), fp={summary['fingerprint']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
