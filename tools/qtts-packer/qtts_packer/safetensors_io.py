"""Zero-dependency Safetensors reader & writer (supports single file & HF sharded checkpoints)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np

from .quant import bf16_u16_to_f32, f32_to_bf16_u16

_DTYPE_MAP = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "U8": np.dtype("u1"),
}


def save_safetensors(path: Path, tensors: Dict[str, np.ndarray], bf16_keys: set[str] | None = None) -> None:
    """Write a dict of NumPy arrays to a valid `.safetensors` file."""
    bf16_keys = bf16_keys or set()
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cursor = 0

    for name in sorted(tensors.keys()):
        arr = tensors[name]
        if name in bf16_keys:
            raw = f32_to_bf16_u16(arr).astype("<u2").tobytes()
            dtype_str = "BF16"
        elif arr.dtype == np.float32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            dtype_str = "F32"
        elif arr.dtype == np.float16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            dtype_str = "F16"
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            dtype_str = "F32"
        end = cursor + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [cursor, end],
        }
        blobs.append(raw)
        cursor = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


def iter_safetensors_file(path: Path) -> Iterator[Tuple[str, np.ndarray, str]]:
    """Stream tensors from a single `.safetensors` file, yielding `(name, array_f32, orig_dtype)`."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            if dtype_str == "BF16":
                arr_u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                arr = bf16_u16_to_f32(arr_u16)
            elif dtype_str in _DTYPE_MAP:
                arr = np.frombuffer(raw, dtype=_DTYPE_MAP[dtype_str]).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for tensor {name}")
            yield name, arr, dtype_str


def iter_checkpoint_tensors(model_dir: Path) -> Iterator[Tuple[str, np.ndarray, str]]:
    """Iterate all tensors in a HuggingFace checkpoint directory.

    Supports:
    - Single or sharded root `.safetensors` (`model.safetensors.index.json` or `*.safetensors`)
    - Official `Qwen3-TTS-12Hz` nested `speech_tokenizer/model.safetensors`, automatically
      prefixing its tensor names with `speech_tokenizer.` so encoder stripping and decoder
      routing work identically across flat and nested layouts.
    """
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        shard_files = sorted(set(index_data["weight_map"].values()))
        for shard in shard_files:
            yield from iter_safetensors_file(model_dir / shard)
    else:
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        for st in st_files:
            yield from iter_safetensors_file(st)

    # Official Qwen3-TTS-12Hz stores the 12Hz Speech Tokenizer in `speech_tokenizer/model.safetensors`
    st_sub = model_dir / "speech_tokenizer" / "model.safetensors"
    if st_sub.exists():
        for name, arr, dtype_str in iter_safetensors_file(st_sub):
            full_name = name if name.startswith("speech_tokenizer.") else f"speech_tokenizer.{name}"
            yield full_name, arr, dtype_str
