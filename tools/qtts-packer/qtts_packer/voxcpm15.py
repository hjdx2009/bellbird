"""Offline packing pipeline for OpenBMB `VoxCPM 1.5` -> canonical `.qtts` (`QTTS0001` v1).

Responsibilities:
1. Load `model.safetensors` (467 BF16 tensors: `base_lm` 24L, `residual_lm` 8L,
   `feat_encoder` 8L, `feat_decoder` 8L, `fsq_layer`, projection layers, `stop_proj`/`stop_head`).
2. Load `audiovae.pth` (or `audiovae.safetensors`), strip all 149 `encoder.*` tensors,
   and offline-fold PyTorch `weight_norm` (`weight_g` + `weight_v` -> `.weight`) on every
   `AudioVAE` decoder `Conv1d` / `ConvTranspose1d`.
3. Apply mixed-precision layer-wise quantization in device-independent canonical format:
   - `base_lm.embed_tokens.weight`: `F16`
   - Transformer layers (`base_lm.layers.*`, `residual_lm.layers.*`,
     `feat_encoder.encoder.layers.*`, `feat_decoder.estimator.decoder.layers.*`):
     `q_proj`/`k_proj`/`o_proj`/`gate_proj`/`up_proj` -> `Q4_0_G32`,
     sensitive `v_proj`/`down_proj` -> `Q8_0_G32`, norms -> `F32`
   - Small projections (`enc_to_lm_proj`, `lm_to_dit_proj`, `res_to_dit_proj`,
     `fsq_layer.*`, `stop_proj`, `stop_head`, `feat_encoder.in_proj`,
     `feat_decoder.estimator.{in_proj,cond_proj,out_proj,time_mlp.*,delta_time_mlp.*}`):
     2D weights with `K % 32 == 0` -> `Q8_0_G32`, biases/norms/`special_token` -> `F32`
   - `AudioVAE` decoder (`audio_vae.decoder.*`): folded conv weights -> `F16`,
     biases & Snake `alpha` -> `F32`.
4. Embed full `config.json` in Section 1 metadata and verbatim `tokenizer.json` in Section 2
   so Rust requires zero external sidecar files.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .format import (
    QTTS_FLAG_ENCODER_STRIPPED,
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from .packer import PackReport, encode_tensor_payload, validate_g32_linear
from .safetensors_io import iter_safetensors_file
from .vocab_prune import PrunedVocab

DEFAULT_VOXCPM15_VOICES: list[dict[str, str]] = [
    {
        "voice_id": "voxcpm_default",
        "display_name": "VoxCPM 1.5 默认音色 (44.1kHz)",
        "language_tag": "zh-CN",
        "preview_text": "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。",
    },
]

_TRANSFORMER_LAYER_PREFIXES = (
    "base_lm.layers.",
    "residual_lm.layers.",
    "feat_encoder.encoder.layers.",
    "feat_decoder.estimator.decoder.layers.",
)

_SMALL_PROJ_PREFIXES = (
    "enc_to_lm_proj.",
    "lm_to_dit_proj.",
    "res_to_dit_proj.",
    "fusion_concat_proj.",
    "fsq_layer.",
    "stop_proj.",
    "stop_head.",
    "feat_encoder.in_proj.",
    "feat_decoder.estimator.in_proj.",
    "feat_decoder.estimator.cond_proj.",
    "feat_decoder.estimator.out_proj.",
    "feat_decoder.estimator.time_mlp.",
    "feat_decoder.estimator.delta_time_mlp.",
)


@dataclass
class VoxCpm15PackConfig:
    model_id: str = "openbmb/VoxCPM1.5"
    preset: str = "voxcpm-1.5"
    group_size: int = 32
    high_precision_sensitive_linear: bool = True  # Keep v_proj / down_proj in Q8_0_G32
    strip_vae_encoder: bool = True
    voices: list[dict[str, str]] = field(default_factory=lambda: list(DEFAULT_VOXCPM15_VOICES))


def fold_weight_norm(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
    """Offline-fold PyTorch `weight_norm(module, dim=0)` into a standard weight tensor.

    Works identically for both `nn.Conv1d` (`[out_ch, in_ch/g, k]`, `g: [out_ch, 1, 1]`)
    and `nn.ConvTranspose1d` (`[in_ch, out_ch/g, k]`, `g: [in_ch, 1, 1]`), because
    PyTorch's default `weight_norm(..., dim=0)` computes the L2 norm over all trailing
    dimensions `(1, 2)` in both cases.
    """
    g = np.asarray(weight_g, dtype=np.float32)
    v = np.asarray(weight_v, dtype=np.float32)
    if v.ndim < 2:
        raise ValueError(f"Expected weight_v with ndim >= 2, got shape {v.shape}")
    if g.ndim != v.ndim or g.shape[0] != v.shape[0] or any(d != 1 for d in g.shape[1:]):
        raise ValueError(f"Incompatible weight_norm shapes: g={g.shape}, v={v.shape}")
    norm_axes = tuple(range(1, v.ndim))
    v_norm = np.sqrt(np.sum(v * v, axis=norm_axes, keepdims=True))
    safe_norm = np.where(v_norm > 0.0, v_norm, np.float32(1.0))
    return np.ascontiguousarray(g * (v / safe_norm), dtype=np.float32)


def _is_decoder_transconv_base(base: str) -> bool:
    """Return True for `decoder.model.<idx>.block.1` ConvTranspose1d layers (`[C_in, C_out, 2*stride]`)."""
    parts = base.split(".")
    return (
        len(parts) == 5
        and parts[0] == "decoder"
        and parts[1] == "model"
        and parts[2].isdigit()
        and int(parts[2]) >= 2
        and parts[3] == "block"
        and parts[4] == "1"
    )


def fold_audiovae_state_dict(
    vae_tensors: dict[str, np.ndarray],
    strip_encoder: bool = True,
) -> tuple[list[tuple[str, np.ndarray]], int, int]:
    """Strip `encoder.*` tensors (optional), fold all `weight_g`/`weight_v` pairs, and
    offline pre-transpose decoder `ConvTranspose1d` weights `[C_in, C_out, K]` -> `weight_taps`
    `[K, C_out, C_in]` for zero-copy `mmap` load on mobile devices (0 ms bind, -77 MB RAM).

    Returns `(folded_items, stripped_count, stripped_fp16_bytes)` where every emitted key
    is prefixed with `audio_vae.` (matching `VoxCPMModel.from_local`).
    """
    stripped_count = 0
    stripped_bytes = 0
    kept: dict[str, np.ndarray] = {}

    for raw_name, arr in vae_tensors.items():
        name = raw_name[len("audio_vae.") :] if raw_name.startswith("audio_vae.") else raw_name
        if strip_encoder and name.startswith("encoder."):
            stripped_count += 1
            stripped_bytes += int(arr.size) * 2
            continue
        # `fc_logvar` is training-only (inference `AudioVAE.encode()` returns `mu` only).
        if name.startswith("encoder.fc_logvar."):
            stripped_count += 1
            stripped_bytes += int(arr.size) * 2
            continue
        kept[name] = np.ascontiguousarray(arr, dtype=np.float32)

    folded: list[tuple[str, np.ndarray]] = []
    consumed: set[str] = set()

    for name in sorted(kept.keys()):
        if name in consumed:
            continue
        if name.endswith(".weight_g"):
            base = name[: -len(".weight_g")]
            v_name = f"{base}.weight_v"
            if v_name not in kept:
                raise ValueError(f"Missing paired weight_v tensor for {name}")
            w = fold_weight_norm(kept[name], kept[v_name])
            if _is_decoder_transconv_base(base) and w.ndim == 3:
                w_taps = np.ascontiguousarray(w.transpose(2, 1, 0), dtype=np.float32)
                folded.append((f"audio_vae.{base}.weight_taps", w_taps))
            else:
                folded.append((f"audio_vae.{base}.weight", w))
            consumed.add(name)
            consumed.add(v_name)
        elif name.endswith(".weight_v"):
            base = name[: -len(".weight_v")]
            g_name = f"{base}.weight_g"
            if g_name not in kept:
                raise ValueError(f"Missing paired weight_g tensor for {name}")
            # Handled when visiting g_name (which sorts before v_name), but handle defensively
            w = fold_weight_norm(kept[g_name], kept[name])
            if _is_decoder_transconv_base(base) and w.ndim == 3:
                w_taps = np.ascontiguousarray(w.transpose(2, 1, 0), dtype=np.float32)
                folded.append((f"audio_vae.{base}.weight_taps", w_taps))
            else:
                folded.append((f"audio_vae.{base}.weight", w))
            consumed.add(g_name)
            consumed.add(name)
        else:
            folded.append((f"audio_vae.{name}", kept[name]))
            consumed.add(name)

    return folded, stripped_count, stripped_bytes


def _load_audiovae_tensors(model_dir: Path) -> dict[str, np.ndarray]:
    """Load AudioVAE tensors from `audiovae.safetensors` or `audiovae.pth`."""
    st_path = model_dir / "audiovae.safetensors"
    if st_path.exists():
        return {name: arr for name, arr, _ in iter_safetensors_file(st_path)}

    pth_path = model_dir / "audiovae.pth"
    if not pth_path.exists():
        raise FileNotFoundError(
            f"AudioVAE checkpoint not found in {model_dir} (expected audiovae.pth or audiovae.safetensors)"
        )

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"PyTorch is required to read {pth_path}; install torch or convert to audiovae.safetensors"
        ) from exc

    ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        out[str(k)] = v.detach().cpu().to(torch.float32).numpy()
    return out


def classify_voxcpm15_module(name: str) -> TensorModule:
    if name == "base_lm.embed_tokens.weight":
        return TensorModule.TEXT_EMBEDDING
    if name.startswith("audio_vae."):
        return TensorModule.CODE2WAV
    if name.startswith(("feat_encoder.", "feat_decoder.")):
        return TensorModule.CODE_PREDICTOR
    if name.startswith(
        (
            "base_lm.",
            "residual_lm.",
            "fsq_layer.",
            "enc_to_lm_proj.",
            "lm_to_dit_proj.",
            "res_to_dit_proj.",
            "fusion_concat_proj.",
            "stop_proj.",
            "stop_head.",
        )
    ):
        return TensorModule.TALKER
    return TensorModule.OTHER


def select_voxcpm15_quant_dtype(
    name: str,
    shape: tuple[int, ...],
    cfg: VoxCpm15PackConfig,
) -> tuple[QuantDType, int]:
    """Mixed-precision quantization policy for VoxCPM 1.5."""
    low = name.lower()

    # AudioVAE decoder: folded conv weights in F16, biases/Snake alpha/SR-cond embeddings in F32
    if name.startswith("audio_vae."):
        if (
            low.endswith(".bias")
            or low.endswith(".alpha")
            or "sr_cond_model." in low
            or low.endswith("sr_bin_boundaries")
            or len(shape) == 1
        ):
            return QuantDType.F32, 0
        return QuantDType.F16, 0

    # Embedding table kept in F16
    if name == "base_lm.embed_tokens.weight":
        return QuantDType.F16, 0

    # 1D norms, biases, and learned CLS special_token kept in F32
    linear_weight = low.endswith(".weight") and name.startswith(
        _TRANSFORMER_LAYER_PREFIXES + _SMALL_PROJ_PREFIXES
    )
    if (
        (len(shape) == 1 and not linear_weight)
        or low.endswith(".bias")
        or "norm" in low
        or name.endswith("special_token")
    ):
        return QuantDType.F32, 0

    # Transformer backbone linear layers (48 layers across 4 identical-width MiniCPM-4 stacks)
    if name.startswith(_TRANSFORMER_LAYER_PREFIXES):
        validate_g32_linear(name, shape, cfg.group_size)
        if cfg.high_precision_sensitive_linear and (
            low.endswith(".v_proj.weight") or low.endswith(".down_proj.weight")
        ):
            return QuantDType.Q8_0G32, cfg.group_size
        return QuantDType.Q4_0G32, cfg.group_size

    # Small projection layers (FSQ, DiT time MLPs, enc/lm/res projections, stop predictor)
    if name.startswith(_SMALL_PROJ_PREFIXES):
        validate_g32_linear(name, shape, cfg.group_size)
        return QuantDType.Q8_0G32, cfg.group_size

    return QuantDType.F16, 0


def _load_voxcpm15_vocab(model_dir: Path, vocab_size: int) -> PrunedVocab:
    """Embed full `tokenizer.json` verbatim in Section 2 with an identity token ID map."""
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"VoxCPM 1.5 requires tokenizer.json in {model_dir}")
    # Compact-serialize valid JSON to strip insignificant whitespace while preserving exact semantics
    tok_obj = json.loads(tok_path.read_text(encoding="utf-8"))
    tok_bytes = json.dumps(tok_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    identity_ids = np.arange(vocab_size, dtype=np.uint32)
    return PrunedVocab(
        orig_vocab_size=vocab_size,
        pruned_to_orig_ids=identity_ids,
        pruned_tokenizer_json=tok_bytes,
    )


def _parse_voxcpm_tag(field_name: str, raw: str, sample_rate: object) -> str | None:
    if not raw:
        return None
    if raw in ("voxcpm15", "voxcpm1.5"):
        return "voxcpm15"
    if raw == "voxcpm2":
        return "voxcpm2"
    if raw == "voxcpm":
        if sample_rate == 48000:
            return "voxcpm2"
        if sample_rate in (None, 44100):
            return "voxcpm15"
        raise ValueError(
            f"Unsupported VoxCPM config ({field_name}='voxcpm', sample_rate={sample_rate}); "
            "only VoxCPM 1.5 at 44100 Hz and VoxCPM2 at 48000 Hz are supported."
        )
    if raw.startswith("voxcpm"):
        raise ValueError(
            f"Unsupported VoxCPM {field_name} '{raw}'; "
            "only VoxCPM 1.5 ('voxcpm', 'voxcpm1.5', 'voxcpm15') and VoxCPM2 ('voxcpm2') are supported."
        )
    raise ValueError(f"Unsupported non-VoxCPM {field_name} '{raw}' for VoxCPM packer.")


def resolve_voxcpm_arch(
    hf_config: dict[str, object],
    *,
    has_fusion_proj: bool | None = None,
    requested_arch: str | None = None,
) -> str:
    """Single source of truth for VoxCPM 1.5 vs VoxCPM2 architecture validation.

    Returns ``"voxcpm15"`` or ``"voxcpm2"`` and raises ``ValueError`` on unsupported
    VoxCPM versions, invalid sample rates, missing required VoxCPM2 weights, or
    contradictions between ``config.json``, weights, and an explicit ``requested_arch``.
    """
    vae_cfg = hf_config.get("audio_vae_config")
    vae_dict = vae_cfg if isinstance(vae_cfg, dict) else {}
    sample_rate = vae_dict.get("out_sample_rate", vae_dict.get("sample_rate"))

    arch_tag = str(hf_config.get("architecture") or "").strip().lower()
    type_tag = str(hf_config.get("model_type") or "").strip().lower()
    arch_parsed = _parse_voxcpm_tag("architecture", arch_tag, sample_rate)
    type_parsed = _parse_voxcpm_tag("model_type", type_tag, sample_rate)
    if arch_parsed is not None and type_parsed is not None and arch_parsed != type_parsed:
        raise ValueError(
            f"Conflicting VoxCPM config: architecture='{arch_tag}' ({arch_parsed}) "
            f"contradicts model_type='{type_tag}' ({type_parsed})."
        )
    detected = arch_parsed or type_parsed

    if detected is None:
        if sample_rate == 48000:
            detected = "voxcpm2"
        elif sample_rate not in (None, 44100):
            raise ValueError(
                f"Unsupported VoxCPM config: sample_rate={sample_rate} "
                "(only VoxCPM 1.5 at 44100 Hz and VoxCPM2 at 48000 Hz are supported)."
            )

    if has_fusion_proj is True:
        if detected == "voxcpm15":
            raise ValueError(
                "Conflicting VoxCPM checkpoint: config declares VoxCPM 1.5, "
                "but weights contain VoxCPM2 'fusion_concat_proj.weight'."
            )
        detected = "voxcpm2"

    resolved = detected or "voxcpm15"
    if requested_arch is not None:
        req = requested_arch.strip().lower()
        if req not in ("voxcpm15", "voxcpm2"):
            raise ValueError(f"Unsupported requested VoxCPM architecture '{requested_arch}'.")
        if detected is not None and detected != req:
            raise ValueError(
                f"Conflicting VoxCPM architecture: --arch={req} does not match checkpoint ({detected})."
            )
        resolved = req

    # Final post-resolution consistency invariants (must hold regardless of how `resolved` was derived).
    if resolved == "voxcpm15":
        if sample_rate not in (None, 44100):
            raise ValueError(
                f"Unsupported VoxCPM 1.5 sample_rate={sample_rate} (expected 44100 Hz)."
            )
        if has_fusion_proj is True:
            raise ValueError(
                "Conflicting VoxCPM 1.5 checkpoint: weights contain VoxCPM2 'fusion_concat_proj.weight'."
            )
    else:
        if sample_rate not in (None, 48000):
            raise ValueError(
                f"Unsupported VoxCPM2 sample_rate={sample_rate} (expected 48000 Hz)."
            )
        if has_fusion_proj is False:
            raise ValueError(
                "Incomplete VoxCPM2 checkpoint: missing required 'fusion_concat_proj.weight'."
            )

    return resolved


def pack_voxcpm15(
    model_dir: Path,
    output_path: Path,
    cfg: VoxCpm15PackConfig | None = None,
    *,
    requested_arch: str | None = None,
) -> PackReport:
    """Convert a local OpenBMB `VoxCPM 1.5` or `VoxCPM2` directory into canonical `.qtts`."""
    cfg = cfg or VoxCpm15PackConfig()

    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    hf_config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    st_path = model_dir / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing model.safetensors in {model_dir}")

    input_count = 0
    input_fp16_equiv = 0
    packed_tensors: list[TensorBlob] = []
    module_bytes: dict[str, int] = {m.name: 0 for m in TensorModule}
    vocab_size = int(hf_config.get("lm_config", {}).get("vocab_size", 0))

    # 1. Stream model.safetensors one tensor at a time (keeps peak RAM low)
    for name, arr_f32, _orig_dtype in iter_safetensors_file(st_path):
        input_count += 1
        input_fp16_equiv += int(arr_f32.size) * 2
        if name == "base_lm.embed_tokens.weight" and arr_f32.ndim == 2:
            vocab_size = int(arr_f32.shape[0])

        module = classify_voxcpm15_module(name)
        dtype, group_size = select_voxcpm15_quant_dtype(name, arr_f32.shape, cfg)
        payload = encode_tensor_payload(arr_f32, dtype, group_size)
        packed_tensors.append(
            TensorBlob(
                name=name,
                module=module,
                dtype=dtype,
                group_size=group_size,
                shape=tuple(int(d) for d in arr_f32.shape),
                payload=payload,
            )
        )
        module_bytes[module.name] += len(payload)

    # 2. Load AudioVAE, strip encoder.*, fold weight_norm offline
    raw_vae = _load_audiovae_tensors(model_dir)
    for arr in raw_vae.values():
        input_count += 1
        input_fp16_equiv += int(arr.size) * 2

    folded_vae, stripped_count, stripped_bytes = fold_audiovae_state_dict(
        raw_vae, strip_encoder=cfg.strip_vae_encoder
    )
    for name, arr_f32 in folded_vae:
        module = classify_voxcpm15_module(name)
        dtype, group_size = select_voxcpm15_quant_dtype(name, arr_f32.shape, cfg)
        payload = encode_tensor_payload(arr_f32, dtype, group_size)
        packed_tensors.append(
            TensorBlob(
                name=name,
                module=module,
                dtype=dtype,
                group_size=group_size,
                shape=tuple(int(d) for d in arr_f32.shape),
                payload=payload,
            )
        )
        module_bytes[module.name] += len(payload)

    # 3. Full tokenizer.json embedded in Section 2 (unpruned)
    vocab = _load_voxcpm15_vocab(model_dir, vocab_size)

    # 4. Build metadata JSON (with model_arch="voxcpm15" or "voxcpm2" + full config.json)
    lm_cfg = hf_config.get("lm_config", {})
    vae_cfg = hf_config.get("audio_vae_config", {})
    enc_cfg = hf_config.get("encoder_config", {})
    dit_cfg = hf_config.get("dit_config", {})

    resolved_arch = resolve_voxcpm_arch(
        hf_config,
        has_fusion_proj=any(t.name == "fusion_concat_proj.weight" for t in packed_tensors),
        requested_arch=requested_arch,
    )
    is_v2 = resolved_arch == "voxcpm2"
    default_sr = 48000 if is_v2 else 44100
    sample_rate = int(vae_cfg.get("out_sample_rate", vae_cfg.get("sample_rate", default_sr)))
    decoder_rates = list(
        vae_cfg.get("decoder_rates", [8, 6, 5, 2, 2, 2] if is_v2 else [7, 7, 6, 3, 2])
    )
    hop_length = int(math.prod(decoder_rates))
    patch_size = int(hf_config.get("patch_size", 4))
    frame_rate_hz = float(sample_rate) / float(hop_length * patch_size)

    hidden_size = int(lm_cfg.get("hidden_size", 2048 if is_v2 else 1024))
    num_heads = int(lm_cfg.get("num_attention_heads", 16))
    head_dim = int(lm_cfg.get("kv_channels") or (hidden_size // num_heads))

    flags = QTTS_FLAG_ENCODER_STRIPPED if cfg.strip_vae_encoder else 0

    model_id = "openbmb/VoxCPM2" if is_v2 and cfg.model_id == "openbmb/VoxCPM1.5" else cfg.model_id
    preset = "voxcpm-2" if is_v2 and cfg.preset == "voxcpm-1.5" else cfg.preset
    voices = cfg.voices
    if is_v2 and voices == DEFAULT_VOXCPM15_VOICES:
        voices = [
            {
                "voice_id": "voxcpm_default",
                "display_name": "VoxCPM2 默认音色 (48kHz)",
                "language_tag": "zh-CN",
                "preview_text": "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。",
            }
        ]

    metadata = {
        "model_arch": "voxcpm2" if is_v2 else "voxcpm15",
        "model_id": model_id,
        "preset": preset,
        "sample_rate": sample_rate,
        "frame_rate_hz": frame_rate_hz,
        "num_codebooks": 0,
        "architecture": {
            "lm_layers": int(lm_cfg.get("num_hidden_layers", 28 if is_v2 else 24)),
            "residual_lm_layers": int(hf_config.get("residual_lm_num_layers", 8)),
            "encoder_layers": int(enc_cfg.get("num_layers", 12 if is_v2 else 8)),
            "dit_layers": int(dit_cfg.get("num_layers", 12 if is_v2 else 8)),
            "hidden_size": hidden_size,
            "intermediate_size": int(lm_cfg.get("intermediate_size", 6144 if is_v2 else 4096)),
            "num_heads": num_heads,
            "num_kv_heads": int(lm_cfg.get("num_key_value_heads", 2)),
            "head_dim": head_dim,
            "patch_size": patch_size,
            "feat_dim": int(hf_config.get("feat_dim", 64)),
            "hop_length": hop_length,
            "decoder_rates": decoder_rates,
            "vocab_size": vocab_size,
        },
        "model_config": hf_config,
        "quant_recipe": {
            "text_embedding": "F16",
            "transformer_backbone": "Q4_0_G32",
            "transformer_sensitive": "Q8_0_G32" if cfg.high_precision_sensitive_linear else "Q4_0_G32",
            "small_projections": "Q8_0_G32",
            "audio_vae_decoder": "F16",
            "audio_vae_weight_norm": "folded_offline",
        },
        "voices": voices,
    }

    fingerprint = write_qtts_container(
        output_path=output_path,
        metadata=metadata,
        tensors=packed_tensors,
        vocab=vocab,
        prefix_kvs=[],
        flags=flags,
    )

    return PackReport(
        output_path=output_path,
        model_fingerprint_hex=fingerprint.hex(),
        input_tensor_count=input_count,
        packed_tensor_count=len(packed_tensors),
        stripped_encoder_tensors=stripped_count,
        stripped_encoder_bytes=stripped_bytes,
        orig_vocab_size=vocab_size,
        pruned_vocab_size=vocab_size,
        prefix_kv_voices=0,
        input_fp16_equiv_bytes=input_fp16_equiv,
        output_file_bytes=output_path.stat().st_size,
        module_bytes=module_bytes,
    )
