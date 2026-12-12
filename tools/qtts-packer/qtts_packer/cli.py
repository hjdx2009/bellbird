"""Command-line interface for `qtts-packer`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .format import inspect_qtts_container
from .packer import PackConfig, pack_qwen3_tts
from .safetensors_io import save_safetensors
from .voxcpm15 import VoxCpm15PackConfig, pack_voxcpm15, resolve_voxcpm_arch


def build_synthetic_qwen3_checkpoint(out_dir: Path, vocab_size: int = 1024, hidden: int = 128) -> None:
    """Generate a compact, structurally realistic Qwen3-TTS-12Hz Safetensors fixture for CI/E2E."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    tensors = {
        # Text embedding (pruned from vocab_size -> target_vocab)
        "talker.model.text_embedding.weight": rng.normal(0, 0.2, (vocab_size, hidden)).astype(np.float32),
        # Talker layer 0 (Q4_0_G32 + sensitive Q8_0_G32 + F32 norms)
        "talker.model.layers.0.input_layernorm.weight": np.ones(hidden, dtype=np.float32),
        "talker.model.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.15, (hidden, hidden)).astype(np.float32),
        "talker.model.layers.0.self_attn.k_proj.weight": rng.normal(0, 0.15, (hidden // 2, hidden)).astype(np.float32),
        "talker.model.layers.0.self_attn.v_proj.weight": rng.normal(0, 0.15, (hidden // 2, hidden)).astype(np.float32),
        "talker.model.layers.0.self_attn.o_proj.weight": rng.normal(0, 0.15, (hidden, hidden)).astype(np.float32),
        "talker.model.layers.0.mlp.gate_proj.weight": rng.normal(0, 0.15, (hidden * 2, hidden)).astype(np.float32),
        "talker.model.layers.0.mlp.up_proj.weight": rng.normal(0, 0.15, (hidden * 2, hidden)).astype(np.float32),
        "talker.model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.15, (hidden, hidden * 2)).astype(np.float32),
        # Code Predictor layer 0 + lm_head (backbone Q4_0_G32, lm_head Q8_0_G32)
        "code_predictor.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.15, (hidden, hidden)).astype(np.float32),
        "code_predictor.layers.0.mlp.gate_proj.weight": rng.normal(0, 0.15, (hidden * 2, hidden)).astype(np.float32),
        "code_predictor.lm_heads.0.weight": rng.normal(0, 0.15, (256, hidden)).astype(np.float32),
        # Speech Decoder (Code2Wav) -> kept in F16 + Snake alpha in F32
        "speech_tokenizer.decoder.conv_in.weight": rng.normal(0, 0.1, (64, 32, 7)).astype(np.float32),
        "speech_tokenizer.decoder.snake0.alpha": np.ones(64, dtype=np.float32),
        # Speech Encoder & Speaker Encoder -> MUST be stripped!
        "speech_tokenizer.encoder.conv0.weight": rng.normal(0, 0.1, (64, 1, 7)).astype(np.float32),
        "speaker_encoder.ecapa_tdnn.layer0.weight": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
    }
    save_safetensors(out_dir / "model.safetensors", tensors, bf16_keys={"talker.model.layers.0.self_attn.q_proj.weight"})

    # Build realistic tokenizer.json with special tokens, ASCII, CJK, and extra low-priority tokens
    vocab: dict[str, int] = {}
    for i in range(256):
        vocab[f"b_{i:02x}"] = i
    cjk_samples = "夜色如墨风穿过青石长街远处的灯笼在雨雾里轻轻摇晃那年秋天少年剑鸣声"
    idx = 256
    for ch in cjk_samples:
        vocab[ch] = idx
        idx += 1
    while idx < vocab_size - 4:
        vocab[f"tok_extra_{idx}"] = idx
        idx += 1
    added = []
    for k, sp in enumerate(["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>"]):
        tid = vocab_size - 4 + k
        vocab[sp] = tid
        added.append({"id": tid, "content": sp, "special": True})

    (out_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "added_tokens": added, "model": {"type": "BPE", "vocab": vocab}}, ensure_ascii=False),
        encoding="utf-8",
    )


def _detect_arch(model_dir: Path, requested_arch: str = "auto") -> str:
    cfg_path = model_dir / "config.json"
    cfg: dict[str, object] | None = None
    is_vox_tag = False
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tags = [
            str(cfg.get("architecture") or "").strip().lower(),
            str(cfg.get("model_type") or "").strip().lower(),
        ]
        is_vox_tag = any(t.startswith("voxcpm") for t in tags)

    if requested_arch == "auto":
        if cfg is not None and is_vox_tag:
            return resolve_voxcpm_arch(cfg)
        if (model_dir / "audiovae.pth").exists() or (model_dir / "audiovae.safetensors").exists():
            return resolve_voxcpm_arch(cfg) if cfg is not None else "voxcpm15"
        return "qwen3_tts"

    if requested_arch in ("voxcpm15", "voxcpm2"):
        if cfg is not None:
            return resolve_voxcpm_arch(cfg, requested_arch=requested_arch)
        return requested_arch

    if requested_arch == "qwen3_tts":
        if cfg is not None and is_vox_tag:
            raise ValueError(
                f"Conflicting architecture in {cfg_path}: --arch=qwen3_tts cannot pack VoxCPM checkpoint."
            )
        return "qwen3_tts"

    raise ValueError(f"Unsupported architecture '{requested_arch}'.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qtts-packer", description="Multi-model -> canonical .qtts packer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a HuggingFace TTS checkpoint directory into .qtts")
    p_pack.add_argument("--input", type=Path, required=True, help="HF checkpoint directory")
    p_pack.add_argument("--output", type=Path, required=True, help="Destination .qtts file")
    p_pack.add_argument(
        "--arch",
        choices=["auto", "qwen3_tts", "voxcpm15", "voxcpm2"],
        default="auto",
        help="Model architecture (default: auto-detect from config.json)",
    )
    p_pack.add_argument("--vocab-size", type=int, default=45_000, help="Target pruned vocab size (qwen3_tts)")
    p_pack.add_argument("--cp-quant", choices=["q4", "q8"], default="q4", help="Code Predictor backbone quantization")
    p_pack.add_argument("--prefix-kv-dir", type=Path, default=None, help="Directory with <voice_id>.safetensors Prefix KV")
    p_pack.add_argument("--synthetic-prefix-kv", action="store_true", help="Generate placeholder Prefix KV blobs")
    p_pack.add_argument("--keep-encoder", action="store_true", help="Do not strip Speech/AudioVAE Encoder tensors")

    p_insp = sub.add_parser("inspect", help="Inspect and validate an existing .qtts container")
    p_insp.add_argument("path", type=Path)

    p_fix = sub.add_parser("make-fixture", help="Create a synthetic Qwen3-TTS checkpoint and pack to .qtts")
    p_fix.add_argument("--work-dir", type=Path, required=True)
    p_fix.add_argument("--output", type=Path, required=True)
    p_fix.add_argument("--orig-vocab", type=int, default=1024)
    p_fix.add_argument("--target-vocab", type=int, default=384)

    args = parser.parse_args(argv)

    if args.cmd == "pack":
        arch = _detect_arch(args.input, requested_arch=args.arch)
        if arch in ("voxcpm15", "voxcpm2"):
            vcfg = VoxCpm15PackConfig(strip_vae_encoder=not args.keep_encoder)
            rep = pack_voxcpm15(
                args.input,
                args.output,
                vcfg,
                requested_arch=None if args.arch == "auto" else args.arch,
            )
        else:
            cfg = PackConfig(
                target_vocab_size=args.vocab_size,
                cp_quant=args.cp_quant,
                strip_speech_encoder=not args.keep_encoder,
                prefix_kv_dir=args.prefix_kv_dir,
                synthetic_prefix_kv=args.synthetic_prefix_kv,
            )
            rep = pack_qwen3_tts(args.input, args.output, cfg)
        print(
            f"Packed [{arch}] {rep.output_path} ({rep.output_file_bytes / (1024 * 1024):.2f} MiB, "
            f"fp={rep.model_fingerprint_hex})\n"
            f"  tensors: {rep.packed_tensor_count}/{rep.input_tensor_count} "
            f"(stripped {rep.stripped_encoder_tensors} encoder tensors, "
            f"{rep.stripped_encoder_bytes / (1024 * 1024):.2f} MiB FP16 saved)\n"
            f"  vocab: {rep.orig_vocab_size} -> {rep.pruned_vocab_size} | prefix_kv_voices={rep.prefix_kv_voices}"
        )
        return 0

    if args.cmd == "inspect":
        rb = inspect_qtts_container(args.path)
        print(
            f"QTTS v{rb.version} arch={rb.metadata.get('model_arch', 'qwen3_tts')} "
            f"flags=0x{rb.flags:x} fp={rb.model_fingerprint.hex()} "
            f"model={rb.metadata['model_id']} sr={rb.metadata.get('sample_rate')}Hz "
            f"tensors={len(rb.tensors)} vocab={rb.vocab_count}/{rb.orig_vocab_size} "
            f"prefix_kv={len(rb.prefix_kv)}"
        )
        return 0

    if args.cmd == "make-fixture":
        build_synthetic_qwen3_checkpoint(args.work_dir, vocab_size=args.orig_vocab, hidden=128)
        cfg = PackConfig(
            target_vocab_size=args.target_vocab,
            synthetic_prefix_kv=True,
            synthetic_prefix_layers=4,
            synthetic_prefix_len=8,
            synthetic_prefix_kv_heads=4,
            synthetic_prefix_head_dim=32,
        )
        rep = pack_qwen3_tts(args.work_dir, args.output, cfg)
        print(
            f"Fixture packed -> {rep.output_path} ({rep.output_file_bytes} bytes, "
            f"fp={rep.model_fingerprint_hex}, tensors={rep.packed_tensor_count}, "
            f"stripped={rep.stripped_encoder_tensors})"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
