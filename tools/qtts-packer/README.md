# `tools/qtts-packer` (Track A Owned)

Offline tool converting official `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` Safetensors checkpoints into
the **device-independent canonical `.qtts` (`QTTS0001` v1)** container specified in
[`docs/QTTS_FORMAT.md`](../../docs/QTTS_FORMAT.md).

## Key Capabilities
- **45K Vocabulary Pruning**: Prunes `text_embedding` (`151,936 -> 45,000`), prioritizing special/control tokens, byte-level base alphabet, CJK Unified Ideographs + punctuation, and ASCII/EN/JA/KO BPE tokens, with O(1) remap table.
- **Speech Encoder Stripping**: Drops `speech_tokenizer.encoder.*`, `speaker_encoder.*`, and `ecapa_tdnn.*` (~350 MB savings) while keeping `speech_tokenizer.decoder.*` (`Code2Wav`).
- **Mixed-Precision Canonical Quantization** (zero chip-locked tile swizzling on disk):
  - `TextEmbedding` → `F16`
  - `Talker` 28L backbone → `Q4_0_G32` (`[scales_bf16 | pad64 | quants_qsu4]`, directly feeds Arm KleidiAI on-device online repack); sensitive `v_proj`/`down_proj` → `Q8_0_G32`
  - `CodePredictor` 5L backbone → `Q4_0_G32` (or `--cp-quant q8`), 15 `lm_head`s → `Q8_0_G32`
  - `Code2Wav` (`speech_tokenizer.decoder.*`) → `F16` weights + `F32` Snake `alpha`/norms
- **Pre-baked Curated Voice Prefix KV**: Packs 64-byte aligned per-voice Prefix KV caches for instant zero-drift playback.

## Quick Usage
```bash
# Run unit tests
PYTHONPATH=tools/qtts-packer pytest tools/qtts-packer/tests -v

# Generate a synthetic fixture and verify cross-language Rust mmap + online repack
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli make-fixture \
  --work-dir /tmp/qtts_ckpt --output /tmp/fixture.qtts
cargo run --release -p voice-cli -- inspect-qtts /tmp/fixture.qtts --repack-dir /tmp/repack_cache

# Pack a real HuggingFace Qwen3-TTS-12Hz-1.7B-CustomVoice directory
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output /path/to/qwen3_tts_1.7b.qtts \
  --vocab-size 45000
```
