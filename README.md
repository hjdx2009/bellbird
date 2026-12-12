<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Framework & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Rust-80%25_Core_%2B_KleidiAI_ASM-1E242B.svg?style=flat-square" alt="Rust + KleidiAI">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Page_Aligned-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Aligned">
  <img src="https://img.shields.io/badge/Runtime-1.2_MB_Single_.so-9A6357.svg?style=flat-square" alt="1.2 MB Single .so">
  <img src="https://img.shields.io/badge/Inference-100%25_Pure_CPU-4F6B84.svg?style=flat-square" alt="100% Pure CPU">
</p>

---

# Bellbird

> **Neural TTS on phone CPU — faster than mobile GPU.**
> *雏凤清于老凤声 — "The young phoenix sings clearer than the old."*

**Bellbird** is an ultra-optimized, multi-device **on-device Neural Voice inference framework** written in **Rust + Arm KleidiAI C/ASM**, paired with a Braun-inspired, zero-dependency **Android System TTS Engine** built for offline audiobooks (Legado, Moon+ Reader, WeRead, and any standard Android `TextToSpeech` reader).

Inside a **single `1.2 MB` `arm64-v8a` shared library** (with **zero GPU/NPU driver dependencies** and **zero Python/ONNX/PyTorch bloat**), Bellbird runs **two completely different flagship neural TTS architectures** faster than real-time purely on a smartphone CPU:

- **Qwen3-TTS-12Hz-1.7B** *(28-layer Talker + 5-layer×15-step Code Predictor + 24 kHz Causal ConvNet)* — **`RTF 0.533` (`1.88×` real-time)** on a 5-sentence audiobook paragraph on Xiaomi 15 pure CPU.
- **OpenBMB VoxCPM 1.5** *(MiniCPM-4 AR + LocDiT Flow Matching + 44.1 kHz Causal AudioVAE)* — **`RTF 0.448` (`2.23×` real-time, `274 ms` TTFA)** in 6-step mode, and **`RTF 0.672` (`315 ms` TTFA)** in full 10-step mode — **beating Adreno OpenCL GPU head-on**.

---

## Real-Silicon Benchmarks (Xiaomi 15 · Snapdragon 8 Elite `SM8750`)

<p align="center">
  <img src="docs/assets/bellbird_benchmark.png" alt="Bellbird Mobile Pure CPU Benchmark vs GPU and Reference Runtimes" width="100%">
</p>

All Bellbird measurements below were captured **directly on a retail Xiaomi 15 (`24129PN74C`, Snapdragon 8 Elite `SM8750`, 2×Prime 4.32GHz + 6×Perf 3.53GHz, 24MB L2, LPDDR5X-5300)** running **100% pure CPU** (zero GPU, zero Hexagon NPU):

| Engine & Model | Hardware Path | Model Size | End-to-End RTF ↓ | Real-Time Speed ↑ | TTFA ↓ | Peak RSS ↓ | Cold Cache Hit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bellbird · VoxCPM 1.5 (6-step `CFG-Zero*`)** | **Pure CPU** *(KleidiAI + NEON)* | **722 MB** | **`0.448`** | **`2.23×`** | **`274 ms`** | **`624.5 MB`** | **`0.60 ms`** |
| **Bellbird · Qwen3-TTS 1.7B (Audiobook `B=4`)** | **Pure CPU** *(Eco Perf-only)* | **1.47 GiB** | **`0.533`** | **`1.88×`** | **`637 ms`** *(hot KV)* | **`1,555 MB`** | **`0.55 ms`** |
| **Bellbird · VoxCPM 1.5 (Full 10-step)** | **Pure CPU** *(KleidiAI + NEON)* | **722 MB** | **`0.672`** | **`1.49×`** | **`315 ms`** | **`624.5 MB`** | **`0.60 ms`** |
| **Bellbird · Qwen3-TTS 1.7B (Single `B=1`)** | **Pure CPU** | **1.47 GiB** | **`0.738`** | **`1.36×`** | **`637 ms`** *(hot KV)* | **`1,400 MB`** | **`0.55 ms`** |
| VoiceBag · VoxCPM 1.5 *(reference)* | Adreno OpenCL GPU *(Xiaomi 14)* | — | `0.861` | `1.16×` | `1,300 ms` | — | — |
| Google LiteRT-LM · Qwen3-TTS 0.6B *(reference)* | Mobile CPU INT8 *(0.6B)* | ~2.44 GB | `1.290` | `0.78×` *(not RT)* | — | `1,900 MB` | — |
| Arm AI Portal · Qwen3-TTS 0.6B *(reference)* | Mobile CPU FP16 + KleidiAI *(0.6B)* | — | `1.390` | `0.72×` *(not RT)* | — | `5,200 MB` | — |

> **Sustained Audiobook Stress & Thermal Verification** (Xiaomi 15, pure CPU):
> - **Cool Eco Perf-Only Tail (`M6`)**: Dropping Prime cores after AR + fast-park spin pool (`12k` spins) cuts SoC junction temp by **`16.7°C`** (`66.7°C → 50.0°C`) across 30 consecutive 1.7B sentences.
> - **Zero Memory Leak & Ultra-Fast Bind**: `VoxCPM 1.5` offline pre-transposed `.weight_taps` speeds model bind **`6.26×`** (`598.9 ms → 95.7 ms`) and locks 30-sentence `VmRSS` at **`600.4 MB`**; 45-sentence 1.7B torture run draws only **`-1%` battery** (`VmRSS 1,308 → 1,341 MB`).

---

## Why Pure CPU Beats Mobile GPU on Neural TTS

Desktop GPUs dominate LLMs because discrete GDDR6X/HBM offers 15× more bandwidth than system RAM. **Smartphones don't have discrete VRAM** — Adreno GPU and Oryon CPU share the exact same LPDDR5X bus (~85 GB/s). In autoregressive neural TTS, four microarchitectural realities flip the script in favor of a hand-tuned CPU engine:

1. **Zero Dispatch Tax on `1 + 15` Micro-Loops**: `Qwen3-TTS-12Hz` runs 1 Talker step + 15 sequential 5-layer Code Predictor steps per 80 ms frame (187.5 steps/s). General frameworks and OpenCL/Vulkan drown in per-step host-device syncs and mutex barriers. Bellbird replaces the Code Predictor with a **zero-allocation static micro-loop (`L ≤ 16` L1-resident KV) + lock-free atomic spin barrier**, slashing 5L CP from ~215 ms/frame to **`9.51 ms/frame` (`22.6×` faster)**.
2. **Hardware-Exact ARM64 Microkernels**:
   - **Arm KleidiAI (`SME2 → i8mm SMMLA → sdot`)** runtime ISA dispatch via `getauxval(AT_HWCAP/AT_HWCAP2)` with **device-independent `.qtts` weights + one-time on-device `.repack` cache** (`0.55 ms` warm load).
   - Hand-written **ARMv8.2 native FP16 `vfmaq_laneq_f16` `8×16` outer-product GEMM** (FP32 accumulation every `KC=64` to prevent overflow) and **ARMv8.6-A `i8mm SMMLA` (`vmmlaq_s32`) `Q8_0_G32`** kernels.
   - Pre-transposed `AudioVAE` weights eliminating **3.6 GB/sentence** of strided memory copies.
3. **Audiobook `Batch = 4` Paradigm Shift**: Reading the `1.47 GiB` Q4 weights from LPDDR5X **once** synthesizes **4 sentences in parallel** inside a paragraph (`Batch = 4` turns memory-bound GEMV into `i8mm`-saturating GEMM), dropping `1.7B` AR to **`0.322 RTF`** while freeing all 8 cores for the vocoder once AR finishes.
4. **Rock-Solid Lock-Screen Reliability**: Zero OpenCL/Vulkan/QNN driver fragmentation across OEM ROMs, zero competition with 120Hz UI rendering, and zero background GPU context kills on lock-screen playback.

---

## Architecture

Bellbird strictly separates **portable hardware primitives**, **pluggable voice models**, a **frozen 6-API C-ABI**, and a **pure-native Android TTS shell** (background playback never starts the Flutter Engine):

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Android Client (app/)                                                   │
│  ├── Flutter Single-Page Braun UI (foreground only, Morandi 5-palette,   │
│  │   19×16 negative-space 120fps PCM waveform grille & glass vernier)    │
│  └── Pure-Native Kotlin TextToSpeechService (216 LOC, ZERO Flutter VM    │
│      in background, DirectByteBuffer 9.6KB zero-copy pull, <20ms cancel) │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │ Frozen 6-API C-ABI (11 symbols, 0 changes)
                               ▼ crates/voice-contract/include/voice_engine.h
┌──────────────────────────────────────────────────────────────────────────┐
│  libvoice_engine.so  (1.2 MB arm64-v8a · Android 15+ 16KB Page Aligned)  │
│  ├── voice-service   Singleton lifecycle, thermal hook, C-ABI FFI        │
│  ├── voice-models    Dynamic .qtts arch dispatch:                        │
│  │                   • Qwen3TtsPipeline (1.7B B=1/B=4 + 24kHz Code2Wav)  │
│  │                   • VoxCpm15Pipeline (LocDiT + 44.1kHz AudioVAE +     │
│  │                     windowed-Sinc 44.1→24kHz C-ABI resampler)         │
│  └── voice-hal       Arm KleidiAI, vfmaq_f16, i8mm Q8, lock-free spin    │
│                      ClusterThreadPool, sysfs topology, online .repack   │
└──────────────────────────────────────────────────────────────────────────┘
```

### Repository Layout

| Path | Description |
| :--- | :--- |
| `crates/voice-contract/` | Frozen 6-API Rust traits & C-ABI header (`include/voice_engine.h`, 11 exported `voice_*` symbols) |
| `crates/voice-hal/` | Hardware abstraction: KleidiAI bridge, `vfmaq_f16` / `i8mm` C/ASM kernels, lock-free cluster pool, `.repack` cache |
| `crates/voice-models/` | `.qtts` zero-copy mmap container parser + `Qwen3-TTS 1.7B` & `VoxCPM 1.5` inference pipelines |
| `crates/voice-service/` | `cdylib`/`staticlib` producing the `1.2 MB` `libvoice_engine.so` |
| `crates/voice-cli/` | Desktop & Android CLI (`synth`, `bench-cp`, `bench-paragraph`, `stress`) |
| `tools/qtts-packer/` | Python packer converting official HuggingFace weights into compact, device-independent `.qtts` bundles |
| `app/` | Braun-inspired single-page Flutter UI + pure-native Kotlin `TextToSpeechService` + C-JNI bridge |
| `design/icons/` | Finalized Bellbird W2-B3 pure-vector SVG / PNG / Android Adaptive / Monochrome brand assets |
| `docs/` | Architecture spec (`SPEC.md`), `.qtts` binary format (`QTTS_FORMAT.md`), VoxCPM 1.5 notes, and visual assets |

---

## Quick Start

### 1. Run Full Workspace Verification (Host + Android `arm64-v8a` Cross-Build)

```bash
./scripts/verify-all.sh
```

This runs Python `qtts-packer` unit tests (`5/5`), Rust workspace tests (`42/42`), cross-language `.qtts` → Rust `mmap` + online `.repack` E2E, the 5-layer Code Predictor benchmark, and Android `arm64-v8a` 16KB page-alignment + 11-symbol C-ABI verification.

### 2. Pack Official Model Weights into `.qtts`

Bellbird uses a **device-independent `.qtts` container** (strips unused encoders, prunes text vocab to 45K, applies mixed-precision quantization, and repacks on-device on first launch):

```bash
# Option A: Pack Qwen3-TTS-12Hz-1.7B-CustomVoice (4.25 GiB -> 1.47 GiB)
python3 -m qtts_packer pack \
  --model-dir /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --output target/models/qwen3_tts_1.7b_customvoice.qtts

# Option B: Pack OpenBMB VoxCPM 1.5 (1.86 GiB -> 722 MB)
python3 -m qtts_packer pack-voxcpm15 \
  --model-dir /path/to/VoxCPM1.5 \
  --output target/models/voxcpm_1.5.qtts
```

### 3. Build the `1.2 MB` Dual-Model Android Engine & Release APK

```bash
# 1. Cross-compile real dual-model libvoice_engine.so + libvoice_jni.so (arm64-v8a, 16KB aligned)
./app/scripts/build_native.sh

# 2. Place your packed .qtts asset (stored uncompressed in APK for zero-copy mmap)
mkdir -p app/android/app/src/main/assets
cp target/models/qwen3_tts_1.7b_customvoice.qtts \
   app/android/app/src/main/assets/qwen3_1.7b_customvoice.qtts

# 3. Build 16KB-aligned Android Release APK
cd app && flutter build apk --release --target-platform android-arm64
```

Install the APK on your Android phone, tap **One-Tap Enable** to set **Bellbird** as your System Text-to-Speech Engine, and enjoy 100% offline neural audiobooks in **Legado**, **Moon+ Reader**, or **WeRead**.

---

## Supported Devices

| Tier | SoCs & Devices | Experience (`Qwen3-TTS 1.7B` / `VoxCPM 1.5`) |
| :--- | :--- | :--- |
| **T0 Flagship (Verified)** | Snapdragon 8 Elite (`SM8750`), 8 Elite Gen 5 (`SM8850`), Dimensity 9400/9500 (12GB+ RAM) | `1.88× – 2.23×` real-time pure CPU, sustains `1.5×` audiobook speed effortlessly |
| **T1 Previous Flagship** | Snapdragon 8 Gen 3 / 8 Gen 2 / 8s Gen 3, Dimensity 9300 (8–12GB RAM) | Smooth real-time playback (`voice-hal` auto-excludes little cores & tunes batch size) |
| **T2 Mid-Range / 6–8GB RAM** | Broad ARM64 `i8mm`/`sdot` devices | Recommended with **VoxCPM 1.5** (`722 MB` package, `~628–716 MB` Peak RSS) |

---

## Acknowledgments

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba Qwen Team (Apache 2.0)
- [VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM) by OpenBMB
- [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai) for world-class ARM64 `i8mm` / `SME2` / `DotProd` microkernels

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
