# Contributing NPU & Device Support to Bellbird

Bellbird keeps its core engine `libvoice_engine.so` (`~1.7 MB`) strictly free of vendor NPU SDKs.
Community hardware support is organized into **three progressive contribution levels** so anyone can help—even without a PC or ADB.

---

## Level 0 · Zero-PC Device Profile Contribution (`Bellbird-Detect.apk`)

**Best for:** Anyone with an Android phone (Snapdragon 8/8s/7, Dimensity, Exynos, Tensor, Kirin, etc.).  
**Requirements:** Phone only (no PC, no ADB, no model weights, **0 network permissions**).

1. Install **`Bellbird-Detect.apk`** (`io.bellbird.detect` — completely separate from the main `io.bellbird.tts` app, will not overwrite your Bellbird installation).
2. Tap **Run Hardware Detect** (~2 seconds). Risky native driver probes run inside an isolated same-UID `:probe` process so buggy OEM drivers cannot crash the UI.
3. Inspect the sanitized preview (zero IMEI, Android ID, serial number, MAC, or private paths).
4. Tap **Copy MD** (or **Save JSON** for `bellbird-device-report.json`) and paste it into a GitHub Issue or PR updating `crates/voice-hal/soc_registry.toml`.

> Note: Newly added chips enter `crates/voice-hal/soc_registry.toml` as `status = "detect_only"` (recognized in Detect APK, fail-closed to CPU in the runtime engine) until a Level 1 verification report promotes them to `status = "verified"`.

### Building `Bellbird-Detect.apk` from source

```bash
./tools/detect-app/build.sh
# Output: target/detect-dist/Bellbird-Detect.apk (<= 5 MB, 0 permissions, 16 KB aligned)
```

---

## Level 1 · Full Device NPU Verification (`scripts/contrib-npu-verify.sh`)

**Best for:** Contributors with a PC + ADB + compiled subgraph bundle who want to promote a `compat` or `detect_only` SoC to `status = "verified"`.

1. Run the standardized verification script against your connected arm64-v8a device:
   ```bash
   ./scripts/contrib-npu-verify.sh \
     --qtts /path/to/voxcpm2.qtts \
     --plugin-dir /path/to/plugin_and_graphs_dir \
     --out-dir ./npu-verify-out
   ```
2. Attach both:
   - `Bellbird-Detect.apk` report (real `untrusted_app` sandbox)
   - `./npu-verify-out/verify-summary.md` & `device-report-shell.json` (`TTFA / RTF / Peak RSS / SNR vs CPU / SenseVoice CER`)
3. Update your SoC entry in `crates/voice-hal/soc_registry.toml` (only include `soc_ids` verified from real device output or Linux `qcom,ids.h`) and run:
   ```bash
   python3 scripts/gen_soc_arches_header.py --check
   cargo test -p voice-hal --features device-probe
   ```

---

## Level 2 · Standalone Accelerator Backend Plugin PR

**Best for:** Developers adding a new vendor/runtime NPU or GPU backend (e.g., LiteRT/TFLite NPU, MediaTek Neuron, Vulkan Compute).

### Hard Architectural Rules
1. **Frozen Core Contract:** `crates/voice-contract/` (6-API, 11 `voice_*` C-ABI symbols + `bellbird_stream_enable_audiobook`) MUST NOT be modified.
2. **Zero Vendor SDK Pollution:** Core `libvoice_engine.so` MUST only depend on Bionic system libraries (`DT_NEEDED`), stay 16 KB page-aligned (`0x4000`), and lazily `dlopen` plugins via `crates/voice-hal/include/voice_accel_plugin.h`.
3. **Pure Single-Step Static Graph Executor:** Diffusion scheduling (`Sway / CFG-Zero* / Euler`) lives exclusively in Rust (`voice-models`). Plugins execute one static tensor graph call synchronously.
4. **Fail-Closed Always:** Unknown/conflicting hardware signals, mismatched `target_tag`, invalid tensors, or runtime faults MUST cleanly fail and let the host fall back to CPU.

### Steps to Submit a Plugin
1. Copy `plugins/voice-plugin-template/` into `plugins/voice-plugin-<backend>/` (single self-contained directory, `-Wall -Wextra -Werror`, `-fvisibility=hidden`, 16 KB `PT_LOAD` alignment).
2. Run the automated compliance verifier:
   ```bash
   # Static ELF / 16KB / ABI symbol audit (safe, zero code execution):
   cargo run --release -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so

   # Full dynamic + numerical gate (run only in a trusted/isolated environment or target device):
   cargo run --release -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so --execute
   ```
3. Run the full workspace gates before opening your PR:
   ```bash
   cargo clippy --workspace --all-targets -- -D warnings
   cargo clippy -p voice-service --no-default-features --features kleidiai-backend --all-targets -- -D warnings
   cargo test --workspace
   cargo test -p voice-service --no-default-features --features kleidiai-backend
   ./scripts/build-android.sh
   ```
