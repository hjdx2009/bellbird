# Building a Bellbird Android APK (Config-Driven)

[简体中文](BUILD_APK.zh-CN.md) · **English**

Bellbird uses a single config-driven entrypoint — **`scripts/build-apk.py`** + declarative TOML profiles in **`build/profiles/`** — to build, verify, sign, and optionally push arm64-v8a Android APKs (Hexagon NPU or lightweight dev shell).

---

## Pipeline Overview

```text
build/profiles/<profile>.toml   (+ optional gitignored build/local.toml  + CLI overrides)
              │
              ▼  python3 scripts/build-apk.py --profile <id> ...
  [0] Preflight --doctor        Verify SDK/NDK/Flutter/JDK, keystore, .qtts fp/encoder, HTP IR, ADB
  [1] Native Core               libvoice_engine.so + libvoice_jni.so (16 KB aligned, frozen C-ABI)
  [2] ABI v3 NPU Plugin         plugins/voice-plugin-qnn/build.sh + voice-cli verify-plugin
  [3] HTP Manifest Binding      Auto-extract .qtts model_fp -> emit accel_bundle_manifest.json
  [4] Atomic Staging            Stage assets/voxcpm2.qtts + assets/accel/qnn/* + jniLibs (auto-cleanup)
  [5] Flutter Release Build     flutter build apk --release --target-platform android-arm64
  [6] Hard Release Gates        zipalign -P 16 · apksigner (no debug) · aapt2 (0 INTERNET) · SHA256
  [7] Optional --push           Push APK (+ optional --with-prosody) to /sdcard/Download/
```

---

## Available Profiles (`build/profiles/`)

| Profile ID | Target Hardware | Offload Mode | Bundled Artifacts |
| :--- | :--- | :--- | :--- |
| `voxcpm2-npu-v79` (**default**) | Snapdragon 8 Elite (`SM8750` / Hexagon `v79`) | Full-NPU Slim (`slim_npu=true`, 5 subgraphs) | Slim `voxcpm2.qtts` (`~490 MiB`, keeps voice cloning, strips 1.41 GiB duplicate CPU weights) + compressed `v79` graphs + ABI v3 QNN plugin (`~1.72 GiB`) |
| `voxcpm2-npu-v75` | Snapdragon 8 Gen 3 (`SM8650` / Hexagon `v75`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v75` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v81` | Snapdragon 8 Elite Gen 5 (`SM8850` / Hexagon `v81`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v81` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v69` | Snapdragon 8+ Gen 1 (`SM8475` / Hexagon `v69`) | Hybrid W8A16 (`LocDiT`+`LocEnc`) | Full `voxcpm2.qtts` (LM runs on CPU) + compressed `v69` graphs + ABI v3 QNN plugin |
| `shell` | Any arm64-v8a Android (UI/Kotlin dev) | None (~19 MB shell) | Loads `.qtts` externally from app storage |

> **System 1 Director (Prosody) & Size Options**:
> - Default Full-NPU Slim APK is **`~1.72 GiB`** (`< 2 GiB`); pass `--push --with-prosody` to side-push the Q8 director (`616 MiB`) for on-device import.
> - For an all-in-one APK with out-of-the-box director seeding, pass **`--bundle-prosody`** (embeds compressed `assets/prosody/*.qtts.bin`, total **`~2.28 GiB`**).
> - To keep duplicate CPU fallback weights inside a Full-NPU APK, pass `--no-slim-npu`.

List profiles anytime:

```bash
python3 scripts/build-apk.py --list-profiles
```

---

## Quick Start (Humans · 3 Steps)

### 1. Configure Local Machine Paths Once

Copy [`build/local.toml.example`](../build/local.toml.example) to `build/local.toml` (gitignored so personal paths and ADB serials are never committed):

```bash
cp build/local.toml.example build/local.toml
# Edit build/local.toml with your Android SDK, NDK, Flutter, JDK, .qtts, HTP graphs, and QNN runtime paths
```

Generate a local release signing keystore once if you don't have `app/android/key.properties`:

```bash
./scripts/gen-release-keystore.sh
```

### 2. Run Preflight Doctor (Zero Side Effects)

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
```

Every missing prerequisite prints an exact `fix:` command. If your `.ctx.onnx` graphs were exported with `ir_version > 10` (for example `ir=13`), pass `--auto-cap-ir` to cap staged copies to `10` without modifying your source files. If you don't have local ONNX Runtime Android headers yet, pass `--fetch-ort-headers` to download them automatically from Maven Central.

### 3. Build, Verify & Push to Phone in One Command

```bash
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --version v1.0.0-beta.7 \
  --build-number 7 \
  --auto-cap-ir \
  --push --with-prosody
```

Outputs are written to `dist/release/<version>-<profile>/`:
- `Bellbird-<version>-<stem>-arm64.apk` (16 KB aligned, release-signed, 0 `INTERNET` permission)
- `SHA256SUMS.txt`
- `build-receipt.json` (git commit, `model_fp`, certificate SHA-256, permissions, bundled subgraphs)

---

## AI-Agent Workflow (Zero Guesswork)

Hand this prompt to any coding AI (**Claude Code, Codex, Cursor, Antigravity**, etc.):

```text
Please build and push a Bellbird NPU APK for my phone using `scripts/build-apk.py`.
1. Run `python3 scripts/build-apk.py --list-profiles --json` to pick the matching profile.
2. Run `python3 scripts/build-apk.py --profile <id> --doctor --json` to inspect missing prerequisites and exact `fix` hints.
3. Configure `build/local.toml` (gitignored) or CLI overrides until `--doctor --json` returns `"ready": true`.
4. Run the build with `--push` (and `--with-prosody` if requested) and report the generated `build-receipt.json`.
```

### Key Safety Guarantees Built Into `scripts/build-apk.py`

- **Guaranteed clean workspace**: All staged `.qtts`, `assets/accel/`, and accelerator `.so` files are removed in a `finally:` block even on build failure or `Ctrl-C`.
- **Fail-closed pre-existing assets**: Refuses to overwrite manually placed `.qtts` or `assets/accel/` files.
- **No blind multi-device ADB pushes**: Refuses to guess when 2+ ADB devices are attached — requires `--device <serial>` or `[device].adb_serial` in `build/local.toml`.
- **Upgrade downgrade guard**: Checks installed `versionCode` on the target phone and refuses accidental downgrades unless `--allow-downgrade` is passed.
- **Strict release gates**: Verifies 16 KB alignment (`zipalign -c -P 16 4`), rejects `CN=Android Debug` (unless `--allow-debug-sign`), and blocks any forbidden permission (`android.permission.INTERNET`).

---

## Creating a Custom Profile

Copy any file in `build/profiles/` (for example `voxcpm2-npu-v79.toml`), adjust `[profile]`, `[model]`, and `[accel]`, then run:

```bash
python3 scripts/build-apk.py --config path/to/my-profile.toml --plan
python3 scripts/build-apk.py --config path/to/my-profile.toml --doctor
python3 scripts/build-apk.py --config path/to/my-profile.toml
```

Precedence order: **CLI flags** > **`build/local.toml`** > **profile TOML**.
