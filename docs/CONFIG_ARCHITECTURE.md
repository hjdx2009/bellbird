# Bellbird Configuration Architecture

Bellbird separates configuration into **three orthogonal layers** so hardware facts, APK packaging, and runtime offload decisions never duplicate or contradict each other.

```text
Layer 1: Hardware Truth          Layer 2: Build & Staging            Layer 3: Runtime Resolution
─────────────────────────        ────────────────────────────        ───────────────────────────────
crates/voice-hal/                build/profiles/*.toml               crates/voice-models/src/runtime/
  soc_registry.toml                (_base -> _voxcpm2_qnn_full       ModelLoadConfig {
  - [[hexagon_arch]]                 -> voxcpm2-npu-v{69,75,79,81})    vocoder_precision,
  - [[soc]]                        scripts/build-apk.py                accel: AccelOffloadConfig {
                                   -> accel_bundle_manifest.json         policy: AccelPolicy,
                                   -> Android .accel_staged_manifest     plugin_dir, graph_dir,
                                                                         initial_perf_hint,
                                                                       }
                                                                     }
                                                                     -> ExecutionProfile
                                                                        (CpuOnly | HybridAccel | FullAccel)
```

---

## 1. Layer 1 — Hardware Truth (`crates/voice-hal/soc_registry.toml`)

**Single Source of Truth** for SoC identity, Hexagon ISA tier, `native_w4a16` capability, and `target_tag`:

- **Rust HAL** (`crates/voice-hal/build.rs`): code-generates `soc_registry_gen.rs` for runtime `DeviceProfile` classification and fail-closed `AccelAuthPolicy` (`Authoritative` / `AllowSelfProbe` / `Denied`).
- **C++ QNN Plugin** (`crates/voice-hal/include/voice_soc_arches.h`): synced via `scripts/gen_soc_arches_header.py --check`.
- **Offline HTP Compiler** (`tools/qnn-locdit-export/compile_htp_offline.py`): resolves QNN `soc_model` and `native_w4a16` guards.
- **APK Builder** (`scripts/build-apk.py`): validates `accel.hexagon_arch`, auto-derives `target_tag` (e.g. `qnn:v79`) and `required_runtime_libs` (`libQnnHtpV79{Skel,Stub}.so`), and fails fast if `slim_npu = true` is paired with `native_w4a16 = false` or missing any of the 3 Full-NPU LM shards.

---

## 2. Layer 2 — Composable Build Profiles & Bundle Manifest

### Composable TOML Profiles (`build/profiles/`)

- Internal shared templates start with `_` and are hidden from `--list-profiles` (and rejected if passed to `--profile`):
  - `_base.toml`: `schema_version = 1`, `[native]` (`kleidiai-backend`, API 31), `[signing]`, `[audit]` (`16 KB` alignment + forbidden `INTERNET` / `QUERY_ALL_PACKAGES`).
  - `_voxcpm2_qnn_full.toml`: `extends = "_base"`, shared 5-subgraph Full-NPU VoxCPM2 + `slim_npu = true` + `quantize_embed_q8 = true` + companion prosody defaults.
- Selectable profiles (`shell`, `voxcpm2-npu-v69`, `voxcpm2-npu-v75`, `voxcpm2-npu-v79`, `voxcpm2-npu-v81`) inherit via `extends` and declare only their delta (`hexagon_arch`, `graph_dirs`, `runtime_libs_dir`).
- Security guards in `scripts/build-apk.py`: `extends` accepts only a single `[A-Za-z0-9_-]+` stem inside `build/profiles/` (no `/`, `\`, `..`, or symlinks), enforces cycle detection and `depth <= 4`, and always retains `DEFAULT_FORBID_PERMISSIONS`.
- Optional machine-local overrides live in gitignored `build/local.toml` (`CLI > local.toml by_profile > local.toml global > profile TOML`).

### Staged Runtime Contract (`accel_bundle_manifest.json`)

- Emitted by `compile_htp_offline.py` and verified by Android `HtpAssetStaging.kt` before publishing an immutable generation directory (`cache_dir/accel/<backend>/gen_<16hex>/`).
- Declares `subgraphs` alongside per-file SHA-256 digests and compatibility metadata (`runtime_abi`, `target_tag`, `model_fp`).
- At runtime, `read_bundle_manifest_subgraphs(backend_cache_dir)` reads only the active backend's isolated `backend_cache_dir` (never the outer CPU `repack_dir`), bounding reads to `<= 64 KiB` and gracefully falling back to local `<sg>.ctx.onnx` / `<sg>.onnx` probes if absent.

---

## 3. Layer 3 — Typed Runtime Offload (`AccelPolicy` & `ExecutionProfile`)

All runtime pipelines accept `ModelLoadConfig { vocoder_precision, accel: AccelOffloadConfig }` (with `HtpOffloadConfig` retained as a type alias) and zero process-global behavior env vars:

| `AccelPolicy` | CLI `--accel-policy` | Runtime Resolution Behavior |
| :--- | :--- | :--- |
| `Auto` *(default)* | `auto` | Manifest/bundle-driven best effort: **FullAccel** (`base_lm.p0/p1 + res_lm + locdit.b1 + locenc.b1`, when `is_v2 && native_w4a16`) → **Hybrid B4** (`locdit.b4 + locenc.b4`, when `locdit.b4` in bundle) → **Hybrid B1** (`locdit.b1 + optional locenc.b1`) → **CpuOnly**. If FullAccel LM open fails, falls back cleanly to Hybrid (B4 if present, else B1). |
| `CpuOnly` | `cpu` / `cpu-only` | Never touches plugins or staged manifests; immediately returns `ExecutionProfile::CpuOnly`. |
| `Hybrid { prefer_batch4, offload_locenc }` | `hybrid` / `hybrid-b1` / `hybrid-b4` | Never loads LM shards; opens `locdit.b1`, optional `locdit.b4`, optional `locenc.b1`, and optional `locenc.b4` (only when both `locdit.b4` and `locenc.b1` opened). |
| `FullAccel` | `full` / `full-accel` | Attempts Full-Accel (`base_lm.p0/p1 + res_lm + locdit.b1 + locenc.b1`, never opening `b4`); falls back to Hybrid B1 / CpuOnly if unavailable. |

### Unified `voice-cli` Accelerator Flags

`synth`, `stream-sim`, `bench-stage`, and `bench-vox2-batch` share one parser (`parse_accel_offload_config`):

- Preferred flags: `--plugin-dir <dir>`, `--graph-dir <dir>`, `--accel-policy auto|cpu|hybrid|hybrid-b4|full`, `--accel-perf burst|sustained|balanced|eco`.
- Backward-compatible legacy shims (`--htp-perf`, `--no-htp-lm`, `--htp-lm`, `--no-locenc-htp`) remain accepted, but contradictory combinations (e.g. mixing `--accel-policy` with `--no-htp-lm`, or `--accel-perf` with `--htp-perf`) fail fast with an explicit error.

---

## 4. 10-Line Recipes

### Recipe A — Add a New Qualcomm SoC / Hexagon Arch Bucket

1. Add `[[soc]]` (and `[[hexagon_arch]]` if a new ISA generation) to `crates/voice-hal/soc_registry.toml`.
2. Sync C++ header: `python3 scripts/gen_soc_arches_header.py` (CI enforces `--check`).
3. Create `build/profiles/voxcpm2-npu-vXX.toml` (~15 lines):
   ```toml
   extends = "_voxcpm2_qnn_full"   # or "_base" for non-W4A16 hybrid targets
   [profile]
   id = "voxcpm2-npu-vXX"
   name = "VoxCPM2 2.0B Full-NPU (Hexagon vXX)"
   version_suffix = "voxcpm2-fullnpu-vXX"
   artifact_stem = "VoxCPM2-FullNPU-vXX"
   [accel]
   hexagon_arch = "vXX"
   graph_dirs = ["target/htp/vXX"]
   runtime_libs_dir = "target/qnn-runtime/vXX"
   ```
4. `target_tag` and `required_runtime_libs` derive automatically from `soc_registry.toml`. Verify with `python3 scripts/build-apk.py --profile voxcpm2-npu-vXX --doctor`.

### Recipe B — Add a New NPU Backend Plugin (e.g. LiteRT / Vulkan / CoreML)

1. Implement the frozen 6-symbol `voice_accel_v3` C-ABI (`crates/voice-hal/include/voice_accel_plugin.h`) as `libvoice_plugin_<backend>.so`.
2. Register `<backend>` in `DEFAULT_PLUGIN_BACKENDS` (`crates/voice-hal/src/plugin_abi.rs`) and authorize target SoCs in `soc_registry.toml` (or `AllowSelfProbe`).
3. Add a build profile with `extends = "_base"` and `[accel] backend = "<backend>"`, `target_tag = "<backend>:<subtag>"`, `subgraphs = [...]`, `required_runtime_libs = [...]`.
4. Emit `accel_bundle_manifest.json` declaring the backend's `subgraphs` — `AccelPolicy::Auto` discovers and selects the active profile with zero changes to `voice-service` or `voice-contract`.

### Recipe C — Add a New Model Variant (e.g. Full-NPU `B=4` or 2-Step MeanFlow)

1. Export and compile the new subgraph artifacts (e.g. `voxcpm2.locdit.b4` or a 2-step `dit_mean_mode = true` `.qtts` + matching graphs) and list them in `accel_bundle_manifest.json`.
2. Add a concise profile inheriting from `_base` or `_voxcpm2_qnn_full` overriding only `[model]` and `[accel].subgraphs`.
3. `AccelPolicy::Auto` reads `accel_bundle_manifest.json` inside `backend_cache_dir` and binds the declared subgraphs automatically (or override per-run via `--accel-policy hybrid-b4` / `--accel-policy full`).
4. Validate with `cargo test --workspace` and `pytest scripts/test_build_apk.py`.
