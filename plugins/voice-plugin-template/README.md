# Bellbird Accelerator Plugin Template (ABI v3)

Minimal `<= 200`-line C++17 starter implementing Bellbird's vendor-agnostic **ABI v3** (`crates/voice-hal/include/voice_accel_plugin.h`).

## Quick Start

1. Copy this directory to `plugins/voice-plugin-<backend>/` and set `kBackendId`, `kTargetTag`, and `kBackendName`.
2. Build for host or Android arm64-v8a (16 KB page-aligned, `-Wall -Wextra -Werror`):
   ```bash
   ./plugins/voice-plugin-template/build.sh --target host
   ./plugins/voice-plugin-template/build.sh --target android
   ```
3. Audit static ELF / 16 KB / `*_v3` symbols (zero code execution):
   ```bash
   cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so
   ```
4. Run full isolated dynamic compliance checks (`--execute` — run only in a credential-free, network-isolated environment):
   ```bash
   cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
   ```
