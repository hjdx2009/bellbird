# Security Policy / 安全政策

## Supported Versions / 支持范围

Security fixes are maintained on the `main` branch and the latest published releases (including `Bellbird-Detect.apk`).

安全修复持续维护在 `main` 分支以及最新发布的正式 Release（包括 `Bellbird-Detect.apk`）。

---

## Reporting a Vulnerability / 漏洞报告方式

**Please do NOT report security vulnerabilities through public GitHub Issues or Pull Requests.**

**请勿通过公开 GitHub Issue 或 Pull Request 披露安全漏洞。**

Instead, use GitHub's built-in **Private Vulnerability Reporting** (Security Advisories):

- Go to the repository **Security** tab → **Advisories** → **Report a vulnerability**  
  (`https://github.com/keanji-x/bellbird/security/advisories/new`)

Please include:
- Affected component / file path / commit SHA or APK release tag
- Reproduction steps or proof-of-concept
- Potential impact (e.g., memory corruption across C-ABI / plugin boundary, path traversal during asset staging, privacy leak in `Bellbird-Detect.apk`)

We aim to acknowledge reports within **72 hours** and coordinate disclosure once a fix is ready.

---

## Security Boundaries & Threat Model / 安全边界说明

1. **Zero-permission `Bellbird-Detect.apk`**:
   - Built with zero Android permissions (no `INTERNET`) and runs native hardware probes in a non-exported `:probe` process.
   - Reports must never include IMEI, Android ID, serial numbers, MAC addresses, or host build paths. Any PII leakage is treated as a high-severity security bug.
2. **Untrusted third-party ABI v3 NPU plugins (`.so`)**:
   - Dynamic native plugins run in-process with the host when loaded. Only load plugins from trusted, signed builds and verified asset bundles (`accel_bundle_manifest.json` SHA-256 verification).
   - `voice-cli verify-plugin <plugin.so>` performs **static-only ELF64 / symbol auditing by default** (zero code execution). Dynamic compliance testing requires explicitly passing `--execute` and executes each test case inside an isolated child process with strict timeouts — always run `--execute` on untrusted binaries inside a minimal-privilege, credential-free, network-isolated environment.
3. **Asset staging & precompiled graph integrity**:
   - Android staging rejects path traversal, symlinks, and missing/mismatched SHA-256 manifests and fails closed to CPU-only execution.
