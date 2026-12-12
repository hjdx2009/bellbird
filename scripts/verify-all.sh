#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/6] Python qtts-packer unit tests ==="
PYTHONPATH=tools/qtts-packer pytest tools/qtts-packer/tests -v

echo ""
echo "=== [2/6] Rust workspace unit tests ==="
cargo test --workspace

echo ""
echo "=== [3/6] Rust voice-service kleidiai-backend tests ==="
cargo test -p voice-service --no-default-features --features kleidiai-backend

echo ""
echo "=== [4/6] Cross-language .qtts -> Rust mmap + Online Repack E2E ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli make-fixture \
    --work-dir "${TMP_DIR}/ckpt" \
    --output "${TMP_DIR}/fixture.qtts"
cargo run --release -p voice-cli -- inspect-qtts "${TMP_DIR}/fixture.qtts" --repack-dir "${TMP_DIR}/repack"
cargo run --release -p voice-cli -- inspect-qtts "${TMP_DIR}/fixture.qtts" --repack-dir "${TMP_DIR}/repack"

echo ""
echo "=== [5/6] 5-Layer Code Predictor (L<=16) static micro-loop benchmark ==="
cargo run --release -p voice-cli -- bench-cp --batch 1 --threads 6 --frames 3 --warmup 1
cargo run --release -p voice-cli -- bench-cp --batch 4 --threads 6 --frames 3 --warmup 1

echo ""
echo "=== [6/6] Android arm64-v8a cross-compilation & C-ABI verification ==="
./scripts/build-android.sh
