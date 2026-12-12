#!/usr/bin/env bash
set -euo pipefail

# Resumable downloader for official Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (Apache-2.0) from HuggingFace.
# Handles already-completed files cleanly (no HTTP 416 on resume).
# Usage: ./scripts/download-qwen3-tts-1.7b.sh [DEST_DIR]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${1:-${ROOT_DIR}/target/models/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
HF_BASE="${HF_ENDPOINT:-https://huggingface.co}/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/resolve/main"

mkdir -p "${DEST_DIR}/speech_tokenizer"

FILES=(
    "config.json"
    "generation_config.json"
    "preprocessor_config.json"
    "tokenizer_config.json"
    "vocab.json"
    "merges.txt"
    "speech_tokenizer/config.json"
    "speech_tokenizer/configuration.json"
    "speech_tokenizer/preprocessor_config.json"
    "speech_tokenizer/model.safetensors"
    "model.safetensors"
)

echo "==> Downloading Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice -> ${DEST_DIR}"
for rel in "${FILES[@]}"; do
    out="${DEST_DIR}/${rel}"
    done_marker="${out}.done"
    url="${HF_BASE}/${rel}"

    if [[ -f "${done_marker}" && -s "${out}" ]]; then
        echo "[$(date +%H:%M:%S)] Skipping ${rel} (already verified complete)"
        continue
    fi

    # Check remote expected size so already-complete files never trigger HTTP 416
    remote_size=$(curl -fsSLI "${url}" | awk 'tolower($1)=="content-length:"{gsub("\r","",$2); val=$2} END{print val+0}')
    local_size=0
    if [[ -f "${out}" ]]; then
        local_size=$(stat -c%s "${out}")
    fi

    if [[ "${remote_size}" -gt 0 && "${local_size}" -eq "${remote_size}" ]]; then
        touch "${done_marker}"
        echo "[$(date +%H:%M:%S)] Verified ${rel} (${local_size} bytes, already complete)"
        continue
    fi

    echo "[$(date +%H:%M:%S)] Fetching ${rel} (local=${local_size}, remote=${remote_size}) ..."
    if [[ "${local_size}" -gt 0 && "${local_size}" -lt "${remote_size}" ]]; then
        curl -fL --retry 5 --retry-delay 3 -C - --progress-bar -o "${out}" "${url}"
    else
        curl -fL --retry 5 --retry-delay 3 --progress-bar -o "${out}" "${url}"
    fi

    final_size=$(stat -c%s "${out}")
    if [[ "${remote_size}" -gt 0 && "${final_size}" -ne "${remote_size}" ]]; then
        echo "ERROR: size mismatch for ${rel}: got ${final_size}, expected ${remote_size}" >&2
        exit 1
    fi
    touch "${done_marker}"
done

echo ""
echo "==> Download complete! Summary:"
ls -lh "${DEST_DIR}" "${DEST_DIR}/speech_tokenizer"
