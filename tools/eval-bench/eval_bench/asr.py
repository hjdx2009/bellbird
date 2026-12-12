"""Read uncompressed PCM WAVs and run a prompt-free SenseVoice recognizer."""

import hashlib
import os
import re
import shutil
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from . import ROOT

CACHE = ROOT / "target/eval-models/sensevoice"
MODEL = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
BASE = f"https://huggingface.co/csukuangfj/{MODEL}/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07"
FILES = {
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_model():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = CACHE / name
        if dest.is_file() and digest(dest) == expected:
            continue
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close()
                if digest(path) != expected:
                    raise ValueError(f"SHA-256 mismatch: {name}")
                os.replace(path, dest)
            finally:
                path.unlink(missing_ok=True)
    return CACHE


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        width, channels, sr, n = (
            wav.getsampwidth(),
            wav.getnchannels(),
            wav.getframerate(),
            wav.getnframes(),
        )
        raw = wav.readframes(n)
    if not n or len(raw) != n * channels * width or sr <= 0:
        raise ValueError(f"empty/truncated WAV: {path}")
    if width == 1:
        samples = np.frombuffer(raw, "u1").astype(np.int32) - 128
    elif width == 3:
        a = np.frombuffer(raw, "u1").reshape(-1, 3).astype(np.int32)
        samples = ((a[:, 0] | a[:, 1] << 8 | a[:, 2] << 16) ^ 0x800000) - 0x800000
    else:
        samples = np.frombuffer(raw, f"<i{width}")
    scale = 1 << (width * 8 - 1)
    clips = int(np.count_nonzero((samples == -scale) | (samples == scale - 1)))
    mono = samples.reshape(-1, channels).mean(axis=1) / scale
    return mono.astype(np.float32), sr, clips


def resample(samples, sr):
    if sr == 16000:
        return samples
    n = max(1, round(len(samples) * 16000 / sr))
    return np.interp(
        np.arange(n) * sr / 16000, np.arange(len(samples)), samples
    ).astype(np.float32)


def strip_tags(text):
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


class BlindASR:
    def __init__(self, threads=4):
        import sherpa_onnx

        cache = ensure_model()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(cache / "model.int8.onnx"),
            tokens=str(cache / "tokens.txt"),
            num_threads=threads,
            provider="cpu",
            language="auto",
            use_itn=False,
            decoding_method="greedy_search",
        )

    def recognize(self, samples, sr):
        x = resample(samples, sr)
        start = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, x)
        self.recognizer.decode_stream(stream)
        out = stream.result
        return {
            "raw": out.text,
            "text": strip_tags(out.text),
            "tokens": list(getattr(out, "tokens", [])),
            "timestamps": list(getattr(out, "timestamps", [])),
            "asr_ms": round((time.perf_counter() - start) * 1000, 2),
        }
