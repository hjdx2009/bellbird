#!/usr/bin/env python3
"""Strict Level 1 NPU verification evaluator (`scripts/verify_npu_summary.py`).

Enforces that:
- CPU baseline explicitly executed on `CpuOnly` with a CPU backend;
- NPU run explicitly executed on an accelerated profile (`HybridHtpLocDiT`/`FullHtpVox2`/
  `HybridAccel`/`FullAccel`) with a non-CPU `loc_dit_backend` whose target matches the profile;
- No conflicting execution profiles exist in a single log;
- Both WAVs are valid non-silent mono PCM16 with matching sample rates and <=5% length delta;
- Optional SenseVoice CER uses real `eval_bench.asr` (`read_wav`, `BlindASR.recognize`) and
  `eval_bench.metrics.score_text`.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

_HTP_PROFILE_RE = re.compile(r"^(HybridHtpLocDiT|FullHtpVox2)\((v[0-9]+)\)$")
_ACCEL_PROFILE_RE = re.compile(
    r"^(HybridAccel|FullAccel)\(([a-z0-9_]+):([a-z0-9_.-]+)\)$"
)
_CPU_BACKEND_RE = re.compile(r"^cpu(?:[-_.][a-z0-9_.-]+)?$")
_PROFILE_FIND_RE = re.compile(r"(?<!\S)execution_profile=(\S*)")
_LOCDIT_FIND_RE = re.compile(r"(?<!\S)loc_dit_backend=(\S*)")


def read_wav_checked(path: Path) -> Tuple[List[float], int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if ch != 1 or sw != 2 or sr <= 0 or nframes == 0:
        raise ValueError(
            f"Unexpected WAV format for {path.name}: ch={ch} sw={sw} sr={sr} frames={nframes}"
        )
    samples = struct.unpack(f"<{nframes}h", raw)
    return [s / 32768.0 for s in samples], sr


def compute_snr_db(ref: List[float], cand: List[float]) -> float:
    n = min(len(ref), len(cand))
    if n == 0:
        raise ValueError("Empty waveform")
    ref_sig = sum(x * x for x in ref[:n])
    cand_sig = sum(x * x for x in cand[:n])
    err = sum((ref[i] - cand[i]) ** 2 for i in range(n))
    if not (math.isfinite(ref_sig) and math.isfinite(cand_sig) and math.isfinite(err)):
        raise ValueError("Non-finite waveform samples")
    if ref_sig <= 1e-12:
        raise ValueError("Silent CPU reference waveform")
    if cand_sig <= 1e-12:
        raise ValueError("Silent NPU candidate waveform")
    if err <= 1e-15:
        return 120.0
    return 10.0 * math.log10(ref_sig / err)


def parse_strict_log(log_text: str, label: str) -> Dict[str, str]:
    profiles = _PROFILE_FIND_RE.findall(log_text)
    if not profiles:
        raise ValueError(f"{label}: missing required execution_profile in log")
    if len(profiles) != 1:
        raise ValueError(
            f"{label}: expected exactly 1 execution_profile entry in log, got {len(profiles)}: {profiles!r}"
        )

    if not profiles[0]:
        raise ValueError(f"{label}: empty execution_profile value in log")

    backends = _LOCDIT_FIND_RE.findall(log_text)
    if not backends:
        raise ValueError(f"{label}: missing required loc_dit_backend in log")
    if len(backends) != 1:
        raise ValueError(
            f"{label}: expected exactly 1 loc_dit_backend entry in log, got {len(backends)}: {backends!r}"
        )
    if not backends[0]:
        raise ValueError(f"{label}: empty loc_dit_backend value in log")

    out: Dict[str, str] = {
        "execution_profile": profiles[0],
        "loc_dit_backend": backends[0],
    }
    for key in ("ttfa_ms", "rtf", "peak_rss_mb", "wall_ms", "audio_sec"):
        matches = re.findall(rf"\b{key}=([0-9.]+)", log_text)
        if matches:
            out[key] = matches[-1]
    for req in ("ttfa_ms", "rtf", "peak_rss_mb"):
        if req not in out:
            raise ValueError(f"{label}: missing required metric {req}")
        val = float(out[req])
        if not math.isfinite(val):
            raise ValueError(f"{label}: non-finite metric {req}={out[req]!r}")
    return out


def verify_profile_and_backend(cpu_m: Dict[str, str], npu_m: Dict[str, str]) -> None:
    cpu_prof = cpu_m["execution_profile"]
    cpu_dit = cpu_m["loc_dit_backend"].lower()
    if cpu_prof != "CpuOnly":
        raise ValueError(f"CPU baseline must run on CpuOnly (got {cpu_prof!r})")
    if not _CPU_BACKEND_RE.fullmatch(cpu_dit):
        raise ValueError(f"CPU baseline must use a valid cpu* LocDiT backend (got {cpu_dit!r})")

    npu_prof = npu_m["execution_profile"]
    npu_dit = npu_m["loc_dit_backend"]
    npu_dit_l = npu_dit.lower()
    if npu_dit_l.startswith("cpu"):
        raise ValueError(f"NPU run fell back to CPU LocDiT backend ({npu_dit!r})")

    htp_m = _HTP_PROFILE_RE.fullmatch(npu_prof)
    if htp_m:
        target_v = htp_m.group(2)
        expected_backend = f"qnn-htp-{target_v}"
        if npu_dit_l != expected_backend:
            raise ValueError(
                f"NPU backend mismatch for {npu_prof!r}: expected {expected_backend!r}, got {npu_dit!r}"
            )
        return

    accel_m = _ACCEL_PROFILE_RE.fullmatch(npu_prof)
    if accel_m:
        backend_id = accel_m.group(2)
        target_sub = accel_m.group(3)
        if backend_id == "qnn":
            if not re.fullmatch(r"v[0-9]+", target_sub):
                raise ValueError(f"Invalid qnn target in profile: {npu_prof!r}")
            expected_backend = f"qnn-htp-{target_sub}"
            if npu_dit_l != expected_backend:
                raise ValueError(
                    f"NPU backend mismatch for {npu_prof!r}: expected {expected_backend!r}, got {npu_dit!r}"
                )
            return
        allowed = {f"{backend_id}-{target_sub}", f"{backend_id}:{target_sub}"}
        if npu_dit_l not in allowed:
            raise ValueError(
                f"NPU backend mismatch for {npu_prof!r}: expected one of {sorted(allowed)!r}, got {npu_dit!r}"
            )
        return

    raise ValueError(
        f"NPU run did NOT activate a recognized accelerated profile (got {npu_prof!r}, "
        f"loc_dit_backend={npu_dit!r})"
    )


def evaluate_run(
    out_dir: Path,
    ref_text: str,
    skip_asr: bool,
    eval_bench_dir: Path,
) -> Tuple[Dict[str, Any], str]:
    cpu_log = (out_dir / "cpu.log").read_text(encoding="utf-8", errors="replace")
    npu_log = (out_dir / "npu.log").read_text(encoding="utf-8", errors="replace")
    cpu_m = parse_strict_log(cpu_log, "CPU")
    npu_m = parse_strict_log(npu_log, "NPU")
    verify_profile_and_backend(cpu_m, npu_m)

    cpu_wav, cpu_sr = read_wav_checked(out_dir / "cpu.wav")
    npu_wav, npu_sr = read_wav_checked(out_dir / "npu.wav")
    if cpu_sr != npu_sr:
        raise ValueError(f"Sample rate mismatch: CPU={cpu_sr} vs NPU={npu_sr}")
    len_diff_ratio = abs(len(cpu_wav) - len(npu_wav)) / max(len(cpu_wav), len(npu_wav))
    if len_diff_ratio > 0.05:
        raise ValueError(
            f"Waveform length divergence {len_diff_ratio:.2%} exceeds 5% "
            f"(CPU={len(cpu_wav)} vs NPU={len(npu_wav)})"
        )
    snr_db = compute_snr_db(cpu_wav, npu_wav)

    cer_status = "skipped"
    cer_cpu: Any = "skipped"
    cer_npu: Any = "skipped"
    if not skip_asr:
        if not (eval_bench_dir / "eval_bench" / "asr.py").is_file():
            cer_status = "missing_eval_bench"
            cer_cpu = cer_status
            cer_npu = cer_status
        else:
            try:
                sys.path.insert(0, str(eval_bench_dir))
                from eval_bench.asr import BlindASR, read_wav  # type: ignore
                from eval_bench.metrics import score_text  # type: ignore

                asr = BlindASR()
                s_cpu, sr_c, _ = read_wav(out_dir / "cpu.wav")
                s_npu, sr_n, _ = read_wav(out_dir / "npu.wav")
                hyp_cpu = asr.recognize(s_cpu, sr_c)["text"]
                hyp_npu = asr.recognize(s_npu, sr_n)["text"]
                cer_cpu = round(float(score_text(ref_text, hyp_cpu)["raw_cer"]), 4)
                cer_npu = round(float(score_text(ref_text, hyp_npu)["raw_cer"]), 4)
                cer_status = "ok"
            except ImportError as exc:
                cer_status = f"missing_deps ({exc.name})"
                cer_cpu = cer_status
                cer_npu = cer_status
            except Exception as exc:
                cer_status = f"error ({type(exc).__name__})"
                cer_cpu = cer_status
                cer_npu = cer_status

    summary: Dict[str, Any] = {
        "status": "PASS",
        "cpu": cpu_m,
        "npu": npu_m,
        "wav_sample_rate": cpu_sr,
        "wav_len_diff_ratio": round(len_diff_ratio, 4),
        "snr_vs_cpu_db": round(snr_db, 2),
        "sensevoice_cer_status": cer_status,
        "sensevoice_cer_cpu": cer_cpu,
        "sensevoice_cer_npu": cer_npu,
    }
    md = (
        f"### Bellbird Level 1 NPU Verification Summary (PASS)\n\n"
        f"| Metric | CPU Baseline (`CpuOnly`) | NPU Plugin (`{npu_m['execution_profile']}`) |\n"
        f"| :--- | :---: | :---: |\n"
        f"| LocDiT Backend | {cpu_m['loc_dit_backend']} | {npu_m['loc_dit_backend']} |\n"
        f"| TTFA (ms) | {cpu_m['ttfa_ms']} | {npu_m['ttfa_ms']} |\n"
        f"| RTF | {cpu_m['rtf']} | {npu_m['rtf']} |\n"
        f"| Peak RSS (MB) | {cpu_m['peak_rss_mb']} | {npu_m['peak_rss_mb']} |\n"
        f"| SenseVoice CER ({cer_status}) | {cer_cpu} | {cer_npu} |\n"
        f"| Waveform SNR vs CPU (dB) | — | {summary['snr_vs_cpu_db']} |\n"
    )
    return summary, md


def main(argv: List[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:
        print(
            "Usage: verify_npu_summary.py <out_dir> <ref_text> <skip_asr:0|1> <eval_bench_dir>",
            file=sys.stderr,
        )
        return 2
    out_dir = Path(args[0])
    ref_text = args[1]
    skip_asr = int(args[2]) != 0
    eval_bench_dir = Path(args[3])
    try:
        summary, md = evaluate_run(out_dir, ref_text, skip_asr, eval_bench_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    (out_dir / "verify-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "verify-summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
