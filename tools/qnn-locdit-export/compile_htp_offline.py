#!/usr/bin/env python3
"""Reproducible multi-SoC Linux x86_64 offline QNN HTP context binary compiler.

Compiles exported VoxCPM2 ONNX subgraphs into Android-ready QNN HTP context binaries:
- LM shards (`voxcpm2.base_lm.p0`, `voxcpm2.base_lm.p1`, `voxcpm2.res_lm`): compiled as
  1.00x weight-shared `(m=1, m=16)` pairs (`ep.share_ep_contexts=1`, `ep.context_embed_mode=0`)
  so decode and chunked prefill share a single `.ctx_qnn.bin` payload.
- Diffusion/encoder subgraphs (`voxcpm2.locdit.b1`, `voxcpm2.locenc.b1`): compiled as
  standalone embedded context graphs (`ep.context_embed_mode=1`).
- Emitted `.ctx.onnx` wrapper shells have `ir_version` downgraded to `10` for compatibility
  with Android `onnxruntime-android-qnn:1.29.0`.

Why x86_64 offline compilation?
Qualcomm ORT QNN EP enforces that multi-graph weight sharing is only available via offline
generation on x86_64 hosts. Compiling offline also removes the ~80-100 MB `libQnnHtpPrepare.so`
compiler library from the Android APK and avoids 1-2 minute first-launch compilation spikes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class HexagonTarget:
    """Declarative Qualcomm Hexagon HTP architecture bucket."""

    name: str
    htp_arch: str
    soc_model: str
    native_w4a16: bool
    example_socs: str


# Keep aligned with `crates/voice-hal/src/topology.rs` (`HexagonCapabilities`).
HEXAGON_TARGETS: Dict[str, HexagonTarget] = {
    "v69": HexagonTarget(
        name="v69",
        htp_arch="69",
        soc_model="42",
        native_w4a16=False,
        example_socs="SM8475 (Snapdragon 8+ Gen 1)",
    ),
    "v73": HexagonTarget(
        name="v73",
        htp_arch="73",
        soc_model="43",
        native_w4a16=True,
        example_socs="SM8550 (Snapdragon 8 Gen 2)",
    ),
    "v75": HexagonTarget(
        name="v75",
        htp_arch="75",
        soc_model="57",
        native_w4a16=True,
        example_socs="SM8650 (Snapdragon 8 Gen 3)",
    ),
    "v79": HexagonTarget(
        name="v79",
        htp_arch="79",
        soc_model="69",
        native_w4a16=True,
        example_socs="SM8750 (Snapdragon 8 Elite)",
    ),
    "v81": HexagonTarget(
        name="v81",
        htp_arch="81",
        soc_model="87",
        native_w4a16=True,
        example_socs="SM8850 (Snapdragon 8 Elite Gen 5)",
    ),
}

DEFAULT_LM_SHARDS: Tuple[str, ...] = (
    "voxcpm2.base_lm.p0",
    "voxcpm2.base_lm.p1",
    "voxcpm2.res_lm",
)
DEFAULT_STANDALONE_GRAPHS: Tuple[str, ...] = (
    "voxcpm2.locdit.b1",
    "voxcpm2.locenc.b1",
)

# Validated on Xiaomi 15 (v79) end-to-end: onnxruntime-qnn 2.4.0 bundles QNN 2.48.0.
# onnxruntime-qnn 2.9.0 (QNN 2.53.0) exhibits silent m=16 LM numerical drift/NaN on v79.
BLOCKED_QNN_VERSIONS: Tuple[str, ...] = ("2.53.",)
ANDROID_COMPAT_IR_VERSION: int = 10


@dataclass(frozen=True)
class CompileJob:
    """One offline compilation unit (standalone graph or weight-shared LM pair)."""

    subgraph: str
    kind: str  # "lm_weight_shared" | "standalone"
    inputs: Tuple[Path, ...]
    outputs: Tuple[Path, ...]


def validate_qnn_sdk_version(
    qnn_version: Optional[str],
    has_lm_jobs: bool,
    allow_untested_qnn: bool = False,
) -> None:
    """Refuse known-broken QNN SDK versions for m=16 LM compilation unless overridden."""
    if not qnn_version or not has_lm_jobs or allow_untested_qnn:
        return
    for prefix in BLOCKED_QNN_VERSIONS:
        if qnn_version.startswith(prefix):
            raise RuntimeError(
                f"Refusing known-broken QNN SDK {qnn_version!r} for m=16 LM graphs "
                f"(causes silent numerical drift/NaN on v79). Use onnxruntime-qnn==2.4.0 "
                f"(QNN 2.48.x) or pass --allow-untested-qnn to override."
            )


def plan_compile_jobs(
    in_dir: Path,
    out_dir: Path,
    target: HexagonTarget,
    subgraphs: Sequence[str],
) -> List[CompileJob]:
    """Build deterministic compile jobs from requested subgraph names."""
    jobs: List[CompileJob] = []
    for sg in subgraphs:
        src_main = in_dir / f"{sg}.onnx"
        src_pf16 = in_dir / f"{sg}.pf16.onnx"
        if sg in DEFAULT_LM_SHARDS:
            if not target.native_w4a16:
                raise ValueError(
                    f"LM shard {sg!r} requires native W4A16 Hexagon target (v73+), "
                    f"but target is {target.name!r} ({target.example_socs})."
                )
            if src_pf16.is_file():
                jobs.append(
                    CompileJob(
                        subgraph=sg,
                        kind="lm_weight_shared",
                        inputs=(src_main, src_pf16),
                        outputs=(
                            out_dir / f"{sg}.ctx.onnx",
                            out_dir / f"{sg}.pf16.ctx.onnx",
                        ),
                    )
                )
            else:
                jobs.append(
                    CompileJob(
                        subgraph=sg,
                        kind="standalone",
                        inputs=(src_main,),
                        outputs=(out_dir / f"{sg}.ctx.onnx",),
                    )
                )
        else:
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="standalone",
                    inputs=(src_main,),
                    outputs=(out_dir / f"{sg}.ctx.onnx",),
                )
            )
    return jobs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    out_dir: Path,
    target: HexagonTarget,
    ort_version: str,
    qnn_pkg_version: str,
    ir_version: int,
) -> Dict[str, Any]:
    """Inventory all generated `.ctx.onnx` and `.bin` artifacts with SHA-256 digests."""
    artifacts: List[Dict[str, Any]] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".ctx.onnx") or p.name.endswith(".bin"):
            artifacts.append(
                {
                    "name": p.name,
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    return {
        "schema": "bellbird.htp.manifest.v1",
        "target_arch": target.name,
        "htp_arch": target.htp_arch,
        "soc_model": target.soc_model,
        "native_w4a16": target.native_w4a16,
        "onnxruntime_version": ort_version,
        "onnxruntime_qnn_version": qnn_pkg_version,
        "onnx_ir_version": ir_version,
        "artifacts": artifacts,
    }


def _detect_qnn_sdk_version(qnn_dir: Path) -> Optional[str]:
    """Best-effort detection of bundled QNN version from package metadata or filename."""
    try:
        import importlib.metadata as md

        ver = md.version("onnxruntime-qnn")
        # Known mapping: onnxruntime-qnn 2.9.x bundles QNN 2.53.x; 2.4.x bundles QNN 2.48.x.
        if ver.startswith("2.9."):
            return "2.53.0 (via onnxruntime-qnn " + ver + ")"
        if ver.startswith("2.4."):
            return "2.48.0 (via onnxruntime-qnn " + ver + ")"
        return ver
    except Exception:
        return None


def _downgrade_ir_version(ctx_onnx_path: Path, ir_version: int) -> None:
    import onnx

    model = onnx.load(str(ctx_onnx_path), load_external_data=False)
    if model.ir_version != ir_version:
        model.ir_version = ir_version
        onnx.save(model, str(ctx_onnx_path))


def _clear_previous_outputs(out_dir: Path, subgraph: str) -> None:
    prefix = f"{subgraph}."
    for p in out_dir.iterdir():
        if p.is_file() and p.name.startswith(prefix) and (
            p.name.endswith(".ctx.onnx") or p.name.endswith(".bin")
        ):
            p.unlink()


def execute_jobs(
    jobs: Sequence[CompileJob],
    target: HexagonTarget,
    out_dir: Path,
    opt_mode: str,
    intra_threads: int,
    ir_version: int,
    allow_untested_qnn: bool,
) -> Dict[str, Any]:
    import onnxruntime as ort
    import onnxruntime_qnn as oq

    qnn_dir = Path(oq.__file__).resolve().parent
    qnn_sdk_ver = _detect_qnn_sdk_version(qnn_dir)
    has_lm_jobs = any(j.kind == "lm_weight_shared" for j in jobs)
    validate_qnn_sdk_version(qnn_sdk_ver, has_lm_jobs, allow_untested_qnn=allow_untested_qnn)

    ep_lib = qnn_dir / "libonnxruntime_providers_qnn.so"
    ort.register_execution_provider_library("QNNExecutionProvider", str(ep_lib))
    qnn_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not qnn_devs:
        raise RuntimeError("No QNNExecutionProvider device registered on this host.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        for inp in job.inputs:
            if not inp.is_file():
                raise FileNotFoundError(f"Missing input ONNX graph: {inp}")

        _clear_previous_outputs(out_dir, job.subgraph)
        t0 = time.time()

        if job.kind == "lm_weight_shared":
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_arch": target.htp_arch,
                "htp_graph_finalization_optimization_mode": opt_mode,
                "enable_htp_fp16_precision": "1",
                "enable_htp_weight_sharing": "1",
            }
            sessions = []
            try:
                for idx, (inp, out_ctx) in enumerate(zip(job.inputs, job.outputs)):
                    is_last = idx == len(job.inputs) - 1
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = intra_threads
                    so.inter_op_num_threads = 1
                    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    so.add_session_config_entry("ep.context_enable", "1")
                    so.add_session_config_entry("ep.context_embed_mode", "0")
                    so.add_session_config_entry("ep.context_file_path", str(out_ctx))
                    so.add_session_config_entry("ep.share_ep_contexts", "1")
                    if is_last:
                        so.add_session_config_entry("ep.stop_share_ep_contexts", "1")
                    so.add_provider_for_devices([qnn_devs[0]], qnn_opts)
                    sessions.append(ort.InferenceSession(str(inp), sess_options=so))
            finally:
                sessions.clear()
        else:
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_arch": target.htp_arch,
                "htp_graph_finalization_optimization_mode": opt_mode,
                "enable_htp_fp16_precision": "1",
            }
            so = ort.SessionOptions()
            so.intra_op_num_threads = intra_threads
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry("ep.context_embed_mode", "1")
            so.add_session_config_entry("ep.context_file_path", str(job.outputs[0]))
            so.add_provider_for_devices([qnn_devs[0]], qnn_opts)
            sess = ort.InferenceSession(str(job.inputs[0]), sess_options=so)
            del sess

        for out_ctx in job.outputs:
            _downgrade_ir_version(out_ctx, ir_version)

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"[{job.subgraph} {target.name} {job.kind}] compiled in {time.time() - t0:.1f}s "
            f"| peak_rss={rss_mib:.1f} MiB",
            flush=True,
        )

    manifest = build_manifest(
        out_dir=out_dir,
        target=target,
        ort_version=ort.__version__,
        qnn_pkg_version=qnn_sdk_ver or "unknown",
        ir_version=ir_version,
    )
    manifest_path = out_dir / "htp_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path} ({len(manifest['artifacts'])} artifacts)", flush=True)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compile VoxCPM2 ONNX subgraphs offline into QNN HTP context binaries."
    )
    p.add_argument(
        "--arch",
        required=True,
        choices=sorted(HEXAGON_TARGETS.keys()),
        help="Target Hexagon architecture bucket (e.g. v75, v79, v81).",
    )
    p.add_argument("--in-dir", required=True, type=Path, help="Directory with exported .onnx graphs.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for .ctx.onnx/.bin.")
    p.add_argument(
        "--subgraphs",
        nargs="+",
        default=list(DEFAULT_LM_SHARDS + DEFAULT_STANDALONE_GRAPHS),
        help="Subgraph names to compile (default: all 5 VoxCPM2 subgraphs).",
    )
    p.add_argument(
        "--opt-mode",
        default="3",
        choices=("1", "2", "3"),
        help="QNN htp_graph_finalization_optimization_mode (default: 3).",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Host CPU threads for offline compilation (default: 2 to bound RAM).",
    )
    p.add_argument(
        "--ir-version",
        type=int,
        default=ANDROID_COMPAT_IR_VERSION,
        help="Target ONNX ir_version for Android ORT 1.29 compatibility (default: 10).",
    )
    p.add_argument(
        "--allow-untested-qnn",
        action="store_true",
        help="Override the guard blocking known-broken QNN SDK versions (e.g. 2.53.x).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved compilation plan without importing onnxruntime_qnn.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    target = HEXAGON_TARGETS[args.arch]
    jobs = plan_compile_jobs(args.in_dir, args.out_dir, target, args.subgraphs)

    print(
        f"Target: {target.name} (htp_arch={target.htp_arch}, soc_model={target.soc_model}, "
        f"native_w4a16={target.native_w4a16}, {target.example_socs})"
    )
    for job in jobs:
        ins = ", ".join(p.name for p in job.inputs)
        outs = ", ".join(p.name for p in job.outputs)
        print(f"  - {job.subgraph} [{job.kind}]: {ins} -> {outs}")

    if args.dry_run:
        return 0

    execute_jobs(
        jobs=jobs,
        target=target,
        out_dir=args.out_dir,
        opt_mode=args.opt_mode,
        intra_threads=args.threads,
        ir_version=args.ir_version,
        allow_untested_qnn=args.allow_untested_qnn,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
