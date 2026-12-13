#!/usr/bin/env python3
"""Reproducible multi-SoC Linux x86_64 offline QNN HTP context binary compiler.

Compiles exported VoxCPM2 ONNX subgraphs into Android-ready QNN HTP context binaries:
- LM shards (`voxcpm2.base_lm.p0`, `voxcpm2.base_lm.p1`, `voxcpm2.res_lm`): compiled as
  1.00x weight-shared `(m=1, m=16)` pairs (`ep.share_ep_contexts=1`, `ep.context_embed_mode=0`)
  so decode and chunked prefill share a single `.ctx_qnn.bin` payload.
- Diffusion/encoder subgraphs (`voxcpm2.locdit.b1`, `voxcpm2.locenc.b1`): compiled as
  standalone embedded context graphs (`ep.context_embed_mode=1`).
- Emitted `.ctx.onnx` wrapper shells have `ir_version` capped at `10` for compatibility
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
import re
import resource
import sys
import tempfile
import time
import tomllib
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


def _load_hexagon_targets_from_registry() -> Dict[str, HexagonTarget]:
    """Load Hexagon HTP target buckets from the single source of truth `soc_registry.toml`."""
    registry_path = Path(__file__).resolve().parents[2] / "crates" / "voice-hal" / "soc_registry.toml"
    data = tomllib.loads(registry_path.read_text(encoding="utf-8"))
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise RuntimeError(f"Unsupported soc_registry.toml schema_version: {schema_version!r}")
    socs = data.get("soc", ())
    targets: Dict[str, HexagonTarget] = {}
    for entry in data.get("hexagon_arch", ()):
        arch = entry["arch"]
        soc_model = entry["default_qnn_soc_model"]
        native_w4a16 = entry["native_w4a16"]
        pref_bits = entry["preferred_weight_bits"]
        example_socs = entry["example_socs"]
        if type(arch) is not int or not (68 <= arch <= 99):
            raise RuntimeError(f"Invalid Hexagon arch in soc_registry.toml: {arch!r}")
        if type(soc_model) is not int or soc_model <= 0:
            raise RuntimeError(f"Invalid default_qnn_soc_model for v{arch}: {soc_model!r}")
        if type(native_w4a16) is not bool:
            raise RuntimeError(f"native_w4a16 must be bool for v{arch}: {native_w4a16!r}")
        if type(pref_bits) is not int or pref_bits != (4 if native_w4a16 else 8):
            raise RuntimeError(f"Inconsistent preferred_weight_bits={pref_bits!r} for v{arch}")
        if type(example_socs) is not str or not example_socs:
            raise RuntimeError(f"example_socs must be non-empty str for v{arch}")
        if not any(
            s.get("vendor") == "qualcomm"
            and type(s.get("hexagon_arch")) is int
            and s.get("hexagon_arch") == arch
            and type(s.get("qnn_soc_model")) is int
            and s.get("qnn_soc_model") == soc_model
            for s in socs
        ):
            raise RuntimeError(
                f"default_qnn_soc_model={soc_model} for v{arch} matches no [[soc]] entry"
            )
        name = f"v{arch}"
        if name in targets:
            raise RuntimeError(f"Duplicate hexagon_arch {name} in soc_registry.toml")
        targets[name] = HexagonTarget(
            name=name,
            htp_arch=str(arch),
            soc_model=str(soc_model),
            native_w4a16=native_w4a16,
            example_socs=example_socs,
        )
    if not targets:
        raise RuntimeError(f"No [[hexagon_arch]] entries found in {registry_path}")
    return targets


# Single source of truth: `crates/voice-hal/soc_registry.toml`.
HEXAGON_TARGETS: Dict[str, HexagonTarget] = _load_hexagon_targets_from_registry()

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
BLOCKED_QNN_MAJOR_MINORS: Tuple[Tuple[int, int], ...] = ((2, 53),)
ANDROID_COMPAT_IR_VERSION: int = 10

_SAFE_SUBGRAPH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class CompileJob:
    """One offline compilation unit (standalone graph or weight-shared LM pair)."""

    subgraph: str
    kind: str  # "lm_weight_shared" | "standalone"
    is_lm: bool
    inputs: Tuple[Path, ...]
    outputs: Tuple[Path, ...]


def validate_subgraph_name(subgraph: str) -> str:
    """Ensure subgraph identifiers are safe basenames without path traversal."""
    if not subgraph or "/" in subgraph or "\\" in subgraph or ".." in subgraph:
        raise ValueError(f"Unsafe subgraph identifier: {subgraph!r}")
    if not _SAFE_SUBGRAPH_RE.match(subgraph):
        raise ValueError(f"Invalid subgraph identifier: {subgraph!r}")
    return subgraph


def is_lm_subgraph(subgraph: str) -> bool:
    """Return True for any LM shard, including standalone `.pf16` variants."""
    base_sg = subgraph.removesuffix(".pf16")
    return base_sg in DEFAULT_LM_SHARDS


def _parse_major_minor(version: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\b|\D)", version)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def validate_qnn_sdk_version(
    qnn_sdk_version: Optional[str],
    has_lm_jobs: bool,
    allow_untested_qnn: bool = False,
) -> None:
    """Refuse known-broken QNN SDK versions for LM compilation unless overridden."""
    if not qnn_sdk_version or not has_lm_jobs or allow_untested_qnn:
        return
    mm = _parse_major_minor(qnn_sdk_version)
    if mm in BLOCKED_QNN_MAJOR_MINORS:
        raise RuntimeError(
            f"Refusing known-broken QNN SDK {qnn_sdk_version!r} for LM graphs "
            f"(causes silent m=16 numerical drift/NaN on v79). Use onnxruntime-qnn==2.4.0 "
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
    seen: set[str] = set()
    for raw_sg in subgraphs:
        sg = validate_subgraph_name(raw_sg)
        if sg in seen:
            continue
        seen.add(sg)
        lm = is_lm_subgraph(sg)
        if lm and not target.native_w4a16:
            raise ValueError(
                f"LM shard {sg!r} requires native W4A16 Hexagon target (v73+), "
                f"but target is {target.name!r} ({target.example_socs})."
            )
        src_main = in_dir / f"{sg}.onnx"
        src_pf16 = in_dir / f"{sg}.pf16.onnx"
        if sg in DEFAULT_LM_SHARDS and src_pf16.is_file():
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="lm_weight_shared",
                    is_lm=True,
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
                    is_lm=lm,
                    inputs=(src_main,),
                    outputs=(out_dir / f"{sg}.ctx.onnx",),
                )
            )
    return jobs


def validate_inputs_and_dirs(in_dir: Path, out_dir: Path, jobs: Sequence[CompileJob]) -> None:
    """Validate output directory separation and all input ONNX files upfront."""
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError(
            f"Refusing to compile in-place with in_dir == out_dir ({in_dir.resolve()})."
        )
    missing = [inp for job in jobs for inp in job.inputs if not inp.is_file()]
    if missing:
        joined = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Missing input ONNX graph(s): {joined}")


def _job_artifact_paths(out_dir: Path, job: CompileJob) -> List[Path]:
    """Return existing compiled artifacts belonging strictly to `job`."""
    expected_names = {p.name for p in job.outputs}
    bin_prefix = f"{job.subgraph}.ctx_"
    paths: List[Path] = []
    if not out_dir.is_dir():
        return paths
    for p in sorted(out_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in expected_names or (
            p.name.startswith(bin_prefix) and p.name.endswith(".bin")
        ):
            paths.append(p)
    return paths


def clear_previous_outputs(out_dir: Path, job: CompileJob) -> List[Path]:
    """Remove only exact prior outputs/sidecars belonging to `job` (never sibling prefixes)."""
    removed: List[Path] = []
    for p in _job_artifact_paths(out_dir, job):
        p.unlink()
        removed.append(p)
    return removed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_accel_bundle_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    model_fp: str,
) -> Dict[str, Any]:
    """Build runtime-verified `accel_bundle_manifest.json` binding model_fp + target_tag + SHA-256."""
    subgraphs: Dict[str, Any] = {}
    for job in jobs:
        files: Dict[str, str] = {}
        for p in _job_artifact_paths(out_dir, job):
            files[p.name] = sha256_file(p)
        subgraphs[job.subgraph] = {"files": files}
    return {
        "schema_version": 1,
        "backend_id": "qnn",
        "target_tag": f"qnn:{target.name}",
        "model_fp": model_fp,
        "subgraphs": subgraphs,
    }


def build_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    ort_version: str,
    ort_qnn_pkg_version: str,
    qnn_sdk_version: str,
    ir_version: int,
) -> Dict[str, Any]:
    """Inventory only the `.ctx.onnx` and `.bin` artifacts produced for `jobs`."""
    scoped: Dict[str, Path] = {}
    for job in jobs:
        for p in _job_artifact_paths(out_dir, job):
            scoped[p.name] = p

    artifacts: List[Dict[str, Any]] = [
        {
            "name": name,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for name, p in sorted(scoped.items())
    ]
    return {
        "schema": "bellbird.htp.manifest.v1",
        "target_arch": target.name,
        "htp_arch": target.htp_arch,
        "soc_model": target.soc_model,
        "native_w4a16": target.native_w4a16,
        "onnxruntime_version": ort_version,
        "onnxruntime_qnn_version": ort_qnn_pkg_version,
        "qnn_sdk_version": qnn_sdk_version,
        "onnx_ir_version": ir_version,
        "artifacts": artifacts,
    }


def map_ort_qnn_to_sdk_version(ort_qnn_pkg_version: Optional[str]) -> Optional[str]:
    """Map known `onnxruntime-qnn` wheel releases to their bundled Qualcomm QNN SDK version."""
    if not ort_qnn_pkg_version:
        return None
    mm = _parse_major_minor(ort_qnn_pkg_version)
    if mm == (2, 9):
        return "2.53.0"
    if mm == (2, 4):
        return "2.48.0"
    return None


def _detect_qnn_versions() -> Tuple[str, Optional[str]]:
    """Detect installed `onnxruntime-qnn` wheel version and mapped QNN SDK version."""
    try:
        import importlib.metadata as md

        pkg_ver = md.version("onnxruntime-qnn")
        return pkg_ver, map_ort_qnn_to_sdk_version(pkg_ver)
    except Exception:
        return "unknown", None


def cap_ir_version(ctx_onnx_path: Path, max_ir_version: int) -> bool:
    """Downgrade `.ctx.onnx` shell `ir_version` atomically if higher than `max_ir_version`."""
    import onnx

    model = onnx.load(str(ctx_onnx_path), load_external_data=False)
    if model.ir_version <= max_ir_version:
        return False
    model.ir_version = max_ir_version
    fd, tmp_name = tempfile.mkstemp(
        dir=str(ctx_onnx_path.parent),
        prefix=f".{ctx_onnx_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        os.replace(tmp_name, ctx_onnx_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return True


def execute_jobs(
    jobs: Sequence[CompileJob],
    target: HexagonTarget,
    in_dir: Path,
    out_dir: Path,
    opt_mode: str,
    intra_threads: int,
    ir_version: int,
    allow_untested_qnn: bool,
    model_fp: str = "",
) -> Dict[str, Any]:
    validate_inputs_and_dirs(in_dir, out_dir, jobs)

    import onnxruntime as ort
    import onnxruntime_qnn as oq

    ort_qnn_pkg_ver, qnn_sdk_ver = _detect_qnn_versions()
    has_lm_jobs = any(j.is_lm for j in jobs)
    validate_qnn_sdk_version(qnn_sdk_ver, has_lm_jobs, allow_untested_qnn=allow_untested_qnn)

    qnn_dir = Path(oq.__file__).resolve().parent
    ep_lib = qnn_dir / "libonnxruntime_providers_qnn.so"
    ort.register_execution_provider_library("QNNExecutionProvider", str(ep_lib))
    qnn_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not qnn_devs:
        raise RuntimeError("No QNNExecutionProvider device registered on this host.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        clear_previous_outputs(out_dir, job)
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
            cap_ir_version(out_ctx, ir_version)

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"[{job.subgraph} {target.name} {job.kind}] compiled in {time.time() - t0:.1f}s "
            f"| peak_rss={rss_mib:.1f} MiB",
            flush=True,
        )

    manifest = build_manifest(
        out_dir=out_dir,
        target=target,
        jobs=jobs,
        ort_version=ort.__version__,
        ort_qnn_pkg_version=ort_qnn_pkg_ver,
        qnn_sdk_version=qnn_sdk_ver or "unknown",
        ir_version=ir_version,
    )
    manifest_path = out_dir / "htp_manifest.json"
    fd, tmp_manifest = tempfile.mkstemp(
        dir=str(out_dir), prefix=".htp_manifest.", suffix=".tmp"
    )
    os.close(fd)
    try:
        Path(tmp_manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
    except Exception:
        if os.path.exists(tmp_manifest):
            os.unlink(tmp_manifest)
        raise
    print(f"Wrote manifest: {manifest_path} ({len(manifest['artifacts'])} artifacts)", flush=True)
    if model_fp:
        bundle = build_accel_bundle_manifest(
            out_dir=out_dir,
            target=target,
            jobs=jobs,
            model_fp=model_fp,
        )
        bundle_path = out_dir / "accel_bundle_manifest.json"
        bfd, tmp_bundle = tempfile.mkstemp(
            dir=str(out_dir), prefix=".accel_bundle_manifest.", suffix=".tmp"
        )
        os.close(bfd)
        try:
            Path(tmp_bundle).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_bundle, bundle_path)
        except Exception:
            if os.path.exists(tmp_bundle):
                os.unlink(tmp_bundle)
            raise
        print(f"Wrote runtime bundle manifest: {bundle_path}", flush=True)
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
        help="Max ONNX ir_version for Android ORT 1.29 compatibility (default: 10).",
    )
    p.add_argument(
        "--allow-untested-qnn",
        action="store_true",
        help="Override the guard blocking known-broken QNN SDK versions (e.g. 2.53.x).",
    )
    p.add_argument(
        "--model-fp",
        default="",
        help="Optional 32-hex model fingerprint to emit runtime-verified accel_bundle_manifest.json.",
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
        print(f"  - {job.subgraph} [{job.kind}, lm={job.is_lm}]: {ins} -> {outs}")

    if args.dry_run:
        return 0

    model_fp = args.model_fp.strip().lower()
    if model_fp and not re.fullmatch(r"[0-9a-f]{32}", model_fp):
        raise ValueError(f"--model-fp must be 32 lowercase hex characters (got {args.model_fp!r})")

    execute_jobs(
        jobs=jobs,
        target=target,
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        opt_mode=args.opt_mode,
        intra_threads=args.threads,
        ir_version=args.ir_version,
        allow_untested_qnn=args.allow_untested_qnn,
        model_fp=model_fp,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
