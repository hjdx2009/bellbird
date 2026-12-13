"""Unit tests for the reproducible multi-SoC offline QNN HTP compiler."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_htp_offline as cho


def test_hexagon_target_table_matches_w4a16_boundary() -> None:
    assert set(cho.HEXAGON_TARGETS.keys()) == {"v69", "v73", "v75", "v79", "v81"}
    assert cho.HEXAGON_TARGETS["v69"].native_w4a16 is False
    for arch in ("v73", "v75", "v79", "v81"):
        assert cho.HEXAGON_TARGETS[arch].native_w4a16 is True


def test_qnn_version_guard_blocks_known_broken_253_for_lm() -> None:
    cho.validate_qnn_sdk_version("2.48.0 (via onnxruntime-qnn 2.4.0)", has_lm_jobs=True)
    with pytest.raises(RuntimeError, match="known-broken QNN SDK"):
        cho.validate_qnn_sdk_version("2.53.0 (via onnxruntime-qnn 2.9.0)", has_lm_jobs=True)
    # Explicit override is allowed for upstream regression testing.
    cho.validate_qnn_sdk_version(
        "2.53.0 (via onnxruntime-qnn 2.9.0)",
        has_lm_jobs=True,
        allow_untested_qnn=True,
    )
    # Non-LM standalone graphs are not blocked by the m=16 LM regression guard.
    cho.validate_qnn_sdk_version("2.53.0 (via onnxruntime-qnn 2.9.0)", has_lm_jobs=False)


def test_plan_compile_jobs_weight_sharing_and_v69_guard(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "voxcpm2.base_lm.p0.onnx").write_bytes(b"m1")
    (in_dir / "voxcpm2.base_lm.p0.pf16.onnx").write_bytes(b"m16")
    (in_dir / "voxcpm2.res_lm.onnx").write_bytes(b"res-m1-only")
    (in_dir / "voxcpm2.locdit.b1.onnx").write_bytes(b"locdit")

    jobs = cho.plan_compile_jobs(
        in_dir,
        out_dir,
        cho.HEXAGON_TARGETS["v79"],
        ["voxcpm2.base_lm.p0", "voxcpm2.res_lm", "voxcpm2.locdit.b1"],
    )
    assert [j.kind for j in jobs] == ["lm_weight_shared", "standalone", "standalone"]
    assert len(jobs[0].outputs) == 2
    assert jobs[0].outputs[1].name == "voxcpm2.base_lm.p0.pf16.ctx.onnx"

    # v69 does not support native W4A16 LM shards.
    with pytest.raises(ValueError, match="requires native W4A16"):
        cho.plan_compile_jobs(in_dir, out_dir, cho.HEXAGON_TARGETS["v69"], ["voxcpm2.base_lm.p0"])


def test_build_manifest_records_ctx_and_bin_digests(tmp_path: Path) -> None:
    (tmp_path / "voxcpm2.res_lm.ctx.onnx").write_bytes(b"shell-m1")
    (tmp_path / "voxcpm2.res_lm.pf16.ctx.onnx").write_bytes(b"shell-m16")
    (tmp_path / "voxcpm2.res_lm.ctx_qnn.bin").write_bytes(b"shared-weights")
    (tmp_path / "unrelated.txt").write_text("ignore", encoding="utf-8")

    manifest = cho.build_manifest(
        out_dir=tmp_path,
        target=cho.HEXAGON_TARGETS["v79"],
        ort_version="1.32.0",
        qnn_pkg_version="2.48.0",
        ir_version=10,
    )
    names = [a["name"] for a in manifest["artifacts"]]
    assert names == [
        "voxcpm2.res_lm.ctx.onnx",
        "voxcpm2.res_lm.ctx_qnn.bin",
        "voxcpm2.res_lm.pf16.ctx.onnx",
    ]
    assert manifest["onnx_ir_version"] == 10
    assert json.loads(json.dumps(manifest))["target_arch"] == "v79"


def test_cli_dry_run_exits_zero(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    rc = cho.main(
        [
            "--arch",
            "v75",
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--subgraphs",
            "voxcpm2.locdit.b1",
            "voxcpm2.locenc.b1",
            "--dry-run",
        ]
    )
    assert rc == 0
