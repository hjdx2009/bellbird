"""Unit tests for `scripts/build-apk.py` (config-driven APK builder)."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "build-apk.py"


def _load_build_apk():
    spec = importlib.util.spec_from_file_location("bellbird_build_apk", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_build_apk()


def _make_fake_qtts(path: Path, fp_hex: str, *, encoder_stripped: bool = False, arch: str = "voxcpm2") -> None:
    meta = json.dumps({"model_arch": arch, "model_id": "test/model"}).encode("utf-8")
    flags = MOD.QTTS_FLAG_ENCODER_STRIPPED if encoder_stripped else 0
    hdr = bytearray(128)
    hdr[0:8] = MOD.QTTS_MAGIC
    struct.pack_into("<II", hdr, 8, 1, flags)
    hdr[16:32] = bytes.fromhex(fp_hex)
    struct.pack_into("<QQ", hdr, 32, 128, len(meta))
    path.write_bytes(bytes(hdr) + meta)


def test_list_profiles_includes_npu_buckets_and_shell():
    profs = MOD.list_profiles()
    ids = {p["id"] for p in profs}
    assert {"voxcpm2-npu-v79", "voxcpm2-npu-v75", "voxcpm2-npu-v81", "voxcpm2-npu-v69", "shell"} <= ids
    for p in profs:
        assert "error" not in p


def test_inspect_qtts_header_reads_fp_and_encoder_flag(tmp_path: Path):
    fp = "0123456789abcdef0123456789abcdef"
    p_enc = tmp_path / "with_enc.qtts"
    p_no_enc = tmp_path / "stripped.qtts"
    _make_fake_qtts(p_enc, fp, encoder_stripped=False)
    _make_fake_qtts(p_no_enc, fp, encoder_stripped=True)

    info_enc = MOD.inspect_qtts_header(p_enc)
    assert info_enc.model_fp == fp
    assert info_enc.has_encoder is True
    assert info_enc.model_arch == "voxcpm2"

    info_no = MOD.inspect_qtts_header(p_no_enc)
    assert info_no.model_fp == fp
    assert info_no.has_encoder is False


def test_local_config_precedence_and_cli_override(tmp_path: Path):
    local_toml = tmp_path / "local.toml"
    local_toml.write_text(
        """
[toolchains]
android_sdk = "/opt/fake-sdk"
android_ndk = "/opt/fake-ndk"
cargo_build_jobs = 4

[paths]
qtts = "/data/global.qtts"
prosody_qtts = "/data/prosody.qtts"

[paths.by_profile.voxcpm2-npu-v79]
qtts = "/data/v79.qtts"
graph_dirs = ["/data/lm", "/data/loc"]
runtime_libs_dir = "/data/qnn-v79"

[device]
adb_serial = "DEV-123"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    args = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--local-config",
            str(local_toml),
            "--version",
            "v1.2.3",
            "--build-number",
            "42",
        ]
    )
    plan = MOD.resolve_plan(args)
    assert plan.profile_id == "voxcpm2-npu-v79"
    assert plan.build_name == "1.2.3-voxcpm2-fullnpu-v79"
    assert plan.build_number == 42
    assert plan.model_qtts == Path("/data/v79.qtts")
    assert plan.graph_dirs == [Path("/data/lm"), Path("/data/loc")]
    assert plan.runtime_libs_dir == Path("/data/qnn-v79")
    assert plan.prosody_qtts == Path("/data/prosody.qtts")
    assert plan.adb_serial == "DEV-123"
    assert plan.cargo_build_jobs == 4

    # CLI flags must override local.toml
    args_cli = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--local-config",
            str(local_toml),
            "--model",
            "/override/model.qtts",
            "--graph-dir",
            "/override/g1",
            "--device",
            "CLI-999",
        ]
    )
    plan_cli = MOD.resolve_plan(args_cli)
    assert plan_cli.model_qtts == Path("/override/model.qtts")
    assert plan_cli.graph_dirs == [Path("/override/g1")]
    assert plan_cli.adb_serial == "CLI-999"


def test_resolve_adb_serial_refuses_ambiguous_multi_device():
    devices = [
        {"serial": "dev-a", "model": "Mi15"},
        {"serial": "dev-b", "model": "K60"},
    ]
    serial, err = MOD.resolve_adb_serial("", devices)
    assert serial is None
    assert err is not None and "Refusing to guess" in err

    serial_ok, err_ok = MOD.resolve_adb_serial("dev-a", devices)
    assert serial_ok == "dev-a"
    assert err_ok is None

    serial_one, err_one = MOD.resolve_adb_serial("", [devices[0]])
    assert serial_one == "dev-a"
    assert err_one is None


def test_find_subgraph_artifacts_across_multiple_dirs(tmp_path: Path):
    d1 = tmp_path / "lm"
    d2 = tmp_path / "loc"
    d1.mkdir()
    d2.mkdir()
    (d1 / "voxcpm2.base_lm.p0.ctx.onnx").write_bytes(b"a")
    (d1 / "voxcpm2.base_lm.p0.pf16.ctx.onnx").write_bytes(b"b")
    (d1 / "voxcpm2.base_lm.p0.ctx_qnn.bin").write_bytes(b"c")
    (d2 / "voxcpm2.locdit.b1.ctx.onnx").write_bytes(b"d")

    found, missing = MOD.find_subgraph_artifacts(
        [d1, d2], ["voxcpm2.base_lm.p0", "voxcpm2.locdit.b1", "voxcpm2.locenc.b1"]
    )
    assert missing == ["voxcpm2.locenc.b1"]
    assert len(found["voxcpm2.base_lm.p0"]) == 3
    assert len(found["voxcpm2.locdit.b1"]) == 1


def test_doctor_rejects_stripped_encoder_when_profile_requires_cloning(tmp_path: Path):
    qtts = tmp_path / "no_enc.qtts"
    _make_fake_qtts(qtts, "a" * 32, encoder_stripped=True)
    args = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--no-local-config",
            "--model",
            str(qtts),
        ]
    )
    plan = MOD.resolve_plan(args)
    ok, checks, _ = MOD.run_doctor(plan)
    assert ok is False
    model_chk = next(c for c in checks if c.id == "model_qtts")
    assert model_chk.status == "fail"
    assert "--keep-encoder" in (model_chk.fix or "")


def test_cli_list_profiles_json(capsys: pytest.CaptureFixture[str]):
    rc = MOD.main(["--list-profiles", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["profiles"]) >= 5


def test_default_profile_is_full_npu_slim_and_supports_bundle_prosody():
    args = MOD.parse_args(["--no-local-config"])
    plan = MOD.resolve_plan(args)
    assert plan.profile_id == "voxcpm2-npu-v79"
    assert plan.slim_npu is True
    assert plan.quantize_embed_q8 is True
    assert plan.bundle_prosody is False
    assert "Director" not in plan.artifact_name

    args_override = MOD.parse_args(
        ["--no-local-config", "--no-slim-npu", "--no-quantize-embed-q8", "--bundle-prosody"]
    )
    plan2 = MOD.resolve_plan(args_override)
    assert plan2.slim_npu is False
    assert plan2.quantize_embed_q8 is False
    assert plan2.bundle_prosody is True
    assert "Director" in plan2.artifact_name
    assert "director" in plan2.build_name
