"""Unit tests for `scripts/build-apk.py` (config-driven APK builder)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import zipfile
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


def test_mode_cli_parsing_defaults_and_plan_resolution():
    # Default mode is all-in-one (100% backward compatible)
    args_default = MOD.parse_args(["--profile", "voxcpm2-npu-v79", "--no-local-config", "--version", "v1.0.0-beta.8"])
    plan_default = MOD.resolve_plan(args_default)
    assert plan_default.mode == "all-in-one"
    assert plan_default.package_name == "io.bellbird.tts"
    assert plan_default.artifact_name == "Bellbird-v1.0.0-beta.8-VoxCPM2-FullNPU-v79-arm64.apk"

    # --mode core
    args_core = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "core",
            "--no-local-config",
            "--version",
            "v1.0.0-beta.8",
            "--build-number",
            "12",
            "--bundle-prosody",
        ]
    )
    plan_core = MOD.resolve_plan(args_core)
    assert plan_core.mode == "core"
    assert plan_core.package_name == "io.bellbird.tts"
    assert plan_core.artifact_name == "Bellbird-Core-voxcpm2-npu-v79-v1.0.0-beta.8.apk"
    assert plan_core.bundle_prosody is False
    plan_core_dict = MOD.plan_to_dict(plan_core)
    assert plan_core_dict["mode"] == "core"
    assert plan_core_dict["model_qtts"] is None
    assert plan_core_dict["subgraphs"] == []
    assert plan_core_dict["runtime_libs_dir"] is not None

    # --mode model-pack
    args_pack = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "model-pack",
            "--no-local-config",
            "--version",
            "v1.0.0-beta.8",
            "--build-number",
            "12",
        ]
    )
    plan_pack = MOD.resolve_plan(args_pack)
    assert plan_pack.mode == "model-pack"
    assert plan_pack.package_name == "io.bellbird.pack.voxcpm2_npu_v79"
    assert plan_pack.artifact_name == "Bellbird-ModelPack-voxcpm2-npu-v79-v1.0.0-beta.8.apk"
    plan_pack_dict = MOD.plan_to_dict(plan_pack)
    assert plan_pack_dict["mode"] == "model-pack"
    assert plan_pack_dict["package_name"] == "io.bellbird.pack.voxcpm2_npu_v79"
    assert plan_pack_dict["runtime_libs_dir"] is None


def test_sanitize_model_pack_package_name():
    assert MOD.sanitize_model_pack_package_name("voxcpm2-npu-v79") == "io.bellbird.pack.voxcpm2_npu_v79"
    assert MOD.sanitize_model_pack_package_name("VoxCPM2.Hybrid/v69") == "io.bellbird.pack.voxcpm2_hybrid_v69"
    assert MOD.sanitize_model_pack_package_name("79-test") == "io.bellbird.pack.p_79_test"
    assert MOD.sanitize_model_pack_package_name("___---___") == "io.bellbird.pack.default"
    long_pkg = MOD.sanitize_model_pack_package_name("x" * 200)
    assert len(long_pkg) <= 128
    assert long_pkg.startswith("io.bellbird.pack.")


def test_build_real_miniature_model_pack_apk_end_to_end(tmp_path: Path):
    sdk = Path(os.environ.get("ANDROID_HOME") or "/mnt/data2/kenji/qwen-tts-toolchains/android-sdk")
    java_home = Path(os.environ.get("JAVA_HOME") or "/mnt/data2/kenji/qwen-tts-toolchains/jdk-17")
    bt = MOD._find_build_tools(sdk)
    android_jar = MOD._find_android_jar(sdk)
    keytool = java_home / "bin" / "keytool"
    if not (bt and android_jar and keytool.is_file()):
        pytest.skip("Host Android SDK build-tools / android.jar / JDK keytool unavailable")

    # 1. Create a temporary release keystore & key.properties in tmp_path
    ks_path = tmp_path / "test-release.jks"
    subprocess.run(
        [
            str(keytool),
            "-genkeypair",
            "-v",
            "-keystore",
            str(ks_path),
            "-storetype",
            "PKCS12",
            "-keyalg",
            "RSA",
            "-keysize",
            "2048",
            "-validity",
            "365",
            "-alias",
            "bellbird_test",
            "-storepass",
            "testpass123",
            "-keypass",
            "testpass123",
            "-dname",
            "CN=Bellbird Test Pack, O=Bellbird, C=US",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    key_props = tmp_path / "key.properties"
    key_props.write_text(
        f"storeFile={ks_path}\nstorePassword=testpass123\nkeyAlias=bellbird_test\nkeyPassword=testpass123\n",
        encoding="utf-8",
    )

    # 2. Prepare miniature .qtts + accel bundle + manifest + .bbvoice anchor
    fp = "0123456789abcdef0123456789abcdef"
    qtts_path = tmp_path / "voxcpm2_mini.qtts"
    _make_fake_qtts(qtts_path, fp, encoder_stripped=False, arch="voxcpm2")

    accel_dir = tmp_path / "accel_bundle"
    accel_dir.mkdir()
    ctx_bytes = b"MINIATURE_QNN_CTX_ONNX_PAYLOAD"
    ctx_file = accel_dir / "voxcpm2.locdit.b1.ctx.onnx"
    ctx_file.write_bytes(ctx_bytes)
    ctx_sha = hashlib.sha256(ctx_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "qnn",
        "target_tag": "qnn:v79",
        "model_fp": fp,
        "subgraphs": {
            "voxcpm2.locdit.b1": {
                "onnx_ir_version": 10,
                "qnn_sdk_version": "2.48.0",
                "files": {"voxcpm2.locdit.b1.ctx.onnx": ctx_sha},
            }
        },
    }
    (accel_dir / "accel_bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voxcpm_default.bbvoice").write_bytes(b"BBVC0001_DUMMY_ANCHOR")

    # 3. Build real signed Companion ModelPack APK
    out_apk = tmp_path / "out" / "Bellbird-ModelPack-voxcpm2-npu-v79-v1.0.0-test.apk"
    pkg_name = MOD.sanitize_model_pack_package_name("voxcpm2-npu-v79")
    result = MOD.build_model_pack_apk(
        package_name=pkg_name,
        version_code=9,
        version_name="1.0.0-test-pack",
        app_label="Bellbird Model Pack (voxcpm2-npu-v79)",
        out_apk=out_apk,
        android_sdk=sdk,
        java_home=java_home,
        key_properties_path=key_props,
        allow_debug_sign=False,
        model_qtts=qtts_path,
        model_asset_name="voxcpm2.qtts",
        accel_backend="qnn",
        accel_bundle_dir=accel_dir,
        voices_dir=voices_dir,
    )
    assert out_apk.is_file()
    assert result["permissions"] == []
    assert len(result["signer_cert_sha256"]) == 64
    assert len(result["apk_sha256"]) == 64

    # 4. Verify ZIP_STORED (uncompressed) for .qtts & presence of accel + voices assets
    with zipfile.ZipFile(out_apk, "r") as zf:
        qtts_info = zf.getinfo("assets/voxcpm2.qtts")
        assert qtts_info.compress_type == zipfile.ZIP_STORED
        assert "assets/accel/qnn/accel_bundle_manifest.json" in zf.namelist()
        assert "assets/accel/qnn/voxcpm2.locdit.b1.ctx.onnx" in zf.namelist()
        assert "assets/voices/voxcpm_default.bbvoice" in zf.namelist()
        assert not any(name.endswith(".dex") for name in zf.namelist())

    # 5. Explicitly verify zipalign, apksigner, aapt2 permissions, and aapt2 xmltree
    aapt2 = bt / "aapt2"
    zipalign = bt / "zipalign"
    apksigner = bt / "apksigner"
    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    env["PATH"] = f"{java_home / 'bin'}:{env.get('PATH', '')}"

    subprocess.run([str(zipalign), "-c", "-P", "16", "4", str(out_apk)], env=env, check=True)
    sig_out = subprocess.run(
        [str(apksigner), "verify", "--print-certs", str(out_apk)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert result["signer_cert_sha256"] in sig_out.lower()

    perms_out = subprocess.run(
        [str(aapt2), "dump", "permissions", str(out_apk)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"package: {pkg_name}" in perms_out
    assert re.findall(r"uses-permission:", perms_out) == []

    xmltree_out = subprocess.run(
        [str(aapt2), "dump", "xmltree", str(out_apk), "--file", "AndroidManifest.xml"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "io.bellbird.tts.action.MODEL_PACK" in xmltree_out
    assert "ModelPackMarker" in xmltree_out
    # Confirm enabled=false on service and hasCode=false on application
    assert re.search(r"A:\s+http://schemas\.android\.com/apk/res/android:enabled\([^)]*\)=false", xmltree_out) or re.search(
        r"A:\s+android:enabled\([^)]*\)=\(type 0x12\)0x0", xmltree_out
    )
    assert re.search(r"A:\s+http://schemas\.android\.com/apk/res/android:hasCode\([^)]*\)=false", xmltree_out) or re.search(
        r"A:\s+android:hasCode\([^)]*\)=\(type 0x12\)0x0", xmltree_out
    )


def test_doctor_mode_specific_requirements(tmp_path: Path):
    # --mode core does NOT require model_qtts or accel_graphs
    args_core = MOD.parse_args(
        [
            "--profile",
            "voxcpm2-npu-v79",
            "--mode",
            "core",
            "--no-local-config",
            "--model",
            str(tmp_path / "does_not_exist.qtts"),
        ]
    )
    plan_core = MOD.resolve_plan(args_core)
    _, checks_core, _ = MOD.run_doctor(plan_core)
    by_id_core = {c.id: c for c in checks_core}
    assert by_id_core["model_qtts"].status == "ok"
    assert by_id_core["accel_graphs"].status == "ok"

    # --mode model-pack does NOT require android_ndk, flutter, or accel_runtime_libs,
    # and explicitly rejects shell profile with no .qtts
    args_pack_shell = MOD.parse_args(
        [
            "--profile",
            "shell",
            "--mode",
            "model-pack",
            "--no-local-config",
        ]
    )
    plan_pack_shell = MOD.resolve_plan(args_pack_shell)
    ok_pack, checks_pack, _ = MOD.run_doctor(plan_pack_shell)
    by_id_pack = {c.id: c for c in checks_pack}
    assert ok_pack is False
    assert by_id_pack["android_ndk"].status == "ok"
    assert by_id_pack["flutter"].status == "ok"
    assert by_id_pack["model_qtts"].status == "fail"
