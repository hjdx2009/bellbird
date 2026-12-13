#!/usr/bin/env python3
"""Generate or verify `crates/voice-hal/include/voice_soc_arches.h` from `soc_registry.toml`.

Usage:
    python3 scripts/gen_soc_arches_header.py --write
    python3 scripts/gen_soc_arches_header.py --check
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "crates" / "voice-hal" / "soc_registry.toml"
HEADER_PATH = REPO_ROOT / "crates" / "voice-hal" / "include" / "voice_soc_arches.h"


def render_header(registry_path: Path) -> str:
    data = tomllib.loads(registry_path.read_text(encoding="utf-8"))
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(f"Unsupported soc_registry.toml schema_version: {schema_version!r}")

    arches = data.get("hexagon_arch")
    socs = data.get("soc")
    if not isinstance(arches, list) or not arches:
        raise ValueError("soc_registry.toml must define a non-empty [[hexagon_arch]] list")
    if not isinstance(socs, list) or not socs:
        raise ValueError("soc_registry.toml must define a non-empty [[soc]] list")

    seen: set[int] = set()
    entries: list[tuple[int, str, int, int]] = []
    for item in arches:
        arch = item["arch"]
        target_tag = item["target_tag"]
        raw_w4 = item["native_w4a16"]
        pref_bits = item["preferred_weight_bits"]
        default_model = item["default_qnn_soc_model"]
        if type(arch) is not int or not (68 <= arch <= 99):
            raise ValueError(f"Invalid Hexagon arch: {arch!r}")
        if type(raw_w4) is not bool:
            raise ValueError(f"native_w4a16 must be bool for v{arch}: {raw_w4!r}")
        if type(pref_bits) is not int or pref_bits != (4 if raw_w4 else 8):
            raise ValueError(f"Inconsistent preferred_weight_bits={pref_bits!r} for v{arch}")
        if type(default_model) is not int or default_model <= 0:
            raise ValueError(f"Invalid default_qnn_soc_model={default_model!r} for v{arch}")
        if arch in seen:
            raise ValueError(f"Duplicate Hexagon arch: {arch}")
        if type(target_tag) is not str or target_tag != f"qnn:v{arch}":
            raise ValueError(f"Mismatched target_tag {target_tag!r} for arch {arch}")
        if not any(
            s.get("vendor") == "qualcomm"
            and type(s.get("hexagon_arch")) is int
            and s.get("hexagon_arch") == arch
            and type(s.get("qnn_soc_model")) is int
            and s.get("qnn_soc_model") == default_model
            for s in socs
        ):
            raise ValueError(
                f"default_qnn_soc_model={default_model} for v{arch} matches no [[soc]] entry"
            )
        native_w4a16 = 1 if raw_w4 else 0
        seen.add(arch)
        entries.append((arch, target_tag, native_w4a16, pref_bits))

    entries.sort(key=lambda e: e[0])
    cases = "\n".join(f"        case {arch}u:" for arch, _, _, _ in entries)
    w4_cases = "\n".join(
        f"        case {arch}u:" for arch, _, native_w4a16, _ in entries if native_w4a16
    )

    return f"""/* AUTO-GENERATED from crates/voice-hal/soc_registry.toml. DO NOT EDIT BY HAND.
 * Regenerate with: python3 scripts/gen_soc_arches_header.py --write
 * Verify sync with: python3 scripts/gen_soc_arches_header.py --check
 */
#ifndef VOICE_SOC_ARCHES_H
#define VOICE_SOC_ARCHES_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define VOICE_SOC_REGISTRY_SCHEMA_VERSION 1u
#define VOICE_QNN_KNOWN_ARCH_COUNT {len(entries)}u

static inline bool voice_qnn_is_known_hexagon_arch(uint16_t arch) {{
    switch (arch) {{
{cases}
            return true;
        default:
            return false;
    }}
}}

static inline bool voice_qnn_arch_supports_native_w4a16(uint16_t arch) {{
    switch (arch) {{
{w4_cases}
            return true;
        default:
            return false;
    }}
}}

#ifdef __cplusplus
}}
#endif

#endif /* VOICE_SOC_ARCHES_H */
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate/check voice_soc_arches.h from soc_registry.toml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write generated header to disk")
    group.add_argument("--check", action="store_true", help="Verify header matches soc_registry.toml")
    args = parser.parse_args(argv)

    rendered = render_header(REGISTRY_PATH)
    if args.write:
        HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
        HEADER_PATH.write_text(rendered, encoding="utf-8")
        print(f"[ok] wrote {HEADER_PATH.relative_to(REPO_ROOT)}")
        return 0

    if not HEADER_PATH.is_file():
        print(f"[fail] missing {HEADER_PATH.relative_to(REPO_ROOT)}; run --write", file=sys.stderr)
        return 1

    actual = HEADER_PATH.read_text(encoding="utf-8")
    if actual != rendered:
        print(
            f"[fail] {HEADER_PATH.relative_to(REPO_ROOT)} is out of sync with "
            f"{REGISTRY_PATH.relative_to(REPO_ROOT)}; run: python3 scripts/gen_soc_arches_header.py --write",
            file=sys.stderr,
        )
        return 1

    print(f"[ok] {HEADER_PATH.relative_to(REPO_ROOT)} is in sync with soc_registry.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
