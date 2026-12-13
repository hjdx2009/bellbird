"""45K vocabulary pruning for Qwen3-TTS (`151,936 -> 45,000` tokens).

Prioritizes:
1. All special / control / TTS modality tokens (`<|...|>` and added_tokens)
2. Basic ASCII, digits, punctuation, and byte-fallback tokens
3. CJK Unified Ideographs + CJK punctuation (core Chinese audiobook coverage)
4. Common English / Japanese / Korean BPE tokens ordered by original BPE merge priority
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class PrunedVocab:
    orig_vocab_size: int
    pruned_to_orig_ids: np.ndarray  # shape [vocab_count], dtype uint32
    pruned_tokenizer_json: bytes


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x3000 <= cp <= 0x303F  # CJK Symbols and Punctuation
        or 0xFF00 <= cp <= 0xFFEF  # Fullwidth forms (，。！？：；)
        or 0x2000 <= cp <= 0x206F  # General Punctuation (“” ‘’ …… ——)
    )


def _is_cjk_or_kana_hangul(ch: str) -> bool:
    cp = ord(ch)
    return (
        _is_cjk_char(ch)
        or 0x3040 <= cp <= 0x30FF  # Hiragana & Katakana
        or 0xAC00 <= cp <= 0xD7AF  # Hangul
    )


def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE: dict[str, int] = _build_gpt2_unicode_to_byte()


def _decode_gpt2_token(token_str: str) -> str:
    """Decode GPT-2 byte-level BPE unicode string (e.g. 'ä½łå¥½' -> '你好', 'Ġworld' -> ' world')."""
    if not token_str:
        return ""
    if all(ch in _GPT2_UNICODE_TO_BYTE for ch in token_str):
        raw = bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in token_str)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return ""
    return token_str


def _token_priority(token_str: str, token_id: int, special_ids: set[int]) -> tuple[int, int]:
    """Lower tuple sorts first (higher retention priority)."""
    if token_id in special_ids or (token_str.startswith("<|") and token_str.endswith("|>")):
        return (0, token_id)
    if token_id < 256:
        # Preserve byte-level BPE base alphabet so any UTF-8 character remains representable!
        return (1, token_id)
    decoded = _decode_gpt2_token(token_str)
    if decoded and any(_is_cjk_char(c) for c in decoded):
        return (2, token_id)
    if decoded and all(ord(c) < 128 for c in decoded):
        return (3, token_id)
    if decoded and any(_is_cjk_or_kana_hangul(c) for c in decoded):
        return (4, token_id)
    return (5, token_id)


def load_hf_tokenizer_data(model_dir: Path, hf_config: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Load tokenizer vocabulary from either `tokenizer.json` or Qwen `vocab.json` + `tokenizer_config.json`."""
    tok_path = model_dir / "tokenizer.json"
    if tok_path.exists():
        data = json.loads(tok_path.read_text(encoding="utf-8"))
    else:
        vocab_path = model_dir / "vocab.json"
        if not vocab_path.exists():
            return None
        vocab_map = json.loads(vocab_path.read_text(encoding="utf-8"))
        added_tokens: list[dict[str, Any]] = []
        tok_cfg_path = model_dir / "tokenizer_config.json"
        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            for tid_str, meta in tok_cfg.get("added_tokens_decoder", {}).items():
                added_tokens.append(
                    {
                        "id": int(tid_str),
                        "content": str(meta.get("content", "")),
                        "special": bool(meta.get("special", True)),
                    }
                )
        data = {
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {"type": "BPE", "vocab": vocab_map},
        }

    # Ensure critical Qwen3-TTS control token IDs from `config.json` are always marked special!
    if hf_config:
        vocab_inv = {int(v): k for k, v in data.get("model", {}).get("vocab", {}).items()}
        existing_ids = {int(x["id"]) for x in data.get("added_tokens", [])}
        for key in (
            "assistant_token_id",
            "im_start_token_id",
            "im_end_token_id",
            "tts_bos_token_id",
            "tts_eos_token_id",
            "tts_pad_token_id",
        ):
            tid = hf_config.get(key)
            if isinstance(tid, int) and tid not in existing_ids:
                content = vocab_inv.get(tid, f"<{key}>")
                data.setdefault("added_tokens", []).append(
                    {"id": tid, "content": content, "special": True}
                )
                existing_ids.add(tid)
    return data


def prune_vocabulary(
    tokenizer_data: dict[str, Any] | None,
    orig_vocab_size: int,
    target_vocab_size: int = 45_000,
) -> PrunedVocab:
    """Select `min(orig_vocab_size, target_vocab_size)` tokens and build remap table."""
    keep_count = min(orig_vocab_size, target_vocab_size)
    if tokenizer_data is None:
        # Synthetic / tokenizer-less mode: retain lowest `keep_count` IDs (base + BPE merges)
        kept_ids = np.arange(keep_count, dtype=np.uint32)
        tok_json = json.dumps(
            {
                "pruned": True,
                "orig_vocab_size": orig_vocab_size,
                "vocab_size": keep_count,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return PrunedVocab(
            orig_vocab_size=orig_vocab_size,
            pruned_to_orig_ids=kept_ids,
            pruned_tokenizer_json=tok_json,
        )

    vocab_map: dict[str, int] = tokenizer_data.get("model", {}).get("vocab", {})
    special_ids: set[int] = set()
    id_to_token: dict[int, str] = {idx: tok for tok, idx in vocab_map.items()}
    for item in tokenizer_data.get("added_tokens", []):
        tid = int(item["id"])
        special_ids.add(tid)
        id_to_token[tid] = str(item.get("content", ""))

    ranked = sorted(
        range(orig_vocab_size),
        key=lambda tid: _token_priority(id_to_token.get(tid, ""), tid, special_ids),
    )
    selected = sorted(ranked[:keep_count])
    kept_ids = np.array(selected, dtype=np.uint32)
    orig_to_pruned = {int(orig_id): new_id for new_id, orig_id in enumerate(selected)}

    pruned_vocab_dict = {
        id_to_token.get(int(orig_id), f"<tok_{orig_id}>"): new_id
        for new_id, orig_id in enumerate(selected)
    }
    pruned_added = []
    for item in tokenizer_data.get("added_tokens", []):
        oid = int(item["id"])
        if oid in orig_to_pruned:
            copied = dict(item)
            copied["id"] = orig_to_pruned[oid]
            pruned_added.append(copied)

    pruned_tok = {
        "version": tokenizer_data.get("version", "1.0"),
        "pruned_from_vocab_size": orig_vocab_size,
        "vocab_size": len(selected),
        "added_tokens": pruned_added,
        "model": {
            "type": tokenizer_data.get("model", {}).get("type", "BPE"),
            "vocab": pruned_vocab_dict,
        },
    }
    return PrunedVocab(
        orig_vocab_size=orig_vocab_size,
        pruned_to_orig_ids=kept_ids,
        pruned_tokenizer_json=json.dumps(pruned_tok, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
    )


def slice_text_embedding(weight_vocab_x_dim: np.ndarray, pruned_to_orig_ids: np.ndarray) -> np.ndarray:
    """Slice `[orig_vocab, hidden]` text embedding matrix down to `[pruned_vocab, hidden]`."""
    return np.ascontiguousarray(weight_vocab_x_dim[pruned_to_orig_ids], dtype=np.float32)
