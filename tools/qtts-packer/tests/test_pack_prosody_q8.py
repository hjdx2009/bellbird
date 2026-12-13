"""Unit tests for BPE merge-closure vocabulary pruning in `pack_prosody_q8.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PACKER_DIR = Path(__file__).resolve().parent.parent
if str(PACKER_DIR) not in sys.path:
    sys.path.insert(0, str(PACKER_DIR))

from pack_prosody_q8 import prune_prosody_bpe_vocab  # noqa: E402
from qtts_packer.vocab_prune import _GPT2_UNICODE_TO_BYTE  # noqa: E402


def _make_synthetic_bpe_tokenizer() -> tuple[bytes, dict[str, int]]:
    vocab: dict[str, int] = {}
    for idx, ch in enumerate(_GPT2_UNICODE_TO_BYTE.keys()):
        vocab[ch] = idx
    # Add a 3-byte CJK character "你" (UTF-8: E4 BD A0) formed by two merges:
    #   b0 = E4, b1 = BD, b2 = A0 -> merge(b0, b1) = b01 -> merge(b01, b2) = ni
    byte_to_ch = {b: ch for ch, b in _GPT2_UNICODE_TO_BYTE.items()}
    b0, b1, b2 = byte_to_ch[0xE4], byte_to_ch[0xBD], byte_to_ch[0xA0]
    b01 = b0 + b1
    ni = b01 + b2
    # Add an unrelated low-priority Cyrillic token that should be dropped
    cyr0, cyr1 = byte_to_ch[0xD0], byte_to_ch[0x90]
    cyr = cyr0 + cyr1

    vocab[b01] = 256
    vocab[ni] = 257
    vocab[cyr] = 258
    vocab["hi"] = 259
    vocab["<|im_start|>"] = 260
    merges = [
        f"{b0} {b1}",
        f"{b01} {b2}",
        f"{cyr0} {cyr1}",
        "h i",
    ]
    tok_json = {
        "version": "1.0",
        "added_tokens": [{"id": 260, "content": "<|im_start|>", "special": True}],
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    return json.dumps(tok_json, ensure_ascii=False).encode("utf-8"), vocab


def test_prune_prosody_bpe_preserves_merge_ancestors_and_monotonic_remap():
    raw_bytes, orig_vocab = _make_synthetic_bpe_tokenizer()
    # Target 259 keeps 256 base bytes + <|im_start|> + b01 (ancestor) + ni ("你")
    # and drops low-priority cyrillic / extra tokens while keeping BPE closure intact.
    pruned, orig_to_pruned = prune_prosody_bpe_vocab(
        raw_bytes,
        orig_vocab_size=261,
        target_vocab_size=259,
        required_orig_ids={260},
    )
    ids = pruned.pruned_to_orig_ids.tolist()
    assert len(ids) == 259
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert 260 in orig_to_pruned
    # "你" (257) AND its partial-UTF8 ancestor b01 (256) MUST both be retained!
    assert 257 in orig_to_pruned
    assert 256 in orig_to_pruned

    tok_out = json.loads(pruned.pruned_tokenizer_json.decode("utf-8"))
    out_vocab = tok_out["model"]["vocab"]
    assert len(out_vocab) == 259
    for m in tok_out["model"]["merges"]:
        a, b = m.split(" ", 1)
        assert a in out_vocab and b in out_vocab and (a + b) in out_vocab
    # All 256 GPT-2 byte tokens retained
    for ch in _GPT2_UNICODE_TO_BYTE:
        assert ch in out_vocab
    # Special token ID remapped cleanly
    assert tok_out["added_tokens"][0]["id"] == orig_to_pruned[260]


def test_prune_prosody_bpe_rejects_impossible_target():
    raw_bytes, _ = _make_synthetic_bpe_tokenizer()
    with pytest.raises(ValueError, match="Mandatory pinned tokens"):
        prune_prosody_bpe_vocab(
            raw_bytes,
            orig_vocab_size=261,
            target_vocab_size=100,
            required_orig_ids={260},
        )
