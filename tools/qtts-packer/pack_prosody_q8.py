#!/usr/bin/env python3
"""Pack a HuggingFace Qwen3 model (e.g. Qwen/Qwen3-0.6B) into a self-contained, zero-repack
Bellbird `prosody_lm` Q8_0_G32 `.qtts` container.

Features:
- Retains full unpruned `tokenizer.json` in Section 2 with identity remap (0 OOV, exact HF BPE).
- Writes strongly-typed `model_config.prosody_lm` (`schema_version = 1`) including chat template
  token IDs, label control/pause/gain/threshold table, and Layer 0 whisper rules.
- Extracts exact `[K, H]` F32 `sys1.label_head.weight` and strips unused full `lm_head.weight`
  (saving ~157.6 MiB on disk).
- Quantizes embeddings and all 28 transformer linear layers in `Q8_0_G32` (direct mmap via
  `voice_hal::ops::matmul_q8_g32_prequant`, zero `.repack` disk cache).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from qtts_packer.format import (
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.quant import quantize_q8_0_g32
from qtts_packer.vocab_prune import PrunedVocab, _GPT2_UNICODE_TO_BYTE, _token_priority

DEFAULT_SYSTEM_PROMPT = """你是中文有声书情感分类器。只输出一个两字情绪词：平静、温柔、紧张、愤怒、悲伤、开心。
规则：
1. 客观环境描写与中性动作旁白一律输出：平静
2. 善意关心、柔和安抚输出：温柔
3. 危机、威胁、悬疑、试探、压迫感输出：紧张
4. 怒斥、质问、爆发、强烈指责输出：愤怒
5. 愧疚、委屈、悲痛、哽咽、诀别输出：悲伤
6. 大笑、喜悦、欣慰、轻松打趣输出：开心

示例：
句：天色渐暗，雨丝顺着瓦檐落下来。
情绪：平静
句：“快走，他们已经包围院子了！”
情绪：紧张
句：“放肆！谁准你进来的！”
情绪：愤怒
句：“别怕，有我在，一切都会好起来的。”
情绪：温柔
句：“对不起，是我连累了大家……”
情绪：悲伤
句：“哈哈，你小子总算活着回来了！”
情绪：开心
句：黑衣人拔出匕首，嘴角勾起一抹冰冷的笑意。
情绪：紧张
句：“外面起风了，快把衣服披上吧。”
情绪：温柔"""

DEFAULT_LABELS = [
    {
        "id": "Neutral",
        "word": "平静",
        "control": "",
        "pause_ms": 260,
        "gain_db": 0.0,
        "narration_min_conf": 0.0,
        "dialogue_min_conf": 0.0,
    },
    {
        "id": "Warm",
        "word": "温柔",
        "control": "声音轻柔，语调温暖",
        "pause_ms": 300,
        "gain_db": 0.5,
        "narration_min_conf": 0.78,
        "dialogue_min_conf": 0.35,
    },
    {
        "id": "Tense",
        "word": "紧张",
        "control": "语气紧张，压低声音，节奏微紧",
        "pause_ms": 220,
        "gain_db": 0.0,
        "narration_min_conf": 0.75,
        "dialogue_min_conf": 0.35,
    },
    {
        "id": "Angry",
        "word": "愤怒",
        "control": "语气激动愤怒，声调上扬",
        "pause_ms": 200,
        "gain_db": -1.5,
        "narration_min_conf": 0.80,
        "dialogue_min_conf": 0.35,
    },
    {
        "id": "Sad",
        "word": "悲伤",
        "control": "语调低沉缓慢，带着悲伤与失落",
        "pause_ms": 420,
        "gain_db": 0.5,
        "narration_min_conf": 0.75,
        "dialogue_min_conf": 0.35,
    },
    {
        "id": "Happy",
        "word": "开心",
        "control": "语气轻松愉快，略带笑意",
        "pause_ms": 240,
        "gain_db": -0.5,
        "narration_min_conf": 0.78,
        "dialogue_min_conf": 0.35,
    },
]

DEFAULT_RULES = {
    "whisper_keywords": ["嘘", "小声点", "小声", "轻声", "低声", "悄悄", "别出声", "别点灯"],
    "whisper_control": "极轻的耳语声，气声明显，小心翼翼",
    "whisper_pause_ms": 320,
    "whisper_gain_db": -1.5,
}


def _parse_merge_pair(entry) -> tuple[str, str]:
    if isinstance(entry, str):
        a, b = entry.split(" ", 1)
        return a, b
    return str(entry[0]), str(entry[1])


def prune_prosody_bpe_vocab(
    tok_json_bytes: bytes,
    orig_vocab_size: int,
    target_vocab_size: int,
    required_orig_ids: set[int],
) -> tuple[PrunedVocab, dict[int, int]]:
    """Prune a GPT-2 byte-level BPE tokenizer.json with exact BPE merge-ancestor closure.

    Guarantees:
    - All 256 GPT-2 byte-level base tokens are retained (0 OOV, lossless UTF-8 fallback).
    - All `required_orig_ids` (added/special tokens, chat template tokens, label tokens) are retained.
    - Every retained BPE token includes its full merge-tree ancestors so multi-byte CJK/English
      words still merge identically instead of splitting into raw bytes.
    - Retained `merges` preserve exact original relative rank order and satisfy `a, b, a+b in vocab`.
    - `pruned_to_orig_ids` is strictly increasing for canonical `prosody_lm` Section 2 validation.
    """
    if target_vocab_size <= 0 or target_vocab_size >= orig_vocab_size:
        raise ValueError(
            f"target_vocab_size must be in 1..{orig_vocab_size - 1}, got {target_vocab_size}"
        )

    tok_data = json.loads(tok_json_bytes.decode("utf-8"))
    model = tok_data["model"]
    orig_vocab: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
    orig_merges = list(model.get("merges", []))

    id_to_vocab_tok: dict[int, str] = {vid: tok for tok, vid in orig_vocab.items()}
    special_ids: set[int] = set(required_orig_ids)
    added_tokens = list(tok_data.get("added_tokens", []))
    for item in added_tokens:
        special_ids.add(int(item["id"]))

    # Always pin all 256 GPT-2 byte-level base characters.
    for ch in _GPT2_UNICODE_TO_BYTE:
        if ch in orig_vocab:
            special_ids.add(orig_vocab[ch])

    # Build first-merge parent map for exact BPE reachability closure.
    parent_of: dict[str, tuple[str, str]] = {}
    for m in orig_merges:
        a, b = _parse_merge_pair(m)
        merged = a + b
        if merged not in parent_of:
            parent_of[merged] = (a, b)

    def closure_ids(tok: str) -> list[int]:
        out: list[int] = []
        stack = [tok]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            vid = orig_vocab.get(cur)
            if vid is not None:
                out.append(vid)
            pair = parent_of.get(cur)
            if pair is not None:
                stack.append(pair[0])
                stack.append(pair[1])
        return out

    kept_ids_set: set[int] = set()
    for rid in sorted(special_ids):
        if rid < 0 or rid >= orig_vocab_size:
            raise ValueError(f"Required token id {rid} out of range 0..{orig_vocab_size}")
        kept_ids_set.add(rid)
        tok = id_to_vocab_tok.get(rid)
        if tok is not None:
            kept_ids_set.update(closure_ids(tok))

    if len(kept_ids_set) > target_vocab_size:
        raise ValueError(
            f"Mandatory pinned tokens + closure ({len(kept_ids_set)}) exceed target_vocab_size ({target_vocab_size})"
        )

    candidates = [vid for vid in orig_vocab.values() if vid not in kept_ids_set and vid < orig_vocab_size]
    candidates.sort(key=lambda vid: _token_priority(id_to_vocab_tok[vid], vid, special_ids))

    for vid in candidates:
        if len(kept_ids_set) >= target_vocab_size:
            break
        if vid in kept_ids_set:
            continue
        need = [x for x in closure_ids(id_to_vocab_tok[vid]) if x not in kept_ids_set]
        if len(kept_ids_set) + len(need) <= target_vocab_size:
            kept_ids_set.update(need)

    selected = sorted(kept_ids_set)
    orig_to_pruned = {orig_id: new_id for new_id, orig_id in enumerate(selected)}

    pruned_vocab = {
        tok: orig_to_pruned[vid]
        for tok, vid in orig_vocab.items()
        if vid in orig_to_pruned
    }
    pruned_merges = []
    for m in orig_merges:
        a, b = _parse_merge_pair(m)
        if a in pruned_vocab and b in pruned_vocab and (a + b) in pruned_vocab:
            pruned_merges.append(m)

    pruned_added = []
    for item in added_tokens:
        oid = int(item["id"])
        if oid in orig_to_pruned:
            copied = dict(item)
            copied["id"] = orig_to_pruned[oid]
            pruned_added.append(copied)

    tok_data["added_tokens"] = pruned_added
    tok_data["model"]["vocab"] = pruned_vocab
    tok_data["model"]["merges"] = pruned_merges
    pruned_tok_bytes = json.dumps(tok_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return (
        PrunedVocab(
            orig_vocab_size=orig_vocab_size,
            pruned_to_orig_ids=np.array(selected, dtype="<u4"),
            pruned_tokenizer_json=pruned_tok_bytes,
        ),
        orig_to_pruned,
    )


def to_f32(t) -> np.ndarray:
    return t.float().numpy()


def main() -> None:
    from safetensors import safe_open
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description="Pack Qwen3 System 1 prosody director into Q8_0_G32 .qtts")
    ap.add_argument("--model-dir", type=Path, required=True, help="HF Qwen3 model directory")
    ap.add_argument("--out", type=Path, required=True, help="Output .qtts path")
    ap.add_argument("--model-id", default="qwen3_0.6b_prosody_q8_v1")
    ap.add_argument("--display-name", default="Qwen3-0.6B 语气导演 (Q8)")
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument(
        "--prune-vocab",
        type=int,
        default=0,
        help="Optional target vocab size (e.g. 45000) with exact BPE closure; 0 keeps full unpruned vocab.",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tok_json_bytes = (args.model_dir / "tokenizer.json").read_bytes()
    hf_tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))

    orig_vocab_size = int(cfg["vocab_size"])
    orig_prefix_ids = list(
        hf_tok.encode(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n", add_special_tokens=True).ids
    )
    orig_user_prefix_ids = list(hf_tok.encode("<|im_start|>user\n", add_special_tokens=True).ids)
    orig_user_suffix_ids = list(
        hf_tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=True).ids
    )

    label_orig_ids: list[int] = []
    for item in DEFAULT_LABELS:
        enc = hf_tok.encode(item["word"], add_special_tokens=False).ids
        if len(enc) != 1:
            raise ValueError(f"Label word '{item['word']}' must be a single token, got {enc}")
        label_orig_ids.append(int(enc[0]))

    if args.prune_vocab and args.prune_vocab < orig_vocab_size:
        required_ids = set(orig_prefix_ids) | set(orig_user_prefix_ids) | set(orig_user_suffix_ids) | set(label_orig_ids)
        vocab_section, orig_to_pruned = prune_prosody_bpe_vocab(
            tok_json_bytes,
            orig_vocab_size=orig_vocab_size,
            target_vocab_size=args.prune_vocab,
            required_orig_ids=required_ids,
        )
        vocab_size = int(vocab_section.pruned_to_orig_ids.shape[0])
        prefix_ids = [orig_to_pruned[i] for i in orig_prefix_ids]
        user_prefix_ids = [orig_to_pruned[i] for i in orig_user_prefix_ids]
        user_suffix_ids = [orig_to_pruned[i] for i in orig_user_suffix_ids]
        label_stored_ids = [orig_to_pruned[i] for i in label_orig_ids]
        keep_orig_indices = vocab_section.pruned_to_orig_ids.astype(np.int64)
        print(
            f"[vocab-prune] {orig_vocab_size} -> {vocab_size} tokens "
            f"(tokenizer JSON {len(tok_json_bytes)/1048576:.2f} -> {len(vocab_section.pruned_tokenizer_json)/1048576:.2f} MiB)",
            flush=True,
        )
    else:
        vocab_size = orig_vocab_size
        prefix_ids = orig_prefix_ids
        user_prefix_ids = orig_user_prefix_ids
        user_suffix_ids = orig_user_suffix_ids
        label_stored_ids = label_orig_ids
        keep_orig_indices = None
        vocab_section = PrunedVocab(
            orig_vocab_size=orig_vocab_size,
            pruned_to_orig_ids=np.arange(orig_vocab_size, dtype="<u4"),
            pruned_tokenizer_json=tok_json_bytes,
        )

    labels_meta = []
    for item, tid in zip(DEFAULT_LABELS, label_stored_ids):
        labels_meta.append(
            {
                "id": item["id"],
                "orig_token_id": tid,
                "control": item["control"],
                "pause_ms": item["pause_ms"],
                "gain_db": item["gain_db"],
                "narration_min_conf": item["narration_min_conf"],
                "dialogue_min_conf": item["dialogue_min_conf"],
            }
        )

    tensors: list[TensorBlob] = []
    with safe_open(str(args.model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        if "lm_head.weight" in keys:
            head_src = "lm_head.weight"
        elif cfg.get("tie_word_embeddings") is True:
            head_src = "model.embed_tokens.weight"
        else:
            raise ValueError("Missing lm_head.weight while tie_word_embeddings is not explicitly True")
        head_full = to_f32(f.get_tensor(head_src))
        lbl_w = np.ascontiguousarray(head_full[label_orig_ids], dtype="<f4")
        tensors.append(
            TensorBlob(
                name="sys1.label_head.weight",
                module=TensorModule.OTHER,
                dtype=QuantDType.F32,
                group_size=0,
                shape=(len(label_orig_ids), int(head_full.shape[1])),
                payload=lbl_w.tobytes(),
            )
        )
        del head_full

        for name in keys:
            if name == "lm_head.weight":
                continue
            w = to_f32(f.get_tensor(name))
            if name == "model.embed_tokens.weight":
                if w.shape[0] != orig_vocab_size:
                    raise ValueError(
                        f"embed_tokens rows {w.shape[0]} != config vocab_size {orig_vocab_size}"
                    )
                if keep_orig_indices is not None:
                    w = np.ascontiguousarray(w[keep_orig_indices], dtype=np.float32)
                payload = quantize_q8_0_g32(w, group_size=32)
                tensors.append(
                    TensorBlob(
                        name=name,
                        module=TensorModule.TEXT_EMBEDDING,
                        dtype=QuantDType.Q8_0G32,
                        group_size=32,
                        shape=tuple(int(d) for d in w.shape),
                        payload=payload,
                    )
                )
            elif w.ndim == 2 and name.endswith(".weight"):
                payload = quantize_q8_0_g32(w, group_size=32)
                tensors.append(
                    TensorBlob(
                        name=name,
                        module=TensorModule.TALKER,
                        dtype=QuantDType.Q8_0G32,
                        group_size=32,
                        shape=tuple(int(d) for d in w.shape),
                        payload=payload,
                    )
                )
            else:
                payload = np.ascontiguousarray(w, dtype="<f4").tobytes()
                tensors.append(
                    TensorBlob(
                        name=name,
                        module=TensorModule.TALKER,
                        dtype=QuantDType.F32,
                        group_size=0,
                        shape=tuple(int(d) for d in w.shape),
                        payload=payload,
                    )
                )

    prosody_profile = {
        "schema_version": 1,
        "backbone": "qwen3",
        "quant": "q8_0_g32",
        "display_name": args.display_name,
        "dims": {
            "vocab_size": vocab_size,
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "num_hidden_layers": int(cfg["num_hidden_layers"]),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg.get("head_dim", int(cfg["hidden_size"]) // int(cfg["num_attention_heads"]))),
            "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(cfg.get("rope_theta", 1_000_000.0)),
            "max_seq": int(args.max_seq),
        },
        "chat_template": {
            "prefix_ids": prefix_ids,
            "user_prefix_ids": user_prefix_ids,
            "user_suffix_ids": user_suffix_ids,
        },
        "labels": labels_meta,
        "rules": DEFAULT_RULES,
    }

    model_config = dict(cfg)
    model_config["prosody_lm"] = prosody_profile
    metadata = {
        "model_arch": "prosody_lm",
        "model_id": args.model_id,
        "preset": "qwen3_0.6b_q8_g32",
        "sample_rate": 24000,
        "frame_rate_hz": 0.0,
        "num_codebooks": 0,
        "model_config": model_config,
        "voices": [],
        "speaker_ids": {},
        "language_ids": {},
    }

    write_qtts_container(
        output_path=args.out,
        metadata=metadata,
        tensors=tensors,
        vocab=vocab_section,
        prefix_kvs=[],
        flags=0,
    )
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"[DONE] wrote {args.out} ({size_mb:.2f} MiB, {len(tensors)} tensors, prefix={len(prefix_ids)} tok) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
