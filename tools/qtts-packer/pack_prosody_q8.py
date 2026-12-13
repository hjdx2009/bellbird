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
from safetensors import safe_open
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from qtts_packer.format import (
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.quant import quantize_q8_0_g32
from qtts_packer.vocab_prune import PrunedVocab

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


def to_f32(t) -> np.ndarray:
    return t.float().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen3 System 1 prosody director into Q8_0_G32 .qtts")
    ap.add_argument("--model-dir", type=Path, required=True, help="HF Qwen3 model directory")
    ap.add_argument("--out", type=Path, required=True, help="Output .qtts path")
    ap.add_argument("--model-id", default="qwen3_0.6b_prosody_q8_v1")
    ap.add_argument("--display-name", default="Qwen3-0.6B 语气导演 (Q8)")
    ap.add_argument("--max-seq", type=int, default=512)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tok_json_bytes = (args.model_dir / "tokenizer.json").read_bytes()
    hf_tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))

    vocab_size = int(cfg["vocab_size"])
    prefix_ids = list(hf_tok.encode(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n", add_special_tokens=True).ids)
    user_prefix_ids = list(hf_tok.encode("<|im_start|>user\n", add_special_tokens=True).ids)
    user_suffix_ids = list(
        hf_tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=True).ids
    )

    labels_meta = []
    label_orig_ids = []
    for item in DEFAULT_LABELS:
        enc = hf_tok.encode(item["word"], add_special_tokens=False).ids
        if len(enc) != 1:
            raise ValueError(f"Label word '{item['word']}' must be a single token, got {enc}")
        tid = int(enc[0])
        label_orig_ids.append(tid)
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
                if w.shape[0] != vocab_size:
                    raise ValueError(
                        f"embed_tokens rows {w.shape[0]} != config vocab_size {vocab_size}"
                    )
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

    # Embed full unpruned tokenizer.json in Section 2 with identity remap (0 OOV!)
    identity_vocab = PrunedVocab(
        orig_vocab_size=vocab_size,
        pruned_to_orig_ids=np.arange(vocab_size, dtype="<u4"),
        pruned_tokenizer_json=tok_json_bytes,
    )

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
        vocab=identity_vocab,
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
