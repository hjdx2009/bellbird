//! Pure-Rust GPT-2 byte-level BPE tokenizer for pruned `.qtts` Qwen3-TTS vocabularies.
//!
//! Reads the pruned vocabulary JSON and `pruned_to_orig_ids` remap table directly from a
//! [`QttsContainer`] (section 2), maps official Qwen3-TTS control tokens (`im_start`, `im_end`,
//! `assistant`, `tts_pad`, `tts_bos`, `tts_eos`, `\n`) to their pruned row indices, and encodes
//! arbitrary Chinese/English/multilingual UTF-8 text via pre-tokenization + optimal pruned-BPE
//! dynamic programming with guaranteed exact single-byte UTF-8 fallback.

use std::collections::HashMap;

use serde::Deserialize;
use voice_contract::TtsError;

use crate::qtts_format::QttsContainer;

/// Official Qwen3-TTS-12Hz original vocabulary IDs (from `config.json` / `vocab.json`).
pub const ORIG_NEWLINE_ID: u32 = 198;
pub const ORIG_ASSISTANT_ID: u32 = 77_091;
pub const ORIG_IM_START_ID: u32 = 151_644;
pub const ORIG_IM_END_ID: u32 = 151_645;
pub const ORIG_TTS_PAD_ID: u32 = 151_671;
pub const ORIG_TTS_BOS_ID: u32 = 151_672;
pub const ORIG_TTS_EOS_ID: u32 = 151_673;

/// Remapped pruned token IDs for Qwen3-TTS special control tokens.
#[derive(Debug, Clone, Copy)]
pub struct Qwen3ControlTokens {
    pub im_start: u32,
    pub im_end: u32,
    pub assistant: u32,
    pub newline: u32,
    pub tts_pad: u32,
    pub tts_bos: u32,
    pub tts_eos: u32,
}

#[derive(Debug, Deserialize)]
struct PrunedTokenizerJson {
    #[serde(default)]
    model: PrunedTokenizerModel,
}

#[derive(Debug, Default, Deserialize)]
struct PrunedTokenizerModel {
    #[serde(default)]
    vocab: HashMap<String, u32>,
}

/// GPT-2 byte-level BPE tokenizer operating directly on a `.qtts` pruned vocabulary.
pub struct Qwen3Tokenizer {
    pub control: Qwen3ControlTokens,
    pub vocab_size: usize,
    /// `pruned_id -> orig_id` (also serves as BPE merge rank for `orig_id >= 256`).
    pruned_to_orig: Vec<u32>,
    orig_to_pruned: HashMap<u32, u32>,
    /// GPT-2 unicode token string -> pruned token ID (excludes special `<|...|>` tokens).
    token_to_id: HashMap<String, u32>,
    /// Reverse table for diagnostics/testing.
    id_to_token: Vec<String>,
    /// Maximum length in chars of any non-special token in `token_to_id`.
    max_token_chars: usize,
    /// Standard GPT-2 byte -> unicode char table.
    byte_to_char: [char; 256],
    /// Reverse GPT-2 unicode char -> raw byte table.
    char_to_byte: HashMap<char, u8>,
    /// Guaranteed single-byte pruned token IDs for all 256 byte values.
    byte_token_ids: [u32; 256],
}

impl Qwen3Tokenizer {
    /// Build a tokenizer directly from a memory-mapped `.qtts` container.
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let remap = container.vocab_remap_ids().ok_or_else(|| {
            TtsError::InvalidModel(".qtts container is missing pruned vocab remap table".into())
        })?;
        let tok_json = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel(".qtts container is missing pruned tokenizer JSON".into())
        })?;
        Self::from_parts(&remap, tok_json)
    }

    /// Build a tokenizer from raw `pruned_to_orig_ids` and pruned tokenizer JSON bytes.
    pub fn from_parts(pruned_to_orig: &[u32], tokenizer_json: &[u8]) -> Result<Self, TtsError> {
        let parsed: PrunedTokenizerJson = serde_json::from_slice(tokenizer_json)
            .map_err(|e| TtsError::InvalidModel(format!("invalid pruned tokenizer JSON: {e}")))?;

        let vocab_size = pruned_to_orig.len();
        let mut orig_to_pruned = HashMap::with_capacity(vocab_size);
        for (pruned_id, &orig_id) in pruned_to_orig.iter().enumerate() {
            orig_to_pruned.insert(orig_id, pruned_id as u32);
        }

        let lookup_ctrl = |orig_id: u32, name: &str| -> Result<u32, TtsError> {
            orig_to_pruned.get(&orig_id).copied().ok_or_else(|| {
                TtsError::InvalidModel(format!(
                    "required Qwen3-TTS control token {name} (orig_id={orig_id}) missing from pruned vocab"
                ))
            })
        };

        let control = Qwen3ControlTokens {
            im_start: lookup_ctrl(ORIG_IM_START_ID, "im_start")?,
            im_end: lookup_ctrl(ORIG_IM_END_ID, "im_end")?,
            assistant: lookup_ctrl(ORIG_ASSISTANT_ID, "assistant")?,
            newline: lookup_ctrl(ORIG_NEWLINE_ID, "newline")?,
            tts_pad: lookup_ctrl(ORIG_TTS_PAD_ID, "tts_pad")?,
            tts_bos: lookup_ctrl(ORIG_TTS_BOS_ID, "tts_bos")?,
            tts_eos: lookup_ctrl(ORIG_TTS_EOS_ID, "tts_eos")?,
        };

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut token_to_id = HashMap::with_capacity(parsed.model.vocab.len());
        let mut id_to_token = vec![String::new(); vocab_size];
        let mut max_token_chars = 1usize;

        for (tok_str, pruned_id) in parsed.model.vocab {
            let idx = pruned_id as usize;
            if idx >= vocab_size {
                continue;
            }
            id_to_token[idx] = tok_str.clone();
            // Exclude special control tags (e.g. `<|im_start|>`, `<tts_pad>`, `<assistant_token_id>`)
            // from normal BPE text matching; they are inserted explicitly via `self.control`.
            let orig_id = pruned_to_orig[idx];
            if orig_id >= 151_643 {
                continue;
            }
            if tok_str.starts_with('<') && tok_str.ends_with('>') && tok_str.len() > 2 && orig_id == ORIG_ASSISTANT_ID {
                // `vocab_prune.py` may tag orig_id 77091 as `<assistant_token_id>`; restore `"assistant"` for text.
                let restored = "assistant".to_string();
                max_token_chars = max_token_chars.max(restored.chars().count());
                token_to_id.insert(restored, pruned_id);
                continue;
            }
            let char_len = tok_str.chars().count();
            if char_len > 0 && tok_str.chars().all(|c| char_to_byte.contains_key(&c)) {
                max_token_chars = max_token_chars.max(char_len);
                token_to_id.insert(tok_str, pruned_id);
            }
        }

        // Verify and index all 256 single-byte fallback tokens.
        let mut byte_token_ids = [0u32; 256];
        for b in 0..256usize {
            let mut key = String::with_capacity(2);
            key.push(byte_to_char[b]);
            let tid = token_to_id.get(&key).copied().ok_or_else(|| {
                TtsError::InvalidModel(format!(
                    "pruned vocab is missing base byte token 0x{b:02x} ({key:?})"
                ))
            })?;
            byte_token_ids[b] = tid;
        }

        Ok(Self {
            control,
            vocab_size,
            pruned_to_orig: pruned_to_orig.to_vec(),
            orig_to_pruned,
            token_to_id,
            id_to_token,
            max_token_chars: max_token_chars.min(64),
            byte_to_char,
            char_to_byte,
            byte_token_ids,
        })
    }

    /// Map an original Qwen2 vocabulary ID to its pruned row ID (if retained).
    #[inline]
    pub fn orig_to_pruned(&self, orig_id: u32) -> Option<u32> {
        self.orig_to_pruned.get(&orig_id).copied()
    }

    /// Map a pruned token ID back to its original Qwen2 vocabulary ID.
    #[inline]
    pub fn pruned_to_orig(&self, pruned_id: u32) -> Option<u32> {
        self.pruned_to_orig.get(pruned_id as usize).copied()
    }

    /// Encode arbitrary UTF-8 text into pruned token IDs using Qwen2-style pre-tokenization
    /// and optimal pruned-BPE dynamic programming with guaranteed single-byte UTF-8 fallback.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len());
        for piece in split_pretokens(text) {
            self.encode_piece(piece, &mut out);
        }
        out
    }

    /// Decode pruned token IDs back to a UTF-8 string (lossy on partial byte sequences).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(id as usize) {
                if tok.chars().all(|c| self.char_to_byte.contains_key(&c)) {
                    for c in tok.chars() {
                        bytes.push(self.char_to_byte[&c]);
                    }
                } else {
                    bytes.extend_from_slice(tok.as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let raw = piece.as_bytes();
        if raw.is_empty() {
            return;
        }
        let n = raw.len();
        // Convert UTF-8 bytes into GPT-2 byte-unicode chars and byte offsets inside `gstr`.
        let mut gstr = String::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0usize);
        for &b in raw {
            gstr.push(self.byte_to_char[b as usize]);
            offsets.push(gstr.len());
        }

        // Fast path: whole piece is in pruned vocab!
        if n <= self.max_token_chars {
            if let Some(&tid) = self.token_to_id.get(gstr.as_str()) {
                out.push(tid);
                return;
            }
        }

        // Dynamic programming over GPT-2 char positions `0..=n`:
        // Minimize `(token_count, sum_of_orig_ranks)` so multi-byte / CJK BPE tokens are chosen
        // even if intermediate sub-merges were pruned, while preferring earlier BPE merges on ties.
        const INF_CNT: u32 = u32::MAX / 4;
        let mut dp_cnt = vec![INF_CNT; n + 1];
        let mut dp_rank = vec![u64::MAX; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut prev_tok = vec![0u32; n + 1];
        dp_cnt[0] = 0;
        dp_rank[0] = 0;

        for i in 0..n {
            let base_cnt = dp_cnt[i];
            if base_cnt == INF_CNT {
                continue;
            }
            let base_rank = dp_rank[i];
            let max_end = (i + self.max_token_chars).min(n);
            let mut matched_single = false;

            for end in (i + 1)..=max_end {
                let sub = &gstr[offsets[i]..offsets[end]];
                if let Some(&tid) = self.token_to_id.get(sub) {
                    if end == i + 1 {
                        matched_single = true;
                    }
                    let orig_rank = self.pruned_to_orig[tid as usize] as u64;
                    let cand_cnt = base_cnt + 1;
                    let cand_rank = base_rank.saturating_add(orig_rank);
                    if cand_cnt < dp_cnt[end]
                        || (cand_cnt == dp_cnt[end] && cand_rank < dp_rank[end])
                    {
                        dp_cnt[end] = cand_cnt;
                        dp_rank[end] = cand_rank;
                        prev_pos[end] = i;
                        prev_tok[end] = tid;
                    }
                }
            }

            if !matched_single {
                let tid = self.byte_token_ids[raw[i] as usize];
                let orig_rank = self.pruned_to_orig[tid as usize] as u64;
                let cand_cnt = base_cnt + 1;
                let cand_rank = base_rank.saturating_add(orig_rank);
                if cand_cnt < dp_cnt[i + 1]
                    || (cand_cnt == dp_cnt[i + 1] && cand_rank < dp_rank[i + 1])
                {
                    dp_cnt[i + 1] = cand_cnt;
                    dp_rank[i + 1] = cand_rank;
                    prev_pos[i + 1] = i;
                    prev_tok[i + 1] = tid;
                }
            }
        }

        // Backtrack chosen token IDs.
        let mut rev = Vec::with_capacity(dp_cnt[n] as usize);
        let mut cur = n;
        while cur > 0 {
            rev.push(prev_tok[cur]);
            cur = prev_pos[cur];
        }
        rev.reverse();
        out.extend_from_slice(&rev);
    }
}

/// Standard GPT-2 byte-to-unicode bijective mapping used by Qwen2 / Qwen3 tokenizers.
pub fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

/// Lightweight Qwen2-compatible pre-tokenizer (zero external regex dependencies):
/// - Attaches a single leading ASCII space `' '` to an English word (`" world"` -> `"Ġworld"`)
/// - Splits English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
/// - Splits individual ASCII digits (`'0'..='9'`)
/// - Keeps CJK/Unicode letter runs together so multi-character Chinese BPE words match cleanly
/// - Separates punctuation and newlines cleanly
fn split_pretokens(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // 1. Check English contractions starting with '\''
        if bytes[i] == b'\'' {
            if let Some(clen) = match_contraction(&text[i..]) {
                pieces.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let ch = text[i..].chars().next().unwrap();

        // 2. Newline / CR
        if ch == '\r' || ch == '\n' {
            let start = i;
            while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 3. Single ASCII digit (Qwen2 tokenizes digits 1-by-1)
        if ch.is_ascii_digit() {
            pieces.push(&text[i..i + 1]);
            i += 1;
            continue;
        }

        // 4. ASCII space: attach to following ASCII letters or non-space punctuation if single space
        if ch == ' ' {
            let next_i = i + 1;
            if next_i < len {
                let next_ch = text[next_i..].chars().next().unwrap();
                if next_ch.is_ascii_alphabetic() {
                    let start = i;
                    i = next_i;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
            let start = i;
            while i < len && bytes[i] == b' ' {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5. ASCII alphabetic word
        if ch.is_ascii_alphabetic() {
            let start = i;
            while i < len && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 6. CJK / non-ASCII alphabetic run (keep contiguous CJK words together for multi-char BPE)
        if !ch.is_ascii() && is_cjk_or_letter(ch) {
            let start = i;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if !c.is_ascii() && is_cjk_or_letter(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 7. Single punctuation / symbol / other whitespace
        let clen = ch.len_utf8();
        pieces.push(&text[i..i + clen]);
        i += clen;
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() >= 3 {
        let pair = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&pair, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 {
        let c = b[1].to_ascii_lowercase();
        if matches!(c, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

#[inline]
fn is_cjk_or_letter(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || c.is_alphabetic()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_tokenizer(extra_tokens: &[(&str, u32)]) -> Qwen3Tokenizer {
        let (b2c, _) = build_gpt2_byte_tables();
        let mut vocab_map = serde_json::Map::new();
        let mut remap = Vec::new();

        // 0..256 base byte tokens (with orig_id 198 = 'Ċ' = '\n' naturally at byte 0x0A,
        // wait: in Qwen2 vocab, orig_id 198 is 'Ċ', so give all 256 base bytes unique orig_ids
        // and explicitly ensure orig_id 198 maps to 'Ċ'!)
        let mut byte_orig = [0u32; 256];
        let mut next_id = 0u32;
        for (b, slot) in byte_orig.iter_mut().enumerate() {
            if b == 0x0A {
                *slot = ORIG_NEWLINE_ID;
            } else {
                if next_id == ORIG_NEWLINE_ID {
                    next_id += 1;
                }
                *slot = next_id;
                next_id += 1;
            }
        }
        for b in 0..256usize {
            let pid = remap.len() as u32;
            remap.push(byte_orig[b]);
            vocab_map.insert(b2c[b].to_string(), serde_json::Value::from(pid));
        }

        // Extra merged tokens (encoded in GPT-2 byte-unicode)
        for &(raw_str, orig_id) in extra_tokens {
            let g: String = raw_str.as_bytes().iter().map(|&b| b2c[b as usize]).collect();
            let pid = remap.len() as u32;
            remap.push(orig_id);
            vocab_map.insert(g, serde_json::Value::from(pid));
        }

        // Control tokens
        for &(label, orig_id) in &[
            ("<assistant_token_id>", ORIG_ASSISTANT_ID),
            ("<|im_start|>", ORIG_IM_START_ID),
            ("<|im_end|>", ORIG_IM_END_ID),
            ("<tts_pad>", ORIG_TTS_PAD_ID),
            ("<tts_text_bos>", ORIG_TTS_BOS_ID),
            ("<tts_text_eod>", ORIG_TTS_EOS_ID),
        ] {
            let pid = remap.len() as u32;
            remap.push(orig_id);
            vocab_map.insert(label.to_string(), serde_json::Value::from(pid));
        }

        let tj = serde_json::json!({
            "version": "1.0",
            "model": { "type": "BPE", "vocab": vocab_map }
        });
        Qwen3Tokenizer::from_parts(&remap, tj.to_string().as_bytes()).expect("build tokenizer")
    }

    #[test]
    fn gpt2_table_is_bijective_and_maps_newline_and_space() {
        let (b2c, c2b) = build_gpt2_byte_tables();
        assert_eq!(c2b.len(), 256);
        assert_eq!(b2c[b'\n' as usize], 'Ċ');
        assert_eq!(b2c[b' ' as usize], 'Ġ');
        for b in 0..256usize {
            assert_eq!(c2b[&b2c[b]], b as u8);
        }
    }

    #[test]
    fn encodes_cjk_bpe_and_exact_byte_fallback_roundtrip() {
        let tok = make_test_tokenizer(&[
            ("你好", 108_386),
            ("，", 3_837),
            ("Hello", 9_707),
            (" world", 1_879),
        ]);

        // Control tokens resolved via remap table
        assert_eq!(tok.pruned_to_orig(tok.control.im_start), Some(ORIG_IM_START_ID));
        assert_eq!(tok.pruned_to_orig(tok.control.assistant), Some(ORIG_ASSISTANT_ID));
        assert_eq!(tok.pruned_to_orig(tok.control.newline), Some(ORIG_NEWLINE_ID));
        assert_eq!(tok.pruned_to_orig(tok.control.tts_eos), Some(ORIG_TTS_EOS_ID));

        // CJK multi-byte BPE + unmerged Chinese byte fallback + English space-prefixed word
        let text = "你好，世界! Hello world";
        let ids = tok.encode(text);
        // "你好" -> 1 token, "，" -> 1 token, "世界" -> 6 raw UTF-8 byte tokens, "!" -> 1, " " -> 1, "Hello" -> 1, " world" -> 1
        assert_eq!(ids.len(), 1 + 1 + 6 + 1 + 1 + 1 + 1);
        assert_eq!(tok.pruned_to_orig(ids[0]), Some(108_386));
        assert_eq!(tok.pruned_to_orig(ids[1]), Some(3_837));
        assert_eq!(tok.decode(&ids), text);
    }
}
