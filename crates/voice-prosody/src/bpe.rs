//! Standalone GPT-2 byte-level BPE tokenizer matching HuggingFace Qwen2/Qwen3 `tokenizer.json`.
//!
//! Deliberately decoupled from `voice-models::qwen3_tokenizer` (which is TTS-specialized):
//! - Runs Unicode NFC normalization -> Qwen2 regex-equivalent pre-tokenization -> ByteLevel
//!   UTF-8 byte mapping -> exact lowest-rank greedy BPE merge.
//! - NEVER matches `added_tokens` (e.g. `<|im_start|>`, `<think>`) inside body text; chat
//!   template tokens are supplied exclusively from `ProsodyChatTemplate`.

use std::collections::HashMap;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;
use voice_contract::TtsError;

#[derive(Deserialize)]
struct HfTokenizerJson {
    model: HfBpeModel,
}

#[derive(Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Str(String),
    Pair(String, String),
}

pub struct ByteLevelBpeTokenizer {
    vocab: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
}

impl ByteLevelBpeTokenizer {
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8]) -> Result<Self, TtsError> {
        let parsed: HfTokenizerJson = serde_json::from_slice(json_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid BPE tokenizer.json: {e}")))?;
        if parsed.model.vocab.is_empty() {
            return Err(TtsError::InvalidModel("empty BPE vocab in tokenizer.json".into()));
        }
        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                MergeEntry::Str(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
                MergeEntry::Pair(a, b) => {
                    merge_ranks.insert((a, b), rank);
                }
            }
        }
        let byte_to_char = build_gpt2_byte_to_char();
        Ok(Self {
            vocab: parsed.model.vocab,
            merge_ranks,
            byte_to_char,
        })
    }

    /// Encode plain body text strictly via NFC + Qwen2 pre-tokenization + ByteLevel BPE.
    /// Special/added tokens (e.g. literal `<|im_start|>`) are ALWAYS treated as ordinary text.
    pub fn encode_plain_text(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized: String = text.nfc().collect();
        let pieces = qwen2_pretokenize(&normalized);
        let mut ids = Vec::with_capacity(pieces.len() * 2);
        let mut byte_buf = String::new();
        for piece in pieces {
            byte_buf.clear();
            for &b in piece.as_bytes() {
                byte_buf.push(self.byte_to_char[b as usize]);
            }
            if let Some(&id) = self.vocab.get(&byte_buf) {
                ids.push(id);
                continue;
            }
            self.bpe_encode_mapped(&byte_buf, &mut ids);
        }
        ids
    }

    fn bpe_encode_mapped(&self, mapped: &str, out: &mut Vec<u32>) {
        let mut tokens: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        if tokens.len() <= 1 {
            for t in tokens {
                if let Some(&id) = self.vocab.get(&t) {
                    out.push(id);
                }
            }
            return;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..tokens.len().saturating_sub(1) {
                if let Some(&rank) = self.merge_ranks.get(&(tokens[i].clone(), tokens[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let first = tokens[idx].clone();
            let second = tokens[idx + 1].clone();
            let mut merged = String::with_capacity(first.len() + second.len());
            merged.push_str(&first);
            merged.push_str(&second);

            // Standard GPT-2 BPE merges all non-overlapping occurrences of the winning pair.
            let mut next = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == first && tokens[i + 1] == second {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(std::mem::take(&mut tokens[i]));
                    i += 1;
                }
            }
            tokens = next;
            if tokens.len() <= 1 {
                break;
            }
        }
        for tok in tokens {
            if let Some(&id) = self.vocab.get(&tok) {
                out.push(id);
            } else {
                // Single-byte fallback (guaranteed present in GPT-2 byte alphabet)
                for ch in tok.chars() {
                    let mut s = [0u8; 4];
                    if let Some(&id) = self.vocab.get(ch.encode_utf8(&mut s)) {
                        out.push(id);
                    }
                }
            }
        }
    }
}

fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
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
    let mut extra = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

/// Exact procedural equivalent of the Qwen2/Qwen3 pre-tokenization regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn qwen2_pretokenize(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rest = &s[i..];

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(m_len) = match_english_contraction(rest) {
            out.push(&s[i..i + m_len]);
            i += m_len;
            continue;
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();
        let c0_len = c0.len_utf8();

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c0) {
            let mut end = c0_len;
            for (off, ch) in chars {
                if is_letter(ch) {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_number(c0) {
            if let Some((_, c1)) = chars.clone().next() {
                if is_letter(c1) {
                    let mut end = c0_len;
                    for (off, ch) in chars {
                        if is_letter(ch) {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&s[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // Branch 3: \p{N} (single digit/numeric char in Qwen2/Qwen3!)
        if is_number(c0) {
            out.push(&s[i..i + c0_len]);
            i += c0_len;
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let start_after_opt_space = if c0 == ' ' {
            if let Some((_, c1)) = chars.clone().next() {
                if !c1.is_whitespace() && !is_letter(c1) && !is_number(c1) {
                    Some(c0_len)
                } else {
                    None
                }
            } else {
                None
            }
        } else if !c0.is_whitespace() && !is_letter(c0) && !is_number(c0) {
            Some(0)
        } else {
            None
        };
        if let Some(p_start) = start_after_opt_space {
            let mut end = p_start;
            for (off, ch) in rest[p_start..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_number(ch) {
                    end = p_start + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            // Optional trailing [\r\n]*
            for (off, ch) in rest[end..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end += ch.len_utf8();
                    let _ = off;
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }

        // Whitespace branches:
        // Branch 5: \s*[\r\n]+
        // Branch 6: \s+(?!\S)
        // Branch 7: \s+
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end = None;
            for (off, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    ws_end = off + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                out.push(&s[i..i + nl_end]);
                i += nl_end;
                continue;
            }
            // No newline inside whitespace run:
            // If followed by non-whitespace and ws has >=2 chars, \s+(?!\S) takes all but the last whitespace char
            if i + ws_end < len {
                let mut prev_end = 0usize;
                let mut count = 0usize;
                for (off, ch) in rest[..ws_end].char_indices() {
                    if count > 0 {
                        prev_end = off;
                    }
                    let _ = ch;
                    count += 1;
                }
                let take = if count >= 2 { prev_end } else { ws_end };
                out.push(&s[i..i + take]);
                i += take;
            } else {
                out.push(&s[i..i + ws_end]);
                i += ws_end;
            }
            continue;
        }

        // Unreachable fallback: advance 1 char
        out.push(&s[i..i + c0_len]);
        i += c0_len;
    }
    out
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn match_english_contraction(rest: &str) -> Option<usize> {
    let b = rest.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    if b.len() >= 3 {
        let a = b[1].to_ascii_lowercase();
        let c = b[2].to_ascii_lowercase();
        if matches!((a, c), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    let a = b[1].to_ascii_lowercase();
    if matches!(a, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}
