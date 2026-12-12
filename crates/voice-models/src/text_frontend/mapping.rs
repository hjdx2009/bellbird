//! Byte-offset mapping between pre-cleaned text and the original input string.

/// Normalized text paired with a byte-level mapping back to the original input string.
pub(crate) struct MappedText {
    pub(crate) text: String,
    /// Length `text.len() + 1`: `byte_to_raw[i]` is the UTF-8 byte boundary in the
    /// original input corresponding to byte `i` of `text`, and `byte_to_raw[text.len()] = raw.len()`.
    byte_to_raw: Vec<usize>,
}

impl MappedText {
    pub(crate) fn with_capacity(raw_len: usize) -> Self {
        Self {
            text: String::with_capacity(raw_len),
            byte_to_raw: Vec::with_capacity(raw_len + 1),
        }
    }

    pub(crate) fn raw_offset(&self, mapped_pos: usize) -> usize {
        self.byte_to_raw[mapped_pos]
    }

    pub(crate) fn push_char(&mut self, c: char, orig_start: usize) {
        let len = c.len_utf8();
        self.text.push(c);
        for _ in 0..len {
            self.byte_to_raw.push(orig_start);
        }
    }

    pub(crate) fn finish(mut self, raw_len: usize) -> Self {
        self.byte_to_raw.push(raw_len);
        self
    }

    pub(crate) fn ends_with_double_newline(&self) -> bool {
        self.text.ends_with("\n\n")
    }

    pub(crate) fn ends_with_newline(&self) -> bool {
        self.text.ends_with('\n')
    }
}
