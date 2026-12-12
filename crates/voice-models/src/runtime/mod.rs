//! Model-independent execution resources and typed stage boundaries.
pub mod buffering;
pub mod decoder;
pub(crate) mod stream;
pub(crate) mod thermal;

pub const INTER_SENTENCE_PAUSE_MS: usize = 180;
pub(crate) mod profile;
