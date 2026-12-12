//! Model-independent execution resources and typed stage boundaries.
pub mod buffering;
pub mod decoder;
pub(crate) mod profile;
pub(crate) mod stream;
pub mod subgraph;
pub(crate) mod thermal;

pub const INTER_SENTENCE_PAUSE_MS: usize = 180;
