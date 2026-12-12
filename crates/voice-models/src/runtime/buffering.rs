//! Per-stream PCM backpressure. Times refer to unread, speed-adjusted audio,
//! never to text length, device playback position or time since synthesis began.
use std::time::Duration;
use voice_contract::{TtsError, AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE};

#[derive(Clone, Copy, Debug)]
pub struct BufferState {
    pub queued: Duration,
    pub incoming: Duration,
    pub paused: bool,
}

pub(crate) fn duration(bytes: usize) -> Duration {
    let samples = bytes / AUDIO_BYTES_PER_SAMPLE;
    let rate = AUDIO_SAMPLE_RATE as usize;
    Duration::new(
        (samples / rate) as u64,
        ((samples % rate) as u64 * 1_000_000_000 / rate as u64) as u32,
    )
}

/// Called under the stream lock. Implementations must not block or call the stream.
/// The runtime always enforces capacity and allows progress on an empty queue.
pub trait BackpressurePolicy: Send {
    fn should_wait(&self, state: BufferState) -> bool;
}

/// Resume as soon as the pending block fits.
pub struct FixedBudget;

impl BackpressurePolicy for FixedBudget {
    fn should_wait(&self, _: BufferState) -> bool {
        false
    }
}

/// After hitting capacity, drain down to the low watermark before refilling.
/// A resume point at or above capacity is equivalent to FixedBudget.
pub struct Watermark {
    pub resume_at: Duration,
}

impl BackpressurePolicy for Watermark {
    fn should_wait(&self, state: BufferState) -> bool {
        state.paused && state.queued > self.resume_at
    }
}

pub struct Buffering {
    pub(crate) startup: Duration,
    pub(crate) capacity: Duration,
    pub(crate) policy: Box<dyn BackpressurePolicy>,
}

impl Buffering {
    pub fn new(
        startup: Duration,
        capacity: Duration,
        policy: impl BackpressurePolicy + 'static,
    ) -> Result<Self, TtsError> {
        if capacity.is_zero() || capacity > Duration::from_secs(60) || startup > capacity {
            return Err(TtsError::InvalidArgument(
                "invalid PCM buffering limits".into(),
            ));
        }
        Ok(Self {
            startup,
            capacity,
            policy: Box::new(policy),
        })
    }

    pub fn audiobook() -> Self {
        Self {
            startup: Duration::from_secs(5),
            capacity: Duration::from_secs(15),
            policy: Box::new(Watermark {
                resume_at: Duration::from_secs(5),
            }),
        }
    }

    pub(crate) fn immediate() -> Self {
        let seconds = std::env::var("VOICE_PCM_BUDGET_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3)
            .clamp(3, 60);
        Self {
            startup: Duration::ZERO,
            capacity: Duration::from_secs(seconds),
            policy: Box::new(FixedBudget),
        }
    }
}
