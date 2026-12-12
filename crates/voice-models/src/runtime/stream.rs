//! Admission, producer backpressure and pull-stream terminal state shared by both models.
use crate::PcmStream;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use voice_contract::{
    CancelToken, ChunkMeta, ThermalLevel, TtsError, AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};

pub(crate) const STREAM_CHANNEL_CAPACITY: usize = 64;
/// Bound real inference workers across both pipelines before allocating their queues and pools.
/// Allow simultaneous system TTS and preview while cool. Existing streams survive a level change.
pub(crate) struct WorkerPermit(&'static AtomicUsize);

impl WorkerPermit {
    pub(crate) fn acquire(status: &AtomicU8) -> Result<Self, TtsError> {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        Self::reserve(&ACTIVE, ThermalLevel::from(status.load(Ordering::Acquire)))
    }

    fn reserve(active: &'static AtomicUsize, level: ThermalLevel) -> Result<Self, TtsError> {
        let limit = if level >= ThermalLevel::Moderate {
            1
        } else {
            2
        };
        let mut n = active.load(Ordering::Acquire);
        while n < limit {
            match active.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Self(active)),
                Err(actual) => n = actual,
            }
        }
        Err(TtsError::Internal("synthesis workers busy".into()))
    }
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) enum StreamItem {
    PcmBytes(Vec<u8>),
    Error(TtsError),
    Done,
}

/// Bytes ready inside Rust, including the partially consumed block. Android's
/// playback position is unknown. Permit one oversized block on an empty queue.
pub(crate) struct PcmBudget {
    bytes: std::sync::Mutex<usize>,
    changed: std::sync::Condvar,
    limit: usize,
}

impl Default for PcmBudget {
    fn default() -> Self {
        Self::with_limit(Self::MAX)
    }
}

impl PcmBudget {
    const MAX: usize = 3 * AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE;

    fn with_limit(limit: usize) -> Self {
        Self {
            bytes: std::sync::Mutex::new(0),
            changed: std::sync::Condvar::new(),
            limit: limit.max(AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE),
        }
    }

    /// Reads optional `VOICE_PCM_BUDGET_SECS` (3..=60s, default 3s) so deep lookahead
    /// Burst-and-Sleep experiments can widen the Rust ring buffer without changing C-ABI.
    fn from_env() -> Self {
        let secs = std::env::var("VOICE_PCM_BUDGET_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|s| s.clamp(3, 60))
            .unwrap_or(3);
        Self::with_limit(secs * AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE)
    }

    fn reserve(&self, n: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        let mut queued = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        while *queued > 0 && queued.saturating_add(n) > self.limit {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // External C cancellation is atomic and does not take this mutex.
            queued = self
                .changed
                .wait_timeout(queued, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        *queued += n;
        Ok(())
    }

    fn release(&self, n: usize) {
        let mut queued = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *queued = queued.saturating_sub(n);
        self.changed.notify_one();
    }
}

#[derive(Clone)]
pub(crate) struct StreamSender {
    tx: SyncSender<StreamItem>,
    budget: Arc<PcmBudget>,
}

impl StreamSender {
    pub(crate) fn new(tx: SyncSender<StreamItem>) -> Self {
        Self {
            tx,
            budget: Arc::new(PcmBudget::from_env()),
        }
    }

    pub(crate) fn budget(&self) -> Arc<PcmBudget> {
        self.budget.clone()
    }

    pub(crate) fn send(&self, item: StreamItem, cancel: &CancelToken) -> Result<(), TtsError> {
        let n = match &item {
            StreamItem::PcmBytes(bytes) => bytes.len(),
            _ => return send_stream_item_cancellable(&self.tx, item, cancel),
        };
        self.budget.reserve(n, cancel)?;
        let result = send_stream_item_cancellable(&self.tx, item, cancel);
        if result.is_err() {
            self.budget.release(n);
        }
        result
    }
}

enum ReadState {
    Data,
    PendingError(TtsError),
    Done,
    Cancelled,
}

/// Shared pull protocol for both model workers. Only Done is a successful EOF.
pub(crate) struct WorkerPcmStream {
    budget: Arc<PcmBudget>,
    rx: Option<Receiver<StreamItem>>,
    cancel: CancelToken,
    pending: Vec<u8>,
    pending_pos: usize,
    state: ReadState,
    worker: Option<JoinHandle<()>>,
}

impl Drop for WorkerPcmStream {
    fn drop(&mut self) {
        // Cancel AND disconnect the receiver BEFORE joining the worker thread so a full
        // bounded sync_channel can NEVER deadlock `voice_stream_free`.
        self.cancel.cancel();
        self.budget.changed.notify_all();
        drop(self.rx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl WorkerPcmStream {
    pub(crate) fn new(
        rx: Receiver<StreamItem>,
        cancel: CancelToken,
        worker: JoinHandle<()>,
    ) -> Self {
        Self {
            budget: Arc::default(),
            rx: Some(rx),
            cancel,
            pending: Vec::new(),
            pending_pos: 0,
            state: ReadState::Data,
            worker: Some(worker),
        }
    }

    pub(crate) fn with_budget(mut self, budget: Arc<PcmBudget>) -> Self {
        self.budget = budget;
        self
    }

    fn receive(&mut self, timeout: Duration) {
        let rx = self.rx.as_ref().expect("receiver present until drop");
        match rx.recv_timeout(timeout) {
            Ok(StreamItem::PcmBytes(bytes)) => {
                self.pending = bytes;
                self.pending_pos = 0;
            }
            Ok(StreamItem::Done) => self.state = ReadState::Done,
            Ok(StreamItem::Error(TtsError::Cancelled)) => self.state = ReadState::Cancelled,
            Ok(StreamItem::Error(err)) => self.state = ReadState::PendingError(err),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                self.state = if self.cancel.is_cancelled() {
                    ReadState::Cancelled
                } else {
                    ReadState::PendingError(TtsError::Internal(
                        "PCM worker disconnected before Done".into(),
                    ))
                };
            }
        }
    }
}

impl PcmStream for WorkerPcmStream {
    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        let max_bytes =
            out_buf.len().min(u32::MAX as usize) / AUDIO_BYTES_PER_SAMPLE * AUDIO_BYTES_PER_SAMPLE;
        loop {
            match &self.state {
                ReadState::PendingError(err) => return Err(err.clone()),
                ReadState::Done => return Ok(None),
                ReadState::Cancelled => return Err(TtsError::Cancelled),
                ReadState::Data => {}
            }
            if self.cancel.is_cancelled() {
                self.state = ReadState::Cancelled;
                return Err(TtsError::Cancelled);
            }
            if max_bytes == 0 {
                return Err(TtsError::InvalidArgument(
                    "buffer must fit one PCM16 sample".into(),
                ));
            }
            if self.pending_pos < self.pending.len() {
                break;
            }
            self.receive(Duration::from_millis(5));
        }

        let n = max_bytes.min(self.pending.len() - self.pending_pos);
        out_buf[..n].copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + n]);
        self.pending_pos += n;
        self.budget.release(n);
        if self.pending_pos == self.pending.len() {
            // Preserve a peeked error across the successful delivery of these bytes.
            self.receive(Duration::ZERO);
        }
        Ok(Some(ChunkMeta {
            bytes_written: n as u32,
            is_final: matches!(self.state, ReadState::Done),
        }))
    }
}

pub(crate) fn send_stream_item_cancellable(
    tx: &SyncSender<StreamItem>,
    mut item: StreamItem,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    loop {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        match tx.try_send(item) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(returned)) => {
                item = returned;
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(TtsError::Cancelled);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    #[test]
    fn byte_budget_allows_large_first_chunk_and_unblocks_on_cancel() {
        let budget = Arc::new(PcmBudget::default());
        let token = CancelToken::new();
        budget.reserve(PcmBudget::MAX + 1, &token).unwrap();
        let other = budget.clone();
        let stop = token.clone();
        let waiter = std::thread::spawn(move || other.reserve(2, &stop));
        budget.release(1);
        token.cancel();
        assert_eq!(waiter.join().unwrap(), Err(TtsError::Cancelled));
        budget.release(2);
        budget.reserve(2, &CancelToken::new()).unwrap();
        assert_eq!(*budget.bytes.lock().unwrap(), PcmBudget::MAX);
    }

    #[test]
    fn admission_releases_worker_slot_and_respects_heat() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let one = WorkerPermit::reserve(&COUNT, ThermalLevel::None).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Moderate).is_err());
        let two = WorkerPermit::reserve(&COUNT, ThermalLevel::Light).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::None).is_err());
        drop((one, two));
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Critical).is_ok());
        assert_eq!(COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn shared_stream_drop_unblocks_full_pcm_and_terminal_queues() {
        for terminal in [
            StreamItem::PcmBytes(vec![3, 4]),
            StreamItem::Done,
            StreamItem::Error(TtsError::Internal("worker failed".into())),
        ] {
            let token = CancelToken::new();
            let worker_token = token.clone();
            let (tx, rx) = mpsc::sync_channel(1);
            tx.send(StreamItem::PcmBytes(vec![1, 2])).unwrap();
            let (ready_tx, ready_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Err(TrySendError::Full(item)) = tx.try_send(terminal) else {
                    panic!("expected full queue")
                };
                ready_tx.send(()).unwrap();
                assert_eq!(
                    send_stream_item_cancellable(&tx, item, &worker_token),
                    Err(TtsError::Cancelled)
                );
            });
            let stream = WorkerPcmStream::new(rx, token.clone(), worker);
            ready_rx.recv().unwrap();
            let (done_tx, done_rx) = mpsc::channel();
            let dropper = std::thread::spawn(move || {
                drop(stream);
                done_tx.send(()).unwrap();
            });
            done_rx
                .recv_timeout(Duration::from_millis(200))
                .expect("stream drop blocked");
            dropper.join().unwrap();
            assert!(token.is_cancelled());
        }
    }

    #[test]
    fn shared_stream_preserves_peeked_error_even_after_cancellation() {
        let (tx, rx) = mpsc::sync_channel(2);
        let token = CancelToken::new();
        let error = TtsError::Internal("decoder failed".into());
        tx.send(StreamItem::PcmBytes(vec![1, 2, 3, 4])).unwrap();
        tx.send(StreamItem::Error(error.clone())).unwrap();
        let mut stream = WorkerPcmStream::new(rx, token.clone(), std::thread::spawn(|| {}));
        let mut buf = [0; 3];
        for pair in [[1, 2], [3, 4]] {
            assert_eq!(
                stream.read_pcm_into(&mut buf),
                Ok(Some(ChunkMeta {
                    bytes_written: 2,
                    is_final: false
                }))
            );
            assert_eq!(buf[..2], pair);
        }
        token.cancel();
        assert_eq!(stream.read_pcm_into(&mut buf), Err(error));
    }

    #[test]
    fn shared_stream_requires_explicit_done() {
        for done in [false, true] {
            let (tx, rx) = mpsc::sync_channel(1);
            if done {
                tx.send(StreamItem::Done).unwrap();
            }
            drop(tx);
            let mut stream =
                WorkerPcmStream::new(rx, CancelToken::new(), std::thread::spawn(|| {}));
            let result = stream.read_pcm_into(&mut [0; 2]);
            if done {
                assert_eq!(result, Ok(None));
            } else {
                assert!(matches!(result, Err(TtsError::Internal(_))));
            }
        }
    }
}
