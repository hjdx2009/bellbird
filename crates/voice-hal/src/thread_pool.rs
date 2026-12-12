//! Cluster-aware affinity-pinned low-latency thread pool (`ClusterThreadPool`).
//!
//! Designed for Voice inference hot loops (e.g. 5-layer Code Predictor 15 steps/frame):
//! - Pins each worker thread to a specific physical core in the selected CPU cluster via
//!   `sched_setaffinity` (automatically excluding little efficiency cores).
//! - Uses a lightweight atomic epoch + bounded spin-then-condvar wakeup to minimize
//!   barrier latency on short GEMV / TinyGEMM dispatches while sleeping cleanly between
//!   utterances for audiobook battery life.

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::topology::DeviceProfile;

thread_local! {
    // Identity only. The pointer is never dereferenced.
    static ACTIVE_POOL: Cell<*const SharedPool> = const { Cell::new(std::ptr::null()) };
}

fn in_callback(pool: &SharedPool, f: impl FnOnce()) {
    struct Reset(*const SharedPool);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_POOL.set(self.0);
        }
    }
    let _reset = Reset(ACTIVE_POOL.replace(pool));
    f();
}

/// Default active spin iterations (~12k pause cycles ≈ 150–250 µs on mobile/desktop CPUs)
/// before background workers park on `Condvar` for rapid C-state entry & audiobook battery savings.
const DEFAULT_SPIN_ITERS: usize = 12_000;

/// Execution cluster role for worker affinity selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterRole {
    /// Steady-state Perf cluster (e.g. 6×Perf on SM8750) for cool Batch=4 AR decoding.
    PerfSteady,
    /// Prime cluster (e.g. 2×Prime on SM8750) for burst Prefill / TTFA.
    PrimeBurst,
    /// Dedicated cores for asynchronous Code2Wav Vocoder overlapping AR.
    VocoderAsync,
    /// All non-little cores (e.g. Prime + Perf combined).
    AllNonLittle,
}

/// Attempt to pin the current OS thread to a single logical CPU core ID.
/// Returns `true` if `sched_setaffinity` succeeded.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pin_current_thread_to_core(core_id: usize) -> bool {
    // Safety: standard Linux/Android `cpu_set_t` and `sched_setaffinity(0, ...)` call.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if core_id >= libc::CPU_SETSIZE as usize {
            return false;
        }
        libc::CPU_SET(core_id, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn pin_current_thread_to_core(_core_id: usize) -> bool {
    false
}

/// Read back the current thread's CPU affinity mask on Linux/Android (for verification).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn current_thread_affinity() -> Vec<usize> {
    let mut out = Vec::new();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &set) {
                    out.push(cpu);
                }
            }
        }
    }
    out
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn current_thread_affinity() -> Vec<usize> {
    Vec::new()
}

type JobFn = unsafe fn(*const (), usize, usize);

#[repr(align(64))]
struct CachePadded<T>(T);

struct JobDesc {
    func: Option<JobFn>,
    ctx: *const (),
    total_items: usize,
    grain: usize,
    active_workers: usize,
}

struct SharedPool {
    /// Monotonic dispatch epoch bumped by the caller on each `parallel_for` or shutdown.
    epoch: CachePadded<AtomicUsize>,
    /// Set to `true` by `Drop` prior to bumping `epoch`.
    shutdown: CachePadded<AtomicBool>,
    /// Count of background workers that have completed the current epoch.
    done_count: CachePadded<AtomicUsize>,
    /// Count of background workers currently parked (or entering park) on `wake_cv`.
    parked_workers: CachePadded<AtomicUsize>,
    /// Diagnostic counter of cold-path `Mutex+Condvar` wakeups performed by callers.
    cold_wakeups: CachePadded<AtomicUsize>,
    /// Lock-free job descriptor synchronized by `epoch` (caller->workers) and `done_count` (workers->caller).
    job: UnsafeCell<JobDesc>,
    affinity_failures: AtomicUsize,
    failed: AtomicBool,
    panic_payloads: Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    /// Cold-path sleep lock/condvar; untouched during active bursts when `parked_workers == 0`.
    park_lock: Mutex<()>,
    wake_cv: Condvar,
    /// Number of spin-loop pause iterations before parking.
    spin_iters: usize,
}

// Safety: `job` is mutated exclusively by the serialized caller while all background workers
// have acknowledged the previous epoch (`done_count == num_bg`) and before publishing the next
// `epoch` (`SeqCst`). Workers only read `job` after observing the new `epoch` (`Acquire`/`SeqCst`)
// and before incrementing `done_count` (`Release`).
unsafe impl Send for SharedPool {}
unsafe impl Sync for SharedPool {}

struct DispatchGuard<'a>(&'a AtomicBool);

impl Drop for DispatchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct EpochWaitGuard<'a> {
    shared: &'a SharedPool,
    expected_done: usize,
}

impl Drop for EpochWaitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let mut spins = 0usize;
        while self.shared.done_count.0.load(Ordering::Acquire) < self.expected_done {
            if spins < self.shared.spin_iters {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

struct WorkerDoneGuard<'a>(&'a AtomicUsize);

impl Drop for WorkerDoneGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Persistent affinity-pinned worker pool for a specific CPU cluster.
pub struct ClusterThreadPool {
    role: ClusterRole,
    core_ids: Vec<usize>,
    shared: Arc<SharedPool>,
    workers: Vec<JoinHandle<()>>,
    /// Lock-free atomic caller serialization flag so concurrent callers never race.
    dispatch_busy: CachePadded<AtomicBool>,
}

impl ClusterThreadPool {
    /// Build a pool sized and pinned according to `DeviceProfile` and `ClusterRole`.
    pub fn for_role(
        profile: &DeviceProfile,
        role: ClusterRole,
        max_threads: Option<usize>,
    ) -> Self {
        let mut cores = match role {
            ClusterRole::PerfSteady => profile.steady_perf_cores(),
            ClusterRole::PrimeBurst => profile.prime_cores(),
            ClusterRole::VocoderAsync => profile.vocoder_worker_cores(),
            ClusterRole::AllNonLittle => profile.all_non_little_cores(),
        };
        if let Some(limit) = max_threads {
            cores.truncate(limit.max(1));
        }
        if cores.is_empty() {
            cores.push(0);
        }
        Self::with_cores(role, cores)
    }

    /// Build a pool pinned to explicit physical core IDs.
    /// Core 0 of the slice is used by the calling thread during `parallel_for`,
    /// while `cores[1..]` run persistent pinned background workers.
    pub fn with_cores(role: ClusterRole, core_ids: Vec<usize>) -> Self {
        Self::with_cores_and_spin(role, core_ids, DEFAULT_SPIN_ITERS)
    }

    fn with_cores_and_spin(role: ClusterRole, core_ids: Vec<usize>, spin_iters: usize) -> Self {
        let core_ids = if core_ids.is_empty() {
            vec![0]
        } else {
            core_ids
        };
        let num_bg = core_ids.len().saturating_sub(1);

        let shared = Arc::new(SharedPool {
            epoch: CachePadded(AtomicUsize::new(0)),
            shutdown: CachePadded(AtomicBool::new(false)),
            done_count: CachePadded(AtomicUsize::new(0)),
            parked_workers: CachePadded(AtomicUsize::new(0)),
            cold_wakeups: CachePadded(AtomicUsize::new(0)),
            affinity_failures: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            panic_payloads: Mutex::new(Vec::new()),
            job: UnsafeCell::new(JobDesc {
                func: None,
                ctx: std::ptr::null(),
                total_items: 0,
                grain: 1,
                active_workers: 0,
            }),
            park_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            spin_iters,
        });

        let mut workers = Vec::with_capacity(num_bg);
        for worker_idx in 0..num_bg {
            let core_id = core_ids[worker_idx + 1];
            let pool = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("voice-{role:?}-c{core_id}"))
                .spawn(move || worker_loop(worker_idx + 1, core_id, pool))
                .expect("spawn voice worker thread");
            workers.push(handle);
        }

        Self {
            role,
            core_ids,
            shared,
            workers,
            dispatch_busy: CachePadded(AtomicBool::new(false)),
        }
    }

    pub fn role(&self) -> ClusterRole {
        self.role
    }

    pub fn num_threads(&self) -> usize {
        self.core_ids.len()
    }

    pub fn core_ids(&self) -> &[usize] {
        &self.core_ids
    }

    /// Workers that could not pin and retained their inherited OS affinity.
    pub fn affinity_failures(&self) -> usize {
        self.shared.affinity_failures.load(Ordering::Relaxed)
    }

    fn check_health(&self) {
        assert!(
            !self.shared.failed.load(Ordering::Acquire),
            "voice worker pool poisoned by callback panic"
        );
    }

    /// Number of background workers currently parked in idle sleep.
    pub fn parked_workers(&self) -> usize {
        self.shared.parked_workers.0.load(Ordering::Acquire)
    }

    /// Total cold-path `Mutex+Condvar` wakeups issued by this pool (0 during active bursts).
    pub fn cold_wakeups(&self) -> usize {
        self.shared.cold_wakeups.0.load(Ordering::Relaxed)
    }

    #[inline]
    fn acquire_dispatch_lock(&self) -> DispatchGuard<'_> {
        let mut spins = 0usize;
        while self
            .dispatch_busy
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if spins < 1024 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        DispatchGuard(&self.dispatch_busy.0)
    }

    /// Execute `f(start, end)` in parallel across `[0, total_items)` in multiples of `grain`.
    /// Same-pool recursion runs locally. A worker panic is resumed on the caller
    /// after the barrier, and subsequent dispatches panic before publishing work.
    /// Every chunk `[start, end)` satisfies `start % grain == 0` (ideal for KleidiAI `n_step` tiles!).
    pub fn parallel_for<F>(&self, total_items: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.check_health();
        if total_items == 0 {
            return;
        }
        let grain = grain.max(1);
        let n_threads = self.core_ids.len();
        let total_tiles = total_items.div_ceil(grain);
        let active = ACTIVE_POOL.get();
        if std::ptr::eq(active, Arc::as_ptr(&self.shared)) || n_threads <= 1 || total_tiles <= 1 {
            in_callback(&self.shared, || f(0, total_items));
            return;
        }

        let num_bg = n_threads - 1;
        let _dispatch_guard = if active.is_null() {
            self.acquire_dispatch_lock()
        } else if self
            .dispatch_busy
            .0
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            DispatchGuard(&self.dispatch_busy.0)
        } else {
            // A nested call must never block on an ancestor or a cross-pool cycle.
            in_callback(&self.shared, || f(0, total_items));
            return;
        };
        self.check_health(); // another caller may have failed while we waited
        let active_threads = n_threads.min(total_tiles);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let func = &*(ctx as *const F);
            func(start, end);
        }

        let ctx_ptr = (&f as *const F) as *const ();

        // Safety: `_dispatch_guard` serializes callers, and the previous epoch waited until
        // all `num_bg` background workers finished reading `job` (`done_count == num_bg`).
        unsafe {
            let job = &mut *self.shared.job.get();
            job.func = Some(trampoline::<F>);
            job.ctx = ctx_ptr;
            job.total_items = total_items;
            job.grain = grain;
            job.active_workers = active_threads;
        }

        self.shared.done_count.0.store(0, Ordering::Relaxed);
        let next_epoch = self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        // SeqCst pairs with worker's `parked_workers.fetch_add(1, SeqCst)` + `epoch.load(SeqCst)`
        // to eliminate missed wakeups without taking any lock on the active hot path.
        self.shared.epoch.0.store(next_epoch, Ordering::SeqCst);

        // Cold-path wakeup ONLY if at least one worker parked after idle timeout.
        if self.shared.parked_workers.0.load(Ordering::SeqCst) > 0 {
            self.shared.cold_wakeups.0.fetch_add(1, Ordering::Relaxed);
            let _guard = self.shared.park_lock.lock().expect("pool park lock");
            self.shared.wake_cv.notify_all();
        }

        // Wait guard guarantees all background workers finish reading `ctx_ptr` before return/unwind.
        let _wait_guard = EpochWaitGuard {
            shared: &self.shared,
            expected_done: num_bg,
        };

        // Caller thread executes slice 0 immediately (zero handoff latency!).
        if let Some((start, end)) = compute_slice(0, active_threads, total_items, grain) {
            in_callback(&self.shared, || f(start, end));
        }
        // No worker may still borrow f when the original panic is resumed.
        drop(_wait_guard);
        if self.shared.failed.load(Ordering::Acquire) {
            let payload = self.shared.panic_payloads.lock().unwrap().remove(0);
            resume_unwind(payload);
        }
    }
}

impl Drop for ClusterThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.0.store(true, Ordering::SeqCst);
        let next_epoch = self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.epoch.0.store(next_epoch, Ordering::SeqCst);
        {
            let _guard = self.shared.park_lock.lock().expect("pool shutdown lock");
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
fn compute_slice(
    worker_id: usize,
    active_workers: usize,
    total_items: usize,
    grain: usize,
) -> Option<(usize, usize)> {
    if worker_id >= active_workers {
        return None;
    }
    let total_tiles = total_items.div_ceil(grain);
    let base_tiles = total_tiles / active_workers;
    let rem_tiles = total_tiles % active_workers;
    let start_tile = worker_id * base_tiles + worker_id.min(rem_tiles);
    let my_tiles = base_tiles + usize::from(worker_id < rem_tiles);
    if my_tiles == 0 {
        return None;
    }
    let start = start_tile * grain;
    let end = (start_tile + my_tiles)
        .saturating_mul(grain)
        .min(total_items);
    if start < end {
        Some((start, end))
    } else {
        None
    }
}

fn worker_loop(worker_id: usize, core_id: usize, shared: Arc<SharedPool>) {
    if !pin_current_thread_to_core(core_id) {
        shared.affinity_failures.fetch_add(1, Ordering::Relaxed);
    }
    let mut seen_epoch = 0usize;

    loop {
        // 1. Hot lock-free spin phase (~60k pause cycles ≈ 1–2 ms) for consecutive micro-loop matmuls
        let mut observed = shared.epoch.0.load(Ordering::Acquire);
        if observed == seen_epoch {
            for _ in 0..shared.spin_iters {
                std::hint::spin_loop();
                observed = shared.epoch.0.load(Ordering::Acquire);
                if observed != seen_epoch {
                    break;
                }
            }
        }

        // 2. Cold park phase for audiobook idle battery savings (zero CPU usage when idle)
        if observed == seen_epoch {
            let mut guard = shared.park_lock.lock().expect("worker park lock");
            shared.parked_workers.0.fetch_add(1, Ordering::SeqCst);
            loop {
                observed = shared.epoch.0.load(Ordering::SeqCst);
                if observed != seen_epoch || shared.shutdown.0.load(Ordering::Acquire) {
                    break;
                }
                guard = shared.wake_cv.wait(guard).expect("worker cv wait");
            }
            shared.parked_workers.0.fetch_sub(1, Ordering::Release);
            drop(guard);
        }

        if shared.shutdown.0.load(Ordering::Acquire) {
            return;
        }

        seen_epoch = observed;
        let _done_guard = WorkerDoneGuard(&shared.done_count.0);

        // Safety: `epoch` Acquire/SeqCst load synchronizes-with caller's SeqCst store after writing `job`.
        // Caller stays blocked in `EpochWaitGuard` until all `num_bg` workers drop `_done_guard`.
        let (func, ctx, total_items, grain, active_workers) = unsafe {
            let job = &*shared.job.get();
            (
                job.func,
                job.ctx,
                job.total_items,
                job.grain,
                job.active_workers,
            )
        };

        if worker_id < active_workers {
            if let (Some(f), Some((start, end))) = (
                func,
                compute_slice(worker_id, active_workers, total_items, grain),
            ) {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    in_callback(&shared, || unsafe { f(ctx, start, end) });
                }));
                if let Err(payload) = result {
                    // Publish before WorkerDoneGuard acknowledges this epoch. Never
                    // drop arbitrary user panic payloads on a persistent worker.
                    shared.panic_payloads.lock().unwrap().push(payload);
                    shared.failed.store(true, Ordering::Release);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    #[test]
    fn parallel_for_preserves_grain_alignment_and_exact_coverage() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let n = 1024usize;
        let grain = 16usize;
        let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();

        pool.parallel_for(n, grain, |start, end| {
            assert_eq!(start % grain, 0);
            assert!(end <= n);
            for i in start..end {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });

        for h in &hits {
            assert_eq!(h.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn worker_affinity_pinning_runs_cleanly_on_linux() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let observed = AtomicUsize::new(0);
        pool.parallel_for(64, 16, |start, end| {
            observed.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(observed.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn hot_burst_uses_zero_mutex_wakeups_and_parks_cleanly_on_idle() {
        // Use a generous spin window here so parallel `cargo test` OS scheduling jitter cannot
        // spuriously expire the spin timer mid-burst; production default is `DEFAULT_SPIN_ITERS` (60k).
        let pool = ClusterThreadPool::with_cores_and_spin(
            ClusterRole::PerfSteady,
            vec![0, 1, 2, 3],
            500_000,
        );
        // Warmup dispatch so all background workers are active and spinning.
        pool.parallel_for(128, 16, |_, _| {});
        let wakeups_after_warmup = pool.cold_wakeups();

        // Simulate 240 consecutive Code Predictor matmuls (2 full frames) in a tight hot burst.
        let total = AtomicUsize::new(0);
        for _ in 0..240 {
            pool.parallel_for(256, 16, |start, end| {
                total.fetch_add(end - start, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 240 * 256);
        assert_eq!(
            pool.cold_wakeups(),
            wakeups_after_warmup,
            "hot burst must incur zero Mutex/Condvar wakeups"
        );

        // Now test idle parking with a short-spin pool.
        let idle_pool =
            ClusterThreadPool::with_cores_and_spin(ClusterRole::PerfSteady, vec![0, 1, 2, 3], 64);
        idle_pool.parallel_for(128, 16, |_, _| {});
        // Wait briefly for all 3 background workers to exhaust 64 spins and park on Condvar.
        for _ in 0..100 {
            if idle_pool.parked_workers() == 3 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            idle_pool.parked_workers(),
            3,
            "all background workers must park cleanly when idle"
        );

        // Dispatch after parking must cleanly wake all workers and compute exact coverage.
        let after_wake = AtomicUsize::new(0);
        idle_pool.parallel_for(256, 16, |start, end| {
            after_wake.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(after_wake.load(Ordering::Relaxed), 256);
        assert!(idle_pool.cold_wakeups() >= 1);
    }

    #[test]
    fn concurrent_callers_partial_tiles_and_rapid_drop_never_deadlock() {
        let pool = Arc::new(ClusterThreadPool::with_cores_and_spin(
            ClusterRole::PerfSteady,
            vec![0, 1, 2, 3, 4, 5],
            128,
        ));
        let mut callers = Vec::new();
        for t in 0..4usize {
            let p = Arc::clone(&pool);
            callers.push(thread::spawn(move || {
                for iter in 0..80usize {
                    // Mix partial-worker tile counts (2 tiles on 6 threads) and full dispatches.
                    let n = if iter % 3 == 0 { 32 } else { 192 };
                    let sum = AtomicUsize::new(0);
                    p.parallel_for(n, 16, |start, end| {
                        sum.fetch_add((end - start) * (t + 1), Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), n * (t + 1));
                }
            }));
        }
        for c in callers {
            c.join().expect("caller thread ok");
        }
        drop(pool);

        // Rapid create -> park/spin -> drop lifecycle stress test.
        for spin in [0usize, 16, 1024] {
            let p = ClusterThreadPool::with_cores_and_spin(
                ClusterRole::PerfSteady,
                vec![0, 1, 2, 3],
                spin,
            );
            p.parallel_for(64, 16, |_, _| {});
            drop(p);
        }
    }

    #[test]
    fn worker_panic_propagates_and_poison_rejects_waiters() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, usize::MAX]);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(2, 1, |start, _| {
                if start != 0 {
                    panic!("worker sentinel");
                }
            })
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"worker sentinel")
        );
        assert_eq!(pool.affinity_failures(), 1);
        for n in [1, 2] {
            assert!(catch_unwind(AssertUnwindSafe(|| pool.parallel_for(n, 1, |_, _| {}))).is_err());
        }
    }

    #[test]
    fn same_pool_recursion_runs_on_caller_and_worker_locally() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let hits = AtomicUsize::new(0);
        pool.parallel_for(2, 1, |_, _| {
            let tid = thread::current().id();
            pool.parallel_for(64, 8, |start, end| {
                assert_eq!(tid, thread::current().id());
                assert_eq!((start, end), (0, 64));
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(hits.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn queued_caller_observes_worker_failure_before_dispatch() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let barrier = std::sync::Barrier::new(2);
        let ran = AtomicBool::new(false);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                barrier.wait();
                catch_unwind(AssertUnwindSafe(|| {
                    pool.parallel_for(2, 1, |_, _| {
                        ran.store(true, Ordering::Relaxed);
                    })
                }))
                .is_err()
            });
            let dispatch = catch_unwind(AssertUnwindSafe(|| {
                pool.parallel_for(2, 1, |start, _| {
                    if start != 0 {
                        barrier.wait();
                        // Allow the other caller to contend for this dispatch.
                        thread::sleep(Duration::from_millis(5));
                        panic!("background failure");
                    }
                })
            }));
            assert!(dispatch.is_err());
            assert!(waiter.join().unwrap());
        });
        assert!(!ran.load(Ordering::Relaxed));
    }
}
