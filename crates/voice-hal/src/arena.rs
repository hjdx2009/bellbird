//! Cache-line aligned zero-allocation `StaticArena` for hot inference paths.
//!
//! Eliminates `malloc`/`free` jitter and heap fragmentation inside Talker,
//! 5-layer Code Predictor (15 steps/frame), and Code2Wav scratch workspaces.
//!
//! Uses monotonic bump allocation via `Cell<usize>` (`&self`) so multiple disjoint
//! mutable buffers can coexist in the same scope, while `reset(&mut self)` and
//! `restore(&mut self, cp)` require `&mut self` so the borrow checker statically
//! guarantees no slice can outlive a reset/restore!

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::Cell;
use std::ptr::NonNull;

const CACHE_LINE_ALIGN: usize = 64;

/// 64-byte aligned bump arena with O(1) reset & scoped checkpoint/restore.
pub struct StaticArena {
    ptr: NonNull<u8>,
    capacity: usize,
    offset: Cell<usize>,
}

// Safety: `StaticArena` owns a disjoint heap allocation; `Cell<usize>` keeps it `!Sync`
// so single-owner thread transfers (`Send`) are sound.
unsafe impl Send for StaticArena {}

impl StaticArena {
    /// Allocate a 64-byte aligned static arena of at least `capacity_bytes`.
    pub fn new(capacity_bytes: usize) -> Self {
        let cap = align_up(capacity_bytes.max(CACHE_LINE_ALIGN), CACHE_LINE_ALIGN);
        let layout = Layout::from_size_align(cap, CACHE_LINE_ALIGN).expect("valid arena layout");
        // Safety: `cap > 0` and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("OOM allocating StaticArena");
        Self {
            ptr,
            capacity: cap,
            offset: Cell::new(0),
        }
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.capacity - self.offset.get()
    }

    #[inline]
    pub fn checkpoint(&self) -> usize {
        self.offset.get()
    }

    /// Rewind the arena to a previous checkpoint. Requires `&mut self` so no live
    /// slices borrowed from the arena can exist across the rewind.
    #[inline]
    pub fn restore(&mut self, checkpoint: usize) {
        debug_assert!(checkpoint <= self.offset.get());
        self.offset.set(checkpoint);
    }

    #[inline]
    pub fn reset(&mut self) {
        self.offset.set(0);
    }

    /// Allocate a 64-byte aligned mutable byte slice from the arena without heap allocation.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_bytes(&self, len: usize) -> &mut [u8] {
        let start = align_up(self.offset.get(), CACHE_LINE_ALIGN);
        let end = start.checked_add(len).expect("StaticArena overflow");
        assert!(
            end <= self.capacity,
            "StaticArena exhausted: needed {end} bytes, capacity {} bytes",
            self.capacity
        );
        self.offset.set(end);
        // Safety: `[start, end)` is strictly monotonic and disjoint from all prior allocations
        // until a `&mut self` `reset`/`restore`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(start), len) }
    }

    /// Allocate a transient 64-byte aligned buffer for the duration of closure `f`,
    /// automatically rewinding the bump pointer when `f` returns.
    pub fn with_temp_bytes<R>(&self, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let cp = self.offset.get();
        let buf = self.alloc_bytes(len);
        let res = f(buf);
        // Safety: `buf` is no longer accessible after `f` returns, and `StaticArena` is `!Sync`.
        self.offset.set(cp);
        res
    }

    /// Allocate a 64-byte aligned mutable `f32` slice.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_f32(&self, len: usize) -> &mut [f32] {
        let byte_len = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("f32 byte length overflow");
        let bytes = self.alloc_bytes(byte_len);
        // Safety: 64-byte aligned pointer satisfies `f32` (4-byte) alignment and length matches.
        unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut f32, len) }
    }

    /// Allocate a 64-byte aligned zeroed `f32` slice.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_f32_zeroed(&self, len: usize) -> &mut [f32] {
        let s = self.alloc_f32(len);
        s.fill(0.0);
        s
    }
}

impl Drop for StaticArena {
    fn drop(&mut self) {
        let layout =
            Layout::from_size_align(self.capacity, CACHE_LINE_ALIGN).expect("valid arena layout");
        // Safety: matches `alloc_zeroed` layout in `Self::new`.
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_enforces_64_byte_alignment_and_zero_leak_checkpoint() {
        let mut arena = StaticArena::new(4096);
        let cp = arena.checkpoint();
        {
            let a = arena.alloc_f32_zeroed(17);
            let b = arena.alloc_bytes(33);
            assert_eq!((a.as_ptr() as usize) % 64, 0);
            assert_eq!((b.as_ptr() as usize) % 64, 0);
            a[0] = 3.5;
            b[0] = 7;
            assert!(arena.used_bytes() >= 128);
            arena.with_temp_bytes(256, |tmp| {
                assert_eq!((tmp.as_ptr() as usize) % 64, 0);
                tmp[0] = 42;
            });
        }
        arena.restore(cp);
        assert_eq!(arena.used_bytes(), 0);
    }
}
