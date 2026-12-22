// Copyright (C) 2026 The Android Open Source Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Lock-free SPSC shared-memory ring buffer for THP touch frames (`libthp_shm_ring`).
//!
//! ABI matches `include/thp_shm_ring.h` byte-for-byte.

#![cfg_attr(not(test), no_std)]
#![allow(missing_docs)]

use core::mem::{align_of, offset_of, size_of};
use core::ptr::NonNull;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

// =========================================================================
// ABI Constants (MUST match include/thp_shm_ring.h byte-for-byte)
// =========================================================================

pub const THP_SHM_MAGIC: u32 = 0x5448_5053; // "THPS"
pub const THP_SHM_VERSION: u32 = 1;
pub const THP_SHM_CAP: usize = 2048;
pub const THP_SHM_MASK: usize = 2047;
pub const THP_SHM_URGENT_RESERVE: usize = 64;
pub const THP_SHM_MAX_POINTS: usize = 10;
pub const THP_SHM_MMAP_BYTES: usize = 790_528; // 193 * 4096 bytes

// ThpShmPoint::action
pub const THP_SHM_ACTION_NONE: u8 = 0;
pub const THP_SHM_ACTION_DOWN: u8 = 1;
pub const THP_SHM_ACTION_MOVE: u8 = 2;
pub const THP_SHM_ACTION_UP: u8 = 3;
pub const THP_SHM_ACTION_CANCEL: u8 = 4;

// ThpShmPoint::tool_type
pub const THP_SHM_TOOL_FINGER: u8 = 0;
pub const THP_SHM_TOOL_PALM: u8 = 1;

// ThpShmSlot::flags
pub const THP_SHM_SLOT_FLAG_URGENT_EDGE: u16 = 1 << 0;
pub const THP_SHM_SLOT_FLAG_FOD: u16 = 1 << 1;

// ThpShmHeader::flags
pub const THP_SHM_HEADER_FLAG_ACTIVE: u32 = 1 << 0;
pub const THP_SHM_HEADER_FLAG_SUSPENDED: u32 = 1 << 1;

// ThpShmHeader::active_profile
pub const THP_SHM_PROFILE_BALANCED: u32 = 0;
pub const THP_SHM_PROFILE_FPS: u32 = 1;
pub const THP_SHM_PROFILE_MOBA: u32 = 2;

// =========================================================================
// ABI Structures
// =========================================================================

/// Single touch contact point (exact 32 bytes, 8-byte aligned).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThpShmPoint {
    pub slot: u8,
    pub action: u8,
    pub tool_type: u8,
    pub flags: u8,
    pub tracking_id: i32,
    pub x: i32,
    pub y: i32,
    pub major: u16,
    pub minor: u16,
    pub pressure: u16,
    pub orientation: i16,
    pub reserved: u32,
}

/// Single ring buffer frame slot (exact 384 bytes = 6 cache lines).
#[repr(C, align(64))]
pub struct ThpShmSlot {
    pub seq: AtomicU64,
    pub ts_ns: u64,
    pub count: u16,
    pub flags: u16,
    pub sub_step: u16,
    pub reserved: u16,
    pub points: [ThpShmPoint; THP_SHM_MAX_POINTS],
    pub _pad: [u8; 40],
}

/// Ring buffer header (exact 192 bytes = 3 cache lines).
#[repr(C, align(64))]
pub struct ThpShmHeader {
    // Cache line 0 (+0)
    pub magic: u32,
    pub version: u32,
    pub capacity: u32,
    pub slot_bytes: u32,
    pub generation: u32,
    pub target_rate_hz: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub flags: u32,
    pub active_profile: u32,
    pub _pad0: [u8; 24],

    // Cache line 1 (+64, producer)
    pub write_seq: AtomicU64,
    pub drop_count: AtomicU64,
    pub _pad1: [u8; 48],

    // Cache line 2 (+128, consumer)
    pub read_seq: AtomicU64,
    pub consumer_sleeping: AtomicU32,
    pub consumer_attached: AtomicU32,
    pub consumer_heartbeat_ns: AtomicU64,
    pub _pad2: [u8; 40],
}

/// Complete shared-memory SPSC ring buffer (exact 196,800 bytes).
#[repr(C, align(64))]
pub struct ThpShmRing {
    pub header: ThpShmHeader,
    pub slots: [ThpShmSlot; THP_SHM_CAP],
}

// =========================================================================
// Compile-time ABI Assertions
// =========================================================================

const _: () = {
    assert!(size_of::<ThpShmPoint>() == 32);
    assert!(align_of::<ThpShmPoint>() == 8);

    assert!(size_of::<ThpShmSlot>() == 384);
    assert!(align_of::<ThpShmSlot>() == 64);
    assert!(offset_of!(ThpShmSlot, points) == 24);
    assert!(offset_of!(ThpShmSlot, _pad) == 344);

    assert!(size_of::<ThpShmHeader>() == 192);
    assert!(align_of::<ThpShmHeader>() == 64);
    assert!(offset_of!(ThpShmHeader, write_seq) == 64);
    assert!(offset_of!(ThpShmHeader, read_seq) == 128);

    assert!(size_of::<ThpShmRing>() == 786_624);
    assert!(align_of::<ThpShmRing>() == 64);
    assert!(offset_of!(ThpShmRing, slots) == 192);
    assert!(size_of::<ThpShmRing>() <= THP_SHM_MMAP_BYTES);
};

// =========================================================================
// Value Snapshot Type (Zero-Alloc Copy Output for Consumer)
// =========================================================================

/// Plain-data snapshot of a drained [`ThpShmSlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThpShmFrame {
    pub seq: u64,
    pub ts_ns: u64,
    pub count: u16,
    pub flags: u16,
    pub sub_step: u16,
    pub reserved: u16,
    pub points: [ThpShmPoint; THP_SHM_MAX_POINTS],
}

impl ThpShmFrame {
    /// Returns the active slice of touch points (`0..=THP_SHM_MAX_POINTS`).
    #[inline]
    pub fn active_points(&self) -> &[ThpShmPoint] {
        let len = (self.count as usize).min(THP_SHM_MAX_POINTS);
        &self.points[..len]
    }
}

/// Validation errors when attaching to an existing shared-memory ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShmRingError {
    NullPointer,
    MisalignedPointer,
    InvalidMagic(u32),
    UnsupportedVersion(u32),
    InvalidCapacity(u32),
    InvalidSlotBytes(u32),
}

// =========================================================================
// Lock-Free SPSC Producer
// =========================================================================

/// Single-producer handle over a mapped [`ThpShmRing`].
pub struct ShmRingProducer {
    ring: NonNull<ThpShmRing>,
}

// SAFETY: Ownership of `ShmRingProducer` represents exclusive single-producer
// access to the shared-memory ring's producer cache line and unconsumed slots.
unsafe impl Send for ShmRingProducer {}

impl ShmRingProducer {
    /// Zero-initializes a mapped [`ThpShmRing`] and returns a producer handle.
    ///
    /// # Safety
    /// - `ptr` must point to a valid, writable, 64-byte-aligned allocation of at
    ///   least `size_of::<ThpShmRing>()` bytes.
    /// - No other producer or consumer may access `ptr` concurrently during init.
    pub unsafe fn init_in_place(
        ptr: *mut ThpShmRing,
        target_rate_hz: u32,
        max_x: u32,
        max_y: u32,
        generation: u32,
    ) -> Result<Self, ShmRingError> {
        let nn = validate_ptr(ptr)?;
        // SAFETY: Caller guarantees valid writable memory for ThpShmRing.
        unsafe {
            core::ptr::write_bytes(nn.as_ptr(), 0, 1);
            let ring = nn.as_ptr();
            let hdr = &mut (*ring).header;
            hdr.magic = THP_SHM_MAGIC;
            hdr.version = THP_SHM_VERSION;
            hdr.capacity = THP_SHM_CAP as u32;
            hdr.slot_bytes = size_of::<ThpShmSlot>() as u32;
            hdr.generation = generation;
            hdr.target_rate_hz = target_rate_hz;
            hdr.max_x = max_x;
            hdr.max_y = max_y;
            hdr.flags = THP_SHM_HEADER_FLAG_ACTIVE;
            hdr.active_profile = THP_SHM_PROFILE_BALANCED;
            hdr.write_seq.store(0, Ordering::Relaxed);
            hdr.drop_count.store(0, Ordering::Relaxed);
            hdr.read_seq.store(0, Ordering::Relaxed);
            hdr.consumer_sleeping.store(0, Ordering::Relaxed);
            hdr.consumer_attached.store(0, Ordering::Relaxed);
            hdr.consumer_heartbeat_ns.store(0, Ordering::Relaxed);
        }
        fence(Ordering::SeqCst);
        Ok(Self { ring: nn })
    }

    /// Wraps an already-initialized [`ThpShmRing`] as the single producer.
    ///
    /// # Safety
    /// - `ptr` must point to a valid, 64-byte-aligned, initialized `ThpShmRing`
    ///   that outlives this handle.
    /// - Only one `ShmRingProducer` may exist for a given ring at a time.
    pub unsafe fn from_raw(ptr: *mut ThpShmRing) -> Result<Self, ShmRingError> {
        let nn = validate_ptr(ptr)?;
        // SAFETY: Pointer is non-null, aligned, and caller guarantees initialized ring.
        unsafe { validate_header(&(*nn.as_ptr()).header)? };
        Ok(Self { ring: nn })
    }

    #[inline]
    fn ring(&self) -> &ThpShmRing {
        // SAFETY: Ring memory outlives self; shared fields use atomics or SPSC protocol.
        unsafe { self.ring.as_ref() }
    }

    /// Lock-free push of a touch frame into the ring.
    ///
    /// Returns `true` if published, or `false` if the ring is full (incrementing
    /// `header.drop_count`). Points beyond [`THP_SHM_MAX_POINTS`] are clamped.
    #[inline]
    pub fn try_push(
        &mut self,
        ts_ns: u64,
        flags: u16,
        sub_step: u16,
        points: &[ThpShmPoint],
    ) -> bool {
        let ring = self.ring();
        let w = ring.header.write_seq.load(Ordering::Relaxed);
        let r = ring.header.read_seq.load(Ordering::Acquire);

        let limit = if (flags & THP_SHM_SLOT_FLAG_URGENT_EDGE) != 0 {
            THP_SHM_CAP as u64
        } else {
            (THP_SHM_CAP - THP_SHM_URGENT_RESERVE) as u64
        };
        if w.wrapping_sub(r) >= limit {
            let drops = ring.header.drop_count.load(Ordering::Relaxed);
            ring.header
                .drop_count
                .store(drops.wrapping_add(1), Ordering::Relaxed);
            return false;
        }

        let count = points.len().min(THP_SHM_MAX_POINTS);
        let idx = (w as usize) & THP_SHM_MASK;
        let next_seq = w.wrapping_add(1);

        // SAFETY: Single producer owns slot `idx` while `w - r < THP_SHM_CAP`
        // and until `slot.seq` and `write_seq` are released.
        unsafe {
            let slot_ptr = core::ptr::addr_of_mut!((*self.ring.as_ptr()).slots[idx]);
            core::ptr::addr_of_mut!((*slot_ptr).ts_ns).write(ts_ns);
            core::ptr::addr_of_mut!((*slot_ptr).count).write(count as u16);
            core::ptr::addr_of_mut!((*slot_ptr).flags).write(flags);
            core::ptr::addr_of_mut!((*slot_ptr).sub_step).write(sub_step);
            core::ptr::addr_of_mut!((*slot_ptr).reserved).write(0);
            if count > 0 {
                let dst = core::ptr::addr_of_mut!((*slot_ptr).points) as *mut ThpShmPoint;
                core::ptr::copy_nonoverlapping(points.as_ptr(), dst, count);
            }
            (*slot_ptr).seq.store(next_seq, Ordering::Release);
        }

        ring.header.write_seq.store(next_seq, Ordering::Release);
        true
    }

    /// Wake-coalescing check to call after a successful [`Self::try_push`].
    ///
    /// Pairs a `SeqCst` fence with the consumer's sleep-preparation fence so
    /// wakeups cannot be lost, and atomically transitions `consumer_sleeping`
    /// from `1 -> 0` so a burst of pushes wakes the consumer at most once.
    #[inline]
    pub fn should_wake_consumer(&self) -> bool {
        fence(Ordering::SeqCst);
        let sleeping = &self.ring().header.consumer_sleeping;
        if sleeping.load(Ordering::Relaxed) == 0 {
            return false;
        }
        sleeping
            .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }

    /// Returns total frames dropped due to a full ring.
    #[inline]
    pub fn drop_count(&self) -> u64 {
        self.ring().header.drop_count.load(Ordering::Relaxed)
    }

    /// Returns the producer's current `write_seq`.
    #[inline]
    pub fn write_seq(&self) -> u64 {
        self.ring().header.write_seq.load(Ordering::Relaxed)
    }

    /// Returns whether a consumer currently marks itself attached.
    #[inline]
    pub fn is_consumer_attached(&self) -> bool {
        self.ring().header.consumer_attached.load(Ordering::Acquire) != 0
    }

    /// Returns the consumer's last reported heartbeat timestamp (ns).
    #[inline]
    pub fn consumer_heartbeat_ns(&self) -> u64 {
        self.ring()
            .header
            .consumer_heartbeat_ns
            .load(Ordering::Acquire)
    }
}

// =========================================================================
// Lock-Free SPSC Consumer
// =========================================================================

/// Single-consumer handle over a mapped [`ThpShmRing`].
pub struct ShmRingConsumer {
    ring: NonNull<ThpShmRing>,
}

// SAFETY: Ownership of `ShmRingConsumer` represents exclusive single-consumer
// access to the shared-memory ring's consumer cache line.
unsafe impl Send for ShmRingConsumer {}

impl ShmRingConsumer {
    /// Attaches to an initialized [`ThpShmRing`] as the single consumer.
    ///
    /// # Safety
    /// - `ptr` must point to a valid, 64-byte-aligned, initialized `ThpShmRing`
    ///   that outlives this handle.
    /// - Only one `ShmRingConsumer` may exist for a given ring at a time.
    pub unsafe fn from_raw(ptr: *mut ThpShmRing) -> Result<Self, ShmRingError> {
        let nn = validate_ptr(ptr)?;
        // SAFETY: Pointer is non-null, aligned, and caller guarantees initialized ring.
        unsafe { validate_header(&(*nn.as_ptr()).header)? };
        Ok(Self { ring: nn })
    }

    #[inline]
    fn ring(&self) -> &ThpShmRing {
        // SAFETY: Ring memory outlives self.
        unsafe { self.ring.as_ref() }
    }

    /// Drains up to `out.len()` published frames into `out` without allocating.
    ///
    /// Returns the number of frames written into `out`.
    #[inline]
    pub fn drain_batch(&mut self, out: &mut [ThpShmFrame]) -> usize {
        if out.is_empty() {
            return 0;
        }

        let ring = self.ring();
        let mut r = ring.header.read_seq.load(Ordering::Relaxed);
        let w = ring.header.write_seq.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r) as usize;
        if avail == 0 {
            return 0;
        }

        let to_read = avail.min(out.len()).min(THP_SHM_CAP);
        let mut drained = 0usize;

        while drained < to_read {
            let expected_seq = r.wrapping_add(1);
            let idx = (r as usize) & THP_SHM_MASK;
            let slot = &ring.slots[idx];

            if slot.seq.load(Ordering::Acquire) != expected_seq {
                break;
            }

            let count = (slot.count as usize).min(THP_SHM_MAX_POINTS);
            let dst = &mut out[drained];
            dst.seq = expected_seq;
            dst.ts_ns = slot.ts_ns;
            dst.count = count as u16;
            dst.flags = slot.flags;
            dst.sub_step = slot.sub_step;
            dst.reserved = slot.reserved;
            if count > 0 {
                dst.points[..count].copy_from_slice(&slot.points[..count]);
            }

            r = expected_seq;
            drained += 1;
        }

        if drained > 0 {
            ring.header.read_seq.store(r, Ordering::Release);
        }
        drained
    }

    /// Pops a single frame if available.
    #[inline]
    pub fn try_pop(&mut self) -> Option<ThpShmFrame> {
        let mut frame = ThpShmFrame::default();
        if self.drain_batch(core::slice::from_mut(&mut frame)) == 1 {
            Some(frame)
        } else {
            None
        }
    }

    /// Prepares the consumer to enter a blocking wait (e.g. `epoll`/`eventfd`).
    ///
    /// Sets `consumer_sleeping = 1`, executes a `SeqCst` fence, and re-checks
    /// whether new frames arrived. Returns `true` if the ring is still empty
    /// and it is safe to sleep; returns `false` (and clears `consumer_sleeping`)
    /// if frames are ready to drain immediately.
    #[inline]
    pub fn prepare_sleep(&self) -> bool {
        let hdr = &self.ring().header;
        hdr.consumer_sleeping.store(1, Ordering::Release);
        fence(Ordering::SeqCst);

        let r = hdr.read_seq.load(Ordering::Relaxed);
        let w = hdr.write_seq.load(Ordering::Acquire);
        if w != r {
            hdr.consumer_sleeping.store(0, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Clears the `consumer_sleeping` flag after waking up.
    #[inline]
    pub fn clear_sleeping(&self) {
        self.ring()
            .header
            .consumer_sleeping
            .store(0, Ordering::Relaxed);
    }

    /// Marks the consumer as attached or detached.
    #[inline]
    pub fn set_attached(&self, attached: bool) {
        self.ring()
            .header
            .consumer_attached
            .store(u32::from(attached), Ordering::Release);
    }

    /// Updates the consumer heartbeat timestamp (monotonic ns).
    #[inline]
    pub fn update_heartbeat(&self, now_ns: u64) {
        self.ring()
            .header
            .consumer_heartbeat_ns
            .store(now_ns, Ordering::Release);
    }

    /// Returns the number of unread frames currently queued.
    #[inline]
    pub fn pending(&self) -> usize {
        let hdr = &self.ring().header;
        let r = hdr.read_seq.load(Ordering::Relaxed);
        let w = hdr.write_seq.load(Ordering::Acquire);
        w.wrapping_sub(r) as usize
    }

    /// Returns the consumer's current `read_seq`.
    #[inline]
    pub fn read_seq(&self) -> u64 {
        self.ring().header.read_seq.load(Ordering::Relaxed)
    }

    /// Returns the producer's `drop_count`.
    #[inline]
    pub fn drop_count(&self) -> u64 {
        self.ring().header.drop_count.load(Ordering::Acquire)
    }

    /// Returns a shared reference to the ring header metadata.
    #[inline]
    pub fn header(&self) -> &ThpShmHeader {
        &self.ring().header
    }
}

// =========================================================================
// Internal Validation Helpers
// =========================================================================

#[inline]
fn validate_ptr(ptr: *mut ThpShmRing) -> Result<NonNull<ThpShmRing>, ShmRingError> {
    let nn = NonNull::new(ptr).ok_or(ShmRingError::NullPointer)?;
    if !(nn.as_ptr() as usize).is_multiple_of(align_of::<ThpShmRing>()) {
        return Err(ShmRingError::MisalignedPointer);
    }
    Ok(nn)
}

#[inline]
fn validate_header(hdr: &ThpShmHeader) -> Result<(), ShmRingError> {
    if hdr.magic != THP_SHM_MAGIC {
        return Err(ShmRingError::InvalidMagic(hdr.magic));
    }
    if hdr.version != THP_SHM_VERSION {
        return Err(ShmRingError::UnsupportedVersion(hdr.version));
    }
    if hdr.capacity != THP_SHM_CAP as u32 {
        return Err(ShmRingError::InvalidCapacity(hdr.capacity));
    }
    if hdr.slot_bytes != size_of::<ThpShmSlot>() as u32 {
        return Err(ShmRingError::InvalidSlotBytes(hdr.slot_bytes));
    }
    Ok(())
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::thread;

    struct OwnedRing {
        ptr: *mut ThpShmRing,
        layout: Layout,
    }

    impl OwnedRing {
        fn new() -> Self {
            let layout = Layout::new::<ThpShmRing>();
            // SAFETY: Layout is non-zero and properly aligned to 64 bytes.
            let ptr = unsafe { alloc_zeroed(layout) as *mut ThpShmRing };
            assert!(!ptr.is_null());
            Self { ptr, layout }
        }

        fn as_mut_ptr(&self) -> *mut ThpShmRing {
            self.ptr
        }
    }

    impl Drop for OwnedRing {
        fn drop(&mut self) {
            // SAFETY: Matches allocation in `OwnedRing::new`.
            unsafe { dealloc(self.ptr as *mut u8, self.layout) };
        }
    }

    fn make_point(slot: u8, action: u8, x: i32, y: i32) -> ThpShmPoint {
        ThpShmPoint {
            slot,
            action,
            tool_type: THP_SHM_TOOL_FINGER,
            flags: 0,
            tracking_id: slot as i32 + 100,
            x,
            y,
            major: 12,
            minor: 10,
            pressure: 512,
            orientation: -15,
            reserved: 0,
        }
    }

    #[test]
    fn abi_layout_matches_contract() {
        assert_eq!(size_of::<ThpShmPoint>(), 32);
        assert_eq!(size_of::<ThpShmSlot>(), 384);
        assert_eq!(size_of::<ThpShmHeader>(), 192);
        assert_eq!(size_of::<ThpShmRing>(), 196_800);
        assert_eq!(THP_SHM_MMAP_BYTES, 49 * 4096);

        assert_eq!(offset_of!(ThpShmHeader, magic), 0);
        assert_eq!(offset_of!(ThpShmHeader, active_profile), 36);
        assert_eq!(offset_of!(ThpShmHeader, write_seq), 64);
        assert_eq!(offset_of!(ThpShmHeader, drop_count), 72);
        assert_eq!(offset_of!(ThpShmHeader, read_seq), 128);
        assert_eq!(offset_of!(ThpShmHeader, consumer_sleeping), 136);
        assert_eq!(offset_of!(ThpShmHeader, consumer_attached), 140);
        assert_eq!(offset_of!(ThpShmHeader, consumer_heartbeat_ns), 144);

        assert_eq!(offset_of!(ThpShmSlot, seq), 0);
        assert_eq!(offset_of!(ThpShmSlot, ts_ns), 8);
        assert_eq!(offset_of!(ThpShmSlot, count), 16);
        assert_eq!(offset_of!(ThpShmSlot, flags), 18);
        assert_eq!(offset_of!(ThpShmSlot, sub_step), 20);
        assert_eq!(offset_of!(ThpShmSlot, reserved), 22);
        assert_eq!(offset_of!(ThpShmSlot, points), 24);
        assert_eq!(offset_of!(ThpShmSlot, _pad), 344);
    }

    #[test]
    fn validation_rejects_null_misaligned_and_bad_header() {
        assert_eq!(
            unsafe { ShmRingConsumer::from_raw(core::ptr::null_mut()) }.err(),
            Some(ShmRingError::NullPointer)
        );

        let ring = OwnedRing::new();
        // Uninitialized header has magic == 0.
        assert_eq!(
            unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()) }.err(),
            Some(ShmRingError::InvalidMagic(0))
        );

        let misaligned = (ring.as_mut_ptr() as usize + 8) as *mut ThpShmRing;
        assert_eq!(
            unsafe { ShmRingConsumer::from_raw(misaligned) }.err(),
            Some(ShmRingError::MisalignedPointer)
        );
    }

    #[test]
    fn basic_push_and_drain_batch() {
        let ring = OwnedRing::new();
        let mut prod = unsafe {
            ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 1280, 2772, 7).unwrap()
        };
        let mut cons = unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()).unwrap() };

        assert_eq!(cons.header().magic, THP_SHM_MAGIC);
        assert_eq!(cons.header().target_rate_hz, 480);
        assert_eq!(cons.header().max_x, 1280);
        assert_eq!(cons.header().max_y, 2772);
        assert_eq!(cons.header().generation, 7);
        assert_eq!(cons.pending(), 0);

        let pts0 = [make_point(0, THP_SHM_ACTION_DOWN, 100, 200)];
        let pts1 = [
            make_point(0, THP_SHM_ACTION_MOVE, 110, 210),
            make_point(1, THP_SHM_ACTION_DOWN, 500, 600),
        ];

        assert!(prod.try_push(1_000, THP_SHM_SLOT_FLAG_URGENT_EDGE, 0, &pts0));
        assert!(prod.try_push(2_000, THP_SHM_SLOT_FLAG_FOD, 1, &pts1));
        assert_eq!(cons.pending(), 2);

        let mut batch = [ThpShmFrame::default(); 4];
        let n = cons.drain_batch(&mut batch);
        assert_eq!(n, 2);
        assert_eq!(cons.pending(), 0);

        assert_eq!(batch[0].seq, 1);
        assert_eq!(batch[0].ts_ns, 1_000);
        assert_eq!(batch[0].flags, THP_SHM_SLOT_FLAG_URGENT_EDGE);
        assert_eq!(batch[0].active_points(), &pts0);

        assert_eq!(batch[1].seq, 2);
        assert_eq!(batch[1].ts_ns, 2_000);
        assert_eq!(batch[1].flags, THP_SHM_SLOT_FLAG_FOD);
        assert_eq!(batch[1].sub_step, 1);
        assert_eq!(batch[1].active_points(), &pts1);
    }

    #[test]
    fn full_ring_drops_and_recovers_across_wraparound() {
        let ring = OwnedRing::new();
        let mut prod = unsafe {
            ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 1280, 2772, 1).unwrap()
        };
        let mut cons = unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()).unwrap() };

        let pt = [make_point(0, THP_SHM_ACTION_MOVE, 42, 84)];

        // Fill all 512 slots.
        for i in 0..THP_SHM_CAP {
            assert!(prod.try_push(i as u64 * 1000, 0, 0, &pt));
        }
        // Next pushes must fail and increment drop_count.
        assert!(!prod.try_push(999_999, 0, 0, &pt));
        assert!(!prod.try_push(999_999, 0, 0, &pt));
        assert_eq!(prod.drop_count(), 2);
        assert_eq!(cons.drop_count(), 2);

        // Drain half (256), push 256 more to exercise wraparound past index 511.
        let mut batch = [ThpShmFrame::default(); 256];
        assert_eq!(cons.drain_batch(&mut batch), 256);
        assert_eq!(batch[0].seq, 1);
        assert_eq!(batch[255].seq, 256);

        for i in 0..256 {
            assert!(prod.try_push((512 + i) as u64 * 1000, 0, 0, &pt));
        }
        assert!(!prod.try_push(0, 0, 0, &pt));
        assert_eq!(prod.drop_count(), 3);

        // Drain remaining 512 in two 256-frame batches.
        assert_eq!(cons.drain_batch(&mut batch), 256);
        assert_eq!(batch[0].seq, 257);
        assert_eq!(batch[255].seq, 512);

        assert_eq!(cons.drain_batch(&mut batch), 256);
        assert_eq!(batch[0].seq, 513);
        assert_eq!(batch[255].seq, 768);
        assert_eq!(cons.pending(), 0);
    }

    #[test]
    fn clamps_excess_points_to_max_points() {
        let ring = OwnedRing::new();
        let mut prod = unsafe {
            ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 1280, 2772, 1).unwrap()
        };
        let mut cons = unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()).unwrap() };

        let too_many = [make_point(0, THP_SHM_ACTION_MOVE, 1, 2); 14];
        assert!(prod.try_push(555, 0, 0, &too_many));
        let frame = cons.try_pop().unwrap();
        assert_eq!(frame.count as usize, THP_SHM_MAX_POINTS);
        assert_eq!(frame.active_points().len(), THP_SHM_MAX_POINTS);
    }

    #[test]
    fn wake_coalescing_transitions_once_per_sleep() {
        let ring = OwnedRing::new();
        let mut prod = unsafe {
            ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 1280, 2772, 1).unwrap()
        };
        let mut cons = unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()).unwrap() };
        let pt = [make_point(0, THP_SHM_ACTION_DOWN, 10, 20)];

        // Consumer awake: producer should not wake.
        assert!(prod.try_push(1, 0, 0, &pt));
        assert!(!prod.should_wake_consumer());

        // Consumer tries to sleep while data is pending: prepare_sleep returns false.
        assert!(!cons.prepare_sleep());
        assert!(cons.try_pop().is_some());

        // Now ring is empty: prepare_sleep returns true.
        assert!(cons.prepare_sleep());

        // Burst of 3 pushes while consumer is sleeping: only the first wakes.
        assert!(prod.try_push(2, 0, 0, &pt));
        assert!(prod.should_wake_consumer());
        assert!(prod.try_push(3, 0, 0, &pt));
        assert!(!prod.should_wake_consumer());
        assert!(prod.try_push(4, 0, 0, &pt));
        assert!(!prod.should_wake_consumer());

        cons.clear_sleeping();
        let mut out = [ThpShmFrame::default(); 8];
        assert_eq!(cons.drain_batch(&mut out), 3);
    }

    #[test]
    fn concurrent_spsc_stress_preserves_order_and_data() {
        const TOTAL: u64 = 100_000;
        let ring = OwnedRing::new();
        let mut prod = unsafe {
            ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 1280, 2772, 1).unwrap()
        };
        let mut cons = unsafe { ShmRingConsumer::from_raw(ring.as_mut_ptr()).unwrap() };

        let producer_thread = thread::spawn(move || {
            for seq in 0..TOTAL {
                let pt = [make_point(
                    (seq % 10) as u8,
                    THP_SHM_ACTION_MOVE,
                    seq as i32,
                    (seq * 2) as i32,
                )];
                while !prod.try_push(seq * 100, (seq & 3) as u16, (seq & 7) as u16, &pt) {
                    thread::yield_now();
                }
                let _ = prod.should_wake_consumer();
            }
        });

        let consumer_thread = thread::spawn(move || {
            cons.set_attached(true);
            let mut batch = [ThpShmFrame::default(); 32];
            let mut received = 0u64;
            while received < TOTAL {
                let n = cons.drain_batch(&mut batch);
                if n == 0 {
                    thread::yield_now();
                    continue;
                }
                for frame in &batch[..n] {
                    assert_eq!(frame.seq, received + 1);
                    assert_eq!(frame.ts_ns, received * 100);
                    assert_eq!(frame.flags, (received & 3) as u16);
                    assert_eq!(frame.sub_step, (received & 7) as u16);
                    assert_eq!(frame.count, 1);
                    assert_eq!(frame.points[0].x, received as i32);
                    assert_eq!(frame.points[0].y, (received * 2) as i32);
                    received += 1;
                }
            }
            cons.update_heartbeat(987_654_321);
            cons.set_attached(false);
        });

        producer_thread.join().unwrap();
        consumer_thread.join().unwrap();
    }
}
