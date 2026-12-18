/*
 * Copyright 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Lock-free shared-memory touch ring consumer (`thp_shm_ring`) with batched
//! ARM64 NEON coordinate transformation.
//!
//! Drains up to `max_frames` published [`thp_shm_ring::ThpShmSlot`] entries in
//! a single acquire/release sweep, packs all active contact coordinates across
//! the sweep into contiguous stack buffers, transforms them in one call to
//! [`crate::neon_coord_transform::transform_coords_batch`], and writes
//! C++-ready [`ShmTouchFrame`] outputs without heap allocation.

use crate::neon_coord_transform::{transform_coords_batch, AffineTransform2D};
use thp_shm_ring::{ShmRingConsumer, ThpShmFrame, ThpShmRing, THP_SHM_MAX_POINTS};

/// Maximum number of frames drained per internal zero-allocation sweep chunk.
pub const MAX_SWEEP_FRAMES: usize = 64;

/// Maximum number of touch points transformed in a single sweep chunk.
const MAX_SWEEP_POINTS: usize = MAX_SWEEP_FRAMES * THP_SHM_MAX_POINTS;

/// Transformed, C++-ready touch frame drained from [`ThpShmRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ShmTouchFrame {
    pub ts_ns: u64,
    pub count: u16,
    pub flags: u16,
    pub x: [f32; THP_SHM_MAX_POINTS],
    pub y: [f32; THP_SHM_MAX_POINTS],
    pub slot: [u8; THP_SHM_MAX_POINTS],
    pub tracking_id: [i32; THP_SHM_MAX_POINTS],
    pub action: [u8; THP_SHM_MAX_POINTS],
    pub tool_type: [u8; THP_SHM_MAX_POINTS],
    pub major: [u16; THP_SHM_MAX_POINTS],
    pub minor: [u16; THP_SHM_MAX_POINTS],
    pub pressure: [u16; THP_SHM_MAX_POINTS],
}

/// Validates that `ring_ptr` is non-null, 64-byte aligned, and points to a
/// [`ThpShmRing`] with a valid magic, version, capacity, and slot size.
///
/// # Safety
/// If `ring_ptr` is non-null and 64-byte aligned, it must point to readable
/// memory of at least `size_of::<ThpShmHeader>()` bytes.
#[inline]
pub unsafe fn shm_is_valid(ring_ptr: *mut ThpShmRing) -> bool {
    // SAFETY: Caller upholds readability if non-null and aligned; `from_raw`
    // checks nullity, alignment, and header ABI fields.
    unsafe { ShmRingConsumer::from_raw(ring_ptr) }.is_ok()
}

/// Updates the consumer sleep state on the shared-memory ring.
///
/// - When `sleeping` is `true`, calls [`ShmRingConsumer::prepare_sleep`], which
///   sets `consumer_sleeping = 1`, issues a `SeqCst` fence, and re-checks
///   whether frames arrived in the meantime. Returns `true` if the ring is
///   still empty and it is safe to block in `epoll`/`eventfd`, or `false` if
///   new frames are ready to drain immediately.
/// - When `sleeping` is `false`, clears `consumer_sleeping` and returns `false`.
///
/// # Safety
/// If `ring_ptr` is non-null and 64-byte aligned, it must point to a valid
/// mapped [`ThpShmRing`].
#[inline]
pub unsafe fn shm_set_consumer_sleeping(ring_ptr: *mut ThpShmRing, sleeping: bool) -> bool {
    // SAFETY: Caller guarantees mapped ring if non-null and aligned.
    let Ok(consumer) = (unsafe { ShmRingConsumer::from_raw(ring_ptr) }) else {
        return false;
    };
    if sleeping {
        consumer.prepare_sleep()
    } else {
        consumer.clear_sleeping();
        false
    }
}

/// Records the consumer's monotonic heartbeat timestamp (nanoseconds) in the
/// shared-memory ring header.
///
/// # Safety
/// If `ring_ptr` is non-null and 64-byte aligned, it must point to a valid
/// mapped [`ThpShmRing`].
#[inline]
pub unsafe fn shm_update_heartbeat(ring_ptr: *mut ThpShmRing, now_ns: u64) {
    // SAFETY: Caller guarantees mapped ring if non-null and aligned.
    if let Ok(consumer) = unsafe { ShmRingConsumer::from_raw(ring_ptr) } {
        consumer.update_heartbeat(now_ns);
    }
}

/// Drains up to `min(out.len(), max_frames)` published frames from `ring_ptr`
/// in lock-free sweeps of up to [`MAX_SWEEP_FRAMES`] (`64`) frames, transforming
/// all active touch coordinates with [`transform_coords_batch`].
///
/// Returns the number of transformed frames written into `out`.
///
/// # Safety
/// - If `ring_ptr` is non-null and 64-byte aligned, it must point to a valid
///   mapped [`ThpShmRing`].
/// - Only one consumer thread may call this function concurrently for a given ring.
pub unsafe fn shm_drain_batch(
    ring_ptr: *mut ThpShmRing,
    tf: &AffineTransform2D,
    out: &mut [ShmTouchFrame],
    max_frames: usize,
) -> usize {
    let limit = out.len().min(max_frames);
    if limit == 0 {
        return 0;
    }

    // SAFETY: Caller guarantees single-consumer access to a valid mapped ring.
    let Ok(mut consumer) = (unsafe { ShmRingConsumer::from_raw(ring_ptr) }) else {
        return 0;
    };

    let mut total_drained = 0usize;
    let mut raw_frames = [ThpShmFrame::default(); MAX_SWEEP_FRAMES];
    let mut raw_x = [0i32; MAX_SWEEP_POINTS];
    let mut raw_y = [0i32; MAX_SWEEP_POINTS];
    let mut out_x = [0.0f32; MAX_SWEEP_POINTS];
    let mut out_y = [0.0f32; MAX_SWEEP_POINTS];

    while total_drained < limit {
        let chunk_cap = (limit - total_drained).min(MAX_SWEEP_FRAMES);
        let n = consumer.drain_batch(&mut raw_frames[..chunk_cap]);
        if n == 0 {
            break;
        }

        // Pack all active points across the drained sweep so ARM64 NEON
        // `chunks_exact(4)` stays saturated even for 1- or 2-finger frames.
        let mut total_pts = 0usize;
        for frame in &raw_frames[..n] {
            let count = (frame.count as usize).min(THP_SHM_MAX_POINTS);
            for pt in &frame.points[..count] {
                raw_x[total_pts] = pt.x;
                raw_y[total_pts] = pt.y;
                total_pts += 1;
            }
        }

        if total_pts > 0 {
            transform_coords_batch(
                &raw_x[..total_pts],
                &raw_y[..total_pts],
                &mut out_x[..total_pts],
                &mut out_y[..total_pts],
                tf,
            );
        }

        let mut pt_cursor = 0usize;
        for (i, raw_frame) in raw_frames[..n].iter().enumerate() {
            let count = (raw_frame.count as usize).min(THP_SHM_MAX_POINTS);
            let mut dst = ShmTouchFrame {
                ts_ns: raw_frame.ts_ns,
                count: count as u16,
                flags: raw_frame.flags,
                ..ShmTouchFrame::default()
            };

            for p in 0..count {
                let src_pt = &raw_frame.points[p];
                dst.x[p] = out_x[pt_cursor];
                dst.y[p] = out_y[pt_cursor];
                dst.slot[p] = src_pt.slot;
                dst.tracking_id[p] = src_pt.tracking_id;
                dst.action[p] = src_pt.action;
                dst.tool_type[p] = src_pt.tool_type;
                dst.major[p] = src_pt.major;
                dst.minor[p] = src_pt.minor;
                dst.pressure[p] = src_pt.pressure;
                pt_cursor += 1;
            }

            out[total_drained + i] = dst;
        }

        total_drained += n;
        if n < chunk_cap {
            break;
        }
    }

    total_drained
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neon_coord_transform::transform_coords_scalar;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use thp_shm_ring::{
        ShmRingProducer, ThpShmPoint, THP_SHM_ACTION_DOWN, THP_SHM_ACTION_MOVE,
        THP_SHM_SLOT_FLAG_URGENT_EDGE, THP_SHM_TOOL_FINGER,
    };

    struct OwnedRing {
        ptr: *mut ThpShmRing,
        layout: Layout,
    }

    impl OwnedRing {
        fn new() -> Self {
            let layout = Layout::new::<ThpShmRing>();
            // SAFETY: Layout is non-zero and 64-byte aligned.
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

    #[test]
    fn test_invalid_pointers_and_uninitialized_ring() {
        let mut out = [ShmTouchFrame::default(); 4];
        let tf = AffineTransform2D::from_display_rotation(128_000.0, 277_200.0, 1_280.0, 2_772.0, 0);

        // SAFETY: Null pointer is explicitly rejected before dereference.
        unsafe {
            assert!(!shm_is_valid(core::ptr::null_mut()));
            assert!(!shm_set_consumer_sleeping(core::ptr::null_mut(), true));
            shm_update_heartbeat(core::ptr::null_mut(), 12345);
            assert_eq!(shm_drain_batch(core::ptr::null_mut(), &tf, &mut out, 4), 0);
        }

        // Uninitialized (zeroed) ring fails magic validation.
        let zeroed = OwnedRing::new();
        // SAFETY: `zeroed` is valid, 64-byte aligned, zeroed memory.
        unsafe {
            assert!(!shm_is_valid(zeroed.as_mut_ptr()));
            assert_eq!(shm_drain_batch(zeroed.as_mut_ptr(), &tf, &mut out, 4), 0);
        }
    }

    #[test]
    fn test_drain_batch_transforms_and_preserves_metadata() {
        let ring = OwnedRing::new();
        // SAFETY: Exclusive initialization of freshly allocated ring.
        let mut producer =
            unsafe { ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 128_000, 277_200, 1) }
                .expect("init_in_place");

        // SAFETY: Ring is initialized and valid.
        assert!(unsafe { shm_is_valid(ring.as_mut_ptr()) });

        // Push 10 frames with varying point counts (1..=5).
        for f in 0..10u64 {
            let npts = ((f % 5) + 1) as usize;
            let mut pts = [ThpShmPoint::default(); 5];
            for p in 0..npts {
                pts[p] = ThpShmPoint {
                    slot: p as u8,
                    action: if f == 0 {
                        THP_SHM_ACTION_DOWN
                    } else {
                        THP_SHM_ACTION_MOVE
                    },
                    tool_type: THP_SHM_TOOL_FINGER,
                    flags: 0,
                    tracking_id: 100 + p as i32,
                    x: (f as i32 * 10_000) + (p as i32 * 5_000),
                    y: (f as i32 * 20_000) + (p as i32 * 8_000),
                    major: 24 + p as u16,
                    minor: 16 + p as u16,
                    pressure: 128 + f as u16,
                    orientation: 0,
                    reserved: 0,
                };
            }
            assert!(producer.try_push(
                1_000_000 + f * 2_083_333,
                THP_SHM_SLOT_FLAG_URGENT_EDGE,
                0,
                &pts[..npts]
            ));
        }

        let tf =
            AffineTransform2D::from_display_rotation(128_000.0, 277_200.0, 2_772.0, 1_280.0, 90);
        let mut out = [ShmTouchFrame::default(); 64];

        // SAFETY: Single consumer draining initialized ring.
        let drained = unsafe { shm_drain_batch(ring.as_mut_ptr(), &tf, &mut out, 64) };
        assert_eq!(drained, 10);

        for f in 0..10usize {
            let expected_npts = (f % 5) + 1;
            let frame = &out[f];
            assert_eq!(frame.ts_ns, 1_000_000 + (f as u64) * 2_083_333);
            assert_eq!(frame.count as usize, expected_npts);
            assert_eq!(frame.flags, THP_SHM_SLOT_FLAG_URGENT_EDGE);

            let mut rx = [0i32; 5];
            let mut ry = [0i32; 5];
            let mut sx = [0.0f32; 5];
            let mut sy = [0.0f32; 5];
            for p in 0..expected_npts {
                rx[p] = (f as i32 * 10_000) + (p as i32 * 5_000);
                ry[p] = (f as i32 * 20_000) + (p as i32 * 8_000);
            }
            transform_coords_scalar(
                &rx[..expected_npts],
                &ry[..expected_npts],
                &mut sx[..expected_npts],
                &mut sy[..expected_npts],
                &tf,
            );

            for p in 0..expected_npts {
                assert!((frame.x[p] - sx[p]).abs() <= 1e-4);
                assert!((frame.y[p] - sy[p]).abs() <= 1e-4);
                assert_eq!(frame.slot[p], p as u8);
                assert_eq!(frame.tracking_id[p], 100 + p as i32);
                assert_eq!(
                    frame.action[p],
                    if f == 0 {
                        THP_SHM_ACTION_DOWN
                    } else {
                        THP_SHM_ACTION_MOVE
                    }
                );
                assert_eq!(frame.tool_type[p], THP_SHM_TOOL_FINGER);
                assert_eq!(frame.major[p], 24 + p as u16);
                assert_eq!(frame.minor[p], 16 + p as u16);
                assert_eq!(frame.pressure[p], 128 + f as u16);
            }
        }
    }

    #[test]
    fn test_sleeping_and_heartbeat_handshake() {
        let ring = OwnedRing::new();
        // SAFETY: Exclusive initialization of freshly allocated ring.
        let mut producer =
            unsafe { ShmRingProducer::init_in_place(ring.as_mut_ptr(), 480, 128_000, 277_200, 1) }
                .expect("init_in_place");

        // SAFETY: Ring is valid and initialized.
        unsafe {
            // Empty ring -> safe to sleep.
            assert!(shm_set_consumer_sleeping(ring.as_mut_ptr(), true));
            assert!(producer.should_wake_consumer());

            // Push a frame -> prepare_sleep must report false (data ready).
            let pt = ThpShmPoint::default();
            assert!(producer.try_push(42_000, 0, 0, &[pt]));
            assert!(!shm_set_consumer_sleeping(ring.as_mut_ptr(), true));

            // Heartbeat update visible to producer.
            shm_update_heartbeat(ring.as_mut_ptr(), 987_654_321);
            assert_eq!(producer.consumer_heartbeat_ns(), 987_654_321);

            // Clearing sleep returns false and leaves ring awake.
            assert!(!shm_set_consumer_sleeping(ring.as_mut_ptr(), false));
        }
    }
}
