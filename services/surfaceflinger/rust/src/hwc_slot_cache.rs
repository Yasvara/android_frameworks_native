//! Flat NEON128-accelerated HWC Buffer Slot LRU Cache (strictly baseline AArch64 NEON128, 0 SVE/SVE2).
//!
//! Shared backend for:
//! - `CompositionEngine/src/HwcBufferCache.cpp` (replaces `std::unordered_map` + `std::stack`)
//! - `DisplayHardware/HwcSlotTracker.cpp` (replaces `android::LruCache` + `OnEntryRemoved`)
//!
//! Memory layout is flat Structure-of-Arrays (SoA) so:
//! - `buffer_id` lookup runs 4-wide `u64` NEON128 (`vld1q_u64` + `vceqq_u64`).
//! - Free-slot search runs 16-wide `u8` NEON128 (`vld1q_u8` + `vceqq_u8` + `vmaxvq_u8`).
//! - LRU eviction runs 2-wide `u64` NEON128 (`vld1q_u64` + `vcltq_u64` + `vbslq_u64`).

/// Result of a slot lookup/allocation query.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfHwcSlotResult {
    pub slot: u32,
    pub requires_refresh: bool,
    pub _pad: [u8; 3],
}

/// Flat SoA LRU cache mapping 64-bit `GraphicBuffer` IDs to HWC slot indices `[0..capacity)`.
pub struct SfHwcSlotCache {
    buffer_ids: Vec<u64>,
    lru_counters: Vec<u64>,
    occupied: Vec<u8>,
    capacity: usize,
    free_count: usize,
    lru_clock: u64,
}

impl SfHwcSlotCache {
    #[inline]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buffer_ids: vec![0u64; cap],
            lru_counters: vec![0u64; cap],
            occupied: vec![0u8; cap],
            capacity: cap,
            free_count: cap,
            lru_clock: 1,
        }
    }

    /// Scalar oracle for finding an occupied slot matching `buffer_id`.
    #[inline]
    pub fn find_slot_scalar(&self, buffer_id: u64) -> Option<usize> {
        let mut i = 0;
        while i < self.capacity {
            if self.occupied[i] != 0 && self.buffer_ids[i] == buffer_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Handwritten AArch64 NEON128 lookup for `buffer_id` (4-wide unrolled `vceqq_u64`).
    #[inline]
    pub fn find_slot(&self, buffer_id: u64) -> Option<usize> {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
            unsafe { find_slot_aarch64(&self.buffer_ids, &self.occupied, buffer_id) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            self.find_slot_scalar(buffer_id)
        }
    }

    /// Scalar oracle for finding the first unoccupied slot.
    #[inline]
    pub fn find_free_slot_scalar(&self) -> Option<usize> {
        let mut i = 0;
        while i < self.capacity {
            if self.occupied[i] == 0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Handwritten AArch64 NEON128 free-slot scan (16-wide `vceqq_u8` + `vmaxvq_u8`).
    #[inline]
    pub fn find_free_slot(&self) -> Option<usize> {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
            unsafe { find_zero_u8_aarch64(&self.occupied) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            self.find_free_slot_scalar()
        }
    }

    /// Scalar oracle for finding the slot index with the smallest `lru_counter`.
    #[inline]
    pub fn find_min_lru_scalar(&self) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = self.lru_counters[0];
        let mut i = 1;
        while i < self.capacity {
            if self.lru_counters[i] < best_val {
                best_val = self.lru_counters[i];
                best_idx = i;
            }
            i += 1;
        }
        best_idx
    }

    /// Handwritten AArch64 NEON128 minimum-LRU scan (`vcltq_u64` + `vbslq_u64`).
    #[inline]
    pub fn find_min_lru(&self) -> usize {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
            unsafe { find_min_u64_aarch64(&self.lru_counters) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            self.find_min_lru_scalar()
        }
    }

    #[inline]
    fn next_lru(&mut self) -> u64 {
        let v = self.lru_clock;
        self.lru_clock = self.lru_clock.wrapping_add(1).max(1);
        v
    }

    /// Looks up `buffer_id`; on hit updates LRU and returns `requires_refresh = false`.
    /// On miss allocates a free slot or evicts the least-recently-used slot and returns
    /// `requires_refresh = true`.
    #[inline]
    pub fn get_or_insert(&mut self, buffer_id: u64) -> SfHwcSlotResult {
        if let Some(slot) = self.find_slot(buffer_id) {
            self.lru_counters[slot] = self.next_lru();
            return SfHwcSlotResult {
                slot: slot as u32,
                requires_refresh: false,
                _pad: [0; 3],
            };
        }

        let slot = if self.free_count > 0 {
            let s = self.find_free_slot().unwrap_or(0);
            self.free_count -= 1;
            s
        } else {
            self.find_min_lru()
        };

        self.buffer_ids[slot] = buffer_id;
        self.occupied[slot] = 1;
        self.lru_counters[slot] = self.next_lru();

        SfHwcSlotResult {
            slot: slot as u32,
            requires_refresh: true,
            _pad: [0; 3],
        }
    }

    /// Removes `buffer_id` if present, returning its freed slot index or `u32::MAX` if absent.
    #[inline]
    pub fn remove(&mut self, buffer_id: u64) -> u32 {
        if let Some(slot) = self.find_slot(buffer_id) {
            self.occupied[slot] = 0;
            self.buffer_ids[slot] = 0;
            self.lru_counters[slot] = 0;
            self.free_count += 1;
            slot as u32
        } else {
            u32::MAX
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn find_slot_aarch64(buffer_ids: &[u64], occupied: &[u8], target: u64) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64, vorrq_u64};

    let n = buffer_ids.len().min(occupied.len());
    let bp = buffer_ids.as_ptr();
    let op = occupied.as_ptr();

    // SAFETY: All pointer offsets stay strictly < n.
    unsafe {
        let vt = vdupq_n_u64(target);
        let mut i = 0;

        while i + 4 <= n {
            let m0 = vceqq_u64(vld1q_u64(bp.add(i)), vt);
            let m1 = vceqq_u64(vld1q_u64(bp.add(i + 2)), vt);
            let any = vorrq_u64(m0, m1);
            if (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) != 0 {
                for lane in 0..4 {
                    let idx = i + lane;
                    if *op.add(idx) != 0 && *bp.add(idx) == target {
                        return Some(idx);
                    }
                }
            }
            i += 4;
        }

        while i + 2 <= n {
            let m0 = vceqq_u64(vld1q_u64(bp.add(i)), vt);
            if (vgetq_lane_u64::<0>(m0) | vgetq_lane_u64::<1>(m0)) != 0 {
                for lane in 0..2 {
                    let idx = i + lane;
                    if *op.add(idx) != 0 && *bp.add(idx) == target {
                        return Some(idx);
                    }
                }
            }
            i += 2;
        }

        while i < n {
            if *op.add(i) != 0 && *bp.add(i) == target {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn find_zero_u8_aarch64(occupied: &[u8]) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8};

    let n = occupied.len();
    let ptr = occupied.as_ptr();

    // SAFETY: All pointer offsets stay strictly < n.
    unsafe {
        let vzero = vdupq_n_u8(0);
        let mut i = 0;

        while i + 16 <= n {
            let m = vceqq_u8(vld1q_u8(ptr.add(i)), vzero);
            if vmaxvq_u8(m) != 0 {
                for lane in 0..16 {
                    if *ptr.add(i + lane) == 0 {
                        return Some(i + lane);
                    }
                }
            }
            i += 16;
        }

        while i < n {
            if *ptr.add(i) == 0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn find_min_u64_aarch64(vals: &[u64]) -> usize {
    use core::arch::aarch64::{
        vaddq_u64, vbslq_u64, vcltq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64,
    };

    let n = vals.len();
    if n <= 1 {
        return 0;
    }

    let ptr = vals.as_ptr();
    const INIT_IDX: [u64; 2] = [0, 1];

    // SAFETY: `n >= 2`, and all `i + 2 <= n` loads remain in bounds.
    unsafe {
        let mut min_val = vld1q_u64(ptr);
        let mut min_idx = vld1q_u64(INIT_IDX.as_ptr());
        let mut cur_idx = min_idx;
        let step = vdupq_n_u64(2);

        let mut i = 2;
        while i + 2 <= n {
            cur_idx = vaddq_u64(cur_idx, step);
            let v = vld1q_u64(ptr.add(i));
            let lt = vcltq_u64(v, min_val);
            min_val = vbslq_u64(lt, v, min_val);
            min_idx = vbslq_u64(lt, cur_idx, min_idx);
            i += 2;
        }

        let v0 = vgetq_lane_u64::<0>(min_val);
        let v1 = vgetq_lane_u64::<1>(min_val);
        let i0 = vgetq_lane_u64::<0>(min_idx) as usize;
        let i1 = vgetq_lane_u64::<1>(min_idx) as usize;

        let (mut best_val, mut best_idx) = if v1 < v0 || (v1 == v0 && i1 < i0) {
            (v1, i1)
        } else {
            (v0, i0)
        };

        if i < n {
            let tail_v = *ptr.add(i);
            if tail_v < best_val {
                best_val = tail_v;
                best_idx = i;
            }
        }
        let _ = best_val;
        best_idx
    }
}
