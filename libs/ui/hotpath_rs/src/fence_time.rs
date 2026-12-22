//! Pure `#![no_std]` Rust Edition 2024 kernels for `FenceTime` timeline scanning/pruning
//! and `FrameStats` delta/monotonicity helpers.

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_fence_find_first_unsignaled(
    timestamps: *const i64,
    len: usize,
    sentinel_max: i64,
) -> usize {
    if timestamps.is_null() || len == 0 {
        return len;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { find_first_unsignaled_neon(timestamps, len, sentinel_max) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { find_first_unsignaled_scalar(timestamps, len, sentinel_max) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_fence_count_signaled_before(
    timestamps: *const i64,
    len: usize,
    cutoff_ns: i64,
) -> usize {
    if timestamps.is_null() || len == 0 {
        return 0;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { count_signaled_before_neon(timestamps, len, cutoff_ns) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { count_signaled_before_scalar(timestamps, len, cutoff_ns) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_framestats_max_delta(
    present_ns: *const i64,
    len: usize,
) -> i64 {
    if present_ns.is_null() || len < 2 {
        return 0;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { framestats_max_delta_neon(present_ns, len) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { framestats_max_delta_scalar(present_ns, len) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_framestats_validate_monotonic(
    timestamps: *const i64,
    len: usize,
) -> bool {
    if timestamps.is_null() || len < 2 {
        return true;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { framestats_validate_monotonic_neon(timestamps, len) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { framestats_validate_monotonic_scalar(timestamps, len) }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn find_first_unsignaled_neon(
    timestamps: *const i64,
    len: usize,
    sentinel_max: i64,
) -> usize {
    use core::arch::aarch64::{vceqq_s64, vdupq_n_s64, vgetq_lane_u64, vld1q_s64};

    let sentinel_vec = unsafe { vdupq_n_s64(sentinel_max) };
    let mut i = 0usize;

    while i + 2 <= len {
        let v = unsafe { vld1q_s64(timestamps.add(i)) };
        let eq = unsafe { vceqq_s64(v, sentinel_vec) };
        let lo = unsafe { vgetq_lane_u64::<0>(eq) };
        let hi = unsafe { vgetq_lane_u64::<1>(eq) };
        if (lo | hi) != 0 {
            return if lo != 0 { i } else { i + 1 };
        }
        i += 2;
    }

    if i < len && unsafe { *timestamps.add(i) } == sentinel_max {
        return i;
    }

    len
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn count_signaled_before_neon(
    timestamps: *const i64,
    len: usize,
    cutoff_ns: i64,
) -> usize {
    use core::arch::aarch64::{
        vcleq_s64, vdupq_n_s64, vdupq_n_u64, vgetq_lane_u64, vld1q_s64, vsubq_u64,
    };

    let cutoff_vec = unsafe { vdupq_n_s64(cutoff_ns) };
    let mut acc = unsafe { vdupq_n_u64(0) };
    let mut i = 0usize;

    while i + 2 <= len {
        let v = unsafe { vld1q_s64(timestamps.add(i)) };
        let mask = unsafe { vcleq_s64(v, cutoff_vec) };
        acc = unsafe { vsubq_u64(acc, mask) };
        i += 2;
    }

    let mut count =
        (unsafe { vgetq_lane_u64::<0>(acc) } + unsafe { vgetq_lane_u64::<1>(acc) }) as usize;

    if i < len && unsafe { *timestamps.add(i) } <= cutoff_ns {
        count += 1;
    }

    count
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn framestats_max_delta_neon(present_ns: *const i64, len: usize) -> i64 {
    use core::arch::aarch64::{
        vbslq_s64, vcgtq_s64, vdupq_n_s64, vgetq_lane_s64, vld1q_s64, vsubq_s64,
    };

    let first_delta = unsafe { *present_ns.add(1) }.wrapping_sub(unsafe { *present_ns });
    let mut max_vec = unsafe { vdupq_n_s64(first_delta) };
    let mut i = 1usize;

    while i + 2 < len {
        let curr = unsafe { vld1q_s64(present_ns.add(i)) };
        let next = unsafe { vld1q_s64(present_ns.add(i + 1)) };
        let delta = unsafe { vsubq_s64(next, curr) };
        let gt = unsafe { vcgtq_s64(delta, max_vec) };
        max_vec = unsafe { vbslq_s64(gt, delta, max_vec) };
        i += 2;
    }

    let lo = unsafe { vgetq_lane_s64::<0>(max_vec) };
    let hi = unsafe { vgetq_lane_s64::<1>(max_vec) };
    let mut max_delta = if lo > hi { lo } else { hi };

    while i + 1 < len {
        let delta = unsafe { *present_ns.add(i + 1) }.wrapping_sub(unsafe { *present_ns.add(i) });
        if delta > max_delta {
            max_delta = delta;
        }
        i += 1;
    }

    max_delta
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn framestats_validate_monotonic_neon(timestamps: *const i64, len: usize) -> bool {
    use core::arch::aarch64::{vcgtq_s64, vgetq_lane_u64, vld1q_s64};

    let mut i = 0usize;

    while i + 2 < len {
        let curr = unsafe { vld1q_s64(timestamps.add(i)) };
        let next = unsafe { vld1q_s64(timestamps.add(i + 1)) };
        let inv = unsafe { vcgtq_s64(curr, next) };
        let lo = unsafe { vgetq_lane_u64::<0>(inv) };
        let hi = unsafe { vgetq_lane_u64::<1>(inv) };
        if (lo | hi) != 0 {
            return false;
        }
        i += 2;
    }

    while i + 1 < len {
        if unsafe { *timestamps.add(i) } > unsafe { *timestamps.add(i + 1) } {
            return false;
        }
        i += 1;
    }

    true
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
unsafe fn find_first_unsignaled_scalar(
    timestamps: *const i64,
    len: usize,
    sentinel_max: i64,
) -> usize {
    for i in 0..len {
        if unsafe { *timestamps.add(i) } == sentinel_max {
            return i;
        }
    }
    len
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
unsafe fn count_signaled_before_scalar(
    timestamps: *const i64,
    len: usize,
    cutoff_ns: i64,
) -> usize {
    let mut count = 0usize;
    for i in 0..len {
        if unsafe { *timestamps.add(i) } <= cutoff_ns {
            count += 1;
        }
    }
    count
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
unsafe fn framestats_max_delta_scalar(present_ns: *const i64, len: usize) -> i64 {
    let mut max_delta = unsafe { *present_ns.add(1) }.wrapping_sub(unsafe { *present_ns });
    let mut i = 1usize;
    while i + 1 < len {
        let delta = unsafe { *present_ns.add(i + 1) }.wrapping_sub(unsafe { *present_ns.add(i) });
        if delta > max_delta {
            max_delta = delta;
        }
        i += 1;
    }
    max_delta
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
unsafe fn framestats_validate_monotonic_scalar(timestamps: *const i64, len: usize) -> bool {
    let mut i = 0usize;
    while i + 1 < len {
        if unsafe { *timestamps.add(i) } > unsafe { *timestamps.add(i + 1) } {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const PENDING: i64 = i64::MAX;
    const INVALID: i64 = -1;

    #[test]
    fn find_first_unsignaled_even_and_odd_lengths() {
        let data = [10, 20, 30, PENDING, 40, PENDING];
        assert_eq!(
            unsafe { yasvara_ui_fence_find_first_unsignaled(data.as_ptr(), data.len(), PENDING) },
            3
        );
        let odd_tail = [10, 20, 30, 40, PENDING];
        assert_eq!(
            unsafe {
                yasvara_ui_fence_find_first_unsignaled(odd_tail.as_ptr(), odd_tail.len(), PENDING)
            },
            4
        );
    }

    #[test]
    fn count_signaled_before_and_framestats() {
        let data = [INVALID, 0, 50, 100, 101, PENDING, 99];
        assert_eq!(
            unsafe { yasvara_ui_fence_count_signaled_before(data.as_ptr(), data.len(), 100) },
            5
        );
        let times = [10, 25, 40, 100, 200];
        assert_eq!(unsafe { yasvara_ui_framestats_max_delta(times.as_ptr(), times.len()) }, 100);
        assert!(unsafe { yasvara_ui_framestats_validate_monotonic(times.as_ptr(), times.len()) });
        let bad = [10, 20, 15, 40];
        assert!(!unsafe { yasvara_ui_framestats_validate_monotonic(bad.as_ptr(), bad.len()) });
    }
}
