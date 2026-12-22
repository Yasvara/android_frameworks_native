//! Pure `#![no_std]` Rust Edition 2024 kernels for libui `DependencyMonitor` & `DebugUtils`.
//! Handwritten AArch64 NEON128 fast paths with zero SVE/SVE2 and clean scalar fallback.

pub const HAL_DATASPACE_STANDARD_MASK: u32 = 0x003F_0000;
pub const HAL_DATASPACE_TRANSFER_MASK: u32 = 0x07C0_0000;
pub const HAL_DATASPACE_RANGE_MASK: u32 = 0x3800_0000;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_dep_find_token_u64(
    tokens: *const u64,
    len: usize,
    target: u64,
) -> isize {
    if tokens.is_null() || len == 0 {
        return -1;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { dep_find_token_u64_neon128(tokens, len, target) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { dep_find_token_u64_scalar(tokens, len, target) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_dep_max_i64(values: *const i64, len: usize) -> i64 {
    if values.is_null() || len == 0 {
        return i64::MIN;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { dep_max_i64_neon128(values, len) }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe { dep_max_i64_scalar(values, len) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_dataspace_decompose(
    dataspace: i32,
    out_standard: *mut u32,
    out_transfer: *mut u32,
    out_range: *mut u32,
) {
    let ds = dataspace as u32;
    if !out_standard.is_null() {
        unsafe {
            *out_standard = ds & HAL_DATASPACE_STANDARD_MASK;
        }
    }
    if !out_transfer.is_null() {
        unsafe {
            *out_transfer = ds & HAL_DATASPACE_TRANSFER_MASK;
        }
    }
    if !out_range.is_null() {
        unsafe {
            *out_range = ds & HAL_DATASPACE_RANGE_MASK;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn dep_find_token_u64_neon128(tokens: *const u64, len: usize, target: u64) -> isize {
    use core::arch::aarch64::{vceqq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64};

    let vtarget = unsafe { vdupq_n_u64(target) };
    let mut i: usize = 0;

    while i + 2 <= len {
        let v = unsafe { vld1q_u64(tokens.add(i)) };
        let eq = unsafe { vceqq_u64(v, vtarget) };
        if unsafe { vgetq_lane_u64::<0>(eq) } != 0 {
            return i as isize;
        }
        if unsafe { vgetq_lane_u64::<1>(eq) } != 0 {
            return (i + 1) as isize;
        }
        i += 2;
    }

    if i < len && unsafe { *tokens.add(i) } == target {
        return i as isize;
    }

    -1
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn dep_max_i64_neon128(values: *const i64, len: usize) -> i64 {
    use core::arch::aarch64::{vbslq_s64, vcgtq_s64, vdupq_n_s64, vgetq_lane_s64, vld1q_s64};

    let mut vmax = unsafe { vdupq_n_s64(i64::MIN) };
    let mut i: usize = 0;

    while i + 2 <= len {
        let v = unsafe { vld1q_s64(values.add(i)) };
        let mask = unsafe { vcgtq_s64(v, vmax) };
        vmax = unsafe { vbslq_s64(mask, v, vmax) };
        i += 2;
    }

    let lane0 = unsafe { vgetq_lane_s64::<0>(vmax) };
    let lane1 = unsafe { vgetq_lane_s64::<1>(vmax) };
    let mut best = if lane0 > lane1 { lane0 } else { lane1 };

    if i < len {
        let tail = unsafe { *values.add(i) };
        if tail > best {
            best = tail;
        }
    }

    best
}

#[cfg(any(not(all(target_arch = "aarch64", target_feature = "neon")), test))]
#[inline]
unsafe fn dep_find_token_u64_scalar(tokens: *const u64, len: usize, target: u64) -> isize {
    let mut i: usize = 0;
    while i < len {
        if unsafe { *tokens.add(i) } == target {
            return i as isize;
        }
        i += 1;
    }
    -1
}

#[cfg(any(not(all(target_arch = "aarch64", target_feature = "neon")), test))]
#[inline]
unsafe fn dep_max_i64_scalar(values: *const i64, len: usize) -> i64 {
    let mut best = i64::MIN;
    let mut i: usize = 0;
    while i < len {
        let v = unsafe { *values.add(i) };
        if v > best {
            best = v;
        }
        i += 1;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    #[test]
    fn find_token_and_max_i64() {
        let data: [u64; 7] = [10, 20, 30, 40, 30, 60, u64::MAX];
        assert_eq!(unsafe { yasvara_ui_dep_find_token_u64(data.as_ptr(), data.len(), 30) }, 2);
        assert_eq!(unsafe { yasvara_ui_dep_find_token_u64(data.as_ptr(), data.len(), 999) }, -1);
        assert_eq!(
            unsafe { dep_find_token_u64_scalar(data.as_ptr(), data.len(), u64::MAX) },
            6
        );

        let vals: [i64; 5] = [i64::MIN, -100, -5, -1000, -2];
        assert_eq!(
            unsafe { yasvara_ui_dep_max_i64(vals.as_ptr(), vals.len()) },
            unsafe { dep_max_i64_scalar(vals.as_ptr(), vals.len()) }
        );
    }

    #[test]
    fn dataspace_decompose_matches_hal_masks() {
        const STD_BT709: u32 = 65_536;
        const TR_SRGB: u32 = 8_388_608;
        const RNG_FULL: u32 = 134_217_728;
        const V0_SRGB: i32 = (STD_BT709 | TR_SRGB | RNG_FULL) as i32;

        let mut s = 0;
        let mut t = 0;
        let mut r = 0;
        unsafe { yasvara_ui_dataspace_decompose(V0_SRGB, &mut s, &mut t, &mut r) };
        assert_eq!((s, t, r), (STD_BT709, TR_SRGB, RNG_FULL));
        unsafe { yasvara_ui_dataspace_decompose(V0_SRGB, ptr::null_mut(), &mut t, ptr::null_mut()) };
        assert_eq!(t, TR_SRGB);
    }
}
