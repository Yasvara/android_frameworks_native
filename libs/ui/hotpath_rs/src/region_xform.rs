// SPDX-License-Identifier: Apache-2.0

//! Handwritten AArch64 NEON128 batch kernels for `android::Region` transforms,
//! bounds reduction, scaling, hit-testing, and invariant validation.

use core::slice;

use crate::UiRect;

const INVALID_RECT: UiRect = UiRect {
    left: 0,
    top: 0,
    right: -1,
    bottom: -1,
};

const CONTAINS_BSEARCH_THRESHOLD: usize = 16;

#[inline]
const fn rect_is_valid(r: UiRect) -> bool {
    r.right.wrapping_sub(r.left) >= 0 && r.bottom.wrapping_sub(r.top) >= 0
}

#[inline]
const fn rect_eq(a: UiRect, b: UiRect) -> bool {
    a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom
}

#[inline]
const fn rect_lt(a: UiRect, b: UiRect) -> bool {
    if a.top != b.top {
        return a.top < b.top;
    }
    if a.left != b.left {
        return a.left < b.left;
    }
    if a.bottom != b.bottom {
        return a.bottom < b.bottom;
    }
    a.right < b.right
}

// ---------------------------------------------------------------------------
// Scalar fallbacks
// ---------------------------------------------------------------------------

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn translate_inplace_scalar(rects: &mut [UiRect], dx: i32, dy: i32) {
    for r in rects.iter_mut() {
        r.left = r.left.saturating_add(dx);
        r.top = r.top.saturating_add(dy);
        r.right = r.right.saturating_add(dx);
        r.bottom = r.bottom.saturating_add(dy);
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn compute_bounds_scalar(rects: &[UiRect]) -> UiRect {
    let first = rects[0];
    let mut min_l = first.left;
    let mut min_t = first.top;
    let mut max_r = first.right;
    let mut max_b = first.bottom;
    for r in &rects[1..] {
        if r.left < min_l {
            min_l = r.left;
        }
        if r.top < min_t {
            min_t = r.top;
        }
        if r.right > max_r {
            max_r = r.right;
        }
        if r.bottom > max_b {
            max_b = r.bottom;
        }
    }
    UiRect {
        left: min_l,
        top: min_t,
        right: max_r,
        bottom: max_b,
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn floor_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let t = x as i32 as f32;
    if t > x && (x >= i32::MIN as f32 && x <= i32::MAX as f32) {
        t - 1.0
    } else if x < i32::MIN as f32 || x > i32::MAX as f32 {
        x
    } else {
        t
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn ceil_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let t = x as i32 as f32;
    if t < x && (x >= i32::MIN as f32 && x <= i32::MAX as f32) {
        t + 1.0
    } else if x < i32::MIN as f32 || x > i32::MAX as f32 {
        x
    } else {
        t
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn round_nearest_even_f32(x: f32) -> f32 {
    if !x.is_finite() || x < i32::MIN as f32 || x > i32::MAX as f32 {
        return x;
    }
    let f = floor_f32(x);
    let diff = x - f;
    if diff > 0.5 {
        f + 1.0
    } else if diff < 0.5 {
        f
    } else {
        let fi = f as i32;
        if (fi & 1) == 0 {
            f
        } else {
            f + 1.0
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn scale_inplace_scalar(rects: &mut [UiRect], sx: f32, sy: f32, round_outward: bool) {
    if round_outward {
        for r in rects.iter_mut() {
            r.left = floor_f32((r.left as f32) * sx) as i32;
            r.top = floor_f32((r.top as f32) * sy) as i32;
            r.right = ceil_f32((r.right as f32) * sx) as i32;
            r.bottom = ceil_f32((r.bottom as f32) * sy) as i32;
        }
    } else {
        for r in rects.iter_mut() {
            r.left = round_nearest_even_f32((r.left as f32) * sx) as i32;
            r.top = round_nearest_even_f32((r.top as f32) * sy) as i32;
            r.right = round_nearest_even_f32((r.right as f32) * sx) as i32;
            r.bottom = round_nearest_even_f32((r.bottom as f32) * sy) as i32;
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn contains_linear_scalar(rects: &[UiRect], x: i32, y: i32) -> bool {
    for r in rects {
        if y >= r.top && y < r.bottom && x >= r.left && x < r.right {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Handwritten AArch64 NEON128 kernels (zero SVE/SVE2)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn translate_inplace_neon(rects: &mut [UiRect], dx: i32, dy: i32) {
    use core::arch::aarch64::{vld1q_s32, vqaddq_s32, vst1q_s32};

    let delta_arr = [dx, dy, dx, dy];
    let v_delta = unsafe { vld1q_s32(delta_arr.as_ptr()) };

    let len = rects.len();
    let ptr = rects.as_mut_ptr().cast::<i32>();
    let mut i = 0usize;

    while i + 2 <= len {
        unsafe {
            let p0 = ptr.add(i * 4);
            let p1 = p0.add(4);
            let r0 = vld1q_s32(p0);
            let r1 = vld1q_s32(p1);
            let o0 = vqaddq_s32(r0, v_delta);
            let o1 = vqaddq_s32(r1, v_delta);
            vst1q_s32(p0, o0);
            vst1q_s32(p1, o1);
        }
        i += 2;
    }

    if i < len {
        unsafe {
            let p0 = ptr.add(i * 4);
            let r0 = vld1q_s32(p0);
            let o0 = vqaddq_s32(r0, v_delta);
            vst1q_s32(p0, o0);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn compute_bounds_neon(rects: &[UiRect]) -> UiRect {
    use core::arch::aarch64::{vgetq_lane_s32, vld1q_s32, vmaxq_s32, vminq_s32};

    let len = rects.len();
    let ptr = rects.as_ptr().cast::<i32>();

    let first = unsafe { vld1q_s32(ptr) };
    let mut vmin0 = first;
    let mut vmax0 = first;
    let mut vmin1 = first;
    let mut vmax1 = first;

    let mut i = 1usize;
    while i + 2 <= len {
        unsafe {
            let p0 = ptr.add(i * 4);
            let p1 = p0.add(4);
            let r0 = vld1q_s32(p0);
            let r1 = vld1q_s32(p1);
            vmin0 = vminq_s32(vmin0, r0);
            vmax0 = vmaxq_s32(vmax0, r0);
            vmin1 = vminq_s32(vmin1, r1);
            vmax1 = vmaxq_s32(vmax1, r1);
        }
        i += 2;
    }

    unsafe {
        vmin0 = vminq_s32(vmin0, vmin1);
        vmax0 = vmaxq_s32(vmax0, vmax1);
    }

    if i < len {
        unsafe {
            let r0 = vld1q_s32(ptr.add(i * 4));
            vmin0 = vminq_s32(vmin0, r0);
            vmax0 = vmaxq_s32(vmax0, r0);
        }
    }

    unsafe {
        UiRect {
            left: vgetq_lane_s32::<0>(vmin0),
            top: vgetq_lane_s32::<1>(vmin0),
            right: vgetq_lane_s32::<2>(vmax0),
            bottom: vgetq_lane_s32::<3>(vmax0),
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn scale_inplace_neon(rects: &mut [UiRect], sx: f32, sy: f32, round_outward: bool) {
    use core::arch::aarch64::{
        vbslq_f32, vcvtq_f32_s32, vcvtq_s32_f32, vld1q_f32, vld1q_s32, vld1q_u32, vmulq_f32,
        vrndmq_f32, vrndnq_f32, vrndpq_f32, vst1q_s32,
    };

    let scale_arr = [sx, sy, sx, sy];
    let lt_mask_arr = [u32::MAX, u32::MAX, 0, 0];
    let v_scale = unsafe { vld1q_f32(scale_arr.as_ptr()) };
    let v_lt_mask = unsafe { vld1q_u32(lt_mask_arr.as_ptr()) };

    let len = rects.len();
    let ptr = rects.as_mut_ptr().cast::<i32>();

    if round_outward {
        for i in 0..len {
            unsafe {
                let p = ptr.add(i * 4);
                let ri = vld1q_s32(p);
                let rf = vmulq_f32(vcvtq_f32_s32(ri), v_scale);
                let lo = vrndmq_f32(rf);
                let hi = vrndpq_f32(rf);
                let rounded = vbslq_f32(v_lt_mask, lo, hi);
                vst1q_s32(p, vcvtq_s32_f32(rounded));
            }
        }
    } else {
        for i in 0..len {
            unsafe {
                let p = ptr.add(i * 4);
                let ri = vld1q_s32(p);
                let rf = vmulq_f32(vcvtq_f32_s32(ri), v_scale);
                let rounded = vrndnq_f32(rf);
                vst1q_s32(p, vcvtq_s32_f32(rounded));
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn contains_linear_neon(rects: &[UiRect], x: i32, y: i32) -> bool {
    use core::arch::aarch64::{
        vbslq_u32, vcgeq_s32, vcltq_s32, vld1q_s32, vld1q_u32, vminvq_u32,
    };

    let pt_arr = [x, y, x, y];
    let ge_mask_arr = [u32::MAX, u32::MAX, 0, 0];
    let v_pt = unsafe { vld1q_s32(pt_arr.as_ptr()) };
    let v_ge_mask = unsafe { vld1q_u32(ge_mask_arr.as_ptr()) };

    let ptr = rects.as_ptr().cast::<i32>();
    for i in 0..rects.len() {
        let hit = unsafe {
            let r = vld1q_s32(ptr.add(i * 4));
            let ge = vcgeq_s32(v_pt, r);
            let lt = vcltq_s32(v_pt, r);
            let combined = vbslq_u32(v_ge_mask, ge, lt);
            vminvq_u32(combined) != 0
        };
        if hit {
            return true;
        }
    }
    false
}

#[inline]
fn compute_bounds_slice(rects: &[UiRect]) -> UiRect {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        compute_bounds_neon(rects)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        compute_bounds_scalar(rects)
    }
}

#[inline]
fn contains_linear(rects: &[UiRect], x: i32, y: i32) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        contains_linear_neon(rects, x, y)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        contains_linear_scalar(rects, x, y)
    }
}

#[inline]
fn contains_point_slice(rects: &[UiRect], x: i32, y: i32) -> bool {
    let len = rects.len();
    if len == 0 {
        return false;
    }
    if len < CONTAINS_BSEARCH_THRESHOLD {
        return contains_linear(rects, x, y);
    }

    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if rects[mid].bottom <= y {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if lo >= len || rects[lo].top > y {
        return false;
    }

    let band_top = rects[lo].top;
    let mut end = lo + 1;
    while end < len && rects[end].top == band_top {
        end += 1;
    }

    contains_linear(&rects[lo..end], x, y)
}

#[inline]
fn validate_region_slice(rects: &[UiRect], bounds: UiRect) -> bool {
    if rects.is_empty() {
        return false;
    }

    if !rect_is_valid(bounds) && !rect_eq(bounds, INVALID_RECT) {
        return false;
    }

    let mut prev = rects[0];
    if !rect_is_valid(prev) && !rect_eq(prev, INVALID_RECT) {
        return false;
    }

    for &cur in &rects[1..] {
        if !rect_is_valid(cur) && !rect_eq(cur, INVALID_RECT) {
            return false;
        }
        if !rect_lt(prev, cur) {
            return false;
        }
        if cur.top == prev.top {
            if cur.bottom != prev.bottom || cur.left < prev.right {
                return false;
            }
        } else if cur.top < prev.bottom {
            return false;
        }
        prev = cur;
    }

    let computed = compute_bounds_slice(rects);
    rect_eq(computed, bounds)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_translate_inplace(
    rects: *mut UiRect,
    len: usize,
    dx: i32,
    dy: i32,
) {
    if rects.is_null() || len == 0 || (dx | dy) == 0 {
        return;
    }
    let slice = unsafe { slice::from_raw_parts_mut(rects, len) };

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        translate_inplace_neon(slice, dx, dy);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        translate_inplace_scalar(slice, dx, dy);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_compute_bounds(
    rects: *const UiRect,
    len: usize,
    out_bounds: *mut UiRect,
) -> bool {
    if rects.is_null() || out_bounds.is_null() || len == 0 {
        return false;
    }
    let slice = unsafe { slice::from_raw_parts(rects, len) };
    let bounds = compute_bounds_slice(slice);
    unsafe {
        out_bounds.write(bounds);
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_scale_inplace(
    rects: *mut UiRect,
    len: usize,
    sx: f32,
    sy: f32,
    round_outward: bool,
) {
    if rects.is_null() || len == 0 {
        return;
    }
    let slice = unsafe { slice::from_raw_parts_mut(rects, len) };

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        scale_inplace_neon(slice, sx, sy, round_outward);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scale_inplace_scalar(slice, sx, sy, round_outward);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_contains_point(
    rects: *const UiRect,
    len: usize,
    x: i32,
    y: i32,
) -> bool {
    if rects.is_null() || len == 0 {
        return false;
    }
    let slice = unsafe { slice::from_raw_parts(rects, len) };
    contains_point_slice(slice, x, y)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_region_validate(
    rects: *const UiRect,
    len: usize,
    bounds: *const UiRect,
) -> bool {
    if rects.is_null() || bounds.is_null() || len == 0 {
        return false;
    }
    let slice = unsafe { slice::from_raw_parts(rects, len) };
    let b = unsafe { bounds.read() };
    validate_region_slice(slice, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn r(left: i32, top: i32, right: i32, bottom: i32) -> UiRect {
        UiRect {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn test_translate_inplace_and_saturating_bounds() {
        let mut rects = [
            r(10, 20, 30, 40),
            r(-5, 0, 15, 25),
            r(i32::MAX - 2, i32::MIN + 2, i32::MAX, i32::MIN + 5),
        ];
        unsafe {
            yasvara_ui_region_translate_inplace(rects.as_mut_ptr(), rects.len(), 5, -10);
        }
        assert_eq!(rects[0], r(15, 10, 35, 30));
        assert_eq!(rects[1], r(0, -10, 20, 15));
        assert_eq!(rects[2], r(i32::MAX, i32::MIN, i32::MAX, i32::MIN));
    }

    #[test]
    fn test_compute_bounds_multiple_and_empty() {
        let rects = [
            r(10, 20, 30, 40),
            r(-5, 5, 50, 25),
            r(0, 100, 12, 120),
            r(3, -10, 100, 60),
            r(20, 20, 25, 25),
        ];
        let mut out = r(0, 0, 0, 0);
        let ok = unsafe { yasvara_ui_region_compute_bounds(rects.as_ptr(), rects.len(), &mut out) };
        assert!(ok);
        assert_eq!(out, r(-5, -10, 100, 120));
        assert_eq!(out, compute_bounds_scalar(&rects));
    }

    #[test]
    fn test_scale_inplace_nearest_and_outward() {
        let mut nearest = [r(1, 2, 5, 6), r(-3, 1, 3, 5)];
        unsafe {
            yasvara_ui_region_scale_inplace(nearest.as_mut_ptr(), nearest.len(), 1.5, 0.5, false);
        }
        assert_eq!(nearest[0], r(2, 1, 8, 3));
        assert_eq!(nearest[1], r(-4, 0, 4, 2));

        let mut outward = [r(1, 1, 5, 5)];
        unsafe {
            yasvara_ui_region_scale_inplace(outward.as_mut_ptr(), outward.len(), 1.5, 0.5, true);
        }
        assert_eq!(outward[0], r(1, 0, 8, 3));
    }

    #[test]
    fn test_contains_point_small_and_bsearch() {
        let small = [r(0, 0, 10, 10), r(20, 0, 30, 10), r(5, 10, 25, 20)];
        unsafe {
            assert!(yasvara_ui_region_contains_point(small.as_ptr(), small.len(), 0, 0));
            assert!(!yasvara_ui_region_contains_point(small.as_ptr(), small.len(), 10, 0));
            assert!(yasvara_ui_region_contains_point(small.as_ptr(), small.len(), 15, 15));
        }

        let mut large = [r(0, 0, 0, 0); 20];
        let mut idx = 0usize;
        while idx < 20 {
            let y0 = (idx as i32) * 10;
            large[idx] = r(idx as i32, y0, idx as i32 + 50, y0 + 10);
            idx += 1;
        }
        unsafe {
            assert!(yasvara_ui_region_contains_point(large.as_ptr(), large.len(), 25, 135));
            assert!(!yasvara_ui_region_contains_point(large.as_ptr(), large.len(), 5, 135));
        }
    }

    #[test]
    fn test_validate_region_invariants() {
        let valid = [r(0, 0, 10, 10), r(20, 0, 30, 10), r(5, 10, 25, 20)];
        let valid_bounds = r(0, 0, 30, 20);
        unsafe {
            assert!(yasvara_ui_region_validate(valid.as_ptr(), valid.len(), &valid_bounds));
            let bad_bounds = r(0, 0, 29, 20);
            assert!(!yasvara_ui_region_validate(valid.as_ptr(), valid.len(), &bad_bounds));
        }
    }
}
