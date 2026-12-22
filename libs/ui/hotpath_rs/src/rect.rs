//! Pure `#![no_std]` Rust Edition 2024 + handwritten AArch64 NEON128 hot-path
//! kernels mirroring AOSP `frameworks/native/libs/ui/Rect.cpp`, `include/ui/Rect.h`,
//! and `include/ui/FloatRect.h`.

use crate::{UiFloatRect, UiRect};

const HAL_TRANSFORM_FLIP_H: u32 = 1;
const HAL_TRANSFORM_FLIP_V: u32 = 2;
const HAL_TRANSFORM_ROT_90: u32 = 4;

#[inline(always)]
const fn rect_empty() -> UiRect {
    UiRect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
const fn rect_is_empty(r: UiRect) -> bool {
    r.right.wrapping_sub(r.left) <= 0 || r.bottom.wrapping_sub(r.top) <= 0
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn round_half_away_from_zero_i32(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn intersect_scalar(a: UiRect, b: UiRect) -> (UiRect, bool) {
    let res = UiRect {
        left: if a.left > b.left { a.left } else { b.left },
        top: if a.top > b.top { a.top } else { b.top },
        right: if a.right < b.right { a.right } else { b.right },
        bottom: if a.bottom < b.bottom {
            a.bottom
        } else {
            b.bottom
        },
    };
    (res, !rect_is_empty(res))
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn reduce_scalar(a: UiRect, exclude: UiRect) -> UiRect {
    let mut mask: u32 = 0;
    mask |= u32::from(exclude.left > a.left);
    mask |= u32::from(exclude.top > a.top) << 1;
    mask |= u32::from(exclude.right < a.right) << 2;
    mask |= u32::from(exclude.bottom < a.bottom) << 3;

    if mask == 0 {
        return rect_empty();
    }

    let mut result = a;
    if (mask & mask.wrapping_sub(1)) == 0 {
        if (mask & 1) != 0 {
            result.right = if result.right < exclude.left {
                result.right
            } else {
                exclude.left
            };
        } else if (mask & 2) != 0 {
            result.bottom = if result.bottom < exclude.top {
                result.bottom
            } else {
                exclude.top
            };
        } else if (mask & 4) != 0 {
            result.left = if result.left > exclude.right {
                result.left
            } else {
                exclude.right
            };
        } else if (mask & 8) != 0 {
            result.top = if result.top > exclude.bottom {
                result.top
            } else {
                exclude.bottom
            };
        }
    }
    result
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn transform_scalar(r: UiRect, xform: u32, width: i32, height: i32) -> UiRect {
    let mut res = r;
    if (xform & HAL_TRANSFORM_FLIP_H) != 0 {
        res = UiRect {
            left: width.wrapping_sub(res.right),
            top: res.top,
            right: width.wrapping_sub(res.left),
            bottom: res.bottom,
        };
    }
    if (xform & HAL_TRANSFORM_FLIP_V) != 0 {
        res = UiRect {
            left: res.left,
            top: height.wrapping_sub(res.bottom),
            right: res.right,
            bottom: height.wrapping_sub(res.top),
        };
    }
    if (xform & HAL_TRANSFORM_ROT_90) != 0 {
        res = UiRect {
            left: height.wrapping_sub(res.bottom),
            top: res.left,
            right: height.wrapping_sub(res.top),
            bottom: res.right,
        };
    }
    res
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn float_rect_to_rect_round_scalar(src: UiFloatRect) -> UiRect {
    UiRect {
        left: round_half_away_from_zero_i32(src.left),
        top: round_half_away_from_zero_i32(src.top),
        right: round_half_away_from_zero_i32(src.right),
        bottom: round_half_away_from_zero_i32(src.bottom),
    }
}

#[inline(always)]
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn scale_scalar(r: UiRect, scale: f32) -> UiRect {
    UiRect {
        left: round_half_away_from_zero_i32(r.left as f32 * scale),
        top: round_half_away_from_zero_i32(r.top as f32 * scale),
        right: round_half_away_from_zero_i32(r.right as f32 * scale),
        bottom: round_half_away_from_zero_i32(r.bottom as f32 * scale),
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{HAL_TRANSFORM_FLIP_H, HAL_TRANSFORM_FLIP_V, HAL_TRANSFORM_ROT_90, rect_empty};
    use crate::{UiFloatRect, UiRect};
    use core::arch::aarch64::{
        int32x2_t, int32x4_t, vcombine_s32, vcvtaq_s32_f32, vcvtq_f32_s32, vdupq_n_s32, vextq_s32,
        vget_high_s32, vget_low_s32, vgetq_lane_s32, vld1_s32, vld1q_f32, vld1q_s32, vmaxq_s32,
        vminq_s32, vmulq_n_f32, vst1q_s32, vsubq_s32,
    };

    #[inline(always)]
    unsafe fn intersect_vec(va: int32x4_t, vb: int32x4_t) -> (int32x4_t, bool) {
        unsafe {
            let v_max = vmaxq_s32(va, vb);
            let v_min = vminq_s32(va, vb);
            let v_res = vcombine_s32(vget_low_s32(v_max), vget_high_s32(v_min));
            let l = vgetq_lane_s32::<0>(v_res);
            let t = vgetq_lane_s32::<1>(v_res);
            let r = vgetq_lane_s32::<2>(v_res);
            let b = vgetq_lane_s32::<3>(v_res);
            let non_empty = r.wrapping_sub(l) > 0 && b.wrapping_sub(t) > 0;
            (v_res, non_empty)
        }
    }

    #[inline(always)]
    pub unsafe fn intersect(a: *const UiRect, b: *const UiRect, out: *mut UiRect) -> bool {
        unsafe {
            let va = vld1q_s32(a.cast::<i32>());
            let vb = vld1q_s32(b.cast::<i32>());
            let (v_res, non_empty) = intersect_vec(va, vb);
            vst1q_s32(out.cast::<i32>(), v_res);
            non_empty
        }
    }

    #[inline(always)]
    pub unsafe fn reduce(a: *const UiRect, exclude: *const UiRect, out: *mut UiRect) {
        unsafe {
            let va = vld1q_s32(a.cast::<i32>());
            let ve = vld1q_s32(exclude.cast::<i32>());

            let al = vgetq_lane_s32::<0>(va);
            let at = vgetq_lane_s32::<1>(va);
            let ar = vgetq_lane_s32::<2>(va);
            let ab = vgetq_lane_s32::<3>(va);

            let el = vgetq_lane_s32::<0>(ve);
            let et = vgetq_lane_s32::<1>(ve);
            let er = vgetq_lane_s32::<2>(ve);
            let eb = vgetq_lane_s32::<3>(ve);

            let mut mask: u32 = 0;
            mask |= u32::from(el > al);
            mask |= u32::from(et > at) << 1;
            mask |= u32::from(er < ar) << 2;
            mask |= u32::from(eb < ab) << 3;

            if mask == 0 {
                *out = rect_empty();
                return;
            }

            if (mask & mask.wrapping_sub(1)) != 0 {
                vst1q_s32(out.cast::<i32>(), va);
                return;
            }

            let mut res = UiRect {
                left: al,
                top: at,
                right: ar,
                bottom: ab,
            };
            if (mask & 1) != 0 {
                res.right = if ar < el { ar } else { el };
            } else if (mask & 2) != 0 {
                res.bottom = if ab < et { ab } else { et };
            } else if (mask & 4) != 0 {
                res.left = if al > er { al } else { er };
            } else if (mask & 8) != 0 {
                res.top = if at > eb { at } else { eb };
            }
            *out = res;
        }
    }

    #[inline(always)]
    fn vdup_lane_from_s32(x: i32, y: i32) -> int32x2_t {
        unsafe { vld1_s32([x, y].as_ptr()) }
    }

    #[inline(always)]
    pub unsafe fn transform(
        r: *const UiRect,
        xform: u32,
        width: i32,
        height: i32,
        out: *mut UiRect,
    ) {
        unsafe {
            let mut v = vld1q_s32(r.cast::<i32>());

            if (xform & HAL_TRANSFORM_FLIP_H) != 0 {
                let swapped = vextq_s32::<2>(v, v);
                let sub = vsubq_s32(vdupq_n_s32(width), swapped);
                v = vcombine_s32(
                    vdup_lane_from_s32(vgetq_lane_s32::<0>(sub), vgetq_lane_s32::<1>(v)),
                    vdup_lane_from_s32(vgetq_lane_s32::<2>(sub), vgetq_lane_s32::<3>(v)),
                );
            }

            if (xform & HAL_TRANSFORM_FLIP_V) != 0 {
                let swapped = vextq_s32::<2>(v, v);
                let sub = vsubq_s32(vdupq_n_s32(height), swapped);
                v = vcombine_s32(
                    vdup_lane_from_s32(vgetq_lane_s32::<0>(v), vgetq_lane_s32::<1>(sub)),
                    vdup_lane_from_s32(vgetq_lane_s32::<2>(v), vgetq_lane_s32::<3>(sub)),
                );
            }

            if (xform & HAL_TRANSFORM_ROT_90) != 0 {
                let l = vgetq_lane_s32::<0>(v);
                let t = vgetq_lane_s32::<1>(v);
                let r_val = vgetq_lane_s32::<2>(v);
                let b = vgetq_lane_s32::<3>(v);
                v = vcombine_s32(
                    vdup_lane_from_s32(height.wrapping_sub(b), l),
                    vdup_lane_from_s32(height.wrapping_sub(t), r_val),
                );
            }

            vst1q_s32(out.cast::<i32>(), v);
        }
    }

    #[inline(always)]
    pub unsafe fn float_rect_to_rect_round(src: *const UiFloatRect, out: *mut UiRect) {
        unsafe {
            let vf = vld1q_f32(src.cast::<f32>());
            let vi = vcvtaq_s32_f32(vf);
            vst1q_s32(out.cast::<i32>(), vi);
        }
    }

    #[inline(always)]
    pub unsafe fn scale(r: *const UiRect, scale_factor: f32, out: *mut UiRect) {
        unsafe {
            let vi = vld1q_s32(r.cast::<i32>());
            let vf = vmulq_n_f32(vcvtq_f32_s32(vi), scale_factor);
            let vr = vcvtaq_s32_f32(vf);
            vst1q_s32(out.cast::<i32>(), vr);
        }
    }

    #[inline(always)]
    pub unsafe fn batch_intersect(
        a: *const UiRect,
        clip: *const UiRect,
        out: *mut UiRect,
        len: usize,
    ) -> usize {
        unsafe {
            let vc = vld1q_s32(clip.cast::<i32>());
            let mut count: usize = 0;
            let mut i: usize = 0;

            while i + 4 <= len {
                let va0 = vld1q_s32(a.add(i).cast::<i32>());
                let va1 = vld1q_s32(a.add(i + 1).cast::<i32>());
                let va2 = vld1q_s32(a.add(i + 2).cast::<i32>());
                let va3 = vld1q_s32(a.add(i + 3).cast::<i32>());

                let (r0, ne0) = intersect_vec(va0, vc);
                let (r1, ne1) = intersect_vec(va1, vc);
                let (r2, ne2) = intersect_vec(va2, vc);
                let (r3, ne3) = intersect_vec(va3, vc);

                vst1q_s32(out.add(i).cast::<i32>(), r0);
                vst1q_s32(out.add(i + 1).cast::<i32>(), r1);
                vst1q_s32(out.add(i + 2).cast::<i32>(), r2);
                vst1q_s32(out.add(i + 3).cast::<i32>(), r3);

                count += usize::from(ne0) + usize::from(ne1) + usize::from(ne2) + usize::from(ne3);
                i += 4;
            }

            while i < len {
                let va = vld1q_s32(a.add(i).cast::<i32>());
                let (vr, ne) = intersect_vec(va, vc);
                vst1q_s32(out.add(i).cast::<i32>(), vr);
                count += usize::from(ne);
                i += 1;
            }

            count
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_rect_intersect(
    a: *const UiRect,
    b: *const UiRect,
    out: *mut UiRect,
) -> bool {
    if a.is_null() || b.is_null() || out.is_null() {
        return false;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::intersect(a, b, out) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let (res, non_empty) = intersect_scalar(unsafe { *a }, unsafe { *b });
        unsafe { *out = res };
        non_empty
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_rect_reduce(
    a: *const UiRect,
    exclude: *const UiRect,
    out: *mut UiRect,
) {
    if a.is_null() || exclude.is_null() || out.is_null() {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::reduce(a, exclude, out) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let res = reduce_scalar(unsafe { *a }, unsafe { *exclude });
        unsafe { *out = res };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_rect_transform(
    r: *const UiRect,
    xform: u32,
    width: i32,
    height: i32,
    out: *mut UiRect,
) {
    if r.is_null() || out.is_null() {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::transform(r, xform, width, height, out) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let res = transform_scalar(unsafe { *r }, xform, width, height);
        unsafe { *out = res };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_rect_scale(r: *const UiRect, scale: f32, out: *mut UiRect) {
    if r.is_null() || out.is_null() {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::scale(r, scale, out) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let res = scale_scalar(unsafe { *r }, scale);
        unsafe { *out = res };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_float_rect_to_rect_round(
    src: *const UiFloatRect,
    out: *mut UiRect,
) {
    if src.is_null() || out.is_null() {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::float_rect_to_rect_round(src, out) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let res = float_rect_to_rect_round_scalar(unsafe { *src });
        unsafe { *out = res };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_rect_batch_intersect(
    a: *const UiRect,
    clip: *const UiRect,
    out: *mut UiRect,
    len: usize,
) -> usize {
    if len == 0 || a.is_null() || clip.is_null() || out.is_null() {
        return 0;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::batch_intersect(a, clip, out, len) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let c = unsafe { *clip };
        let mut count: usize = 0;
        let mut i: usize = 0;
        while i < len {
            let (res, ne) = intersect_scalar(unsafe { *a.add(i) }, c);
            unsafe { *out.add(i) = res };
            count += usize::from(ne);
            i += 1;
        }
        count
    }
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

    const fn fr(left: f32, top: f32, right: f32, bottom: f32) -> UiFloatRect {
        UiFloatRect {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn test_intersect_overlap_and_empty() {
        let a = r(10, 20, 100, 200);
        let b = r(50, 10, 150, 120);
        let mut out = rect_empty();
        assert!(unsafe { yasvara_ui_rect_intersect(&a, &b, &mut out) });
        assert_eq!(out, r(50, 20, 100, 120));

        let c = r(200, 200, 300, 300);
        assert!(!unsafe { yasvara_ui_rect_intersect(&a, &c, &mut out) });
    }

    #[test]
    fn test_reduce_all_cases() {
        let base = r(10, 20, 100, 200);
        let mut out = r(1, 2, 3, 4);
        unsafe { yasvara_ui_rect_reduce(&base, &r(0, 0, 200, 300), &mut out) };
        assert_eq!(out, rect_empty());
        unsafe { yasvara_ui_rect_reduce(&base, &r(40, 0, 200, 300), &mut out) };
        assert_eq!(out, r(10, 20, 40, 200));
        unsafe { yasvara_ui_rect_reduce(&base, &r(20, 30, 80, 150), &mut out) };
        assert_eq!(out, base);
    }

    #[test]
    fn test_transform_all_hal_flags() {
        let base = r(10, 20, 30, 60);
        let mut out = rect_empty();
        unsafe { yasvara_ui_rect_transform(&base, HAL_TRANSFORM_ROT_90, 100, 200, &mut out) };
        assert_eq!(out, r(140, 10, 180, 30));
        unsafe { yasvara_ui_rect_transform(&base, 7, 100, 200, &mut out) };
        assert_eq!(out, r(20, 70, 60, 90));
    }

    #[test]
    fn test_float_rect_round_and_scale() {
        let mut out = rect_empty();
        unsafe { yasvara_ui_float_rect_to_rect_round(&fr(0.5, 2.5, -0.5, -2.5), &mut out) };
        assert_eq!(out, r(1, 3, -1, -3));
        unsafe { yasvara_ui_rect_scale(&r(1, 3, 5, -3), 0.5, &mut out) };
        assert_eq!(out, r(1, 2, 3, -2));
    }

    #[test]
    fn test_batch_intersect() {
        let input = [
            r(0, 0, 50, 50),
            r(200, 200, 300, 300),
            r(10, 10, 120, 120),
            r(100, 0, 150, 50),
            r(20, 20, 40, 40),
        ];
        let clip = r(0, 0, 100, 100);
        let mut out = [rect_empty(); 5];
        let count = unsafe { yasvara_ui_rect_batch_intersect(input.as_ptr(), &clip, out.as_mut_ptr(), 5) };
        assert_eq!(count, 3);
    }
}
