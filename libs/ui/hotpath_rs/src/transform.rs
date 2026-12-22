//! Pure `#![no_std]` hot-path rewrite of `android::ui::Transform`
//! (`frameworks/native/libs/ui/Transform.cpp`).

use crate::{UiFloatRect, UiRect};

pub const ROT_0: u32 = 0;
pub const FLIP_H: u32 = 1;
pub const FLIP_V: u32 = 2;
pub const ROT_90: u32 = 4;
pub const ROT_180: u32 = FLIP_H | FLIP_V;
#[allow(dead_code)]
pub const ROT_270: u32 = ROT_180 | ROT_90;
pub const ROT_INVALID: u32 = 0x80;

#[allow(dead_code)]
pub const IDENTITY: u32 = 0;
pub const TRANSLATE: u32 = 0x1;
pub const ROTATE: u32 = 0x2;
pub const SCALE: u32 = 0x4;
pub const UNKNOWN: u32 = 0x8;

#[inline(always)]
fn is_zero(f: f32) -> bool {
    f.abs() <= 0.0
}

#[inline(always)]
fn abs_is_one(f: f32) -> bool {
    is_zero(f.abs() - 1.0)
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn floor_f32_scalar(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let truncated = (x as i64) as f32;
    if truncated > x {
        truncated - 1.0
    } else {
        truncated
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn ceil_f32_scalar(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let truncated = (x as i64) as f32;
    if truncated < x {
        truncated + 1.0
    } else {
        truncated
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn mat33_mul_neon(lhs: *const f32, rhs: *const f32, out: *mut f32) {
    use core::arch::aarch64::{vfmaq_n_f32, vgetq_lane_f32, vld1q_f32, vmulq_n_f32};

    unsafe {
        let a0_arr = [*lhs.add(0), *lhs.add(1), *lhs.add(2), 0.0];
        let a1_arr = [*lhs.add(3), *lhs.add(4), *lhs.add(5), 0.0];
        let a2_arr = [*lhs.add(6), *lhs.add(7), *lhs.add(8), 0.0];

        let a0 = vld1q_f32(a0_arr.as_ptr());
        let a1 = vld1q_f32(a1_arr.as_ptr());
        let a2 = vld1q_f32(a2_arr.as_ptr());

        let mut b = [0.0f32; 9];
        core::ptr::copy_nonoverlapping(rhs, b.as_mut_ptr(), 9);

        let mut col = 0usize;
        while col < 3 {
            let base = col * 3;
            let mut acc = vmulq_n_f32(a0, b[base]);
            acc = vfmaq_n_f32(acc, a1, b[base + 1]);
            acc = vfmaq_n_f32(acc, a2, b[base + 2]);
            *out.add(base) = vgetq_lane_f32::<0>(acc);
            *out.add(base + 1) = vgetq_lane_f32::<1>(acc);
            *out.add(base + 2) = vgetq_lane_f32::<2>(acc);
            col += 1;
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
unsafe fn mat33_mul_scalar(lhs: *const f32, rhs: *const f32, out: *mut f32) {
    unsafe {
        let mut a = [0.0f32; 9];
        let mut b = [0.0f32; 9];
        core::ptr::copy_nonoverlapping(lhs, a.as_mut_ptr(), 9);
        core::ptr::copy_nonoverlapping(rhs, b.as_mut_ptr(), 9);

        let mut col = 0usize;
        while col < 3 {
            let base = col * 3;
            let b0 = b[base];
            let b1 = b[base + 1];
            let b2 = b[base + 2];
            *out.add(base) = a[0] * b0 + a[3] * b1 + a[6] * b2;
            *out.add(base + 1) = a[1] * b0 + a[4] * b1 + a[7] * b2;
            *out.add(base + 2) = a[2] * b0 + a[5] * b1 + a[8] * b2;
            col += 1;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_mat33_mul(
    lhs: *const f32,
    rhs: *const f32,
    out: *mut f32,
) {
    if lhs.is_null() || rhs.is_null() || out.is_null() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        mat33_mul_neon(lhs, rhs, out);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        mat33_mul_scalar(lhs, rhs, out);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_mat33_inverse(
    m: *const f32,
    out: *mut f32,
) -> bool {
    if m.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        let a = *m.add(0);
        let c = *m.add(1);
        let b = *m.add(3);
        let d = *m.add(4);
        let tx = *m.add(6);
        let ty = *m.add(7);

        let det = a * d - c * b;
        if det == 0.0 || !det.is_finite() {
            return false;
        }
        let idet = 1.0f32 / det;

        let r00 = d * idet;
        let r01 = -c * idet;
        let r10 = -b * idet;
        let r11 = a * idet;

        let neg_tx = -tx;
        let neg_ty = -ty;

        *out.add(0) = r00;
        *out.add(1) = r01;
        *out.add(2) = 0.0;
        *out.add(3) = r10;
        *out.add(4) = r11;
        *out.add(5) = 0.0;
        *out.add(6) = r00 * neg_tx + r10 * neg_ty;
        *out.add(7) = r01 * neg_tx + r11 * neg_ty;
        *out.add(8) = 1.0;
    }
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn transform_float_rect_bounds_neon(
    m: *const f32,
    l: f32,
    t: f32,
    r: f32,
    b: f32,
) -> (f32, f32, f32, f32) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vmaxvq_f32, vminvq_f32};

    unsafe {
        let xs_arr = [l, r, l, r];
        let ys_arr = [t, t, b, b];
        let xs = vld1q_f32(xs_arr.as_ptr());
        let ys = vld1q_f32(ys_arr.as_ptr());

        let m0 = *m.add(0);
        let m1 = *m.add(1);
        let m3 = *m.add(3);
        let m4 = *m.add(4);
        let m6 = *m.add(6);
        let m7 = *m.add(7);

        let tx = vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(m6), xs, m0), ys, m3);
        let ty = vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(m7), xs, m1), ys, m4);

        (vminvq_f32(tx), vminvq_f32(ty), vmaxvq_f32(tx), vmaxvq_f32(ty))
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
unsafe fn transform_float_rect_bounds_scalar(
    m: *const f32,
    l: f32,
    t: f32,
    r: f32,
    b: f32,
) -> (f32, f32, f32, f32) {
    unsafe {
        let m0 = *m.add(0);
        let m1 = *m.add(1);
        let m3 = *m.add(3);
        let m4 = *m.add(4);
        let m6 = *m.add(6);
        let m7 = *m.add(7);

        let lt_x = m0 * l + m3 * t + m6;
        let lt_y = m1 * l + m4 * t + m7;
        let rt_x = m0 * r + m3 * t + m6;
        let rt_y = m1 * r + m4 * t + m7;
        let lb_x = m0 * l + m3 * b + m6;
        let lb_y = m1 * l + m4 * b + m7;
        let rb_x = m0 * r + m3 * b + m6;
        let rb_y = m1 * r + m4 * b + m7;

        let min_x = lt_x.min(rt_x).min(lb_x.min(rb_x));
        let min_y = lt_y.min(rt_y).min(lb_y.min(rb_y));
        let max_x = lt_x.max(rt_x).max(lb_x.max(rb_x));
        let max_y = lt_y.max(rt_y).max(lb_y.max(rb_y));
        (min_x, min_y, max_x, max_y)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_float_rect(
    m: *const f32,
    r: *const UiFloatRect,
    out: *mut UiFloatRect,
) {
    if m.is_null() || r.is_null() || out.is_null() {
        return;
    }
    unsafe {
        let src = *r;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (min_x, min_y, max_x, max_y) =
            transform_float_rect_bounds_neon(m, src.left, src.top, src.right, src.bottom);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let (min_x, min_y, max_x, max_y) =
            transform_float_rect_bounds_scalar(m, src.left, src.top, src.right, src.bottom);

        *out = UiFloatRect {
            left: min_x,
            top: min_y,
            right: max_x,
            bottom: max_y,
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_rect(
    m: *const f32,
    r: *const UiRect,
    out: *mut UiRect,
) {
    if m.is_null() || r.is_null() || out.is_null() {
        return;
    }
    unsafe {
        let src = *r;
        let l = src.left as f32;
        let t = src.top as f32;
        let rt = src.right as f32;
        let b = src.bottom as f32;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{
                vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vrndmq_f32,
            };
            let (min_x, min_y, max_x, max_y) = transform_float_rect_bounds_neon(m, l, t, rt, b);
            let bounds = [min_x, min_y, max_x, max_y];
            let rounded = vrndmq_f32(vaddq_f32(vld1q_f32(bounds.as_ptr()), vdupq_n_f32(0.5)));
            *out = UiRect {
                left: vgetq_lane_f32::<0>(rounded) as i32,
                top: vgetq_lane_f32::<1>(rounded) as i32,
                right: vgetq_lane_f32::<2>(rounded) as i32,
                bottom: vgetq_lane_f32::<3>(rounded) as i32,
            };
        }

        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let (min_x, min_y, max_x, max_y) = transform_float_rect_bounds_scalar(m, l, t, rt, b);
            *out = UiRect {
                left: floor_f32_scalar(min_x + 0.5) as i32,
                top: floor_f32_scalar(min_y + 0.5) as i32,
                right: floor_f32_scalar(max_x + 0.5) as i32,
                bottom: floor_f32_scalar(max_y + 0.5) as i32,
            };
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_rect_outwards(
    m: *const f32,
    r: *const UiRect,
    out: *mut UiRect,
) {
    if m.is_null() || r.is_null() || out.is_null() {
        return;
    }
    unsafe {
        let src = *r;
        let l = src.left as f32;
        let t = src.top as f32;
        let rt = src.right as f32;
        let b = src.bottom as f32;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{vgetq_lane_f32, vld1q_f32, vrndmq_f32, vrndpq_f32};
            let (min_x, min_y, max_x, max_y) = transform_float_rect_bounds_neon(m, l, t, rt, b);
            let bounds = [min_x, min_y, max_x, max_y];
            let v = vld1q_f32(bounds.as_ptr());
            let fl = vrndmq_f32(v);
            let ce = vrndpq_f32(v);
            *out = UiRect {
                left: vgetq_lane_f32::<0>(fl) as i32,
                top: vgetq_lane_f32::<1>(fl) as i32,
                right: vgetq_lane_f32::<2>(ce) as i32,
                bottom: vgetq_lane_f32::<3>(ce) as i32,
            };
        }

        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let (min_x, min_y, max_x, max_y) = transform_float_rect_bounds_scalar(m, l, t, rt, b);
            *out = UiRect {
                left: floor_f32_scalar(min_x) as i32,
                top: floor_f32_scalar(min_y) as i32,
                right: ceil_f32_scalar(max_x) as i32,
                bottom: ceil_f32_scalar(max_y) as i32,
            };
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_transform_classify_type(m: *const f32) -> u32 {
    if m.is_null() {
        return (ROT_INVALID << 8) | UNKNOWN;
    }
    unsafe {
        let a = *m.add(0);
        let c = *m.add(1);
        let b = *m.add(3);
        let d = *m.add(4);
        let x = *m.add(6);
        let y = *m.add(7);

        let mut scale = false;
        let mut flags = ROT_0;

        if is_zero(b) && is_zero(c) {
            if a < 0.0 {
                flags |= FLIP_H;
            }
            if d < 0.0 {
                flags |= FLIP_V;
            }
            if !abs_is_one(a) || !abs_is_one(d) {
                scale = true;
            }
        } else if is_zero(a) && is_zero(d) {
            flags |= ROT_90;
            if b > 0.0 {
                flags |= FLIP_V;
            }
            if c < 0.0 {
                flags |= FLIP_H;
            }
            if !abs_is_one(b) || !abs_is_one(c) {
                scale = true;
            }
        } else {
            flags = ROT_INVALID;
        }

        let mut ty = flags << 8;
        if (flags & ROT_INVALID) != 0 {
            ty |= UNKNOWN;
        } else {
            if (flags & ROT_90) != 0 || (flags & ROT_180) == ROT_180 {
                ty |= ROTATE;
            }
            if (flags & FLIP_H) != 0 {
                ty ^= SCALE;
            }
            if (flags & FLIP_V) != 0 {
                ty ^= SCALE;
            }
            if scale {
                ty |= SCALE;
            }
        }

        if !is_zero(x) || !is_zero(y) {
            ty |= TRANSLATE;
        }

        ty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    fn rot90(w: f32) -> [f32; 9] {
        [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, w, 0.0, 1.0]
    }

    fn assert_mat_eq(actual: &[f32; 9], expected: &[f32; 9]) {
        for i in 0..9 {
            assert!((actual[i] - expected[i]).abs() <= 1e-5);
        }
    }

    #[test]
    fn test_identity_and_classification() {
        unsafe {
            assert_eq!(yasvara_ui_transform_classify_type(ID.as_ptr()), IDENTITY);
            assert_eq!(
                yasvara_ui_transform_classify_type(rot90(0.0).as_ptr()),
                (ROT_90 << 8) | ROTATE
            );
        }
    }

    #[test]
    fn test_mul_and_inverse_roundtrip() {
        let m = [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 10.0, -4.0, 1.0];
        let mut inv = [0.0f32; 9];
        let mut prod = [0.0f32; 9];
        unsafe {
            assert!(yasvara_ui_transform_mat33_inverse(m.as_ptr(), inv.as_mut_ptr()));
            yasvara_ui_transform_mat33_mul(m.as_ptr(), inv.as_ptr(), prod.as_mut_ptr());
        }
        assert_mat_eq(&prod, &ID);
    }

    #[test]
    fn test_rect_transform() {
        let r90 = rot90(100.0);
        let rect = UiRect::new(10, 20, 40, 80);
        let mut out_rect = UiRect::EMPTY;
        unsafe {
            yasvara_ui_transform_rect(r90.as_ptr(), &rect, &mut out_rect);
        }
        assert_eq!(out_rect, UiRect::new(20, 10, 80, 40));
    }
}
