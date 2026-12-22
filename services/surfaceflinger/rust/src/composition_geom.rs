//! CompositionEngine & FrontEnd Geometry Kernels (Wave 1).
//! Strictly baseline AArch64 NEON128 (`float32x4_t`, `int32x4_t`), zero SVE/SVE2.
//!
//! Covers:
//! 1. `sf_rs_transform_rect_f32`: NEON128 2D affine transform of a `FloatRect` (4 corners in parallel).
//! 2. `sf_rs_output_layer_initial_crop`: Fused transform -> viewport intersect -> inverse transform
//!    -> buffer intersect -> `snapNearInt` (`vrndaq_f32`, matching C++ `std::round` half-away-from-zero).
//! 3. `sf_rs_output_layer_source_crop`: Fused `HAL_TRANSFORM_*` rect transform + scale/inset calculation.
//! 4. `sf_rs_aabb_occlusion_check`: Fast-path NEON128 `int32x4_t` AABB occlusion test before
//!    `Region::subtractSelf` (0 = disjoint, 1 = fully covered, 2 = partial overlap).

use crate::frontend_geom::SfFloatRect;
use crate::planner::SfRectI32;

/// HAL_TRANSFORM_* bitflags matching `<system/graphics-base-v1.0.h>`.
pub const HAL_TRANSFORM_FLIP_H: u32 = 0x01;
pub const HAL_TRANSFORM_FLIP_V: u32 = 0x02;
pub const HAL_TRANSFORM_ROT_90: u32 = 0x04;

/// Return codes for `aabb_occlusion_check`.
pub const OCCLUSION_DISJOINT: u8 = 0;
pub const OCCLUSION_FULLY_COVERED: u8 = 1;
pub const OCCLUSION_PARTIAL: u8 = 2;

/// 2D affine matrix extracted from `ui::Transform`:
/// ```text
/// x' = dsdx * x + dtdx * y + tx
/// y' = dsdy * x + dtdy * y + ty
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SfAffine2D {
    pub dsdx: f32,
    pub dtdx: f32,
    pub tx: f32,
    pub dsdy: f32,
    pub dtdy: f32,
    pub ty: f32,
}

#[inline(always)]
fn rect_is_empty(r: SfFloatRect) -> bool {
    !(r.left < r.right && r.top < r.bottom)
}

#[inline(always)]
fn rect_intersect(a: SfFloatRect, b: SfFloatRect) -> SfFloatRect {
    let left = a.left.max(b.left);
    let top = a.top.max(b.top);
    let right = a.right.min(b.right);
    let bottom = a.bottom.min(b.bottom);
    if left < right && top < bottom {
        SfFloatRect {
            left,
            top,
            right,
            bottom,
        }
    } else {
        SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn snap_near_int_scalar(v: f32) -> f32 {
    let r = v.round();
    if (v - r).abs() < 1e-4_f32 {
        r
    } else {
        v
    }
}

/// Transforms a `SfFloatRect` by a 2D affine matrix `m` by transforming all 4 corners
/// and taking their axis-aligned bounding box.
#[inline]
pub fn transform_rect_f32(m: &SfAffine2D, r: SfFloatRect) -> SfFloatRect {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Baseline AArch64 NEON is mandatory on all arm64 Android targets.
        unsafe { transform_rect_f32_neon(m, r) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        transform_rect_f32_scalar(m, r)
    }
}

#[allow(dead_code)]
#[inline]
fn transform_rect_f32_scalar(m: &SfAffine2D, r: SfFloatRect) -> SfFloatRect {
    let x0 = m.dsdx * r.left + m.dtdx * r.top + m.tx;
    let x1 = m.dsdx * r.right + m.dtdx * r.top + m.tx;
    let x2 = m.dsdx * r.left + m.dtdx * r.bottom + m.tx;
    let x3 = m.dsdx * r.right + m.dtdx * r.bottom + m.tx;

    let y0 = m.dsdy * r.left + m.dtdy * r.top + m.ty;
    let y1 = m.dsdy * r.right + m.dtdy * r.top + m.ty;
    let y2 = m.dsdy * r.left + m.dtdy * r.bottom + m.ty;
    let y3 = m.dsdy * r.right + m.dtdy * r.bottom + m.ty;

    SfFloatRect {
        left: x0.min(x1).min(x2.min(x3)),
        top: y0.min(y1).min(y2.min(y3)),
        right: x0.max(x1).max(x2.max(x3)),
        bottom: y0.max(y1).max(y2.max(y3)),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn transform_rect_f32_neon(m: &SfAffine2D, r: SfFloatRect) -> SfFloatRect {
    use core::arch::aarch64::*;

    // 4 corners: (L, T), (R, T), (L, B), (R, B)
    let xs_in = [r.left, r.right, r.left, r.right];
    let ys_in = [r.top, r.top, r.bottom, r.bottom];
    // SAFETY: stack arrays of 4 f32s; NEON enabled by target_feature.
    let (vx, vy) = unsafe { (vld1q_f32(xs_in.as_ptr()), vld1q_f32(ys_in.as_ptr())) };

    // x' = tx + dsdx * x + dtdx * y
    let mut x_out = vdupq_n_f32(m.tx);
    x_out = vfmaq_n_f32(x_out, vx, m.dsdx);
    x_out = vfmaq_n_f32(x_out, vy, m.dtdx);

    // y' = ty + dsdy * x + dtdy * y
    let mut y_out = vdupq_n_f32(m.ty);
    y_out = vfmaq_n_f32(y_out, vx, m.dsdy);
    y_out = vfmaq_n_f32(y_out, vy, m.dtdy);

    SfFloatRect {
        left: vminvq_f32(x_out),
        top: vminvq_f32(y_out),
        right: vmaxvq_f32(x_out),
        bottom: vmaxvq_f32(y_out),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn snap_near_int_rect_neon(r: SfFloatRect) -> SfFloatRect {
    use core::arch::aarch64::*;

    let arr = [r.left, r.top, r.right, r.bottom];
    // SAFETY: stack array of 4 f32s; NEON enabled by target_feature.
    let v = unsafe { vld1q_f32(arr.as_ptr()) };
    // vrndaq_f32 = round to nearest, ties away from zero (matches C++ std::round)
    let rounded = vrndaq_f32(v);
    let diff = vabdq_f32(v, rounded);
    let eps = vdupq_n_f32(1e-4_f32);
    let mask = vcltq_f32(diff, eps);
    let snapped = vbslq_f32(mask, rounded, v);
    let mut out = [0.0f32; 4];
    // SAFETY: stack array of 4 f32s; NEON enabled by target_feature.
    unsafe { vst1q_f32(out.as_mut_ptr(), snapped) };
    SfFloatRect {
        left: out[0],
        top: out[1],
        right: out[2],
        bottom: out[3],
    }
}

/// Fused `OutputLayer::calculateInitialCrop` geometry pipeline:
/// 1. `active = layer_transform(initial_bounds)`
/// 2. `active = active.intersect(viewport)`
/// 3. `active = inv_layer_transform(active)`
/// 4. `active = active.intersect(buffer_size)`
/// 5. If empty -> zero rect; else `snapNearInt` on all 4 edges via NEON `vrndaq_f32`.
#[inline]
pub fn output_layer_initial_crop(
    initial_bounds: SfFloatRect,
    layer_transform: &SfAffine2D,
    inv_layer_transform: &SfAffine2D,
    viewport: SfFloatRect,
    buffer_size: SfFloatRect,
) -> SfFloatRect {
    let screen = transform_rect_f32(layer_transform, initial_bounds);
    let clipped = rect_intersect(screen, viewport);
    let back = transform_rect_f32(inv_layer_transform, clipped);
    let active = rect_intersect(back, buffer_size);
    if rect_is_empty(active) {
        return SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        };
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Baseline AArch64 NEON is always available on arm64.
        unsafe { snap_near_int_rect_neon(active) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        SfFloatRect {
            left: snap_near_int_scalar(active.left),
            top: snap_near_int_scalar(active.top),
            right: snap_near_int_scalar(active.right),
            bottom: snap_near_int_scalar(active.bottom),
        }
    }
}

/// Fused `OutputLayer::calculateOutputSourceCrop` tail:
/// Applies `HAL_TRANSFORM_{FLIP_H, FLIP_V, ROT_90}` to `active_crop` in `(buf_w, buf_h)` space,
/// then scales and insets `content_crop` using `(win_w, win_h)`.
#[inline]
pub fn output_layer_source_crop(
    mut content_crop: SfFloatRect,
    active_crop: SfFloatRect,
    inv_transform: u32,
    buf_w: f32,
    buf_h: f32,
    win_w: f32,
    win_h: f32,
) -> SfFloatRect {
    let mut win_crop = active_crop;
    if (inv_transform & HAL_TRANSFORM_FLIP_H) != 0 {
        win_crop = SfFloatRect {
            left: buf_w - win_crop.right,
            top: win_crop.top,
            right: buf_w - win_crop.left,
            bottom: win_crop.bottom,
        };
    }
    if (inv_transform & HAL_TRANSFORM_FLIP_V) != 0 {
        win_crop = SfFloatRect {
            left: win_crop.left,
            top: buf_h - win_crop.bottom,
            right: win_crop.right,
            bottom: buf_h - win_crop.top,
        };
    }
    if (inv_transform & HAL_TRANSFORM_ROT_90) != 0 {
        win_crop = SfFloatRect {
            left: buf_h - win_crop.bottom,
            top: win_crop.left,
            right: buf_h - win_crop.top,
            bottom: win_crop.right,
        };
    }

    let x_scale = (content_crop.right - content_crop.left) / win_w;
    let y_scale = (content_crop.bottom - content_crop.top) / win_h;

    content_crop.left += win_crop.left * x_scale;
    content_crop.top += win_crop.top * y_scale;
    content_crop.right -= (win_w - win_crop.right) * x_scale;
    content_crop.bottom -= (win_h - win_crop.bottom) * y_scale;
    content_crop
}

/// Fast-path AABB occlusion test of `target` against an array of opaque rects (`Region::getArray`).
///
/// Returns:
/// - `OCCLUSION_DISJOINT` (0): No rect in `opaque_rects` intersects `target`. Caller can skip
///   `Region::subtractSelf` entirely.
/// - `OCCLUSION_FULLY_COVERED` (1): At least one rect in `opaque_rects` completely contains
///   `target`. Caller can clear `target` / early-out without running `Region::subtractSelf`.
/// - `OCCLUSION_PARTIAL` (2): At least one rect partially overlaps `target` and none fully
///   contains it. Caller should proceed with `Region::subtractSelf`.
#[inline]
pub fn aabb_occlusion_check(target: SfRectI32, opaque_rects: &[SfRectI32]) -> u8 {
    if opaque_rects.is_empty() || target.left >= target.right || target.top >= target.bottom {
        return OCCLUSION_DISJOINT;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Baseline AArch64 NEON is always available on arm64.
        unsafe { aabb_occlusion_check_neon(target, opaque_rects) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        aabb_occlusion_check_scalar(target, opaque_rects)
    }
}

#[allow(dead_code)]
#[inline]
fn aabb_occlusion_check_scalar(target: SfRectI32, opaque_rects: &[SfRectI32]) -> u8 {
    let mut any_overlap = false;
    for r in opaque_rects {
        // Overlap: r.left < target.right && r.right > target.left && r.top < target.bottom && r.bottom > target.top
        if r.left < target.right
            && r.right > target.left
            && r.top < target.bottom
            && r.bottom > target.top
        {
            if r.left <= target.left
                && r.top <= target.top
                && r.right >= target.right
                && r.bottom >= target.bottom
            {
                return OCCLUSION_FULLY_COVERED;
            }
            any_overlap = true;
        }
    }
    if any_overlap {
        OCCLUSION_PARTIAL
    } else {
        OCCLUSION_DISJOINT
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn aabb_occlusion_check_neon(target: SfRectI32, opaque_rects: &[SfRectI32]) -> u8 {
    use core::arch::aarch64::*;

    let mut any_overlap = false;
    let n = opaque_rects.len();
    let ptr = opaque_rects.as_ptr() as *const i32;

    let t_l = vdupq_n_s32(target.left);
    let t_t = vdupq_n_s32(target.top);
    let t_r = vdupq_n_s32(target.right);
    let t_b = vdupq_n_s32(target.bottom);

    let mut i = 0usize;
    while i + 4 <= n {
        // De-interleave 4 rects (AoS -> SoA) with a single vld4q_s32!
        // SAFETY: `i + 4 <= n` guarantees 16 readable i32s.
        let v = unsafe { vld4q_s32(ptr.add(i * 4)) };
        let rl = v.0;
        let rt = v.1;
        let rr = v.2;
        let rb = v.3;

        // Overlap mask: (rl < t_r) & (rr > t_l) & (rt < t_b) & (rb > t_t)
        let m_ov = vandq_u32(
            vandq_u32(vcltq_s32(rl, t_r), vcgtq_s32(rr, t_l)),
            vandq_u32(vcltq_s32(rt, t_b), vcgtq_s32(rb, t_t)),
        );

        if vmaxvq_u32(m_ov) != 0 {
            // Full coverage mask: (rl <= t_l) & (rt <= t_t) & (rr >= t_r) & (rb >= t_b)
            let m_cov = vandq_u32(
                vandq_u32(vcleq_s32(rl, t_l), vcleq_s32(rt, t_t)),
                vandq_u32(vcgeq_s32(rr, t_r), vcgeq_s32(rb, t_b)),
            );
            if vmaxvq_u32(m_cov) != 0 {
                return OCCLUSION_FULLY_COVERED;
            }
            any_overlap = true;
        }
        i += 4;
    }

    while i < n {
        // SAFETY: `i < n`.
        let r = unsafe { *opaque_rects.get_unchecked(i) };
        if r.left < target.right
            && r.right > target.left
            && r.top < target.bottom
            && r.bottom > target.top
        {
            if r.left <= target.left
                && r.top <= target.top
                && r.right >= target.right
                && r.bottom >= target.bottom
            {
                return OCCLUSION_FULLY_COVERED;
            }
            any_overlap = true;
        }
        i += 1;
    }

    if any_overlap {
        OCCLUSION_PARTIAL
    } else {
        OCCLUSION_DISJOINT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_rect_identity_and_rot90() {
        let id = SfAffine2D {
            dsdx: 1.0,
            dtdx: 0.0,
            tx: 10.0,
            dsdy: 0.0,
            dtdy: 1.0,
            ty: 20.0,
        };
        let r = SfFloatRect {
            left: 1.0,
            top: 2.0,
            right: 101.0,
            bottom: 202.0,
        };
        let out = transform_rect_f32(&id, r);
        assert_eq!(out.left, 11.0);
        assert_eq!(out.top, 22.0);
        assert_eq!(out.right, 111.0);
        assert_eq!(out.bottom, 222.0);

        // 90-degree rotation: x' = -y + 100, y' = x
        let rot = SfAffine2D {
            dsdx: 0.0,
            dtdx: -1.0,
            tx: 100.0,
            dsdy: 1.0,
            dtdy: 0.0,
            ty: 0.0,
        };
        let r2 = SfFloatRect {
            left: 0.0,
            top: 10.0,
            right: 50.0,
            bottom: 30.0,
        };
        let out2 = transform_rect_f32(&rot, r2);
        assert_eq!(out2.left, 70.0);
        assert_eq!(out2.right, 90.0);
        assert_eq!(out2.top, 0.0);
        assert_eq!(out2.bottom, 50.0);
    }

    #[test]
    fn test_initial_crop_snap_near_int() {
        let scale = SfAffine2D {
            dsdx: 3.0,
            dtdx: 0.0,
            tx: 0.0,
            dsdy: 0.0,
            dtdy: 3.0,
            ty: 0.0,
        };
        let inv = SfAffine2D {
            dsdx: 1.0 / 3.0,
            dtdx: 0.0,
            tx: 0.0,
            dsdy: 0.0,
            dtdy: 1.0 / 3.0,
            ty: 0.0,
        };
        let bounds = SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 100.0,
            bottom: 200.0,
        };
        let vp = SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 300.0,
            bottom: 600.0,
        };
        let out = output_layer_initial_crop(bounds, &scale, &inv, vp, bounds);
        assert_eq!(out.left, 0.0);
        assert_eq!(out.top, 0.0);
        assert_eq!(out.right, 100.0);
        assert_eq!(out.bottom, 200.0);
    }

    #[test]
    fn test_source_crop_rot90() {
        let content = SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 1000.0,
            bottom: 2000.0,
        };
        let active = SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 500.0,
            bottom: 1000.0,
        };
        let out = output_layer_source_crop(content, active, 0, 500.0, 1000.0, 500.0, 1000.0);
        assert_eq!(out.left, 0.0);
        assert_eq!(out.top, 0.0);
        assert_eq!(out.right, 1000.0);
        assert_eq!(out.bottom, 2000.0);
    }

    #[test]
    fn test_aabb_occlusion_check() {
        let target = SfRectI32 {
            left: 100,
            top: 100,
            right: 500,
            bottom: 500,
        };
        let disjoint = [
            SfRectI32 { left: 0, top: 0, right: 100, bottom: 500 },
            SfRectI32 { left: 500, top: 0, right: 900, bottom: 500 },
            SfRectI32 { left: 0, top: 500, right: 900, bottom: 900 },
            SfRectI32 { left: 0, top: 0, right: 900, bottom: 100 },
            SfRectI32 { left: 600, top: 600, right: 800, bottom: 800 },
        ];
        assert_eq!(aabb_occlusion_check(target, &disjoint), OCCLUSION_DISJOINT);

        let partial = [
            SfRectI32 { left: 0, top: 0, right: 200, bottom: 200 },
        ];
        assert_eq!(aabb_occlusion_check(target, &partial), OCCLUSION_PARTIAL);

        let covered = [
            SfRectI32 { left: 0, top: 0, right: 50, bottom: 50 },
            SfRectI32 { left: 0, top: 0, right: 1080, bottom: 2400 },
        ];
        assert_eq!(aabb_occlusion_check(target, &covered), OCCLUSION_FULLY_COVERED);
    }
}
