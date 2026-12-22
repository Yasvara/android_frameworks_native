//! FrontEnd LayerSnapshotBuilder & MergeableHierarchy geometry kernels
//! (strictly baseline AArch64 NEON128 `float32x4_t`, 0 SVE/SVE2).

/// 16-byte float rectangle matching `android::FloatRect` layout `[left, top, right, bottom]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SfFloatRect {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

/// 32-byte rounded corner radii matching `android::gui::CornerRadii`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SfCornerRadii {
    pub tl_x: f32,
    pub tl_y: f32,
    pub tr_x: f32,
    pub tr_y: f32,
    pub bl_x: f32,
    pub bl_y: f32,
    pub br_x: f32,
    pub br_y: f32,
}

pub const CORNER_MASK_TL: u8 = 1 << 0;
pub const CORNER_MASK_TR: u8 = 1 << 1;
pub const CORNER_MASK_BL: u8 = 1 << 2;
pub const CORNER_MASK_BR: u8 = 1 << 3;

/// Scalar oracle computing 4-bit overlap mask between `child` and the 4 rounded-corner regions
/// of `parent` defined by `radii`:
/// - bit 0 (0x1): top-left
/// - bit 1 (0x2): top-right
/// - bit 2 (0x4): bottom-left
/// - bit 3 (0x8): bottom-right
#[inline]
pub fn corners_overlap_mask_scalar(
    child: &SfFloatRect,
    parent: &SfFloatRect,
    radii: &SfCornerRadii,
) -> u8 {
    let overlaps = |l: f32, t: f32, r: f32, b: f32| -> bool {
        let il = child.left.max(l);
        let it = child.top.max(t);
        let ir = child.right.min(r);
        let ib = child.bottom.min(b);
        il < ir && it < ib
    };

    let mut mask: u8 = 0;
    if overlaps(
        parent.left,
        parent.top,
        parent.left + radii.tl_x,
        parent.top + radii.tl_y,
    ) {
        mask |= CORNER_MASK_TL;
    }
    if overlaps(
        parent.right - radii.tr_x,
        parent.top,
        parent.right,
        parent.top + radii.tr_y,
    ) {
        mask |= CORNER_MASK_TR;
    }
    if overlaps(
        parent.left,
        parent.bottom - radii.bl_y,
        parent.left + radii.bl_x,
        parent.bottom,
    ) {
        mask |= CORNER_MASK_BL;
    }
    if overlaps(
        parent.right - radii.br_x,
        parent.bottom - radii.br_y,
        parent.right,
        parent.bottom,
    ) {
        mask |= CORNER_MASK_BR;
    }
    mask
}

/// Handwritten AArch64 NEON128 4-corner simultaneous intersection kernel (0 SVE/SVE2).
///
/// Packs `[TL, TR, BL, BR]` across the 4 `f32` lanes of `float32x4_t` and evaluates all
/// 4 `FloatRect::intersect` + `!isEmpty()` checks in parallel.
#[inline]
pub fn corners_overlap_mask(
    child: &SfFloatRect,
    parent: &SfFloatRect,
    radii: &SfCornerRadii,
) -> u8 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { corners_overlap_mask_aarch64(child, parent, radii) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        corners_overlap_mask_scalar(child, parent, radii)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn corners_overlap_mask_aarch64(
    child: &SfFloatRect,
    parent: &SfFloatRect,
    radii: &SfCornerRadii,
) -> u8 {
    use core::arch::aarch64::{
        vaddvq_u32, vandq_u32, vcltq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32, vmaxq_f32, vminq_f32,
    };

    let c_left = [
        parent.left,
        parent.right - radii.tr_x,
        parent.left,
        parent.right - radii.br_x,
    ];
    let c_top = [
        parent.top,
        parent.top,
        parent.bottom - radii.bl_y,
        parent.bottom - radii.br_y,
    ];
    let c_right = [
        parent.left + radii.tl_x,
        parent.right,
        parent.left + radii.bl_x,
        parent.right,
    ];
    let c_bottom = [
        parent.top + radii.tl_y,
        parent.top + radii.tr_y,
        parent.bottom,
        parent.bottom,
    ];
    const WEIGHTS: [u32; 4] = [1, 2, 4, 8];

    // SAFETY: All stack arrays have 4 elements matching 128-bit `vld1q_*` loads.
    unsafe {
        let il = vmaxq_f32(vdupq_n_f32(child.left), vld1q_f32(c_left.as_ptr()));
        let it = vmaxq_f32(vdupq_n_f32(child.top), vld1q_f32(c_top.as_ptr()));
        let ir = vminq_f32(vdupq_n_f32(child.right), vld1q_f32(c_right.as_ptr()));
        let ib = vminq_f32(vdupq_n_f32(child.bottom), vld1q_f32(c_bottom.as_ptr()));

        let non_empty = vandq_u32(vcltq_f32(il, ir), vcltq_f32(it, ib));
        let bits = vandq_u32(non_empty, vld1q_u32(WEIGHTS.as_ptr()));
        vaddvq_u32(bits) as u8
    }
}

/// Scalar oracle for unioning a slice of `SfFloatRect`s (skipping empty rects).
#[inline]
pub fn merge_bounds_f32_scalar(rects: &[SfFloatRect]) -> Option<SfFloatRect> {
    let mut acc = SfFloatRect {
        left: f32::INFINITY,
        top: f32::INFINITY,
        right: f32::NEG_INFINITY,
        bottom: f32::NEG_INFINITY,
    };
    let mut any = false;
    for &r in rects {
        if r.left < r.right && r.top < r.bottom {
            any = true;
            if r.left < acc.left {
                acc.left = r.left;
            }
            if r.top < acc.top {
                acc.top = r.top;
            }
            if r.right > acc.right {
                acc.right = r.right;
            }
            if r.bottom > acc.bottom {
                acc.bottom = r.bottom;
            }
        }
    }
    if any { Some(acc) } else { None }
}

/// Handwritten AArch64 NEON128 bounding-box union over `SfFloatRect` slice (0 SVE/SVE2).
#[inline]
pub fn merge_bounds_f32(rects: &[SfFloatRect]) -> Option<SfFloatRect> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { merge_bounds_f32_aarch64(rects) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        merge_bounds_f32_scalar(rects)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn merge_bounds_f32_aarch64(rects: &[SfFloatRect]) -> Option<SfFloatRect> {
    use core::arch::aarch64::{
        vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vmaxq_f32, vminq_f32,
    };

    let n = rects.len();
    if n == 0 {
        return None;
    }

    let ptr = rects.as_ptr() as *const f32;
    // SAFETY: Each `SfFloatRect` is 4 contiguous `f32`s (`#[repr(C)]`), and `i < n`.
    unsafe {
        let mut vmin = vdupq_n_f32(f32::INFINITY);
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut any = false;

        let mut i = 0;
        while i < n {
            let v = vld1q_f32(ptr.add(i * 4));
            let l = vgetq_lane_f32::<0>(v);
            let t = vgetq_lane_f32::<1>(v);
            let r = vgetq_lane_f32::<2>(v);
            let b = vgetq_lane_f32::<3>(v);
            if l < r && t < b {
                any = true;
                vmin = vminq_f32(vmin, v);
                vmax = vmaxq_f32(vmax, v);
            }
            i += 1;
        }

        if any {
            Some(SfFloatRect {
                left: vgetq_lane_f32::<0>(vmin),
                top: vgetq_lane_f32::<1>(vmin),
                right: vgetq_lane_f32::<2>(vmax),
                bottom: vgetq_lane_f32::<3>(vmax),
            })
        } else {
            None
        }
    }
}
