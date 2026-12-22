//! CompositionEngine Planner hot-path kernels (baseline AArch64 NEON128 + HW CRC32C, 0 SVE/SVE2).
//!
//! Accelerates:
//! 1. `Flattener::calculateDisplayCost` — single-pass NEON128 bounding-box + pixel-area cost
//!    without allocating or merging an `android::Region`.
//! 2. `LayerState::getNonBufferHash` — batch 64-bit hash combining with HW CRC32C.
//! 3. `LayerStack::getApproximateMatch` — NEON128 2-wide `u64` hash + composition-type pre-filter.

/// 16-byte integer rectangle matching `android::Rect` layout `[left, top, right, bottom]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfRectI32 {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Approximate match pre-filter outcomes for `LayerStack::getApproximateMatch`.
pub const PLANNER_APPROX_EXACT: u8 = 0;
pub const PLANNER_APPROX_SINGLE_DIFF: u8 = 1;
pub const PLANNER_APPROX_NO_MATCH: u8 = 2;

/// Scalar oracle for `Flattener::calculateDisplayCost`.
///
/// Mirrors AOSP `Flattener::calculateDisplayCost`:
/// - Each layer adds `width * height` (input read cost).
/// - Non-empty layers (`left < right && top < bottom`) expand the covered bounding box.
/// - If any layer has `is_client[i] != 0` and the bounding box is non-empty, adds
///   `2 * bbox_width * bbox_height` (GPU write + DPU read of client target).
#[inline]
pub fn planner_display_cost_scalar(rects: &[SfRectI32], is_client: &[u8]) -> usize {
    let n = rects.len().min(is_client.len());
    if n == 0 {
        return 0;
    }

    let mut min_l = i32::MAX;
    let mut min_t = i32::MAX;
    let mut max_r = i32::MIN;
    let mut max_b = i32::MIN;
    let mut has_non_empty = false;
    let mut has_client = false;
    let mut cost: i64 = 0;

    let mut i = 0;
    while i < n {
        let r = rects[i];
        let w = (r.right as i64).wrapping_sub(r.left as i64);
        let h = (r.bottom as i64).wrapping_sub(r.top as i64);
        cost = cost.wrapping_add(w.wrapping_mul(h));

        if r.left < r.right && r.top < r.bottom {
            has_non_empty = true;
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
        has_client |= is_client[i] != 0;
        i += 1;
    }

    if has_client && has_non_empty {
        let bw = (max_r as i64).wrapping_sub(min_l as i64);
        let bh = (max_b as i64).wrapping_sub(min_t as i64);
        cost = cost.wrapping_add(2i64.wrapping_mul(bw.wrapping_mul(bh)));
    }

    cost as usize
}

/// Handwritten AArch64 NEON128 display-cost & bounding-box kernel (0 SVE/SVE2).
#[inline]
pub fn planner_display_cost(rects: &[SfRectI32], is_client: &[u8]) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { planner_display_cost_aarch64(rects, is_client) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        planner_display_cost_scalar(rects, is_client)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn planner_display_cost_aarch64(rects: &[SfRectI32], is_client: &[u8]) -> usize {
    use core::arch::aarch64::{
        vdupq_n_s32, vgetq_lane_s32, vld1q_s32, vmaxq_s32, vminq_s32,
    };

    let n = rects.len().min(is_client.len());
    if n == 0 {
        return 0;
    }

    let rptr = rects.as_ptr() as *const i32;
    let cptr = is_client.as_ptr();

    // SAFETY: Each `SfRectI32` is 4 contiguous `i32`s (`#[repr(C)]`), and `i < n`.
    unsafe {
        let mut vmin = vdupq_n_s32(i32::MAX);
        let mut vmax = vdupq_n_s32(i32::MIN);
        let mut has_non_empty = false;
        let mut client_acc: u8 = 0;
        let mut cost: i64 = 0;

        let mut i = 0;
        while i < n {
            let v = vld1q_s32(rptr.add(i * 4));
            let l = vgetq_lane_s32::<0>(v);
            let t = vgetq_lane_s32::<1>(v);
            let r = vgetq_lane_s32::<2>(v);
            let b = vgetq_lane_s32::<3>(v);

            let w = (r as i64).wrapping_sub(l as i64);
            let h = (b as i64).wrapping_sub(t as i64);
            cost = cost.wrapping_add(w.wrapping_mul(h));

            if l < r && t < b {
                has_non_empty = true;
                vmin = vminq_s32(vmin, v);
                vmax = vmaxq_s32(vmax, v);
            }

            client_acc |= *cptr.add(i);
            i += 1;
        }

        if client_acc != 0 && has_non_empty {
            let bw = (vgetq_lane_s32::<2>(vmax) as i64)
                .wrapping_sub(vgetq_lane_s32::<0>(vmin) as i64);
            let bh = (vgetq_lane_s32::<3>(vmax) as i64)
                .wrapping_sub(vgetq_lane_s32::<1>(vmin) as i64);
            cost = cost.wrapping_add(2i64.wrapping_mul(bw.wrapping_mul(bh)));
        }

        cost as usize
    }
}

/// Combines a slice of 64-bit layer hashes using HW CRC32C (`yasvara_hw`) on AArch64,
/// or golden-ratio mixing fallback on host builds.
#[inline]
pub fn planner_hash_combine_batch(hashes: &[u64]) -> u64 {
    let mut lo: u32 = 0;
    let mut hi: u32 = 0;
    for &v in hashes {
        #[cfg(feature = "yasvara_hw")]
        {
            let b0 = v.to_le_bytes();
            let b1 = (v ^ 0x9e37_79b9_7f4a_7c15u64).to_le_bytes();
            lo = yasvara_hw::simd::crc32c_hw(lo, &b0);
            hi = yasvara_hw::simd::crc32c_hw(hi, &b1);
        }
        #[cfg(not(feature = "yasvara_hw"))]
        {
            let mixed = ((hi as u64) << 32) | (lo as u64);
            let next = mixed ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15u64)
                .wrapping_add(mixed << 6)
                .wrapping_add(mixed >> 2);
            lo = next as u32;
            hi = (next >> 32) as u32;
        }
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Scalar oracle for `LayerStack::getApproximateMatch` pre-filter.
#[inline]
pub fn planner_find_approx_mismatch_scalar(
    lhs_hashes: &[u64],
    rhs_hashes: &[u64],
    lhs_comp: &[i32],
    rhs_comp: &[i32],
    client_comp: i32,
) -> (u8, usize) {
    let n = lhs_hashes
        .len()
        .min(rhs_hashes.len())
        .min(lhs_comp.len())
        .min(rhs_comp.len());

    let mut found_diff: Option<usize> = None;
    let mut i = 0;
    while i < n {
        if lhs_hashes[i] != rhs_hashes[i] {
            let lc = lhs_comp[i];
            let rc = rhs_comp[i];
            if lc == client_comp && rc == client_comp {
                i += 1;
                continue;
            }
            if lc != rc || found_diff.is_some() {
                return (PLANNER_APPROX_NO_MATCH, 0);
            }
            found_diff = Some(i);
        }
        i += 1;
    }

    match found_diff {
        None => (PLANNER_APPROX_EXACT, 0),
        Some(idx) => (PLANNER_APPROX_SINGLE_DIFF, idx),
    }
}

/// Handwritten AArch64 NEON128 pre-filter for `LayerStack::getApproximateMatch` (0 SVE/SVE2).
///
/// Compares 2x `u64` layer hashes per 128-bit vector (`vld1q_u64` + `vceqq_u64`) and
/// only inspects `comp_type` on lanes where hashes actually differ.
#[inline]
pub fn planner_find_approx_mismatch(
    lhs_hashes: &[u64],
    rhs_hashes: &[u64],
    lhs_comp: &[i32],
    rhs_comp: &[i32],
    client_comp: i32,
) -> (u8, usize) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe {
            planner_find_approx_mismatch_aarch64(
                lhs_hashes,
                rhs_hashes,
                lhs_comp,
                rhs_comp,
                client_comp,
            )
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        planner_find_approx_mismatch_scalar(lhs_hashes, rhs_hashes, lhs_comp, rhs_comp, client_comp)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn planner_find_approx_mismatch_aarch64(
    lhs_hashes: &[u64],
    rhs_hashes: &[u64],
    lhs_comp: &[i32],
    rhs_comp: &[i32],
    client_comp: i32,
) -> (u8, usize) {
    use core::arch::aarch64::{vandq_u64, vceqq_u64, vgetq_lane_u64, vld1q_u64};

    let n = lhs_hashes
        .len()
        .min(rhs_hashes.len())
        .min(lhs_comp.len())
        .min(rhs_comp.len());
    let lp = lhs_hashes.as_ptr();
    let rp = rhs_hashes.as_ptr();
    let lcp = lhs_comp.as_ptr();
    let rcp = rhs_comp.as_ptr();

    let mut found_diff: Option<usize> = None;
    let mut i = 0;

    // SAFETY: All pointer offsets remain strictly < n.
    unsafe {
        // 4x unrolled (2x 128-bit NEON compares per iteration).
        while i + 4 <= n {
            let eq0 = vceqq_u64(vld1q_u64(lp.add(i)), vld1q_u64(rp.add(i)));
            let eq1 = vceqq_u64(vld1q_u64(lp.add(i + 2)), vld1q_u64(rp.add(i + 2)));
            let all_eq = vandq_u64(eq0, eq1);
            if (vgetq_lane_u64::<0>(all_eq) & vgetq_lane_u64::<1>(all_eq)) != u64::MAX {
                for lane in 0..4 {
                    let idx = i + lane;
                    if *lp.add(idx) != *rp.add(idx) {
                        let lc = *lcp.add(idx);
                        let rc = *rcp.add(idx);
                        if lc == client_comp && rc == client_comp {
                            continue;
                        }
                        if lc != rc || found_diff.is_some() {
                            return (PLANNER_APPROX_NO_MATCH, 0);
                        }
                        found_diff = Some(idx);
                    }
                }
            }
            i += 4;
        }

        while i + 2 <= n {
            let eq0 = vceqq_u64(vld1q_u64(lp.add(i)), vld1q_u64(rp.add(i)));
            if (vgetq_lane_u64::<0>(eq0) & vgetq_lane_u64::<1>(eq0)) != u64::MAX {
                for lane in 0..2 {
                    let idx = i + lane;
                    if *lp.add(idx) != *rp.add(idx) {
                        let lc = *lcp.add(idx);
                        let rc = *rcp.add(idx);
                        if lc == client_comp && rc == client_comp {
                            continue;
                        }
                        if lc != rc || found_diff.is_some() {
                            return (PLANNER_APPROX_NO_MATCH, 0);
                        }
                        found_diff = Some(idx);
                    }
                }
            }
            i += 2;
        }

        while i < n {
            if *lp.add(i) != *rp.add(i) {
                let lc = *lcp.add(i);
                let rc = *rcp.add(i);
                if !(lc == client_comp && rc == client_comp) {
                    if lc != rc || found_diff.is_some() {
                        return (PLANNER_APPROX_NO_MATCH, 0);
                    }
                    found_diff = Some(i);
                }
            }
            i += 1;
        }
    }

    match found_diff {
        None => (PLANNER_APPROX_EXACT, 0),
        Some(idx) => (PLANNER_APPROX_SINGLE_DIFF, idx),
    }
}
