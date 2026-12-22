//! Baseline AArch64 NEON + HW CRC32C kernels for SurfaceFlinger (strictly 0 SVE/SVE2).

/// Scalar oracle for weighted histogram sum: sum(buckets[i] as i64 * counts[i] as i64).
#[inline]
pub fn scalar_hist_weighted_sum(buckets: &[i32], counts: &[i32]) -> i64 {
    let n = buckets.len().min(counts.len());
    let mut sum: i64 = 0;
    let mut i = 0;
    while i < n {
        sum = sum.wrapping_add((buckets[i] as i64).wrapping_mul(counts[i] as i64));
        i += 1;
    }
    sum
}

/// NEON-accelerated weighted sum for i32 buckets and i32 counts (widened to i64 via vmlal_s32).
#[inline]
pub fn neon_hist_weighted_sum(buckets: &[i32], counts: &[i32]) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { neon_hist_weighted_sum_aarch64(buckets, counts) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_hist_weighted_sum(buckets, counts)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn neon_hist_weighted_sum_aarch64(buckets: &[i32], counts: &[i32]) -> i64 {
    use core::arch::aarch64::{
        vaddvq_s64, vdupq_n_s64, vget_low_s32, vld1q_s32, vmlal_high_s32, vmlal_s32,
    };

    let n = buckets.len().min(counts.len());
    let pb = buckets.as_ptr();
    let pc = counts.as_ptr();

    // SAFETY: All NEON intrinsics are valid on aarch64+neon; pointer offsets stay strictly < n.
    unsafe {
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut i = 0;

        while i + 4 <= n {
            let vb = vld1q_s32(pb.add(i));
            let vc = vld1q_s32(pc.add(i));
            acc0 = vmlal_s32(acc0, vget_low_s32(vb), vget_low_s32(vc));
            acc1 = vmlal_high_s32(acc1, vb, vc);
            i += 4;
        }

        let mut sum = vaddvq_s64(acc0).wrapping_add(vaddvq_s64(acc1));
        while i < n {
            sum = sum.wrapping_add((*pb.add(i) as i64).wrapping_mul(*pc.add(i) as i64));
            i += 1;
        }
        sum
    }
}

/// Scalar index search for an `i32` key in a slice.
#[inline]
pub fn scalar_find_i32(ids: &[i32], target: i32) -> Option<usize> {
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == target {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// NEON-accelerated index search for an `i32` layer ID in a contiguous slice.
#[inline]
pub fn neon_find_i32(ids: &[i32], target: i32) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { neon_find_i32_aarch64(ids, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_find_i32(ids, target)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn neon_find_i32_aarch64(ids: &[i32], target: i32) -> Option<usize> {
    use core::arch::aarch64::{vceqq_s32, vdupq_n_s32, vld1q_s32, vmaxvq_u32, vorrq_u32};

    let n = ids.len();
    let ptr = ids.as_ptr();

    // SAFETY: All NEON loads stay strictly within [0, n) bounds.
    unsafe {
        let vt = vdupq_n_s32(target);
        let mut i = 0;

        while i + 8 <= n {
            let v0 = vld1q_s32(ptr.add(i));
            let v1 = vld1q_s32(ptr.add(i + 4));
            let m0 = vceqq_s32(v0, vt);
            let m1 = vceqq_s32(v1, vt);
            if vmaxvq_u32(vorrq_u32(m0, m1)) != 0 {
                for lane in 0..8 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 8;
        }

        while i + 4 <= n {
            let v0 = vld1q_s32(ptr.add(i));
            if vmaxvq_u32(vceqq_s32(v0, vt)) != 0 {
                for lane in 0..4 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 4;
        }

        while i < n {
            if *ptr.add(i) == target {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

/// NEON-accelerated membership test for an `i32` layer ID.
#[inline]
pub fn neon_contains_layer_id(ids: &[i32], target: i32) -> bool {
    neon_find_i32(ids, target).is_some()
}

/// Hardware CRC32C hash for a 32-bit layer ID (via `yasvara_hw`), with FNV-1a host fallback.
#[inline]
pub fn hw_hash_layer_id(layer_id: i32) -> u32 {
    hw_hash_u32(layer_id as u32)
}

/// Scalar index search for a `u32` key in a slice.
#[inline]
pub fn scalar_find_u32(keys: &[u32], target: u32) -> Option<usize> {
    let mut i = 0;
    while i < keys.len() {
        if keys[i] == target {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// NEON-accelerated index search for a `u32` UID/key in a contiguous slice.
#[inline]
pub fn neon_find_u32(keys: &[u32], target: u32) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { neon_find_u32_aarch64(keys, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_find_u32(keys, target)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn neon_find_u32_aarch64(keys: &[u32], target: u32) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u32, vdupq_n_u32, vld1q_u32, vmaxvq_u32, vorrq_u32};

    let n = keys.len();
    let ptr = keys.as_ptr();

    // SAFETY: All NEON loads stay strictly within [0, n) bounds.
    unsafe {
        let vt = vdupq_n_u32(target);
        let mut i = 0;

        while i + 8 <= n {
            let v0 = vld1q_u32(ptr.add(i));
            let v1 = vld1q_u32(ptr.add(i + 4));
            let m0 = vceqq_u32(v0, vt);
            let m1 = vceqq_u32(v1, vt);
            if vmaxvq_u32(vorrq_u32(m0, m1)) != 0 {
                for lane in 0..8 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 8;
        }

        while i + 4 <= n {
            let v0 = vld1q_u32(ptr.add(i));
            if vmaxvq_u32(vceqq_u32(v0, vt)) != 0 {
                for lane in 0..4 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 4;
        }

        while i < n {
            if *ptr.add(i) == target {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

/// Hardware CRC32C hash for a 32-bit unsigned key (via `yasvara_hw`), with FNV-1a host fallback.
#[inline]
pub fn hw_hash_u32(key: u32) -> u32 {
    let bytes = key.to_le_bytes();
    #[cfg(feature = "yasvara_hw")]
    {
        yasvara_hw::simd::crc32c_hw(0x9e37_79b9, &bytes)
    }
    #[cfg(not(feature = "yasvara_hw"))]
    {
        let mut h: u32 = 0x811c_9dc5;
        for &b in &bytes {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }
}
