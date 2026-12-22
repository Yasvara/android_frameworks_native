//! AArch64 NEON + HW CRC32C SIMD kernels for `memtrackproxy`.
//! Optimized for SM8735 (ARMv9.2-A Cortex-A720, baseline NEON + CRC32C, strictly 0 SVE/SVE2).

#[inline(always)]
pub fn neon_memeq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `a.len() == b.len()` and bounds are checked before every 16-byte load.
        unsafe { neon_memeq_aarch64(a, b) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        a == b
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn neon_memeq_aarch64(a: &[u8], b: &[u8]) -> bool {
    use core::arch::aarch64::*;
    let len = a.len();
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 16 <= len {
        let va = vld1q_u8(pa.add(i));
        let vb = vld1q_u8(pb.add(i));
        let cmp = vceqq_u8(va, vb);
        if vminvq_u8(cmp) == 0 {
            return false;
        }
        i += 16;
    }
    while i < len {
        if *pa.add(i) != *pb.add(i) {
            return false;
        }
        i += 1;
    }
    true
}

/// Bitmasks matching `android.hardware.memtrack.MemtrackRecord` constants.
pub const FLAG_SHARED: i32 = 1 << 3;
pub const FLAG_SHARED_PSS: i32 = 1 << 4;
pub const FLAG_PRIVATE: i32 = 1 << 5;

/// Single-pass NEON aggregation of SoA `(flags, size_in_bytes)` records.
/// Returns `(total_bytes, private_bytes, shared_bytes)` using saturating addition.
#[inline]
pub fn neon_sum_memtrack_records(flags: &[i32], sizes: &[i64]) -> (i64, i64, i64) {
    let n = flags.len().min(sizes.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `n <= flags.len()` and `n <= sizes.len()`.
        unsafe { neon_sum_memtrack_records_aarch64(flags, sizes, n) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_sum_memtrack_records(flags, sizes, n)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon_sum_memtrack_records_aarch64(
    flags: &[i32],
    sizes: &[i64],
    n: usize,
) -> (i64, i64, i64) {
    use core::arch::aarch64::*;
    let pf = flags.as_ptr();
    let ps = sizes.as_ptr();

    let mut total_v = vdupq_n_s64(0);
    let mut priv_v = vdupq_n_s64(0);
    let mut shared_v = vdupq_n_s64(0);
    let zero_i64 = vdupq_n_s64(0);
    let v_priv_bit = vdup_n_s32(FLAG_PRIVATE);
    let v_shared_bits = vdup_n_s32(FLAG_SHARED | FLAG_SHARED_PSS);
    let zero_i32 = vdup_n_s32(0);

    let mut i = 0usize;
    while i + 2 <= n {
        // Load 2x i64 sizes and 2x i32 flags.
        let s = vld1q_s64(ps.add(i));
        let f2 = vld1_s32(pf.add(i));

        // Clamp negative sizes to 0 branchlessly.
        let pos_mask = vcgtq_s64(s, zero_i64);
        let s_pos = vbslq_s64(pos_mask, s, zero_i64);
        total_v = vaddq_s64(total_v, s_pos);

        // Private mask: (flag & FLAG_PRIVATE) != 0 -> widen 2x i32 mask to 2x u64.
        let f_priv = vand_s32(f2, v_priv_bit);
        let is_priv = vcgt_s32(f_priv, zero_i32);
        let is_priv_u64 = vreinterpretq_u64_s64(vmovl_s32(vreinterpret_s32_u32(is_priv)));
        let priv_add = vbslq_s64(is_priv_u64, s_pos, zero_i64);
        priv_v = vaddq_s64(priv_v, priv_add);

        // Shared mask: (flag & (FLAG_SHARED | FLAG_SHARED_PSS)) != 0.
        let f_shared = vand_s32(f2, v_shared_bits);
        let is_shared = vcgt_s32(f_shared, zero_i32);
        let is_shared_u64 = vreinterpretq_u64_s64(vmovl_s32(vreinterpret_s32_u32(is_shared)));
        let shared_add = vbslq_s64(is_shared_u64, s_pos, zero_i64);
        shared_v = vaddq_s64(shared_v, shared_add);

        i += 2;
    }

    let mut total = vgetq_lane_s64::<0>(total_v).saturating_add(vgetq_lane_s64::<1>(total_v));
    let mut priv_b = vgetq_lane_s64::<0>(priv_v).saturating_add(vgetq_lane_s64::<1>(priv_v));
    let mut shared_b = vgetq_lane_s64::<0>(shared_v).saturating_add(vgetq_lane_s64::<1>(shared_v));

    while i < n {
        let s = (*ps.add(i)).max(0);
        let f = *pf.add(i);
        total = total.saturating_add(s);
        if (f & FLAG_PRIVATE) != 0 {
            priv_b = priv_b.saturating_add(s);
        }
        if (f & (FLAG_SHARED | FLAG_SHARED_PSS)) != 0 {
            shared_b = shared_b.saturating_add(s);
        }
        i += 1;
    }

    (total, priv_b, shared_b)
}

#[allow(dead_code)]
pub fn scalar_sum_memtrack_records(flags: &[i32], sizes: &[i64], n: usize) -> (i64, i64, i64) {
    let mut total = 0i64;
    let mut priv_b = 0i64;
    let mut shared_b = 0i64;
    for i in 0..n {
        let s = sizes[i].max(0);
        let f = flags[i];
        total = total.saturating_add(s);
        if (f & FLAG_PRIVATE) != 0 {
            priv_b = priv_b.saturating_add(s);
        }
        if (f & (FLAG_SHARED | FLAG_SHARED_PSS)) != 0 {
            shared_b = shared_b.saturating_add(s);
        }
    }
    (total, priv_b, shared_b)
}

/// Hardware CRC32C hash for `(pid, memtrack_type)` cache indexing.
#[inline(always)]
pub fn hw_hash_pid_type(pid: i32, mtype: i32) -> u32 {
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&pid.to_le_bytes());
    buf[4..8].copy_from_slice(&mtype.to_le_bytes());
    #[cfg(feature = "yasvara_hw")]
    {
        yasvara_hw::simd::crc32c_hw(0, &buf)
    }
    #[cfg(not(feature = "yasvara_hw"))]
    {
        // Fast FNV-1a fallback for host tests without yasvara_hw.
        let mut h: u32 = 0x811c_9dc5;
        for &b in &buf {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }
}
