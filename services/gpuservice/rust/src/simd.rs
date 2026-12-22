// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Hand-written AArch64 NEON + ARMv8.1 HW CRC32C primitives for `gpuservice`.
//!
//! Zero SVE/SVE2 (strictly SM8735 / Cortex-A720 NEON + HW CRC32C).

use std::hash::{BuildHasher, Hasher};

/// Sums a slice of `u64` values using 128-bit AArch64 NEON (`vld1q_u64` + `vaddq_u64`).
#[inline]
pub fn neon_sum_u64(values: &[u64]) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        let ptr = values.as_ptr();
        let len = values.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);

        while i + 4 <= len {
            let v0 = vld1q_u64(ptr.add(i));
            let v1 = vld1q_u64(ptr.add(i + 2));
            acc0 = vaddq_u64(acc0, v0);
            acc1 = vaddq_u64(acc1, v1);
            i += 4;
        }
        if i + 2 <= len {
            let v0 = vld1q_u64(ptr.add(i));
            acc0 = vaddq_u64(acc0, v0);
            i += 2;
        }
        let sum_vec = vaddq_u64(acc0, acc1);
        let mut total = vgetq_lane_u64(sum_vec, 0).wrapping_add(vgetq_lane_u64(sum_vec, 1));
        if i < len {
            total = total.wrapping_add(*ptr.add(i));
        }
        total
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        values.iter().fold(0u64, |a, &b| a.wrapping_add(b))
    }
}

/// Computes `(min, max, sum)` of `u64` timing/stat samples in a single 128-bit AArch64 NEON pass
/// using `vld1q_u64`, `vaddq_u64`, and branchless 2-lane `u64` min/max (`vcgtq_u64` + `vbslq_u64`).
#[inline]
pub fn neon_stats_u64(values: &[u64]) -> (u64, u64, u64) {
    if values.is_empty() {
        return (0, 0, 0);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        let ptr = values.as_ptr();
        let len = values.len();
        let mut i = 0usize;

        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);
        let mut vmin0 = vdupq_n_u64(u64::MAX);
        let mut vmin1 = vdupq_n_u64(u64::MAX);
        let mut vmax0 = vdupq_n_u64(0);
        let mut vmax1 = vdupq_n_u64(0);

        while i + 4 <= len {
            let v0 = vld1q_u64(ptr.add(i));
            let v1 = vld1q_u64(ptr.add(i + 2));

            acc0 = vaddq_u64(acc0, v0);
            acc1 = vaddq_u64(acc1, v1);

            vmin0 = vbslq_u64(vcgtq_u64(vmin0, v0), v0, vmin0);
            vmin1 = vbslq_u64(vcgtq_u64(vmin1, v1), v1, vmin1);

            vmax0 = vbslq_u64(vcgtq_u64(v0, vmax0), v0, vmax0);
            vmax1 = vbslq_u64(vcgtq_u64(v1, vmax1), v1, vmax1);

            i += 4;
        }
        if i + 2 <= len {
            let v0 = vld1q_u64(ptr.add(i));
            acc0 = vaddq_u64(acc0, v0);
            vmin0 = vbslq_u64(vcgtq_u64(vmin0, v0), v0, vmin0);
            vmax0 = vbslq_u64(vcgtq_u64(v0, vmax0), v0, vmax0);
            i += 2;
        }

        let sum_vec = vaddq_u64(acc0, acc1);
        let min_vec = vbslq_u64(vcgtq_u64(vmin0, vmin1), vmin1, vmin0);
        let max_vec = vbslq_u64(vcgtq_u64(vmax0, vmax1), vmax0, vmax1);

        let mut sum = vgetq_lane_u64(sum_vec, 0).wrapping_add(vgetq_lane_u64(sum_vec, 1));
        let mut min_v = vgetq_lane_u64(min_vec, 0).min(vgetq_lane_u64(min_vec, 1));
        let mut max_v = vgetq_lane_u64(max_vec, 0).max(vgetq_lane_u64(max_vec, 1));

        if i < len {
            let v = *ptr.add(i);
            sum = sum.wrapping_add(v);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        (min_v, max_v, sum)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let mut min_v = u64::MAX;
        let mut max_v = 0u64;
        let mut sum = 0u64;
        for &v in values {
            sum = sum.wrapping_add(v);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        (min_v, max_v, sum)
    }
}

#[inline]
pub fn crc32c(seed: u32, data: &[u8]) -> u32 {
    #[cfg(feature = "yasvara_hw")]
    {
        yasvara_hw::simd::crc32c_hw(seed, data)
    }
    #[cfg(not(feature = "yasvara_hw"))]
    {
        let mut crc = !seed;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            }
        }
        !crc
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Crc32cHasher {
    lo: u32,
    hi: u32,
}

impl Default for Crc32cHasher {
    #[inline]
    fn default() -> Self {
        Self {
            lo: 0x9E37_79B9,
            hi: 0x85EB_CA6B,
        }
    }
}

impl Hasher for Crc32cHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.lo = crc32c(self.lo, bytes);
        self.hi = crc32c(self.hi ^ (bytes.len() as u32), bytes);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.lo = crc32c(self.lo, &i.to_ne_bytes());
        self.hi = self.hi.wrapping_mul(0x27D4_EB2D) ^ (i as u32);
    }

    #[inline]
    fn finish(&self) -> u64 {
        ((self.hi as u64) << 32) | (self.lo as u64)
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Crc32cBuildHasher;

impl BuildHasher for Crc32cBuildHasher {
    type Hasher = Crc32cHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        Crc32cHasher::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_and_sum_edge_cases() {
        assert_eq!(neon_sum_u64(&[]), 0);
        assert_eq!(neon_stats_u64(&[]), (0, 0, 0));
        assert_eq!(neon_stats_u64(&[42]), (42, 42, 42));
        assert_eq!(neon_stats_u64(&[0]), (0, 0, 0));
        assert_eq!(neon_stats_u64(&[u64::MAX]), (u64::MAX, u64::MAX, u64::MAX));
        assert_eq!(neon_stats_u64(&[10, 5]), (5, 10, 15));
        assert_eq!(neon_stats_u64(&[10, 5, 20]), (5, 20, 35));
        let vals = [99, 1, 50, 7, 1000, 3, 42];
        assert_eq!(neon_sum_u64(&vals), 1202);
        assert_eq!(neon_stats_u64(&vals), (1, 1000, 1202));
    }
}
