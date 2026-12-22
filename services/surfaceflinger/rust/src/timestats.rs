//! Fixed-bucket histogram replacing `std::unordered_map<int32_t, int32_t>` in TimeStatsHelper.

use crate::simd;

/// Exact 85 canonical bucket edges from `TimeStatsHelper.cpp` (`HISTOGRAM_CONFIG`).
pub const HISTOGRAM_SIZE: usize = 85;
/// Padded to 88 (22 x 4 NEON lanes) so weighted sum executes without scalar tail.
pub const HISTOGRAM_PADDED_SIZE: usize = 88;

pub const HISTOGRAM_CONFIG: [i32; HISTOGRAM_PADDED_SIZE] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 38, 40, 42, 44, 46, 48, 50, 54, 58, 62, 66, 70, 74,
    78, 82, 86, 90, 94, 98, 102, 106, 110, 114, 118, 122, 126, 130, 134, 138, 142, 146, 150, 200,
    250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000,
    // 3 zero-padding lanes for 4-wide NEON alignment
    0, 0, 0,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SfHistBucket {
    pub ms: i32,
    pub count: i32,
}

#[derive(Clone)]
pub struct SfHistogram {
    counts: [i32; HISTOGRAM_PADDED_SIZE],
    total_count: i64,
    non_zero_buckets: usize,
}

impl Default for SfHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl SfHistogram {
    #[inline]
    pub const fn new() -> Self {
        Self {
            counts: [0; HISTOGRAM_PADDED_SIZE],
            total_count: 0,
            non_zero_buckets: 0,
        }
    }

    /// Maps `delta_ms` to one of the 85 canonical buckets using exact `std::lower_bound` semantics.
    #[inline]
    fn bucket_index(delta_ms: i32) -> Option<usize> {
        if delta_ms < 0 {
            return None;
        }
        if delta_ms <= 34 {
            return Some(delta_ms as usize);
        }
        if delta_ms <= 50 {
            // 35..=36 -> 35 (36ms), 37..=38 -> 36 (38ms), ..., 49..=50 -> 42 (50ms)
            return Some(35 + ((delta_ms - 35) / 2) as usize);
        }
        if delta_ms <= 150 {
            // 51..=54 -> 43 (54ms), ..., 147..=150 -> 67 (150ms)
            return Some(43 + ((delta_ms - 51) / 4) as usize);
        }
        if delta_ms >= 1000 {
            return Some(HISTOGRAM_SIZE - 1);
        }
        // 151..=200 -> 68 (200ms), ..., 951..=1000 -> 84 (1000ms)
        Some(68 + ((delta_ms - 151) / 50) as usize)
    }

    #[inline]
    pub fn insert(&mut self, delta_ms: i32) {
        if let Some(idx) = Self::bucket_index(delta_ms) {
            if self.counts[idx] == 0 {
                self.non_zero_buckets += 1;
            }
            self.counts[idx] = self.counts[idx].saturating_add(1);
            self.total_count += 1;
        }
    }

    #[inline]
    pub fn total_time(&self) -> i64 {
        simd::neon_hist_weighted_sum(&HISTOGRAM_CONFIG, &self.counts)
    }

    #[inline]
    pub const fn total_count(&self) -> i64 {
        self.total_count
    }

    #[inline]
    pub fn average_time(&self) -> f32 {
        if self.total_count == 0 {
            return 0.0;
        }
        (self.total_time() as f32) / (self.total_count as f32)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.counts = [0; HISTOGRAM_PADDED_SIZE];
        self.total_count = 0;
        self.non_zero_buckets = 0;
    }

    #[inline]
    pub const fn non_zero_count(&self) -> usize {
        self.non_zero_buckets
    }

    #[inline]
    pub fn get_count(&self, bucket_ms: i32) -> i32 {
        if let Some(idx) = Self::bucket_index(bucket_ms) {
            if HISTOGRAM_CONFIG[idx] == bucket_ms {
                return self.counts[idx];
            }
        }
        0
    }

    /// Exports non-zero buckets into `out`.
    /// - If `sort_by_count_desc == false`: ascending by `ms` (already sorted, O(85)).
    /// - If `sort_by_count_desc == true`: descending by `count`, tie-breaking ascending by `ms`
    ///   (matches `TimeStats.cpp` pulled histogram top-K ordering), truncated to `out.len()`.
    pub fn export_sorted(&self, out: &mut [SfHistBucket], sort_by_count_desc: bool) -> usize {
        if out.is_empty() || self.non_zero_buckets == 0 {
            return 0;
        }

        if !sort_by_count_desc {
            let mut written = 0;
            for (&ms, &c) in HISTOGRAM_CONFIG[..HISTOGRAM_SIZE]
                .iter()
                .zip(&self.counts[..HISTOGRAM_SIZE])
            {
                if c > 0 {
                    out[written] = SfHistBucket { ms, count: c };
                    written += 1;
                    if written == out.len() {
                        break;
                    }
                }
            }
            return written;
        }

        // Stack-allocated scratch buffer (85 * 8 = 680 bytes): zero heap allocations!
        let mut tmp = [SfHistBucket { ms: 0, count: 0 }; HISTOGRAM_SIZE];
        let mut n = 0;
        for (&ms, &c) in HISTOGRAM_CONFIG[..HISTOGRAM_SIZE]
            .iter()
            .zip(&self.counts[..HISTOGRAM_SIZE])
        {
            if c > 0 {
                tmp[n] = SfHistBucket { ms, count: c };
                n += 1;
            }
        }

        tmp[..n].sort_unstable_by(|a, b| b.count.cmp(&a.count).then_with(|| a.ms.cmp(&b.ms)));
        let copy_len = n.min(out.len());
        out[..copy_len].copy_from_slice(&tmp[..copy_len]);
        copy_len
    }
}
