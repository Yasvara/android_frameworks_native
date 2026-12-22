//! LayerInfo frame-time math and RefreshRateHistory SoA ring buffer.
//! Strictly baseline AArch64 NEON (0 SVE/SVE2).

pub const HISTORY_SIZE: usize = 90;
pub const HISTORY_DURATION_NS: i64 = 2_000_000_000; // 2s
pub const MARGIN_CONSISTENT_FPS: f32 = 1.0;
pub const K_FREQUENT_LAYER_WINDOW_SIZE: usize = 4;
pub const K_NUM_SMALL_DIRTY_THRESHOLD: i32 = 2;
pub const K_MIN_PERIOD_BETWEEN_FRAMES_NS: i64 = (1e9_f32 / 240.0_f32) as i64; // 4_166_666
pub const K_MAX_PERIOD_BETWEEN_FRAMES_NS: i64 = 100_000_000; // 10 Hz
pub const K_MIN_PERIOD_BETWEEN_SMALL_DIRTY_FRAMES_NS: i64 = (1e9_f32 / 60.0_f32) as i64; // 16_666_666

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfFrameTimeDataPod {
    pub present_time_ns: i64,
    pub queue_time_ns: i64,
    pub pending_mode_change: bool,
    pub is_small_dirty: bool,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfRefreshRateStats {
    pub min_fps: f32,
    pub max_fps: f32,
    pub consistent: bool,
    pub has_data: bool,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfLayerFrequentInput {
    pub now_ns: i64,
    pub last_updated_time_ns: i64,
    pub active_threshold_ns: i64,
    pub max_period_for_frequent_ns: i64,
    pub total_frame_count: usize,
    pub is_frequency_conclusive: bool,
    pub last_refresh_rate_infrequent: bool,
    pub last_refresh_rate_animating: bool,
    pub _pad: [u8; 5],
    pub last_small_dirty_count: i32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfLayerFrequentResult {
    pub is_frequent: bool,
    pub clear_history: bool,
    pub is_conclusive: bool,
    pub is_small_dirty: bool,
    pub next_small_dirty_count: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfAvgFrameTimeResult {
    pub has_value: bool,
    pub _pad: [u8; 3],
    pub small_dirty_count: i32,
    pub average_ns: i64,
}

const _: () = assert!(core::mem::size_of::<SfFrameTimeDataPod>() == 24);
const _: () = assert!(core::mem::size_of::<SfRefreshRateStats>() == 12);
const _: () = assert!(core::mem::size_of::<SfLayerFrequentResult>() == 8);
const _: () = assert!(core::mem::size_of::<SfAvgFrameTimeResult>() == 16);

/// Fixed-capacity SoA circular buffer for `LayerInfo::RefreshRateHistory`.
/// Retains at most `HISTORY_SIZE - 1` (89) entries to match C++ `while (size >= HISTORY_SIZE)`.
pub struct SfRefreshRateHistory {
    fps: [f32; HISTORY_SIZE],
    timestamps: [i64; HISTORY_SIZE],
    head: usize,
    len: usize,
}

impl Default for SfRefreshRateHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl SfRefreshRateHistory {
    pub const fn new() -> Self {
        Self {
            fps: [0.0; HISTORY_SIZE],
            timestamps: [0; HISTORY_SIZE],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn add(&mut self, fps_value: f32, now_ns: i64) -> SfRefreshRateStats {
        let tail = (self.head + self.len) % HISTORY_SIZE;
        self.fps[tail] = fps_value;
        self.timestamps[tail] = now_ns;
        self.len += 1;

        while self.len >= HISTORY_SIZE
            || (self.len > 0 && now_ns.saturating_sub(self.timestamps[self.head]) > HISTORY_DURATION_NS)
        {
            self.head = (self.head + 1) % HISTORY_SIZE;
            self.len -= 1;
        }

        if self.len == 0 {
            return SfRefreshRateStats::default();
        }

        let (min_fps, max_fps) = self.min_max_fps();
        SfRefreshRateStats {
            min_fps,
            max_fps,
            consistent: (max_fps - min_fps) < MARGIN_CONSISTENT_FPS,
            has_data: true,
            _pad: [0; 2],
        }
    }

    #[inline]
    fn min_max_fps(&self) -> (f32, f32) {
        let first_len = (HISTORY_SIZE - self.head).min(self.len);
        let first = &self.fps[self.head..self.head + first_len];
        let (mut min_v, mut max_v) = min_max_f32_slice(first);
        if self.len > first_len {
            let second = &self.fps[..self.len - first_len];
            let (min2, max2) = min_max_f32_slice(second);
            if min2 < min_v {
                min_v = min2;
            }
            if max2 > max_v {
                max_v = max2;
            }
        }
        (min_v, max_v)
    }
}

#[inline]
pub fn min_max_f32_scalar(slice: &[f32]) -> (f32, f32) {
    let mut min_v = slice[0];
    let mut max_v = slice[0];
    let mut i = 1;
    while i < slice.len() {
        let v = slice[i];
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    (min_v, max_v)
}

#[inline]
pub fn min_max_f32_slice(slice: &[f32]) -> (f32, f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if slice.len() >= 4 {
            // SAFETY: target_arch = aarch64 and target_feature = neon guaranteed by cfg; len >= 4.
            return unsafe { min_max_f32_neon_aarch64(slice) };
        }
    }
    min_max_f32_scalar(slice)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn min_max_f32_neon_aarch64(slice: &[f32]) -> (f32, f32) {
    use core::arch::aarch64::{vld1q_f32, vmaxq_f32, vmaxvq_f32, vminq_f32, vminvq_f32};

    let n = slice.len();
    let ptr = slice.as_ptr();
    // SAFETY: Caller guarantees n >= 4; all loads stay within [0, n).
    unsafe {
        let mut vmin = vld1q_f32(ptr);
        let mut vmax = vmin;
        let mut i = 4;
        while i + 4 <= n {
            let v = vld1q_f32(ptr.add(i));
            vmin = vminq_f32(vmin, v);
            vmax = vmaxq_f32(vmax, v);
            i += 4;
        }
        let mut min_v = vminvq_f32(vmin);
        let mut max_v = vmaxvq_f32(vmax);
        while i < n {
            let v = *ptr.add(i);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            i += 1;
        }
        (min_v, max_v)
    }
}

/// Exact parity with `LayerInfo::calculateAverageFrameTime()` (`LayerInfo.cpp:236-303`).
pub fn calc_avg_frame_time(
    frames: &[SfFrameTimeDataPod],
    has_reported_fps: bool,
) -> SfAvgFrameTimeResult {
    if frames.len() < 2 {
        return SfAvgFrameTimeResult::default();
    }

    let mut is_missing_present_time = false;
    for f in frames {
        if f.pending_mode_change {
            return SfAvgFrameTimeResult::default();
        }
        if f.present_time_ns == 0 {
            is_missing_present_time = true;
        }
    }

    if is_missing_present_time && !has_reported_fps {
        return SfAvgFrameTimeResult::default();
    }

    let mut total_deltas: i64 = 0;
    let mut num_deltas: i64 = 0;
    let mut small_dirty_count: i32 = 0;
    let mut prev_idx: usize = 0;

    for i in 1..frames.len() {
        let curr_t = if is_missing_present_time {
            frames[i].queue_time_ns
        } else {
            frames[i].present_time_ns
        };
        let prev_t = if is_missing_present_time {
            frames[prev_idx].queue_time_ns
        } else {
            frames[prev_idx].present_time_ns
        };
        let curr_delta = curr_t - prev_t;

        if curr_delta < K_MIN_PERIOD_BETWEEN_FRAMES_NS {
            continue;
        }
        if frames[i].is_small_dirty && curr_delta < K_MIN_PERIOD_BETWEEN_SMALL_DIRTY_FRAMES_NS {
            small_dirty_count += 1;
            continue;
        }

        prev_idx = i;

        if curr_delta > K_MAX_PERIOD_BETWEEN_FRAMES_NS {
            continue;
        }

        total_deltas += curr_delta;
        num_deltas += 1;
    }

    if num_deltas == 0 {
        return SfAvgFrameTimeResult {
            has_value: false,
            _pad: [0; 3],
            small_dirty_count,
            average_ns: 0,
        };
    }

    let avg = (total_deltas as f64) / (num_deltas as f64);
    SfAvgFrameTimeResult {
        has_value: true,
        _pad: [0; 3],
        small_dirty_count,
        average_ns: avg as i64,
    }
}

/// Exact parity with `LayerInfo::isFrequent(nsecs_t now)` (`LayerInfo.cpp:87-150`).
pub fn eval_is_frequent(
    tail: &[SfFrameTimeDataPod],
    input: &SfLayerFrequentInput,
) -> SfLayerFrequentResult {
    if input.total_frame_count < K_FREQUENT_LAYER_WINDOW_SIZE {
        return SfLayerFrequentResult {
            is_frequent: true,
            clear_history: false,
            is_conclusive: true,
            is_small_dirty: false,
            next_small_dirty_count: input.last_small_dirty_count,
        };
    }

    if input.last_updated_time_ns < input.active_threshold_ns {
        return SfLayerFrequentResult {
            is_frequent: false,
            clear_history: false,
            is_conclusive: true,
            is_small_dirty: false,
            next_small_dirty_count: input.last_small_dirty_count,
        };
    }

    if tail.len() < K_FREQUENT_LAYER_WINDOW_SIZE {
        return SfLayerFrequentResult {
            is_frequent: true,
            clear_history: false,
            is_conclusive: true,
            is_small_dirty: false,
            next_small_dirty_count: input.last_small_dirty_count,
        };
    }

    let mut is_frequent = true;
    let mut is_infrequent = true;
    let mut small_dirty_count: i32 = 0;
    let n = tail.len() - 1;
    for i in 0..(K_FREQUENT_LAYER_WINDOW_SIZE - 1) {
        let curr = &tail[n - i];
        let prev = &tail[n - i - 1];
        if curr.queue_time_ns - prev.queue_time_ns < input.max_period_for_frequent_ns {
            is_infrequent = false;
            if curr.present_time_ns == 0 && curr.is_small_dirty {
                small_dirty_count += 1;
            }
        } else {
            is_frequent = false;
        }
    }

    let mut is_small_dirty = false;
    let mut next_small_dirty_count = input.last_small_dirty_count;
    if small_dirty_count >= K_NUM_SMALL_DIRTY_THRESHOLD {
        if next_small_dirty_count >= HISTORY_SIZE as i32 {
            is_small_dirty = true;
        } else {
            next_small_dirty_count += 1;
        }
    } else {
        next_small_dirty_count = 0;
    }

    if is_frequent || is_infrequent {
        return SfLayerFrequentResult {
            is_frequent,
            clear_history: is_frequent && !input.is_frequency_conclusive,
            is_conclusive: true,
            is_small_dirty,
            next_small_dirty_count,
        };
    }

    let fallback_frequent = !input.last_refresh_rate_infrequent;
    SfLayerFrequentResult {
        is_frequent: fallback_frequent,
        clear_history: fallback_frequent && input.last_refresh_rate_animating,
        is_conclusive: false,
        is_small_dirty: false,
        next_small_dirty_count,
    }
}
