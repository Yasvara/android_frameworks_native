//! SurfaceFlinger Rust FFI static library (Wave 1: TimeStats, FrameTracer, JankTracker).
//! Strictly baseline AArch64 NEON + HW CRC32C via `yasvara_hw` (0 SVE/SVE2).

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

pub mod composition_geom;
pub mod frame_timeline;
pub mod frametracer;
pub mod frontend_geom;
pub mod hwc_slot_cache;
pub mod jank;
pub mod layer_info;
pub mod planner;
pub mod rate_mappings;
pub mod refresh_rate;
pub mod session_layer_map;
pub mod simd;
pub mod timestats;
pub mod vsync_predictor;

use crate::composition_geom::{
    aabb_occlusion_check, output_layer_initial_crop, output_layer_source_crop, transform_rect_f32,
    SfAffine2D, OCCLUSION_DISJOINT,
};
use crate::frame_timeline::{
    calc_display_present_jitter, delay_match_vsync_cadence, SfTimelineItemPod, SfTokenRing,
};
use crate::frametracer::{SfPendingFenceEntry, SfPendingFenceRing};
use crate::frontend_geom::{
    corners_overlap_mask, merge_bounds_f32, SfCornerRadii, SfFloatRect,
};
use crate::hwc_slot_cache::{SfHwcSlotCache, SfHwcSlotResult};
use crate::jank::{SfJankBatcher, SfJankDataPod};
use crate::layer_info::{
    calc_avg_frame_time, eval_is_frequent, SfAvgFrameTimeResult, SfFrameTimeDataPod,
    SfLayerFrequentInput, SfLayerFrequentResult, SfRefreshRateHistory, SfRefreshRateStats,
};
use crate::planner::{
    planner_display_cost, planner_find_approx_mismatch, planner_hash_combine_batch, SfRectI32,
    PLANNER_APPROX_NO_MATCH,
};
use crate::rate_mappings::{SfRateMappings, SfUidFloatEntry, SfUidFloatMap};
use crate::refresh_rate::{
    calculate_layer_score, distance_score, distance_scores_batch, frame_rate_divisor,
    is_fractional_pair_or_multiple, SfLayerScoreParams,
};
use crate::session_layer_map::SfSessionLayerMap;
use crate::timestats::{SfHistBucket, SfHistogram};
use crate::vsync_predictor::{
    vsync_linear_regression, vsync_stability_stddev, SfVsyncRegressionResult,
    VSYNC_REGRESSION_INVALID,
};

// ===========================================================================
// TimeStats Histogram FFI
// ===========================================================================

/// Allocates a new `SfHistogram` on the heap.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_hist_new() -> *mut SfHistogram {
    Box::into_raw(Box::new(SfHistogram::new()))
}

/// Frees an `SfHistogram` allocated by `sf_rs_hist_new` or `sf_rs_hist_clone`.
///
/// # Safety
/// `ptr` must be null or a valid pointer previously returned by `sf_rs_hist_new`/`sf_rs_hist_clone`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_free(ptr: *mut SfHistogram) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was allocated via `Box::into_raw` and is not aliased.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Deep-clones an `SfHistogram`. Returns null if `ptr` is null.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_clone(ptr: *const SfHistogram) -> *mut SfHistogram {
    if ptr.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    let cloned = unsafe { (*ptr).clone() };
    Box::into_raw(Box::new(cloned))
}

/// Inserts a millisecond delta into the fixed-bucket histogram.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_insert(ptr: *mut SfHistogram, delta_ms: i32) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access to `ptr`.
        unsafe {
            (*ptr).insert(delta_ms);
        }
    }
}

/// Computes the weighted total time in milliseconds using NEON `vmlal_s32`.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_total_time(ptr: *const SfHistogram) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).total_time() }
}

/// Returns total inserted sample count.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_total_count(ptr: *const SfHistogram) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).total_count() }
}

/// Returns mean delta in milliseconds (`0.0` if empty).
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_average_time(ptr: *const SfHistogram) -> f32 {
    if ptr.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).average_time() }
}

/// Resets all buckets and counters to zero.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_clear(ptr: *mut SfHistogram) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access to `ptr`.
        unsafe {
            (*ptr).clear();
        }
    }
}

/// Returns the count for an exact canonical `bucket_ms` (0 if absent).
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_get_count(ptr: *const SfHistogram, bucket_ms: i32) -> i32 {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).get_count(bucket_ms) }
}

/// Returns the number of non-zero buckets.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_non_zero_count(ptr: *const SfHistogram) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).non_zero_count() }
}

/// Exports non-zero buckets into `out_ptr[..max_len]`.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfHistogram`.
/// If `max_len > 0`, `out_ptr` must be non-null and writable for `max_len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hist_export_sorted(
    ptr: *const SfHistogram,
    out_ptr: *mut SfHistBucket,
    max_len: usize,
    sort_by_count_desc: bool,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid and `out_ptr` has capacity `max_len`.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).export_sorted(out, sort_by_count_desc)
    }
}

// ===========================================================================
// FrameTracer Pending Fence Ring FFI
// ===========================================================================

/// Allocates a new `SfPendingFenceRing`.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_pending_fence_ring_new() -> *mut SfPendingFenceRing {
    Box::into_raw(Box::new(SfPendingFenceRing::new()))
}

/// Frees an `SfPendingFenceRing`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_pending_fence_ring_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_pending_fence_ring_free(ptr: *mut SfPendingFenceRing) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees ownership transfer back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Returns current number of pending fences.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfPendingFenceRing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_pending_fence_ring_len(ptr: *const SfPendingFenceRing) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).len() }
}

/// Copies the entry at `idx` into `out_entry`. Returns `false` if out of bounds.
///
/// # Safety
/// `ptr` must be null or valid; `out_entry` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_pending_fence_ring_get(
    ptr: *const SfPendingFenceRing,
    idx: usize,
    out_entry: *mut SfPendingFenceEntry,
) -> bool {
    if ptr.is_null() || out_entry.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `ptr` and `out_entry` are valid.
    unsafe {
        if let Some(entry) = (*ptr).get(idx) {
            *out_entry = entry;
            true
        } else {
            false
        }
    }
}

/// Appends a pending fence entry.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfPendingFenceRing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_pending_fence_ring_push(
    ptr: *mut SfPendingFenceRing,
    entry: SfPendingFenceEntry,
) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).push(entry);
        }
    }
}

/// Removes entry at `idx` in O(1) via swap-remove, writing the freed C++ slot index to `out_freed_slot`.
///
/// # Safety
/// `ptr` must be null or valid; `out_freed_slot` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_pending_fence_ring_swap_remove(
    ptr: *mut SfPendingFenceRing,
    idx: usize,
    out_freed_slot: *mut u32,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees exclusive mutable access to `ptr` and valid `out_freed_slot` if non-null.
    unsafe {
        if let Some(slot) = (*ptr).swap_remove(idx) {
            if !out_freed_slot.is_null() {
                *out_freed_slot = slot;
            }
            true
        } else {
            false
        }
    }
}

/// Checks if a signaled fence timestamp is valid for trace emission.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_pending_fence_should_emit(
    signal_time_ns: i64,
    start_time_ns: i64,
    deadline_ns: i64,
) -> bool {
    SfPendingFenceRing::should_emit(signal_time_ns, start_time_ns, deadline_ns)
}

// ===========================================================================
// JankTracker Batcher FFI
// ===========================================================================

/// Allocates a new `SfJankBatcher` (`batch_size == 0` defaults to 50).
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_jank_batcher_new(batch_size: usize) -> *mut SfJankBatcher {
    Box::into_raw(Box::new(SfJankBatcher::new(batch_size)))
}

/// Frees an `SfJankBatcher`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_jank_batcher_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_jank_batcher_free(ptr: *mut SfJankBatcher) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees ownership transfer back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Pushes one `SfJankDataPod` for `layer_id`. If `allow_flush` is true and the layer reaches
/// `batch_size`, drains into `out_buf[..out_cap]` and writes `out_max_vsync`.
///
/// # Safety
/// `ptr` and `data` must be valid if non-null; if `out_cap > 0`, `out_buf` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_jank_batcher_push(
    ptr: *mut SfJankBatcher,
    layer_id: i32,
    data: *const SfJankDataPod,
    allow_flush: bool,
    out_buf: *mut SfJankDataPod,
    out_cap: usize,
    out_max_vsync: *mut i64,
) -> usize {
    if ptr.is_null() || data.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers and buffer capacity.
    unsafe {
        let out = if out_buf.is_null() || out_cap == 0 {
            &mut []
        } else {
            core::slice::from_raw_parts_mut(out_buf, out_cap)
        };
        let (count, max_vsync) = (*ptr).push(layer_id, *data, allow_flush, out);
        if !out_max_vsync.is_null() {
            *out_max_vsync = max_vsync;
        }
        count
    }
}

/// Returns buffered `JankData` count for `layer_id`.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfJankBatcher`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_jank_batcher_pending_len(
    ptr: *const SfJankBatcher,
    layer_id: i32,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ptr` is valid for shared read.
    unsafe { (*ptr).pending_len(layer_id) }
}

/// Drains buffered `JankData` for `layer_id` into `out_buf[..out_cap]`.
///
/// # Safety
/// `ptr` must be valid; if `out_cap > 0`, `out_buf` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_jank_batcher_drain(
    ptr: *mut SfJankBatcher,
    layer_id: i32,
    out_buf: *mut SfJankDataPod,
    out_cap: usize,
    out_max_vsync: *mut i64,
) -> usize {
    if ptr.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers and capacity.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_buf, out_cap);
        let (count, max_vsync) = (*ptr).drain_layer(layer_id, out);
        if !out_max_vsync.is_null() {
            *out_max_vsync = max_vsync;
        }
        count
    }
}

/// Clears all buffered jank data across all layers.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfJankBatcher`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_jank_batcher_clear(ptr: *mut SfJankBatcher) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).clear();
        }
    }
}

// ===========================================================================
// SIMD Helpers FFI
// ===========================================================================

/// NEON-accelerated `i32` layer ID membership test.
///
/// # Safety
/// If `len > 0`, `ids_ptr` must be non-null and readable for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_contains_layer_id(
    ids_ptr: *const i32,
    len: usize,
    target_id: i32,
) -> bool {
    if ids_ptr.is_null() || len == 0 {
        return false;
    }
    // SAFETY: Caller guarantees `ids_ptr` is readable for `len` elements.
    let ids = unsafe { core::slice::from_raw_parts(ids_ptr, len) };
    simd::neon_contains_layer_id(ids, target_id)
}

/// Hardware CRC32C hash for a layer ID.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_hash_layer_id(layer_id: i32) -> u32 {
    simd::hw_hash_layer_id(layer_id)
}

// ===========================================================================
// Wave 2: VSyncPredictor Linear Regression & Stability Stddev FFI
// ===========================================================================

/// Runs fixed-point linear regression on vsync timestamps (NEON `i64x2`, 0 SVE).
///
/// # Safety
/// If `len > 0`, `timestamps_ptr` must be non-null and readable for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_vsync_linear_regression(
    timestamps_ptr: *const i64,
    len: usize,
    current_timestamp: i64,
    oldest_ts: i64,
    ideal_period: i64,
    predictor_threshold_ns: i64,
    outlier_tolerance_percent: u64,
) -> SfVsyncRegressionResult {
    if timestamps_ptr.is_null() || len == 0 {
        return SfVsyncRegressionResult {
            slope: ideal_period,
            intercept: 0,
            status: VSYNC_REGRESSION_INVALID,
            _pad: [0; 7],
        };
    }
    // SAFETY: Caller guarantees `timestamps_ptr` is readable for `len` elements.
    let ts = unsafe { core::slice::from_raw_parts(timestamps_ptr, len) };
    vsync_linear_regression(
        ts,
        current_timestamp,
        oldest_ts,
        ideal_period,
        predictor_threshold_ns,
        outlier_tolerance_percent,
    )
}

/// Computes HW vsync stability standard deviation in nanoseconds (NEON `f64x2`, 0 SVE).
///
/// # Safety
/// If `len > 0`, `errors_ptr` must be non-null and readable for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_vsync_stability_stddev(
    errors_ptr: *const i64,
    len: usize,
) -> i64 {
    if errors_ptr.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `errors_ptr` is readable for `len` elements.
    let errs = unsafe { core::slice::from_raw_parts(errors_ptr, len) };
    vsync_stability_stddev(errs)
}

// ===========================================================================
// Wave 2: LayerInfo Frame-Time Math & RefreshRateHistory FFI
// ===========================================================================

/// Allocates a new `SfRefreshRateHistory` SoA ring buffer.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_rr_history_new() -> *mut SfRefreshRateHistory {
    Box::into_raw(Box::new(SfRefreshRateHistory::new()))
}

/// Frees an `SfRefreshRateHistory`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_rr_history_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rr_history_free(ptr: *mut SfRefreshRateHistory) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers ownership back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Clears all entries in `SfRefreshRateHistory`.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfRefreshRateHistory`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rr_history_clear(ptr: *mut SfRefreshRateHistory) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).clear();
        }
    }
}

/// Adds a refresh rate sample, evicts expired entries, and returns NEON min/max stats.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfRefreshRateHistory`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rr_history_add(
    ptr: *mut SfRefreshRateHistory,
    fps_value: f32,
    now_ns: i64,
) -> SfRefreshRateStats {
    if ptr.is_null() {
        return SfRefreshRateStats::default();
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).add(fps_value, now_ns) }
}

/// Returns current number of stored refresh-rate history entries.
///
/// # Safety
/// `ptr` must be null or point to a valid `SfRefreshRateHistory`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rr_history_len(ptr: *const SfRefreshRateHistory) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid shared read.
    unsafe { (*ptr).len() }
}

/// Calculates average frame time from `frames_ptr[..len]`.
///
/// # Safety
/// If `len > 0`, `frames_ptr` must be readable for `len` elements; `out_result` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_layer_calc_avg_frame_time(
    frames_ptr: *const SfFrameTimeDataPod,
    len: usize,
    has_reported_fps: bool,
    out_result: *mut SfAvgFrameTimeResult,
) -> bool {
    if out_result.is_null() {
        return false;
    }
    if frames_ptr.is_null() || len == 0 {
        // SAFETY: `out_result` checked non-null.
        unsafe {
            *out_result = SfAvgFrameTimeResult::default();
        }
        return false;
    }
    // SAFETY: Caller guarantees `frames_ptr` is readable for `len` elements and `out_result` is writable.
    unsafe {
        let frames = core::slice::from_raw_parts(frames_ptr, len);
        let res = calc_avg_frame_time(frames, has_reported_fps);
        *out_result = res;
        res.has_value
    }
}

/// Evaluates whether a layer is frequent based on the last 4 frames and state.
///
/// # Safety
/// `input` must be valid if non-null; if `tail_len > 0`, `tail4_ptr` must be readable for `tail_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_layer_is_frequent(
    tail4_ptr: *const SfFrameTimeDataPod,
    tail_len: usize,
    input: *const SfLayerFrequentInput,
) -> SfLayerFrequentResult {
    if input.is_null() {
        return SfLayerFrequentResult::default();
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let tail = if tail4_ptr.is_null() || tail_len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(tail4_ptr, tail_len)
        };
        eval_is_frequent(tail, &*input)
    }
}

// ===========================================================================
// Wave 2: RefreshRateSelector Pure-Math Scoring FFI
// ===========================================================================

/// Computes `ratio^2` distance score between `reference_fps` and `refresh_fps`.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_distance_score(reference_fps: f32, refresh_fps: f32) -> f32 {
    distance_score(reference_fps, refresh_fps)
}

/// NEON batch distance score for `len` refresh rates.
///
/// # Safety
/// If `len > 0`, both `refresh_fps_ptr` and `out_scores_ptr` must be valid for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_distance_scores_batch(
    reference_fps: f32,
    refresh_fps_ptr: *const f32,
    len: usize,
    out_scores_ptr: *mut f32,
) {
    if refresh_fps_ptr.is_null() || out_scores_ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller guarantees valid buffers of length `len`.
    unsafe {
        let rates = core::slice::from_raw_parts(refresh_fps_ptr, len);
        let out = core::slice::from_raw_parts_mut(out_scores_ptr, len);
        distance_scores_batch(reference_fps, rates, out);
    }
}

/// Returns integer frame-rate divisor or `0` if not within tolerance.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_frame_rate_divisor(display_fps: f32, layer_fps: f32) -> i32 {
    frame_rate_divisor(display_fps, layer_fps)
}

/// Checks if two frame rates form a 1000/1001 fractional pair or multiple.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_is_fractional_pair_or_multiple(a_fps: f32, b_fps: f32) -> bool {
    is_fractional_pair_or_multiple(a_fps, b_fps)
}

/// Computes `RefreshRateSelector::calculateLayerScoreLocked` in pure Rust.
///
/// # Safety
/// `layer` must be null or point to a valid `SfLayerScoreParams`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_calculate_layer_score(
    layer: *const SfLayerScoreParams,
    refresh_fps: f32,
    refresh_period_ns: i64,
    max_app_request_fps: f32,
    is_seamless_switch: bool,
) -> f32 {
    if layer.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees `layer` is valid for shared read.
    unsafe {
        calculate_layer_score(
            &*layer,
            refresh_fps,
            refresh_period_ns,
            max_app_request_fps,
            is_seamless_switch,
        )
    }
}

// ===========================================================================
// Wave 2: Rate & Small-Area Allow Mappings FFI
// ===========================================================================

/// Allocates a new `SfRateMappings` backing store.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_rate_mappings_new() -> *mut SfRateMappings {
    Box::into_raw(Box::new(SfRateMappings::new()))
}

/// Frees an `SfRateMappings`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_rate_mappings_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_free(ptr: *mut SfRateMappings) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers ownership back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Looks up frame rate override for `uid` (backdoor first, then content if supported).
///
/// # Safety
/// `ptr` and `out_hz` must be valid if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_get(
    ptr: *const SfRateMappings,
    uid: u32,
    supports_by_content: bool,
    out_hz: *mut f32,
) -> bool {
    if ptr.is_null() || out_hz.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        if let Some(hz) = (*ptr).get(uid, supports_by_content) {
            *out_hz = hz;
            true
        } else {
            false
        }
    }
}

/// Returns `max(content.len(), backdoor.len())`.
///
/// # Safety
/// `ptr` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_max_count(ptr: *const SfRateMappings) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid shared read.
    unsafe { (*ptr).max_count() }
}

/// Exports merged backdoor + content overrides into `out_ptr[..max_len]`.
///
/// # Safety
/// `ptr` must be valid; if `max_len > 0`, `out_ptr` must be writable for `max_len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_export_all(
    ptr: *const SfRateMappings,
    supports_by_content: bool,
    out_ptr: *mut SfUidFloatEntry,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid buffer.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).export_all(supports_by_content, out)
    }
}

/// Exports either the backdoor or content table into `out_ptr[..max_len]`.
///
/// # Safety
/// `ptr` must be valid; if `max_len > 0`, `out_ptr` must be writable for `max_len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_export_table(
    ptr: *const SfRateMappings,
    backdoor: bool,
    out_ptr: *mut SfUidFloatEntry,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid buffer.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).export_table(backdoor, out)
    }
}

/// Updates content override table if changed under `isApproxEqual`.
///
/// # Safety
/// `ptr` must be valid; if `len > 0`, `entries_ptr` must be readable for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_update_content(
    ptr: *mut SfRateMappings,
    entries_ptr: *const SfUidFloatEntry,
    len: usize,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let entries = if entries_ptr.is_null() || len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(entries_ptr, len)
        };
        (*ptr).update_content(entries)
    }
}

/// Sets or removes (when `hz == 0.0`) a backdoor override for `uid`.
///
/// # Safety
/// `ptr` must be null or valid for exclusive mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_rate_mappings_set_backdoor(
    ptr: *mut SfRateMappings,
    uid: u32,
    hz: f32,
) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).set_backdoor(uid, hz);
        }
    }
}

/// Allocates a new `SfUidFloatMap`.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_uid_f32_map_new() -> *mut SfUidFloatMap {
    Box::into_raw(Box::new(SfUidFloatMap::new()))
}

/// Frees an `SfUidFloatMap`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_uid_f32_map_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_uid_f32_map_free(ptr: *mut SfUidFloatMap) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers ownership back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Replaces `SfUidFloatMap` entries with valid values in `[min_val, max_val]` (first-wins).
///
/// # Safety
/// `ptr` must be valid; if `len > 0`, `entries_ptr` must be readable for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_uid_f32_map_replace_if_valid(
    ptr: *mut SfUidFloatMap,
    entries_ptr: *const SfUidFloatEntry,
    len: usize,
    min_val: f32,
    max_val: f32,
) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let entries = if entries_ptr.is_null() || len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(entries_ptr, len)
        };
        (*ptr).replace_if_valid(entries, min_val, max_val);
    }
}

/// Inserts `(key, value)` only if `key` is absent (`std::unordered_map::emplace` semantics).
///
/// # Safety
/// `ptr` must be null or valid for exclusive mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_uid_f32_map_insert_if_absent(
    ptr: *mut SfUidFloatMap,
    key: u32,
    value: f32,
) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).insert_if_absent(key, value);
        }
    }
}

/// Looks up `key` in `SfUidFloatMap`.
///
/// # Safety
/// `ptr` and `out_value` must be valid if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_uid_f32_map_get(
    ptr: *const SfUidFloatMap,
    key: u32,
    out_value: *mut f32,
) -> bool {
    if ptr.is_null() || out_value.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        if let Some(v) = (*ptr).get(key) {
            *out_value = v;
            true
        } else {
            false
        }
    }
}

// ===========================================================================
// Wave 2: FrameTimeline TokenRing & Pure Jank Math FFI
// ===========================================================================

/// Allocates a new O(1) `SfTokenRing`.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_token_ring_new() -> *mut SfTokenRing {
    Box::into_raw(Box::new(SfTokenRing::new()))
}

/// Frees an `SfTokenRing`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_token_ring_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_token_ring_free(ptr: *mut SfTokenRing) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers ownership back to Rust.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Generates next monotonic token and stores `item` in O(1).
///
/// # Safety
/// `ptr` must be null or valid for exclusive mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_token_ring_generate(
    ptr: *mut SfTokenRing,
    item: SfTimelineItemPod,
) -> i64 {
    if ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).generate(item) }
}

/// Retrieves predictions for `token` in O(1) with exact 500-token expiry.
///
/// # Safety
/// `ptr` and `out_item` must be valid if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_token_ring_get(
    ptr: *const SfTokenRing,
    token: i64,
    out_item: *mut SfTimelineItemPod,
) -> bool {
    if ptr.is_null() || out_item.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        if let Some(item) = (*ptr).get(token) {
            *out_item = item;
            true
        } else {
            false
        }
    }
}

/// Pure display present jitter helper.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_calc_display_present_jitter(
    present_delay: i64,
    refresh_period_ns: i64,
) -> i64 {
    calc_display_present_jitter(present_delay, refresh_period_ns)
}

/// Pure vsync cadence matching helper.
#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_delay_match_vsync_cadence(
    present_delay: i64,
    refresh_period_ns: i64,
    present_threshold_ns: i64,
    threshold_anim_period_ns: i64,
) -> bool {
    delay_match_vsync_cadence(
        present_delay,
        refresh_period_ns,
        present_threshold_ns,
        threshold_anim_period_ns,
    )
}

// ===========================================================================
// Host Unit Tests
// ===========================================================================

// ===========================================================================
// Wave 3: CompositionEngine Planner FFI (NEON128 + HW CRC32C)
// ===========================================================================

/// Computes display cost and bounding box in a single NEON128 pass.
///
/// # Safety
/// If `len > 0`, `rects_ptr` and `is_client_ptr` must be valid for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_planner_display_cost(
    rects_ptr: *const SfRectI32,
    is_client_ptr: *const u8,
    len: usize,
) -> usize {
    if len == 0 || rects_ptr.is_null() || is_client_ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid slices of length `len`.
    let (rects, is_client) = unsafe {
        (
            core::slice::from_raw_parts(rects_ptr, len),
            core::slice::from_raw_parts(is_client_ptr, len),
        )
    };
    planner_display_cost(rects, is_client)
}

/// Combines an array of 64-bit layer hashes using HW CRC32C (or fallback mixer).
///
/// # Safety
/// If `len > 0`, `hashes_ptr` must be valid for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_planner_hash_combine_batch(
    hashes_ptr: *const u64,
    len: usize,
) -> u64 {
    if len == 0 || hashes_ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid slice of length `len`.
    let hashes = unsafe { core::slice::from_raw_parts(hashes_ptr, len) };
    planner_hash_combine_batch(hashes)
}

/// NEON128 pre-filter for `LayerStack::getApproximateMatch`.
///
/// # Safety
/// If `len > 0`, all four input pointers must be valid for `len` elements.
/// `out_diff_idx` may be null or point to a writable `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_planner_find_approx_mismatch(
    lhs_hashes_ptr: *const u64,
    rhs_hashes_ptr: *const u64,
    lhs_comp_ptr: *const i32,
    rhs_comp_ptr: *const i32,
    len: usize,
    client_comp_type: i32,
    out_diff_idx: *mut usize,
) -> u8 {
    if len == 0 {
        if !out_diff_idx.is_null() {
            // SAFETY: Caller guarantees `out_diff_idx` is valid for write.
            unsafe {
                *out_diff_idx = 0;
            }
        }
        return crate::planner::PLANNER_APPROX_EXACT;
    }
    if lhs_hashes_ptr.is_null()
        || rhs_hashes_ptr.is_null()
        || lhs_comp_ptr.is_null()
        || rhs_comp_ptr.is_null()
    {
        return PLANNER_APPROX_NO_MATCH;
    }
    // SAFETY: Caller guarantees valid slices of length `len`.
    let (lhs_h, rhs_h, lhs_c, rhs_c) = unsafe {
        (
            core::slice::from_raw_parts(lhs_hashes_ptr, len),
            core::slice::from_raw_parts(rhs_hashes_ptr, len),
            core::slice::from_raw_parts(lhs_comp_ptr, len),
            core::slice::from_raw_parts(rhs_comp_ptr, len),
        )
    };
    let (status, idx) = planner_find_approx_mismatch(lhs_h, rhs_h, lhs_c, rhs_c, client_comp_type);
    if !out_diff_idx.is_null() {
        // SAFETY: Caller guarantees `out_diff_idx` is valid for write.
        unsafe {
            *out_diff_idx = idx;
        }
    }
    status
}

// ===========================================================================
// Wave 3: FrontEnd Geometry FFI (NEON128 float32x4_t)
// ===========================================================================

/// Evaluates all 4 rounded-corner region overlaps in parallel (bit0=TL, bit1=TR, bit2=BL, bit3=BR).
///
/// # Safety
/// All three pointers must be non-null and valid for shared reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_corners_overlap_mask(
    child_rect: *const SfFloatRect,
    parent_rect: *const SfFloatRect,
    radii: *const SfCornerRadii,
) -> u8 {
    if child_rect.is_null() || parent_rect.is_null() || radii.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers for shared read.
    unsafe { corners_overlap_mask(&*child_rect, &*parent_rect, &*radii) }
}

/// Computes the union bounding box of non-empty `SfFloatRect`s using NEON128.
///
/// # Safety
/// If `len > 0`, `rects_ptr` must be valid for `len` elements. `out_bounds` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_merge_bounds_f32(
    rects_ptr: *const SfFloatRect,
    len: usize,
    out_bounds: *mut SfFloatRect,
) -> bool {
    if len == 0 || rects_ptr.is_null() || out_bounds.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid slice of length `len`.
    let rects = unsafe { core::slice::from_raw_parts(rects_ptr, len) };
    if let Some(bounds) = merge_bounds_f32(rects) {
        // SAFETY: Caller guarantees `out_bounds` is valid for write.
        unsafe {
            *out_bounds = bounds;
        }
        true
    } else {
        false
    }
}

// ===========================================================================
// Wave 3: PowerAdvisor ADPF SessionLayerMap FFI (NEON128 vceqq_s32)
// ===========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_session_layer_map_new() -> *mut SfSessionLayerMap {
    Box::into_raw(Box::new(SfSessionLayerMap::new()))
}

/// Frees an `SfSessionLayerMap` allocated by `sf_rs_session_layer_map_new`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_session_layer_map_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_free(ptr: *mut SfSessionLayerMap) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive ownership.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Notifies map of dead ADPF sessions.
///
/// # Safety
/// `ptr` must be valid for mutable access; if `len > 0`, `sessions_ptr` must be valid for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_notify_sessions_died(
    ptr: *mut SfSessionLayerMap,
    sessions_ptr: *const i32,
    len: usize,
) {
    if ptr.is_null() || len == 0 || sessions_ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let sessions = core::slice::from_raw_parts(sessions_ptr, len);
        (*ptr).notify_sessions_died(sessions);
    }
}

/// Notifies map of dead SurfaceFlinger layers.
///
/// # Safety
/// `ptr` must be valid for mutable access; if `len > 0`, `layers_ptr` must be valid for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_notify_layers_died(
    ptr: *mut SfSessionLayerMap,
    layers_ptr: *const i32,
    len: usize,
) {
    if ptr.is_null() || len == 0 || layers_ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let layers = core::slice::from_raw_parts(layers_ptr, len);
        (*ptr).notify_layers_died(layers);
    }
}

/// Binds an ADPF session to a set of layer IDs.
///
/// # Safety
/// `ptr` must be valid for mutable access; if `len > 0`, `layer_ids_ptr` must be valid for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_bind(
    ptr: *mut SfSessionLayerMap,
    session_id: i32,
    layer_ids_ptr: *const i32,
    len: usize,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let layers = if len == 0 || layer_ids_ptr.is_null() {
            &[]
        } else {
            core::slice::from_raw_parts(layer_ids_ptr, len)
        };
        (*ptr).bind_session_to_layers(session_id, layers)
    }
}

/// Returns the number of sessions associated with `layer_id`.
///
/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_get_sessions_len(
    ptr: *const SfSessionLayerMap,
    layer_id: i32,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).get_associated_sessions(layer_id).len() }
}

/// Copies sessions associated with `layer_id` into `out_ptr` (up to `max_len`).
///
/// # Safety
/// `ptr` must be valid for shared read; `out_ptr` must be valid for `max_len` writes if `max_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_get_sessions(
    ptr: *const SfSessionLayerMap,
    layer_id: i32,
    out_ptr: *mut i32,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let src = (*ptr).get_associated_sessions(layer_id);
        let count = src.len().min(max_len);
        core::ptr::copy_nonoverlapping(src.as_ptr(), out_ptr, count);
        count
    }
}

/// Returns true if `layer_id` is mapped to any ADPF session.
///
/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_is_layer_relevant(
    ptr: *const SfSessionLayerMap,
    layer_id: i32,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).is_layer_relevant(layer_id) }
}

/// Returns the number of pending updated layer IDs.
///
/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_updated_layers_len(
    ptr: *const SfSessionLayerMap,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).updated_layers_len() }
}

/// Drains updated layer IDs into `out_ptr` and clears the internal list.
///
/// # Safety
/// `ptr` must be valid for mutable access; `out_ptr` must be valid for `max_len` writes if `max_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_drain_updated_layers(
    ptr: *mut SfSessionLayerMap,
    out_ptr: *mut i32,
    max_len: usize,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let out = if out_ptr.is_null() || max_len == 0 {
            &mut []
        } else {
            core::slice::from_raw_parts_mut(out_ptr, max_len)
        };
        (*ptr).drain_updated_layers(out)
    }
}

/// Returns true if no sessions, layers, or pending updates exist.
///
/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_session_layer_map_is_idle(ptr: *const SfSessionLayerMap) -> bool {
    if ptr.is_null() {
        return true;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).is_idle() }
}

// ===========================================================================
// Wave 4: HWC Buffer Slot LRU Cache FFI (NEON128 vceqq_u64 + vcltq_u64)
// ===========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sf_rs_hwc_slot_cache_new(capacity: usize) -> *mut SfHwcSlotCache {
    Box::into_raw(Box::new(SfHwcSlotCache::new(capacity)))
}

/// Frees an `SfHwcSlotCache` allocated by `sf_rs_hwc_slot_cache_new`.
///
/// # Safety
/// `ptr` must be null or previously returned by `sf_rs_hwc_slot_cache_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hwc_slot_cache_free(ptr: *mut SfHwcSlotCache) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive ownership.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Looks up or allocates/evicts an HWC slot for `buffer_id`.
///
/// # Safety
/// `ptr` must be valid for mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hwc_slot_cache_get_or_insert(
    ptr: *mut SfHwcSlotCache,
    buffer_id: u64,
) -> SfHwcSlotResult {
    if ptr.is_null() {
        return SfHwcSlotResult {
            slot: u32::MAX,
            requires_refresh: true,
            _pad: [0; 3],
        };
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).get_or_insert(buffer_id) }
}

/// Removes `buffer_id` from the cache, returning its freed slot or `u32::MAX`.
///
/// # Safety
/// `ptr` must be valid for mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_hwc_slot_cache_remove(
    ptr: *mut SfHwcSlotCache,
    buffer_id: u64,
) -> u32 {
    if ptr.is_null() {
        return u32::MAX;
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).remove(buffer_id) }
}

// ===========================================================================
// CompositionEngine & FrontEnd Geometry Kernels (Wave 1, NEON128)
// ===========================================================================

/// Transforms a `SfFloatRect` by a 2D affine matrix using NEON128.
///
/// # Safety
/// `mat` and `rect` must be non-null valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_transform_rect_f32(
    mat: *const SfAffine2D,
    rect: *const SfFloatRect,
) -> SfFloatRect {
    if mat.is_null() || rect.is_null() {
        return SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        };
    }
    // SAFETY: Caller guarantees valid pointers for shared read.
    unsafe { transform_rect_f32(&*mat, *rect) }
}

/// Fused `OutputLayer::calculateInitialCrop` geometry pipeline (NEON128 + `vrndaq_f32`).
///
/// # Safety
/// `initial_bounds`, `layer_transform`, `inv_layer_transform`, `viewport`, and `buffer_size`
/// must be non-null valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_output_layer_initial_crop(
    initial_bounds: *const SfFloatRect,
    layer_transform: *const SfAffine2D,
    inv_layer_transform: *const SfAffine2D,
    viewport: *const SfFloatRect,
    buffer_size: *const SfFloatRect,
) -> SfFloatRect {
    if initial_bounds.is_null()
        || layer_transform.is_null()
        || inv_layer_transform.is_null()
        || viewport.is_null()
        || buffer_size.is_null()
    {
        return SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        };
    }
    // SAFETY: Caller guarantees valid pointers for shared read.
    unsafe {
        output_layer_initial_crop(
            *initial_bounds,
            &*layer_transform,
            &*inv_layer_transform,
            *viewport,
            *buffer_size,
        )
    }
}

/// Fused `OutputLayer::calculateOutputSourceCrop` tail (HAL transform + inset scaling).
///
/// # Safety
/// `content_crop` and `active_crop` must be non-null valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_output_layer_source_crop(
    content_crop: *const SfFloatRect,
    active_crop: *const SfFloatRect,
    inv_transform: u32,
    buf_w: f32,
    buf_h: f32,
    win_w: f32,
    win_h: f32,
) -> SfFloatRect {
    if content_crop.is_null() || active_crop.is_null() {
        return SfFloatRect {
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        };
    }
    // SAFETY: Caller guarantees valid pointers for shared read.
    unsafe {
        output_layer_source_crop(
            *content_crop,
            *active_crop,
            inv_transform,
            buf_w,
            buf_h,
            win_w,
            win_h,
        )
    }
}

/// Fast-path NEON128 AABB occlusion check before `Region::subtractSelf`.
/// Returns 0 = disjoint, 1 = fully covered, 2 = partial overlap.
///
/// # Safety
/// `target` must be non-null; if `opaque_len > 0`, `opaque_ptr` must be valid for `opaque_len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_rs_aabb_occlusion_check(
    target: *const SfRectI32,
    opaque_ptr: *const SfRectI32,
    opaque_len: usize,
) -> u8 {
    if target.is_null() || opaque_ptr.is_null() || opaque_len == 0 {
        return OCCLUSION_DISJOINT;
    }
    // SAFETY: Caller guarantees `target` and `opaque_ptr[..opaque_len]` are valid for shared read.
    unsafe {
        let rects = core::slice::from_raw_parts(opaque_ptr, opaque_len);
        aabb_occlusion_check(*target, rects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frametracer::K_FENCE_SIGNALLING_DEADLINE_NS;
    use crate::timestats::{HISTOGRAM_CONFIG, HISTOGRAM_SIZE};

    fn sample_jank(vsync: i64, jtype: i32) -> SfJankDataPod {
        SfJankDataPod {
            frame_vsync_id: vsync,
            jank_type_legacy: jtype,
            jank_type: jtype,
            frame_interval_ns: 8_333_333,
            scheduled_app_frame_time_ns: 4_000_000,
            actual_app_frame_time_ns: 5_000_000,
            present_delay_ns: 1_000_000,
            actual_present_delta_ns: 8_333_333,
            jank_score: 0.25,
            desired_present_time_ns: 100_000_000,
            present_time_ns: 101_000_000,
        }
    }

    #[test]
    fn test_neon_histogram_weighted_sum_parity() {
        for len in [0usize, 1, 3, 4, 5, 7, 16, 84, 85, 88, 129] {
            let buckets: Vec<i32> = (0..len).map(|i| ((i * 13) % 1001) as i32).collect();
            let counts: Vec<i32> = (0..len).map(|i| ((i * 7 + 1) % 5000) as i32).collect();
            let expected = simd::scalar_hist_weighted_sum(&buckets, &counts);
            let actual = simd::neon_hist_weighted_sum(&buckets, &counts);
            assert_eq!(actual, expected, "mismatch at len={len}");
        }
    }

    #[test]
    fn test_histogram_bucket_mapping_and_sorted_export() {
        let mut h = SfHistogram::new();
        // Verify exact lower_bound parity against HISTOGRAM_CONFIG for -10..=1100
        for delta in -10..=1100 {
            h.clear();
            h.insert(delta);
            if delta < 0 {
                assert_eq!(h.total_count(), 0);
                assert_eq!(h.total_time(), 0);
            } else {
                let expected_bucket = if delta >= 1000 {
                    1000
                } else {
                    let pos = HISTOGRAM_CONFIG[..HISTOGRAM_SIZE].partition_point(|&b| b < delta);
                    HISTOGRAM_CONFIG[pos]
                };
                assert_eq!(h.total_count(), 1);
                assert_eq!(h.total_time(), expected_bucket as i64, "delta={delta}");
                assert_eq!(h.get_count(expected_bucket), 1);
            }
        }

        h.clear();
        for &d in &[-5, 16, 16, 16, 35, 151, 5000, 5000] {
            h.insert(d);
        }
        // 16 -> 16 (x3), 35 -> 36 (x1), 151 -> 200 (x1), 5000 -> 1000 (x2)
        assert_eq!(h.total_count(), 7);
        assert_eq!(h.total_time(), 3 * 16 + 36 + 200 + 2 * 1000);

        let mut asc = [SfHistBucket { ms: 0, count: 0 }; 8];
        let n_asc = h.export_sorted(&mut asc, false);
        assert_eq!(n_asc, 4);
        assert_eq!(
            &asc[..4],
            &[
                SfHistBucket { ms: 16, count: 3 },
                SfHistBucket { ms: 36, count: 1 },
                SfHistBucket { ms: 200, count: 1 },
                SfHistBucket { ms: 1000, count: 2 },
            ]
        );

        let mut desc = [SfHistBucket { ms: 0, count: 0 }; 2];
        let n_desc = h.export_sorted(&mut desc, true);
        assert_eq!(n_desc, 2);
        assert_eq!(
            &desc[..2],
            &[
                SfHistBucket { ms: 16, count: 3 },
                SfHistBucket { ms: 1000, count: 2 },
            ]
        );
    }

    #[test]
    fn test_pending_fence_swap_remove_compaction() {
        let mut ring = SfPendingFenceRing::new();
        for i in 0u32..6 {
            ring.push(SfPendingFenceEntry {
                frame_number: i as u64,
                start_time_ns: 1_000 + i as i64,
                fence_type: 1,
                fence_slot_idx: i,
            });
        }
        assert_eq!(ring.len(), 6);

        // Remove entries with even slot index using O(1) swap-remove loop.
        let mut idx = 0;
        let mut freed = Vec::new();
        while idx < ring.len() {
            let entry = ring.get(idx).unwrap();
            if entry.fence_slot_idx.is_multiple_of(2) {
                freed.push(ring.swap_remove(idx).unwrap());
            } else {
                idx += 1;
            }
        }
        freed.sort_unstable();
        assert_eq!(freed, vec![0, 2, 4]);
        assert_eq!(ring.len(), 3);

        let mut kept: Vec<u32> = (0..ring.len())
            .map(|i| ring.get(i).unwrap().fence_slot_idx)
            .collect();
        kept.sort_unstable();
        assert_eq!(kept, vec![1, 3, 5]);

        assert!(SfPendingFenceRing::should_emit(
            1_000 + K_FENCE_SIGNALLING_DEADLINE_NS,
            1_000,
            K_FENCE_SIGNALLING_DEADLINE_NS
        ));
        assert!(!SfPendingFenceRing::should_emit(
            999,
            1_000,
            K_FENCE_SIGNALLING_DEADLINE_NS
        ));
    }

    #[test]
    fn test_jank_batching_flush_and_hash_table_transition() {
        let mut batcher = SfJankBatcher::new(4);
        let mut out = [sample_jank(0, 0); 8];

        for v in [10i64, 30, 20] {
            let (cnt, _) = batcher.push(42, sample_jank(v, 1), true, &mut out);
            assert_eq!(cnt, 0);
        }
        assert_eq!(batcher.pending_len(42), 3);

        // 4th push triggers auto-flush
        let (cnt, max_vsync) = batcher.push(42, sample_jank(25, 2), true, &mut out);
        assert_eq!(cnt, 4);
        assert_eq!(max_vsync, 30);
        assert_eq!(out[0].frame_vsync_id, 10);
        assert_eq!(out[3].frame_vsync_id, 25);
        assert_eq!(batcher.pending_len(42), 0);

        // Exceed LINEAR_SCAN_THRESHOLD (32) to exercise CRC32C open-addressed index
        for lid in 100..150 {
            let (c, _) = batcher.push(lid, sample_jank(lid as i64 * 10, 1), false, &mut out);
            assert_eq!(c, 0);
        }
        assert_eq!(batcher.pending_len(145), 1);
        let (drained, mv) = batcher.drain_layer(145, &mut out);
        assert_eq!(drained, 1);
        assert_eq!(mv, 1450);
        assert_eq!(batcher.pending_len(145), 0);
    }

    #[test]
    fn test_neon_layer_id_lookup_parity() {
        for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
            let ids: Vec<i32> = (0..len).map(|i| (i as i32) * 3 - 20).collect();
            for probe in [-999, -20, 0, 1, 10, 100, 999] {
                assert_eq!(
                    simd::neon_find_i32(&ids, probe),
                    simd::scalar_find_i32(&ids, probe),
                    "len={len} probe={probe}"
                );
            }
            if !ids.is_empty() {
                assert_eq!(simd::neon_find_i32(&ids, ids[0]), Some(0));
                assert_eq!(simd::neon_find_i32(&ids, ids[len - 1]), Some(len - 1));
            }
        }
    }

    #[test]
    fn test_wave2_vsync_predictor_regression_and_stddev() {
        let ideal = 8_333_333i64; // 120 Hz
        let true_slope = 8_334_000i64;
        let base = 1_000_000_000i64;
        let ts: Vec<i64> = (0..10).map(|i| base + i * true_slope).collect();
        let res = vsync_linear_regression(&ts, *ts.last().unwrap(), base, ideal, 500_000_000, 25);
        assert_eq!(res.status, crate::vsync_predictor::VSYNC_REGRESSION_OK);
        assert!((res.slope - true_slope).abs() <= 2);
        assert!(res.intercept.abs() <= 10);

        let errors: Vec<i64> = vec![-1200, 800, -400, 1500, 200, -900, 600, -300, 100];
        assert_eq!(
            vsync_stability_stddev(&errors),
            crate::vsync_predictor::vsync_stability_stddev_scalar(&errors)
        );
    }

    #[test]
    fn test_wave2_layer_info_ring_and_frame_math() {
        let mut hist = SfRefreshRateHistory::new();
        for i in 0..95u64 {
            let fps = if i.is_multiple_of(2) { 60.0 } else { 60.5 };
            let st = hist.add(fps, 1_000_000_000 + (i as i64) * 10_000_000);
            assert!(st.has_data);
            assert!(st.consistent);
        }
        // Exact C++ `while (size >= HISTORY_SIZE)` retains at most 89 entries.
        assert_eq!(hist.len(), 89);

        // Evict everything older than 2s
        let st2 = hist.add(120.0, 10_000_000_000);
        assert_eq!(hist.len(), 1);
        assert_eq!(st2.min_fps, 120.0);
        assert_eq!(st2.max_fps, 120.0);

        // Average frame time parity
        let frames: Vec<SfFrameTimeDataPod> = (0..5)
            .map(|i| SfFrameTimeDataPod {
                present_time_ns: 1_000_000_000 + i * 16_666_666,
                queue_time_ns: 1_000_000_000 + i * 16_666_666,
                pending_mode_change: false,
                is_small_dirty: false,
                _pad: [0; 6],
            })
            .collect();
        let avg = calc_avg_frame_time(&frames, true);
        assert!(avg.has_value);
        assert_eq!(avg.average_ns, 16_666_666);
    }

    #[test]
    fn test_wave2_refresh_rate_scoring_and_neon_batch() {
        let rates = [24.0f32, 30.0, 48.0, 59.94, 60.0, 90.0, 120.0, 144.0, 240.0];
        let mut neon_out = [0.0f32; 9];
        let mut scalar_out = [0.0f32; 9];
        distance_scores_batch(60.0, &rates, &mut neon_out);
        crate::refresh_rate::distance_scores_batch_scalar(60.0, &rates, &mut scalar_out);
        for (a, b) in neon_out.iter().zip(scalar_out.iter()) {
            assert!((a - b).abs() < 1e-6, "neon={a} scalar={b}");
        }
        assert_eq!(frame_rate_divisor(120.0, 60.0), 2);
        assert_eq!(frame_rate_divisor(120.0, 24.0), 5);
        assert_eq!(frame_rate_divisor(90.0, 60.0), 0);
        assert!(is_fractional_pair_or_multiple(59.94, 60.0));
        assert!(is_fractional_pair_or_multiple(29.97, 60.0));
    }

    #[test]
    fn test_wave2_rate_mappings_and_u32_neon_lookup() {
        let mut rm = SfRateMappings::new();
        let entries = [
            SfUidFloatEntry { uid: 1001, value: 60.0 },
            SfUidFloatEntry { uid: 1002, value: 90.0 },
        ];
        assert!(rm.update_content(&entries));
        assert!(!rm.update_content(&entries)); // unchanged
        assert_eq!(rm.get(1001, true), Some(60.0));
        assert_eq!(rm.get(1001, false), None);

        rm.set_backdoor(1001, 120.0);
        assert_eq!(rm.get(1001, false), Some(120.0));
        rm.set_backdoor(1001, 0.0);
        assert_eq!(rm.get(1001, true), Some(60.0));

        // Exercise >32 entries (HW CRC32C index table transition)
        let mut map = SfUidFloatMap::new();
        for u in 1u32..=64 {
            map.insert_if_absent(u, 0.25);
        }
        map.insert_if_absent(10, 0.99); // insert_if_absent must not overwrite
        assert_eq!(map.get(10), Some(0.25));
        assert_eq!(map.get(64), Some(0.25));
        assert_eq!(map.get(999), None);
    }

    #[test]
    fn test_wave2_frame_timeline_token_ring() {
        let mut ring = SfTokenRing::new();
        for i in 0..505i64 {
            let tok = ring.generate(SfTimelineItemPod {
                start_time: i * 10,
                end_time: i * 10 + 5,
                present_time: i * 10 + 8,
                desired_present_time: i * 10 + 8,
            });
            assert_eq!(tok, i);
        }
        // Tokens 0..=4 expired (505 - 4 = 501 > 500); token 5..=504 live.
        assert_eq!(ring.get(4), None);
        assert_eq!(ring.get(5).unwrap().start_time, 50);
        assert_eq!(ring.get(504).unwrap().start_time, 5040);
        assert_eq!(ring.get(505), None);
        assert_eq!(ring.get(-1), None);
    }

    #[test]
    fn test_wave3_planner_display_cost_and_approx_mismatch() {
        let rects = [
            SfRectI32 { left: 0, top: 0, right: 1080, bottom: 2400 },
            SfRectI32 { left: 100, top: 200, right: 500, bottom: 800 },
            SfRectI32 { left: 50, top: 50, right: 50, bottom: 100 }, // empty rect ignored for bbox
        ];
        let is_client_no = [0u8, 0, 0];
        let is_client_yes = [0u8, 1, 0];
        assert_eq!(
            planner_display_cost(&rects, &is_client_no),
            crate::planner::planner_display_cost_scalar(&rects, &is_client_no)
        );
        assert_eq!(
            planner_display_cost(&rects, &is_client_yes),
            crate::planner::planner_display_cost_scalar(&rects, &is_client_yes)
        );
        assert_eq!(
            planner_display_cost(&rects, &is_client_yes),
            1080 * 2400 + 400 * 600 + 2 * (1080 * 2400)
        );

        let lhs_h = [11u64, 22, 33, 44, 55, 66];
        let mut rhs_h = lhs_h;
        let lhs_c = [2i32, 2, 1, 2, 2, 2]; // 1 = CLIENT, 2 = DEVICE
        let rhs_c = [2i32, 2, 1, 2, 2, 2];
        assert_eq!(
            planner_find_approx_mismatch(&lhs_h, &rhs_h, &lhs_c, &rhs_c, 1),
            (crate::planner::PLANNER_APPROX_EXACT, 0)
        );
        // Differing on CLIENT/CLIENT still counts as exact match
        rhs_h[2] = 999;
        assert_eq!(
            planner_find_approx_mismatch(&lhs_h, &rhs_h, &lhs_c, &rhs_c, 1),
            (crate::planner::PLANNER_APPROX_EXACT, 0)
        );
        // Single DEVICE diff at index 4
        rhs_h[4] = 888;
        assert_eq!(
            planner_find_approx_mismatch(&lhs_h, &rhs_h, &lhs_c, &rhs_c, 1),
            (crate::planner::PLANNER_APPROX_SINGLE_DIFF, 4)
        );
        // Second DEVICE diff -> NO_MATCH
        rhs_h[1] = 777;
        assert_eq!(
            planner_find_approx_mismatch(&lhs_h, &rhs_h, &lhs_c, &rhs_c, 1),
            (crate::planner::PLANNER_APPROX_NO_MATCH, 0)
        );
    }

    #[test]
    fn test_wave3_frontend_corners_and_merge_bounds() {
        let parent = SfFloatRect { left: 0.0, top: 0.0, right: 1000.0, bottom: 2000.0 };
        let radii = SfCornerRadii {
            tl_x: 40.0,
            tl_y: 40.0,
            tr_x: 40.0,
            tr_y: 40.0,
            bl_x: 40.0,
            bl_y: 40.0,
            br_x: 40.0,
            br_y: 40.0,
        };
        let center_child = SfFloatRect { left: 100.0, top: 100.0, right: 900.0, bottom: 1900.0 };
        assert_eq!(corners_overlap_mask(&center_child, &parent, &radii), 0);

        let tl_br_child = SfFloatRect { left: 10.0, top: 10.0, right: 990.0, bottom: 1990.0 };
        assert_eq!(
            corners_overlap_mask(&tl_br_child, &parent, &radii),
            crate::frontend_geom::corners_overlap_mask_scalar(&tl_br_child, &parent, &radii)
        );
        assert_eq!(corners_overlap_mask(&tl_br_child, &parent, &radii), 0xF);

        let top_only = SfFloatRect { left: 0.0, top: 0.0, right: 1000.0, bottom: 100.0 };
        assert_eq!(
            corners_overlap_mask(&top_only, &parent, &radii),
            crate::frontend_geom::CORNER_MASK_TL | crate::frontend_geom::CORNER_MASK_TR
        );

        let rects = [
            SfFloatRect { left: 10.0, top: 20.0, right: 100.0, bottom: 200.0 },
            SfFloatRect { left: 50.0, top: 50.0, right: 50.0, bottom: 90.0 }, // empty
            SfFloatRect { left: -5.0, top: 15.0, right: 300.0, bottom: 150.0 },
        ];
        assert_eq!(
            merge_bounds_f32(&rects),
            Some(SfFloatRect { left: -5.0, top: 15.0, right: 300.0, bottom: 200.0 })
        );
    }

    #[test]
    fn test_wave3_session_layer_map() {
        let mut map = SfSessionLayerMap::new();
        assert!(map.is_idle());
        assert!(map.bind_session_to_layers(10, &[3, 1, 2, 2]));
        assert!(!map.is_idle());
        assert!(map.is_layer_relevant(2));
        assert_eq!(map.get_associated_sessions(2), &[10]);

        let mut updated = [0i32; 8];
        let n = map.drain_updated_layers(&mut updated);
        assert_eq!(n, 3);
        assert_eq!(map.updated_layers_len(), 0);

        // Rebind session 10 to [2, 4] -> layer 1, 3 unbound; layer 4 bound
        assert!(map.bind_session_to_layers(10, &[2, 4]));
        assert!(!map.is_layer_relevant(1));
        assert!(map.is_layer_relevant(4));

        map.notify_layers_died(&[2]);
        assert!(!map.is_layer_relevant(2));
        map.notify_sessions_died(&[10]);
        assert!(!map.is_layer_relevant(4));
        let _ = map.drain_updated_layers(&mut updated);
        assert!(map.is_idle());
    }

    #[test]
    fn test_wave4_hwc_slot_cache_lru_and_eviction() {
        let mut cache = SfHwcSlotCache::new(4);
        // Fill slots 0..4 in order
        for i in 0u64..4 {
            let r = cache.get_or_insert(100 + i);
            assert_eq!(r.slot, i as u32);
            assert!(r.requires_refresh);
        }
        // Hit on 100 refreshes its LRU so 101 becomes oldest
        let hit = cache.get_or_insert(100);
        assert_eq!(hit.slot, 0);
        assert!(!hit.requires_refresh);

        // Inserting 200 must evict 101 (slot 1)
        let evict = cache.get_or_insert(200);
        assert_eq!(evict.slot, 1);
        assert!(evict.requires_refresh);

        // Removing 102 frees slot 2; next insert reuses slot 2
        assert_eq!(cache.remove(102), 2);
        assert_eq!(cache.remove(999), u32::MAX);
        let reuse = cache.get_or_insert(300);
        assert_eq!(reuse.slot, 2);
        assert!(reuse.requires_refresh);

        // Large 64-slot parity check
        let mut big = SfHwcSlotCache::new(64);
        for i in 0u64..64 {
            let r = big.get_or_insert(1000 + i);
            assert_eq!(r.slot, i as u32);
            assert!(r.requires_refresh);
        }
        assert_eq!(big.find_slot(1037), big.find_slot_scalar(1037));
        assert_eq!(big.find_min_lru(), big.find_min_lru_scalar());
    }
}
