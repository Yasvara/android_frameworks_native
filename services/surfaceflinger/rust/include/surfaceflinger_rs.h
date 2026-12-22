#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// TimeStats Fixed-Bucket Histogram (85 canonical buckets, NEON weighted sum)
// ---------------------------------------------------------------------------
typedef struct SfHistogram SfHistogram;

typedef struct SfHistBucket {
    int32_t ms;
    int32_t count;
} SfHistBucket;

SfHistogram* sf_rs_hist_new(void);
void sf_rs_hist_free(SfHistogram* ptr);
SfHistogram* sf_rs_hist_clone(const SfHistogram* ptr);
void sf_rs_hist_insert(SfHistogram* ptr, int32_t delta_ms);
int64_t sf_rs_hist_total_time(const SfHistogram* ptr);
int64_t sf_rs_hist_total_count(const SfHistogram* ptr);
float sf_rs_hist_average_time(const SfHistogram* ptr);
void sf_rs_hist_clear(SfHistogram* ptr);
int32_t sf_rs_hist_get_count(const SfHistogram* ptr, int32_t bucket_ms);
size_t sf_rs_hist_non_zero_count(const SfHistogram* ptr);
size_t sf_rs_hist_export_sorted(const SfHistogram* ptr, SfHistBucket* out_ptr, size_t max_len,
                                bool sort_by_count_desc);

// ---------------------------------------------------------------------------
// FrameTracer Pending Fence Ring (O(1) swap-remove compaction)
// ---------------------------------------------------------------------------
typedef struct SfPendingFenceRing SfPendingFenceRing;

typedef struct SfPendingFenceEntry {
    uint64_t frame_number;
    int64_t start_time_ns;
    int32_t fence_type;
    uint32_t fence_slot_idx;
} SfPendingFenceEntry;

SfPendingFenceRing* sf_rs_pending_fence_ring_new(void);
void sf_rs_pending_fence_ring_free(SfPendingFenceRing* ptr);
size_t sf_rs_pending_fence_ring_len(const SfPendingFenceRing* ptr);
bool sf_rs_pending_fence_ring_get(const SfPendingFenceRing* ptr, size_t idx,
                                  SfPendingFenceEntry* out_entry);
void sf_rs_pending_fence_ring_push(SfPendingFenceRing* ptr, SfPendingFenceEntry entry);
bool sf_rs_pending_fence_ring_swap_remove(SfPendingFenceRing* ptr, size_t idx,
                                          uint32_t* out_freed_slot);
bool sf_rs_pending_fence_should_emit(int64_t signal_time_ns, int64_t start_time_ns,
                                     int64_t deadline_ns);

// ---------------------------------------------------------------------------
// JankTracker Batcher (80-byte POD, NEON/CRC32C layer lookup, single-pass flush)
// ---------------------------------------------------------------------------
typedef struct SfJankBatcher SfJankBatcher;

typedef struct SfJankDataPod {
    int64_t frame_vsync_id;
    int32_t jank_type_legacy;
    int32_t jank_type;
    int64_t frame_interval_ns;
    int64_t scheduled_app_frame_time_ns;
    int64_t actual_app_frame_time_ns;
    int64_t present_delay_ns;
    int64_t actual_present_delta_ns;
    double jank_score;
    int64_t desired_present_time_ns;
    int64_t present_time_ns;
} SfJankDataPod;

SfJankBatcher* sf_rs_jank_batcher_new(size_t batch_size);
void sf_rs_jank_batcher_free(SfJankBatcher* ptr);
size_t sf_rs_jank_batcher_push(SfJankBatcher* ptr, int32_t layer_id, const SfJankDataPod* data,
                               bool allow_flush, SfJankDataPod* out_buf, size_t out_cap,
                               int64_t* out_max_vsync);
size_t sf_rs_jank_batcher_pending_len(const SfJankBatcher* ptr, int32_t layer_id);
size_t sf_rs_jank_batcher_drain(SfJankBatcher* ptr, int32_t layer_id, SfJankDataPod* out_buf,
                                size_t out_cap, int64_t* out_max_vsync);
void sf_rs_jank_batcher_clear(SfJankBatcher* ptr);

// ---------------------------------------------------------------------------
// SIMD Helpers (baseline AArch64 NEON + HW CRC32C, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
bool sf_rs_contains_layer_id(const int32_t* ids_ptr, size_t len, int32_t target_id);
uint32_t sf_rs_hash_layer_id(int32_t layer_id);

// ---------------------------------------------------------------------------
// VSyncPredictor Linear Regression & Stability Stddev (NEON i64x2/f64x2, 0 SVE)
// ---------------------------------------------------------------------------
typedef struct SfVsyncRegressionResult {
    int64_t slope;
    int64_t intercept;
    uint8_t status; // 0=ok, 1=bottom_zero, 2=outlier, 3=invalid_input
    uint8_t _pad[7];
} SfVsyncRegressionResult;

SfVsyncRegressionResult sf_rs_vsync_linear_regression(const int64_t* timestamps_ptr, size_t len,
                                                      int64_t current_timestamp, int64_t oldest_ts,
                                                      int64_t ideal_period,
                                                      int64_t predictor_threshold_ns,
                                                      uint64_t outlier_tolerance_percent);
int64_t sf_rs_vsync_stability_stddev(const int64_t* errors_ptr, size_t len);

// ---------------------------------------------------------------------------
// LayerInfo Frame-Time Math & RefreshRateHistory Ring Buffer (NEON, 0 SVE)
// ---------------------------------------------------------------------------
typedef struct SfRefreshRateHistory SfRefreshRateHistory;

typedef struct SfFrameTimeDataPod {
    int64_t present_time_ns;
    int64_t queue_time_ns;
    bool pending_mode_change;
    bool is_small_dirty;
    uint8_t _pad[6];
} SfFrameTimeDataPod;

typedef struct SfRefreshRateStats {
    float min_fps;
    float max_fps;
    bool consistent;
    bool has_data;
    uint8_t _pad[2];
} SfRefreshRateStats;

typedef struct SfLayerFrequentInput {
    int64_t now_ns;
    int64_t last_updated_time_ns;
    int64_t active_threshold_ns;
    int64_t max_period_for_frequent_ns;
    size_t total_frame_count;
    bool is_frequency_conclusive;
    bool last_refresh_rate_infrequent;
    bool last_refresh_rate_animating;
    uint8_t _pad[5];
    int32_t last_small_dirty_count;
    uint32_t _pad2;
} SfLayerFrequentInput;

typedef struct SfLayerFrequentResult {
    bool is_frequent;
    bool clear_history;
    bool is_conclusive;
    bool is_small_dirty;
    int32_t next_small_dirty_count;
} SfLayerFrequentResult;

typedef struct SfAvgFrameTimeResult {
    bool has_value;
    uint8_t _pad[3];
    int32_t small_dirty_count;
    int64_t average_ns;
} SfAvgFrameTimeResult;

SfRefreshRateHistory* sf_rs_rr_history_new(void);
void sf_rs_rr_history_free(SfRefreshRateHistory* ptr);
void sf_rs_rr_history_clear(SfRefreshRateHistory* ptr);
SfRefreshRateStats sf_rs_rr_history_add(SfRefreshRateHistory* ptr, float fps_value, int64_t now_ns);
size_t sf_rs_rr_history_len(const SfRefreshRateHistory* ptr);
bool sf_rs_layer_calc_avg_frame_time(const SfFrameTimeDataPod* frames_ptr, size_t len,
                                     bool has_reported_fps, SfAvgFrameTimeResult* out_result);
SfLayerFrequentResult sf_rs_layer_is_frequent(const SfFrameTimeDataPod* tail4_ptr, size_t tail_len,
                                              const SfLayerFrequentInput* input);

// ---------------------------------------------------------------------------
// RefreshRateSelector Pure-Math Scoring Kernel (NEON f32x4, 0 SVE)
// ---------------------------------------------------------------------------
typedef struct SfLayerScoreParams {
    float desired_fps;
    int64_t desired_period_ns;
    float weight;
    int32_t vote;
    int32_t frame_rate_category;
    int32_t seamlessness;
    uint8_t focused;
    uint8_t supports_override;
    uint8_t _pad[2];
} SfLayerScoreParams;

float sf_rs_distance_score(float reference_fps, float refresh_fps);
void sf_rs_distance_scores_batch(float reference_fps, const float* refresh_fps_ptr, size_t len,
                                 float* out_scores_ptr);
int32_t sf_rs_frame_rate_divisor(float display_fps, float layer_fps);
bool sf_rs_is_fractional_pair_or_multiple(float a_fps, float b_fps);
float sf_rs_calculate_layer_score(const SfLayerScoreParams* layer, float refresh_fps,
                                  int64_t refresh_period_ns, float max_app_request_fps,
                                  bool is_seamless_switch);

// ---------------------------------------------------------------------------
// Rate & Small-Area Allow Mappings (flat u32->f32 tables, NEON + HW CRC32C)
// ---------------------------------------------------------------------------
typedef struct SfRateMappings SfRateMappings;
typedef struct SfUidFloatMap SfUidFloatMap;

typedef struct SfUidFloatEntry {
    uint32_t uid;
    float value;
} SfUidFloatEntry;

SfRateMappings* sf_rs_rate_mappings_new(void);
void sf_rs_rate_mappings_free(SfRateMappings* ptr);
bool sf_rs_rate_mappings_get(const SfRateMappings* ptr, uint32_t uid, bool supports_by_content,
                             float* out_hz);
size_t sf_rs_rate_mappings_max_count(const SfRateMappings* ptr);
size_t sf_rs_rate_mappings_export_all(const SfRateMappings* ptr, bool supports_by_content,
                                      SfUidFloatEntry* out_ptr, size_t max_len);
size_t sf_rs_rate_mappings_export_table(const SfRateMappings* ptr, bool backdoor,
                                        SfUidFloatEntry* out_ptr, size_t max_len);
bool sf_rs_rate_mappings_update_content(SfRateMappings* ptr, const SfUidFloatEntry* entries_ptr,
                                        size_t len);
void sf_rs_rate_mappings_set_backdoor(SfRateMappings* ptr, uint32_t uid, float hz);

SfUidFloatMap* sf_rs_uid_f32_map_new(void);
void sf_rs_uid_f32_map_free(SfUidFloatMap* ptr);
void sf_rs_uid_f32_map_replace_if_valid(SfUidFloatMap* ptr, const SfUidFloatEntry* entries_ptr,
                                        size_t len, float min_val, float max_val);
void sf_rs_uid_f32_map_insert_if_absent(SfUidFloatMap* ptr, uint32_t key, float value);
bool sf_rs_uid_f32_map_get(const SfUidFloatMap* ptr, uint32_t key, float* out_value);

// ---------------------------------------------------------------------------
// FrameTimeline TokenRing & Pure Jank Math (O(1) ring, 0 SVE)
// ---------------------------------------------------------------------------
typedef struct SfTokenRing SfTokenRing;

typedef struct SfTimelineItemPod {
    int64_t start_time;
    int64_t end_time;
    int64_t present_time;
    int64_t desired_present_time;
} SfTimelineItemPod;

SfTokenRing* sf_rs_token_ring_new(void);
void sf_rs_token_ring_free(SfTokenRing* ptr);
int64_t sf_rs_token_ring_generate(SfTokenRing* ptr, SfTimelineItemPod item);
bool sf_rs_token_ring_get(const SfTokenRing* ptr, int64_t token, SfTimelineItemPod* out_item);
int64_t sf_rs_calc_display_present_jitter(int64_t present_delay, int64_t refresh_period_ns);
bool sf_rs_delay_match_vsync_cadence(int64_t present_delay, int64_t refresh_period_ns,
                                     int64_t present_threshold_ns,
                                     int64_t threshold_anim_period_ns);

// ---------------------------------------------------------------------------
// CompositionEngine Planner Hot Paths (NEON128 + HW CRC32C, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
typedef struct SfRectI32 {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
} SfRectI32;

// Return codes for sf_rs_planner_find_approx_mismatch
#define SF_RS_PLANNER_APPROX_EXACT 0
#define SF_RS_PLANNER_APPROX_SINGLE_DIFF 1
#define SF_RS_PLANNER_APPROX_NO_MATCH 2

size_t sf_rs_planner_display_cost(const SfRectI32* rects_ptr, const uint8_t* is_client_ptr,
                                  size_t len);
uint64_t sf_rs_planner_hash_combine_batch(const uint64_t* hashes_ptr, size_t len);
uint8_t sf_rs_planner_find_approx_mismatch(const uint64_t* lhs_hashes_ptr,
                                           const uint64_t* rhs_hashes_ptr,
                                           const int32_t* lhs_comp_ptr, const int32_t* rhs_comp_ptr,
                                           size_t len, int32_t client_comp_type,
                                           size_t* out_diff_idx);

// ---------------------------------------------------------------------------
// FrontEnd Geometry Kernels (NEON128 float32x4_t, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
typedef struct SfFloatRect {
    float left;
    float top;
    float right;
    float bottom;
} SfFloatRect;

typedef struct SfCornerRadii {
    float tl_x;
    float tl_y;
    float tr_x;
    float tr_y;
    float bl_x;
    float bl_y;
    float br_x;
    float br_y;
} SfCornerRadii;

// Bitmask returned by sf_rs_corners_overlap_mask: TL=0x1, TR=0x2, BL=0x4, BR=0x8
uint8_t sf_rs_corners_overlap_mask(const SfFloatRect* child_rect, const SfFloatRect* parent_rect,
                                   const SfCornerRadii* radii);
bool sf_rs_merge_bounds_f32(const SfFloatRect* rects_ptr, size_t len, SfFloatRect* out_bounds);

// ---------------------------------------------------------------------------
// PowerAdvisor ADPF SessionLayerMap (flat NEON128 vceqq_s32, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
typedef struct SfSessionLayerMap SfSessionLayerMap;

SfSessionLayerMap* sf_rs_session_layer_map_new(void);
void sf_rs_session_layer_map_free(SfSessionLayerMap* ptr);
void sf_rs_session_layer_map_notify_sessions_died(SfSessionLayerMap* ptr,
                                                  const int32_t* sessions_ptr, size_t len);
void sf_rs_session_layer_map_notify_layers_died(SfSessionLayerMap* ptr, const int32_t* layers_ptr,
                                                size_t len);
bool sf_rs_session_layer_map_bind(SfSessionLayerMap* ptr, int32_t session_id,
                                  const int32_t* layer_ids_ptr, size_t len);
size_t sf_rs_session_layer_map_get_sessions_len(const SfSessionLayerMap* ptr, int32_t layer_id);
size_t sf_rs_session_layer_map_get_sessions(const SfSessionLayerMap* ptr, int32_t layer_id,
                                            int32_t* out_ptr, size_t max_len);
bool sf_rs_session_layer_map_is_layer_relevant(const SfSessionLayerMap* ptr, int32_t layer_id);
size_t sf_rs_session_layer_map_updated_layers_len(const SfSessionLayerMap* ptr);
size_t sf_rs_session_layer_map_drain_updated_layers(SfSessionLayerMap* ptr, int32_t* out_ptr,
                                                    size_t max_len);
bool sf_rs_session_layer_map_is_idle(const SfSessionLayerMap* ptr);

// ---------------------------------------------------------------------------
// HWC Buffer Slot LRU Cache (flat NEON128 vceqq_u64 + vcltq_u64, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
typedef struct SfHwcSlotCache SfHwcSlotCache;

typedef struct SfHwcSlotResult {
    uint32_t slot;
    bool requires_refresh;
    uint8_t _pad[3];
} SfHwcSlotResult;

SfHwcSlotCache* sf_rs_hwc_slot_cache_new(size_t capacity);
void sf_rs_hwc_slot_cache_free(SfHwcSlotCache* ptr);
SfHwcSlotResult sf_rs_hwc_slot_cache_get_or_insert(SfHwcSlotCache* ptr, uint64_t buffer_id);
uint32_t sf_rs_hwc_slot_cache_remove(SfHwcSlotCache* ptr, uint64_t buffer_id);

// ---------------------------------------------------------------------------
// CompositionEngine & FrontEnd Geometry Kernels (Wave 1, NEON128, 0 SVE/SVE2)
// ---------------------------------------------------------------------------
typedef struct SfAffine2D {
    float dsdx;
    float dtdx;
    float tx;
    float dsdy;
    float dtdy;
    float ty;
} SfAffine2D;

#define SF_RS_OCCLUSION_DISJOINT 0
#define SF_RS_OCCLUSION_FULLY_COVERED 1
#define SF_RS_OCCLUSION_PARTIAL 2

SfFloatRect sf_rs_transform_rect_f32(const SfAffine2D* mat, const SfFloatRect* rect);
SfFloatRect sf_rs_output_layer_initial_crop(const SfFloatRect* initial_bounds,
                                            const SfAffine2D* layer_transform,
                                            const SfAffine2D* inv_layer_transform,
                                            const SfFloatRect* viewport,
                                            const SfFloatRect* buffer_size);
SfFloatRect sf_rs_output_layer_source_crop(const SfFloatRect* content_crop,
                                           const SfFloatRect* active_crop, uint32_t inv_transform,
                                           float buf_w, float buf_h, float win_w, float win_h);
uint8_t sf_rs_aabb_occlusion_check(const SfRectI32* target, const SfRectI32* opaque_ptr,
                                   size_t opaque_len);

#ifdef __cplusplus
}
#endif
