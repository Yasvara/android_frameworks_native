// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UiRect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
} UiRect;

typedef struct UiFloatRect {
    float left;
    float top;
    float right;
    float bottom;
} UiFloatRect;

typedef struct UiGraphicBufferHeader {
    int32_t magic;
    int32_t width;
    int32_t height;
    int32_t stride;
    int32_t format;
    int32_t layer_count;
    int32_t usage_lo;
    int32_t id_hi;
    int32_t id_lo;
    int32_t generation_number;
    int32_t num_fds;
    int32_t num_ints;
    int32_t usage_hi;
} UiGraphicBufferHeader;

// Region boolean sweep-line (Region.cpp)
size_t yasvara_ui_region_boolean_op(uint32_t op, const UiRect* lhs, size_t lhs_len,
                                    const UiRect* rhs, size_t rhs_len, UiRect* out, size_t out_cap,
                                    UiRect* out_bounds);

// Region batch transform / bounds / scale / hit-test / validate (Region.cpp)
void yasvara_ui_region_translate_inplace(UiRect* rects, size_t len, int32_t dx, int32_t dy);
bool yasvara_ui_region_compute_bounds(const UiRect* rects, size_t len, UiRect* out_bounds);
void yasvara_ui_region_scale_inplace(UiRect* rects, size_t len, float sx, float sy,
                                     bool round_outward);
bool yasvara_ui_region_contains_point(const UiRect* rects, size_t len, int32_t x, int32_t y);
bool yasvara_ui_region_validate(const UiRect* rects, size_t len, const UiRect* bounds);

// Rect / FloatRect hot-paths (Rect.cpp)
bool yasvara_ui_rect_intersect(const UiRect* a, const UiRect* b, UiRect* out);
void yasvara_ui_rect_reduce(const UiRect* a, const UiRect* exclude, UiRect* out);
void yasvara_ui_rect_transform(const UiRect* r, uint32_t xform, int32_t width, int32_t height,
                               UiRect* out);
void yasvara_ui_rect_scale(const UiRect* r, float scale, UiRect* out);
void yasvara_ui_float_rect_to_rect_round(const UiFloatRect* src, UiRect* out);
size_t yasvara_ui_rect_batch_intersect(const UiRect* a, const UiRect* clip, UiRect* out,
                                       size_t len);

// Transform 3x3 matrix & rect transforms (Transform.cpp)
void yasvara_ui_transform_mat33_mul(const float* lhs, const float* rhs, float* out);
bool yasvara_ui_transform_mat33_inverse(const float* m, float* out);
void yasvara_ui_transform_rect(const float* m, const UiRect* r, UiRect* out);
void yasvara_ui_transform_rect_outwards(const float* m, const UiRect* r, UiRect* out);
void yasvara_ui_transform_float_rect(const float* m, const UiFloatRect* r, UiFloatRect* out);
uint32_t yasvara_ui_transform_classify_type(const float* m);

// ColorSpace matrix & transfer functions (ColorSpace.cpp)
void yasvara_ui_colorspace_compute_xyz_matrix(const float* primaries_xy, const float* white_xy,
                                              float* out_rgb_to_xyz);
void yasvara_ui_colorspace_chromatic_adaptation(const float* bradford_or_mat,
                                                const float* src_white_xyz,
                                                const float* dst_white_xyz, float* out_mat3);
void yasvara_ui_colorspace_mat3_mul_vec3_batch(const float* mat3, const float* src_rgb,
                                               float* dst_rgb, size_t count);
float yasvara_ui_colorspace_eotf_oetf(const float* params, float x, bool is_eotf);

// PixelFormat & PublicFormat O(1) LUTs (PixelFormat.cpp, PublicFormat.cpp)
ptrdiff_t yasvara_ui_bytes_per_pixel(int32_t format);
ptrdiff_t yasvara_ui_bits_per_pixel(int32_t format);
int32_t yasvara_ui_public_to_hal_format(int32_t public_format);
int32_t yasvara_ui_public_to_hal_dataspace(int32_t public_format);
int32_t yasvara_ui_hal_to_public_format(int32_t hal_format, int32_t hal_dataspace);

// FenceTime & FrameStats NEON helpers (FenceTime.cpp, FrameStats.cpp)
size_t yasvara_ui_fence_find_first_unsignaled(const int64_t* timestamps, size_t len,
                                              int64_t sentinel_max);
size_t yasvara_ui_fence_count_signaled_before(const int64_t* timestamps, size_t len,
                                              int64_t cutoff_ns);
int64_t yasvara_ui_framestats_max_delta(const int64_t* present_ns, size_t len);
bool yasvara_ui_framestats_validate_monotonic(const int64_t* timestamps, size_t len);

// GraphicBuffer flatten/unflatten & handle copy (GraphicBuffer.cpp)
bool yasvara_ui_gb_pack_header(const UiGraphicBufferHeader* hdr, int32_t* dst_words,
                               size_t dst_cap_words);
int32_t yasvara_ui_gb_unpack_header(const int32_t* src_words, size_t src_len_words,
                                    UiGraphicBufferHeader* out_hdr);
void yasvara_ui_gb_copy_handle_ints_neon(const int32_t* src, int32_t* dst, size_t count);

// DependencyMonitor & DebugUtils helpers (DependencyMonitor.cpp, DebugUtils.cpp)
ssize_t yasvara_ui_dep_find_token_u64(const uint64_t* tokens, size_t len, uint64_t target);
int64_t yasvara_ui_dep_max_i64(const int64_t* values, size_t len);
void yasvara_ui_dataspace_decompose(int32_t dataspace, uint32_t* out_standard,
                                    uint32_t* out_transfer, uint32_t* out_range);

#ifdef __cplusplus
}
#endif
