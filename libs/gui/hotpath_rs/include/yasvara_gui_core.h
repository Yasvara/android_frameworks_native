// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct YasvaraGuiRect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
} YasvaraGuiRect;

typedef struct YasvaraGuiLutEntry {
    int32_t dimension;
    int32_t size;
    int32_t sampling_key;
} YasvaraGuiLutEntry;

/**
 * NEON-accelerated multi-rect 2D strided pixel copy for Surface::copyBlt.
 * Returns true on success, false if inputs are null or stride/offset arithmetic overflows.
 */
bool yasvara_gui_copy_blt_rects(uint8_t* dst_bits,
                                const uint8_t* src_bits,
                                uint32_t dst_stride_px,
                                uint32_t src_stride_px,
                                size_t bpp,
                                const YasvaraGuiRect* rects,
                                size_t rect_count);

/**
 * Single-pass NEON 4x4 column-major texture transform matrix computation
 * for GLConsumer::computeTransformMatrix.
 */
void yasvara_gui_compute_transform_matrix(float out_transform[16],
                                          float buffer_width,
                                          float buffer_height,
                                          int32_t pixel_format,
                                          int32_t crop_left,
                                          int32_t crop_top,
                                          int32_t crop_right,
                                          int32_t crop_bottom,
                                          uint32_t transform,
                                          bool filtering);

/**
 * Overflow-checked DisplayLuts::getMaxEndOffset across all LUT entries.
 * Returns max end offset, or 0 if any entry is invalid or overflows.
 */
size_t yasvara_gui_display_luts_max_end_offset(const int32_t* offsets,
                                               const YasvaraGuiLutEntry* entries,
                                               size_t count);

#ifdef __cplusplus
}
#endif
