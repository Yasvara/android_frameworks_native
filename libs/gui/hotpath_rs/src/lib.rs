// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#![cfg_attr(not(test), no_std)]
#![allow(clippy::too_many_arguments)]

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct YasvaraGuiRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct YasvaraGuiLutEntry {
    pub dimension: i32,
    pub size: i32,
    pub sampling_key: i32,
}

// Android HAL / PixelFormat constants matching system/graphics-base-v1.0.h
const PIXEL_FORMAT_RGBA_8888: i32 = 1;
const PIXEL_FORMAT_RGBX_8888: i32 = 2;
const PIXEL_FORMAT_RGB_888: i32 = 3;
const PIXEL_FORMAT_RGB_565: i32 = 4;
const PIXEL_FORMAT_BGRA_8888: i32 = 5;
const PIXEL_FORMAT_RGBA_FP16: i32 = 22;
const PIXEL_FORMAT_RGBA_1010102: i32 = 43;

const NATIVE_WINDOW_TRANSFORM_FLIP_H: u32 = 0x01;
const NATIVE_WINDOW_TRANSFORM_FLIP_V: u32 = 0x02;
const NATIVE_WINDOW_TRANSFORM_ROT_90: u32 = 0x04;

// Precomputed 4x4 column-major base matrices for all 8 combinations of
// (FLIP_H = bit 0, FLIP_V = bit 1, ROT_90 = bit 2), applied in AOSP order:
//   xform = I * (FLIP_H ? mtxFlipH : I) * (FLIP_V ? mtxFlipV : I) * (ROT_90 ? mtxRot90 : I)
const BASE_XFORM_TABLE: [[f32; 16]; 8] = [
    // 0: Identity
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ],
    // 1: FLIP_H
    [
        -1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         1.0, 0.0, 0.0, 1.0,
    ],
    // 2: FLIP_V
    [
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.0,  1.0, 0.0, 1.0,
    ],
    // 3: FLIP_H * FLIP_V (ROT_180)
    [
        -1.0,  0.0, 0.0, 0.0,
         0.0, -1.0, 0.0, 0.0,
         0.0,  0.0, 1.0, 0.0,
         1.0,  1.0, 0.0, 1.0,
    ],
    // 4: ROT_90
    [
         0.0, 1.0, 0.0, 0.0,
        -1.0, 0.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         1.0, 0.0, 0.0, 1.0,
    ],
    // 5: FLIP_H * ROT_90
    [
        0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ],
    // 6: FLIP_V * ROT_90
    [
         0.0, -1.0, 0.0, 0.0,
        -1.0,  0.0, 0.0, 0.0,
         0.0,  0.0, 1.0, 0.0,
         1.0,  1.0, 0.0, 1.0,
    ],
    // 7: FLIP_H * FLIP_V * ROT_90 (ROT_270)
    [
        0.0, -1.0, 0.0, 0.0,
        1.0,  0.0, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.0,  1.0, 0.0, 1.0,
    ],
];

/// Fast AArch64 NEON 64-byte/iter streaming copy for non-overlapping pixel rows.
#[inline(always)]
#[allow(unused_mut)]
unsafe fn copy_bytes_neon(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u8, vst1q_u8};

        while len >= 64 {
            // SAFETY: Caller guarantees `src` and `dst` are valid non-overlapping buffers
            // of at least `len` bytes.
            unsafe {
                let v0 = vld1q_u8(src);
                let v1 = vld1q_u8(src.add(16));
                let v2 = vld1q_u8(src.add(32));
                let v3 = vld1q_u8(src.add(48));
                vst1q_u8(dst, v0);
                vst1q_u8(dst.add(16), v1);
                vst1q_u8(dst.add(32), v2);
                vst1q_u8(dst.add(48), v3);
                src = src.add(64);
                dst = dst.add(64);
            }
            len -= 64;
        }
        while len >= 16 {
            // SAFETY: `len >= 16` remains within caller-guaranteed non-overlapping bounds.
            unsafe {
                let v0 = vld1q_u8(src);
                vst1q_u8(dst, v0);
                src = src.add(16);
                dst = dst.add(16);
            }
            len -= 16;
        }
    }

    if len > 0 {
        // SAFETY: Remaining `len` bytes are valid and non-overlapping per caller contract.
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// NEON-accelerated multi-rect 2D strided pixel copy for `Surface::copyBlt`.
///
/// # Safety
/// `dst_bits` and `src_bits` must point to valid non-overlapping locked GraphicBuffer
/// planes covering all coordinates in `rects[0..rect_count]`, and `rects` must be valid
/// for `rect_count` elements.
#[no_mangle]
pub unsafe extern "C" fn yasvara_gui_copy_blt_rects(
    dst_bits: *mut u8,
    src_bits: *const u8,
    dst_stride_px: u32,
    src_stride_px: u32,
    bpp: usize,
    rects: *const YasvaraGuiRect,
    rect_count: usize,
) -> bool {
    if rect_count == 0 {
        return true;
    }
    if dst_bits.is_null() || src_bits.is_null() || rects.is_null() || bpp == 0 {
        return false;
    }

    let dbpr = match (dst_stride_px as usize).checked_mul(bpp) {
        Some(v) => v,
        None => return false,
    };
    let sbpr = match (src_stride_px as usize).checked_mul(bpp) {
        Some(v) => v,
        None => return false,
    };

    // SAFETY: Non-null `rects` with `rect_count` valid elements guaranteed by caller.
    let rect_slice = unsafe { core::slice::from_raw_parts(rects, rect_count) };
    for r in rect_slice {
        let h = r.bottom.saturating_sub(r.top);
        let w = r.right.saturating_sub(r.left);
        if h <= 0 || w <= 0 || r.left < 0 || r.top < 0 {
            continue;
        }

        let row_bytes = match (w as usize).checked_mul(bpp) {
            Some(v) => v,
            None => return false,
        };
        let s_px = match (src_stride_px as usize)
            .checked_mul(r.top as usize)
            .and_then(|v| v.checked_add(r.left as usize))
            .and_then(|v| v.checked_mul(bpp))
        {
            Some(v) => v,
            None => return false,
        };
        let d_px = match (dst_stride_px as usize)
            .checked_mul(r.top as usize)
            .and_then(|v| v.checked_add(r.left as usize))
            .and_then(|v| v.checked_mul(bpp))
        {
            Some(v) => v,
            None => return false,
        };

        // SAFETY: Computed byte offsets are overflow-checked and within the locked planes.
        let mut s = unsafe { src_bits.add(s_px) };
        // SAFETY: Computed byte offsets are overflow-checked and within the locked planes.
        let mut d = unsafe { dst_bits.add(d_px) };

        if dbpr == sbpr && row_bytes == sbpr {
            if let Some(total) = row_bytes.checked_mul(h as usize) {
                // SAFETY: Contiguous full-stride block is within non-overlapping planes.
                unsafe { copy_bytes_neon(d, s, total) };
                continue;
            } else {
                return false;
            }
        }

        let mut rows = h as usize;
        while rows > 0 {
            // SAFETY: Each row slice is within the locked non-overlapping planes.
            unsafe {
                copy_bytes_neon(d, s, row_bytes);
                d = d.add(dbpr);
                s = s.add(sbpr);
            }
            rows -= 1;
        }
    }

    true
}

/// Single-pass NEON 4x4 column-major transform matrix computation for `GLConsumer`.
///
/// # Safety
/// `out_transform` must be null or point to a writable array of at least 16 `f32` values.
#[no_mangle]
pub unsafe extern "C" fn yasvara_gui_compute_transform_matrix(
    out_transform: *mut f32,
    buffer_width: f32,
    buffer_height: f32,
    pixel_format: i32,
    crop_left: i32,
    crop_top: i32,
    crop_right: i32,
    crop_bottom: i32,
    transform: u32,
    filtering: bool,
) {
    if out_transform.is_null() {
        return;
    }

    let idx = ((transform & NATIVE_WINDOW_TRANSFORM_FLIP_H) != 0) as usize
        | (((transform & NATIVE_WINDOW_TRANSFORM_FLIP_V) != 0) as usize) << 1
        | (((transform & NATIVE_WINDOW_TRANSFORM_ROT_90) != 0) as usize) << 2;
    let base = &BASE_XFORM_TABLE[idx];

    let mut sx = 1.0f32;
    let mut sy = 1.0f32;
    let mut tx = 0.0f32;
    let mut ty = 0.0f32;

    let crop_w = crop_right - crop_left;
    let crop_h = crop_bottom - crop_top;
    let is_empty = crop_w <= 0 || crop_h <= 0;

    if !is_empty {
        let shrink_amount = if filtering {
            match pixel_format {
                PIXEL_FORMAT_RGBA_8888
                | PIXEL_FORMAT_RGBX_8888
                | PIXEL_FORMAT_RGBA_FP16
                | PIXEL_FORMAT_RGBA_1010102
                | PIXEL_FORMAT_RGB_888
                | PIXEL_FORMAT_RGB_565
                | PIXEL_FORMAT_BGRA_8888 => 0.5f32,
                _ => 1.0f32,
            }
        } else {
            0.0f32
        };

        let cw = crop_w as f32;
        let ch = crop_h as f32;
        if cw < buffer_width {
            tx = (crop_left as f32 + shrink_amount) / buffer_width;
            sx = (cw - 2.0f32 * shrink_amount) / buffer_width;
        }
        if ch < buffer_height {
            ty = ((buffer_height - crop_bottom as f32) + shrink_amount) / buffer_height;
            sy = (ch - 2.0f32 * shrink_amount) / buffer_height;
        }
    }

    // Combined affine (mtxFlipV * crop) applied to each column of `base`:
    //   out.col[0..3] = base.col[0..3] * [sx, -sy, 1, 1]
    //   out.col[3]    = [tx, 1 - ty, 0, 0] + base.col[3] * [sx, -sy, 1, 1]
    let scale = [sx, -sy, 1.0f32, 1.0f32];
    let bias = [tx, 1.0f32 - ty, 0.0f32, 0.0f32];

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32};

        // SAFETY: `scale`, `bias`, and `base` have 4/4/16 f32s; `out_transform` has 16 f32s.
        unsafe {
            let vs = vld1q_f32(scale.as_ptr());
            let vb = vld1q_f32(bias.as_ptr());
            let c0 = vmulq_f32(vld1q_f32(base.as_ptr()), vs);
            let c1 = vmulq_f32(vld1q_f32(base.as_ptr().add(4)), vs);
            let c2 = vmulq_f32(vld1q_f32(base.as_ptr().add(8)), vs);
            let c3 = vfmaq_f32(vb, vld1q_f32(base.as_ptr().add(12)), vs);

            vst1q_f32(out_transform, c0);
            vst1q_f32(out_transform.add(4), c1);
            vst1q_f32(out_transform.add(8), c2);
            vst1q_f32(out_transform.add(12), c3);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // SAFETY: `out_transform` is non-null and valid for 16 f32 elements per caller contract.
        let out = unsafe { core::slice::from_raw_parts_mut(out_transform, 16) };
        for col in 0..3 {
            let o = col * 4;
            out[o] = base[o] * scale[0];
            out[o + 1] = base[o + 1] * scale[1];
            out[o + 2] = base[o + 2] * scale[2];
            out[o + 3] = base[o + 3] * scale[3];
        }
        out[12] = bias[0] + base[12] * scale[0];
        out[13] = bias[1] + base[13] * scale[1];
        out[14] = bias[2] + base[14] * scale[2];
        out[15] = bias[3] + base[15] * scale[3];
    }
}

/// Overflow-checked `DisplayLuts::getMaxEndOffset` validation across all LUT entries.
///
/// # Safety
/// `offsets` and `entries` must be valid for `count` readable elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn yasvara_gui_display_luts_max_end_offset(
    offsets: *const i32,
    entries: *const YasvaraGuiLutEntry,
    count: usize,
) -> usize {
    if count == 0 || offsets.is_null() || entries.is_null() {
        return 0;
    }

    // SAFETY: Non-null slices of length `count` guaranteed by caller.
    let off_slice = unsafe { core::slice::from_raw_parts(offsets, count) };
    // SAFETY: Non-null slices of length `count` guaranteed by caller.
    let ent_slice = unsafe { core::slice::from_raw_parts(entries, count) };

    let mut max_end: usize = 0;
    for i in 0..count {
        let entry = ent_slice[i];
        if entry.size <= 0 {
            return 0;
        }
        let s = entry.size as usize;
        let per_channel = match entry.dimension {
            1 => s,
            3 => match s.checked_mul(s).and_then(|v| v.checked_mul(s)) {
                Some(v) => v,
                None => return 0,
            },
            _ => return 0,
        };

        let total_elements = if entry.dimension == 1 {
            per_channel
        } else {
            match per_channel.checked_mul(3) {
                Some(v) => v,
                None => return 0,
            }
        };

        if off_slice[i] < 0 {
            return 0;
        }
        let end = match (off_slice[i] as usize).checked_add(total_elements) {
            Some(v) => v,
            None => return 0,
        };
        if end > max_end {
            max_end = end;
        }
    }

    max_end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += a[k * 4 + row] * b[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        out
    }

    fn ref_compute_transform(
        bw: f32,
        bh: f32,
        fmt: i32,
        cl: i32,
        ct: i32,
        cr: i32,
        cb: i32,
        transform: u32,
        filtering: bool,
    ) -> [f32; 16] {
        let flip_h: [f32; 16] = [
            -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let flip_v: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ];
        let rot90: [f32; 16] = [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let mut xform: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        if (transform & NATIVE_WINDOW_TRANSFORM_FLIP_H) != 0 {
            xform = mat4_mul(&xform, &flip_h);
        }
        if (transform & NATIVE_WINDOW_TRANSFORM_FLIP_V) != 0 {
            xform = mat4_mul(&xform, &flip_v);
        }
        if (transform & NATIVE_WINDOW_TRANSFORM_ROT_90) != 0 {
            xform = mat4_mul(&xform, &rot90);
        }
        if cr > cl && cb > ct {
            let mut tx = 0.0f32;
            let mut ty = 0.0f32;
            let mut sx = 1.0f32;
            let mut sy = 1.0f32;
            let shrink = if filtering {
                match fmt {
                    PIXEL_FORMAT_RGBA_8888
                    | PIXEL_FORMAT_RGBX_8888
                    | PIXEL_FORMAT_RGBA_FP16
                    | PIXEL_FORMAT_RGBA_1010102
                    | PIXEL_FORMAT_RGB_888
                    | PIXEL_FORMAT_RGB_565
                    | PIXEL_FORMAT_BGRA_8888 => 0.5,
                    _ => 1.0,
                }
            } else {
                0.0
            };
            if ((cr - cl) as f32) < bw {
                tx = (cl as f32 + shrink) / bw;
                sx = ((cr - cl) as f32 - 2.0 * shrink) / bw;
            }
            if ((cb - ct) as f32) < bh {
                ty = ((bh - cb as f32) + shrink) / bh;
                sy = ((cb - ct) as f32 - 2.0 * shrink) / bh;
            }
            let crop: [f32; 16] = [
                sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, 0.0, 1.0,
            ];
            xform = mat4_mul(&crop, &xform);
        }
        mat4_mul(&flip_v, &xform)
    }

    #[test]
    fn test_compute_transform_all_combinations() {
        let crops = [(0, 0, 0, 0), (16, 32, 1000, 1800), (0, 0, 1080, 2400)];
        let fmts = [PIXEL_FORMAT_RGBA_8888, 0x23]; // RGBA vs YUV420
        for transform in 0..8u32 {
            for &(cl, ct, cr, cb) in &crops {
                for &fmt in &fmts {
                    for &filtering in &[false, true] {
                        let expected = ref_compute_transform(
                            1080.0, 2400.0, fmt, cl, ct, cr, cb, transform, filtering,
                        );
                        let mut got = [0.0f32; 16];
                        // SAFETY: `got` is a valid 16-element f32 buffer.
                        unsafe {
                            yasvara_gui_compute_transform_matrix(
                                got.as_mut_ptr(),
                                1080.0,
                                2400.0,
                                fmt,
                                cl,
                                ct,
                                cr,
                                cb,
                                transform,
                                filtering,
                            );
                        }
                        for i in 0..16 {
                            assert!(
                                (got[i] - expected[i]).abs() < 1e-6,
                                "mismatch at idx {i} (t={transform}, fmt={fmt}, filt={filtering}): got={} exp={}",
                                got[i],
                                expected[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_copy_blt_rects() {
        let mut src = vec![0u8; 64 * 32 * 4];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i & 0xff) as u8;
        }
        let mut dst = vec![0u8; 64 * 32 * 4];
        let rects = [
            YasvaraGuiRect { left: 4, top: 2, right: 40, bottom: 18 },
            YasvaraGuiRect { left: 0, top: 20, right: 64, bottom: 32 },
        ];
        // SAFETY: `src` and `dst` are disjoint 64x32 RGBA buffers; `rects` is valid.
        let ok = unsafe {
            yasvara_gui_copy_blt_rects(
                dst.as_mut_ptr(),
                src.as_ptr(),
                64,
                64,
                4,
                rects.as_ptr(),
                rects.len(),
            )
        };
        assert!(ok);
        for y in 2..18 {
            for x in 4..40 {
                let off = (y * 64 + x) * 4;
                assert_eq!(&dst[off..off + 4], &src[off..off + 4]);
            }
        }
        assert_eq!(&dst[20 * 64 * 4..32 * 64 * 4], &src[20 * 64 * 4..32 * 64 * 4]);
    }

    #[test]
    fn test_display_luts_max_end_offset() {
        let offsets = [0i32, 256];
        let entries = [
            YasvaraGuiLutEntry { dimension: 1, size: 256, sampling_key: 0 },
            YasvaraGuiLutEntry { dimension: 3, size: 17, sampling_key: 0 },
        ];
        // SAFETY: `offsets` and `entries` each contain 2 valid elements.
        let max_end = unsafe {
            yasvara_gui_display_luts_max_end_offset(offsets.as_ptr(), entries.as_ptr(), 2)
        };
        assert_eq!(max_end, 256 + 17 * 17 * 17 * 3);

        let bad_offsets = [-1i32];
        assert_eq!(
            // SAFETY: `bad_offsets` and `entries` each have at least 1 valid element.
            unsafe {
                yasvara_gui_display_luts_max_end_offset(bad_offsets.as_ptr(), entries.as_ptr(), 1)
            },
            0
        );
    }
}
