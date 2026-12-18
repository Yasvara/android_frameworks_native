/*
 * Copyright 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Batch 2D affine coordinate transformation with ARM64 NEON acceleration
//! and a portable scalar fallback for host (`x86_64`) builds and tail elements.
//!
//! Designed for converting high-resolution raw touch coordinates (e.g.
//! `128000 x 277200` sub-pixel units) into display coordinates across
//! Portrait / Landscape `0° / 90° / 180° / 270°` rotations with viewport
//! clamping, while remaining strictly bounds-safe under ASan and HWASan.

/// 2D affine transformation matrix with output viewport clamping:
///
/// ```text
/// x_out = clamp(a * (raw_x as f32) + b * (raw_y as f32) + tx, min_x, max_x)
/// y_out = clamp(c * (raw_x as f32) + d * (raw_y as f32) + ty, min_y, max_y)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct AffineTransform2D {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub c: f32,
    pub d: f32,
    pub ty: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

impl AffineTransform2D {
    /// Constructs an affine transform mapping a raw touch sensor plane
    /// (`raw_w x raw_h`) into a display viewport (`disp_w x disp_h`) for a
    /// given counter-clockwise display rotation (`0`, `90`, `180`, or `270` degrees).
    #[inline]
    #[allow(dead_code)]
    pub fn from_display_rotation(
        raw_w: f32,
        raw_h: f32,
        disp_w: f32,
        disp_h: f32,
        rotation_deg: u32,
    ) -> Self {
        let safe_raw_w = if raw_w > 0.0 { raw_w } else { 1.0 };
        let safe_raw_h = if raw_h > 0.0 { raw_h } else { 1.0 };
        match rotation_deg % 360 {
            90 => Self {
                a: 0.0,
                b: disp_w / safe_raw_h,
                tx: 0.0,
                c: -disp_h / safe_raw_w,
                d: 0.0,
                ty: disp_h,
                min_x: 0.0,
                max_x: disp_w,
                min_y: 0.0,
                max_y: disp_h,
            },
            180 => Self {
                a: -disp_w / safe_raw_w,
                b: 0.0,
                tx: disp_w,
                c: 0.0,
                d: -disp_h / safe_raw_h,
                ty: disp_h,
                min_x: 0.0,
                max_x: disp_w,
                min_y: 0.0,
                max_y: disp_h,
            },
            270 => Self {
                a: 0.0,
                b: -disp_w / safe_raw_h,
                tx: disp_w,
                c: disp_h / safe_raw_w,
                d: 0.0,
                ty: 0.0,
                min_x: 0.0,
                max_x: disp_w,
                min_y: 0.0,
                max_y: disp_h,
            },
            _ => Self {
                a: disp_w / safe_raw_w,
                b: 0.0,
                tx: 0.0,
                c: 0.0,
                d: disp_h / safe_raw_h,
                ty: 0.0,
                min_x: 0.0,
                max_x: disp_w,
                min_y: 0.0,
                max_y: disp_h,
            },
        }
    }
}

/// Scalar reference implementation of the batch 2D affine coordinate transform.
///
/// Uses `f32::mul_add` and non-panicking `.min(max).max(min)` clamping so
/// outputs match the ARM64 NEON `vfmaq_f32` / `vminq_f32` / `vmaxq_f32` path.
#[inline]
pub fn transform_coords_scalar(
    raw_x: &[i32],
    raw_y: &[i32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    tf: &AffineTransform2D,
) {
    let len = raw_x.len().min(raw_y.len()).min(out_x.len()).min(out_y.len());
    let rx = &raw_x[..len];
    let ry = &raw_y[..len];
    let ox = &mut out_x[..len];
    let oy = &mut out_y[..len];

    for i in 0..len {
        let fx = rx[i] as f32;
        let fy = ry[i] as f32;
        let x = tf.b.mul_add(fy, tf.a.mul_add(fx, tf.tx));
        let y = tf.d.mul_add(fy, tf.c.mul_add(fx, tf.ty));
        ox[i] = x.min(tf.max_x).max(tf.min_x);
        oy[i] = y.min(tf.max_y).max(tf.min_y);
    }
}

/// ARM64 NEON 4-wide vectorized implementation using `vcvtq_f32_s32`,
/// `vfmaq_f32`, `vminq_f32`, and `vmaxq_f32` over `chunks_exact(4)` with a
/// bounds-safe scalar tail for the remaining `0..3` elements.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn transform_coords_neon(
    raw_x: &[i32],
    raw_y: &[i32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    tf: &AffineTransform2D,
) {
    use core::arch::aarch64::{
        vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vld1q_s32, vmaxq_f32, vminq_f32, vst1q_f32,
    };

    let len = raw_x.len().min(raw_y.len()).min(out_x.len()).min(out_y.len());
    let rx = &raw_x[..len];
    let ry = &raw_y[..len];
    let ox = &mut out_x[..len];
    let oy = &mut out_y[..len];

    let mut rx_chunks = rx.chunks_exact(4);
    let mut ry_chunks = ry.chunks_exact(4);
    let mut ox_chunks = ox.chunks_exact_mut(4);
    let mut oy_chunks = oy.chunks_exact_mut(4);

    let (v_a, v_b, v_tx, v_c, v_d, v_ty, v_min_x, v_max_x, v_min_y, v_max_y) = (
        vdupq_n_f32(tf.a),
        vdupq_n_f32(tf.b),
        vdupq_n_f32(tf.tx),
        vdupq_n_f32(tf.c),
        vdupq_n_f32(tf.d),
        vdupq_n_f32(tf.ty),
        vdupq_n_f32(tf.min_x),
        vdupq_n_f32(tf.max_x),
        vdupq_n_f32(tf.min_y),
        vdupq_n_f32(tf.max_y),
    );

    for (((rxc, ryc), oxc), oyc) in (&mut rx_chunks)
        .zip(&mut ry_chunks)
        .zip(&mut ox_chunks)
        .zip(&mut oy_chunks)
    {
        // SAFETY: `chunks_exact(4)` guarantees each slice contains at least 4 valid
        // contiguous elements (16 bytes), so 128-bit NEON loads and stores stay strictly
        // within bounds under ASan and HWASan.
        unsafe {
            let fx = vcvtq_f32_s32(vld1q_s32(rxc.as_ptr()));
            let fy = vcvtq_f32_s32(vld1q_s32(ryc.as_ptr()));

            let x = vfmaq_f32(vfmaq_f32(v_tx, v_a, fx), v_b, fy);
            let x_clamped = vmaxq_f32(v_min_x, vminq_f32(v_max_x, x));

            let y = vfmaq_f32(vfmaq_f32(v_ty, v_c, fx), v_d, fy);
            let y_clamped = vmaxq_f32(v_min_y, vminq_f32(v_max_y, y));

            vst1q_f32(oxc.as_mut_ptr(), x_clamped);
            vst1q_f32(oyc.as_mut_ptr(), y_clamped);
        }
    }

    let rx_rem = rx_chunks.remainder();
    if !rx_rem.is_empty() {
        transform_coords_scalar(
            rx_rem,
            ry_chunks.remainder(),
            ox_chunks.into_remainder(),
            oy_chunks.into_remainder(),
            tf,
        );
    }
}

/// Transforms a batch of raw integer coordinates `(raw_x, raw_y)` into clamped
/// floating-point display coordinates `(out_x, out_y)` using `tf`.
///
/// Processes `min(raw_x.len(), raw_y.len(), out_x.len(), out_y.len())` points.
/// Uses ARM64 NEON 4-wide SIMD on `aarch64` targets with NEON enabled, and a
/// portable scalar fallback on all other targets (including `x86_64` host tests).
#[inline]
pub fn transform_coords_batch(
    raw_x: &[i32],
    raw_y: &[i32],
    out_x: &mut [f32],
    out_y: &mut [f32],
    tf: &AffineTransform2D,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Compiled only when `target_arch = "aarch64"` and `target_feature = "neon"`.
        unsafe {
            transform_coords_neon(raw_x, raw_y, out_x, out_y, tf);
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        transform_coords_scalar(raw_x, raw_y, out_x, out_y, tf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAW_W: f32 = 128_000.0;
    const RAW_H: f32 = 277_200.0;
    const DISP_W: f32 = 1_280.0;
    const DISP_H: f32 = 2_772.0;

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} to be within {eps} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_batch_matches_scalar_across_rotations_and_lengths() {
        let sample_x: [i32; 13] = [
            -5_000, 0, 12_800, 32_000, 64_000, 96_000, 128_000, 135_000, 1_234, 54_321, 99_999,
            127_999, 42,
        ];
        let sample_y: [i32; 13] = [
            -2_500, 0, 27_720, 69_300, 138_600, 207_900, 277_200, 290_000, 9_876, 111_111,
            222_222, 277_199, 777,
        ];

        let rotations: [(u32, f32, f32); 4] = [
            (0, DISP_W, DISP_H),   // Portrait 0°
            (90, DISP_H, DISP_W),  // Landscape 90°
            (180, DISP_W, DISP_H), // Portrait 180°
            (270, DISP_H, DISP_W), // Landscape 270°
        ];

        for &(rot, w, h) in &rotations {
            let tf = AffineTransform2D::from_display_rotation(RAW_W, RAW_H, w, h, rot);
            for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 10, 13] {
                let mut batch_x = vec![-1.0f32; len];
                let mut batch_y = vec![-1.0f32; len];
                let mut scalar_x = vec![-1.0f32; len];
                let mut scalar_y = vec![-1.0f32; len];

                transform_coords_batch(
                    &sample_x[..len],
                    &sample_y[..len],
                    &mut batch_x,
                    &mut batch_y,
                    &tf,
                );
                transform_coords_scalar(
                    &sample_x[..len],
                    &sample_y[..len],
                    &mut scalar_x,
                    &mut scalar_y,
                    &tf,
                );

                for i in 0..len {
                    assert_close(batch_x[i], scalar_x[i], 1e-4);
                    assert_close(batch_y[i], scalar_y[i], 1e-4);
                    assert!(batch_x[i] >= tf.min_x && batch_x[i] <= tf.max_x);
                    assert!(batch_y[i] >= tf.min_y && batch_y[i] <= tf.max_y);
                }
            }
        }
    }

    #[test]
    fn test_portrait_and_landscape_known_coordinates() {
        let raw_x = [0, 64_000, 128_000, -10_000, 200_000];
        let raw_y = [0, 138_600, 277_200, -10_000, 400_000];
        let mut out_x = [0.0f32; 5];
        let mut out_y = [0.0f32; 5];

        // Portrait 0°: 128000x277200 -> 1280x2772
        let tf0 = AffineTransform2D::from_display_rotation(RAW_W, RAW_H, DISP_W, DISP_H, 0);
        transform_coords_batch(&raw_x, &raw_y, &mut out_x, &mut out_y, &tf0);
        assert_close(out_x[0], 0.0, 1e-4);
        assert_close(out_y[0], 0.0, 1e-4);
        assert_close(out_x[1], 640.0, 1e-4);
        assert_close(out_y[1], 1_386.0, 1e-4);
        assert_close(out_x[2], 1_280.0, 1e-4);
        assert_close(out_y[2], 2_772.0, 1e-4);
        // Clamped out-of-range points
        assert_close(out_x[3], 0.0, 1e-4);
        assert_close(out_y[3], 0.0, 1e-4);
        assert_close(out_x[4], 1_280.0, 1e-4);
        assert_close(out_y[4], 2_772.0, 1e-4);

        // Landscape 90°: display is 2772x1280
        let tf90 = AffineTransform2D::from_display_rotation(RAW_W, RAW_H, DISP_H, DISP_W, 90);
        transform_coords_batch(&raw_x, &raw_y, &mut out_x, &mut out_y, &tf90);
        assert_close(out_x[0], 0.0, 1e-4);
        assert_close(out_y[0], 1_280.0, 1e-4);
        assert_close(out_x[1], 1_386.0, 1e-4);
        assert_close(out_y[1], 640.0, 1e-4);
        assert_close(out_x[2], 2_772.0, 1e-4);
        assert_close(out_y[2], 0.0, 1e-4);

        // Landscape 270°: display is 2772x1280
        let tf270 = AffineTransform2D::from_display_rotation(RAW_W, RAW_H, DISP_H, DISP_W, 270);
        transform_coords_batch(&raw_x, &raw_y, &mut out_x, &mut out_y, &tf270);
        assert_close(out_x[0], 2_772.0, 1e-4);
        assert_close(out_y[0], 0.0, 1e-4);
        assert_close(out_x[1], 1_386.0, 1e-4);
        assert_close(out_y[1], 640.0, 1e-4);
        assert_close(out_x[2], 0.0, 1e-4);
        assert_close(out_y[2], 1_280.0, 1e-4);
    }

    #[test]
    fn test_mismatched_slice_lengths_are_bounds_safe() {
        let raw_x = [12_800, 25_600, 38_400, 51_200, 64_000];
        let raw_y = [27_720, 55_440, 83_160];
        let mut out_x = [999.0f32; 4];
        let mut out_y = [999.0f32; 2];
        let tf = AffineTransform2D::from_display_rotation(RAW_W, RAW_H, DISP_W, DISP_H, 0);

        transform_coords_batch(&raw_x, &raw_y, &mut out_x, &mut out_y, &tf);
        assert_close(out_x[0], 128.0, 1e-4);
        assert_close(out_x[1], 256.0, 1e-4);
        assert_close(out_x[2], 999.0, 1e-4); // untouched beyond min len = 2
        assert_close(out_y[0], 277.2, 1e-3);
        assert_close(out_y[1], 554.4, 1e-3);
    }
}
