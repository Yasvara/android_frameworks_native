//! Pure `no_std` Rust Edition 2024 + handwritten AArch64 NEON128 kernels for
//! `android::ColorSpace` matrix math, chromatic adaptation, batch RGB matrix
//! transforms, and parametric EOTF/OETF transfer functions.

use core::ptr;

unsafe extern "C" {
    fn powf(x: f32, y: f32) -> f32;
}

pub const BRADFORD_COL_MAJOR: [f32; 9] = [
    0.8951, -0.7502, 0.0389,
    0.2664, 1.7135, -0.0685,
    -0.1614, 0.0367, 1.0296,
];

#[allow(dead_code)]
pub const ILLUMINANT_D50_XYZ: [f32; 3] = [0.964212, 1.0, 0.825188];

#[inline(always)]
fn mat3_mul_vec3_scalar(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn mat3_mul_scalar(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let c0 = mat3_mul_vec3_scalar(a, [b[0], b[1], b[2]]);
    let c1 = mat3_mul_vec3_scalar(a, [b[3], b[4], b[5]]);
    let c2 = mat3_mul_vec3_scalar(a, [b[6], b[7], b[8]]);
    [c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]]
}

#[inline(always)]
fn mat3_inverse_col_major(m: &[f32; 9]) -> [f32; 9] {
    let m00 = m[0];
    let m10 = m[1];
    let m20 = m[2];
    let m01 = m[3];
    let m11 = m[4];
    let m21 = m[5];
    let m02 = m[6];
    let m12 = m[7];
    let m22 = m[8];

    let c00 = m11 * m22 - m21 * m12;
    let c10 = m21 * m02 - m01 * m22;
    let c20 = m01 * m12 - m11 * m02;

    let det = m00 * c00 + m10 * c10 + m20 * c20;
    let inv_det = 1.0 / det;

    let c01 = m20 * m12 - m10 * m22;
    let c11 = m00 * m22 - m20 * m02;
    let c21 = m10 * m02 - m00 * m12;

    let c02 = m10 * m21 - m20 * m11;
    let c12 = m20 * m01 - m00 * m21;
    let c22 = m00 * m11 - m10 * m01;

    [
        c00 * inv_det,
        c01 * inv_det,
        c02 * inv_det,
        c10 * inv_det,
        c11 * inv_det,
        c12 * inv_det,
        c20 * inv_det,
        c21 * inv_det,
        c22 * inv_det,
    ]
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn compute_xyz_matrix_scalar(p: &[f32; 6], w: &[f32; 2]) -> [f32; 9] {
    let (rx, ry) = (p[0], p[1]);
    let (gx, gy) = (p[2], p[3]);
    let (bx, by) = (p[4], p[5]);
    let (wx, wy) = (w[0], w[1]);

    let one_rx_ry = (1.0 - rx) / ry;
    let one_gx_gy = (1.0 - gx) / gy;
    let one_bx_by = (1.0 - bx) / by;
    let one_wx_wy = (1.0 - wx) / wy;

    let rx_ry = rx / ry;
    let gx_gy = gx / gy;
    let bx_by = bx / by;
    let wx_wy = wx / wy;

    let by_s = ((one_wx_wy - one_rx_ry) * (gx_gy - rx_ry)
        - (wx_wy - rx_ry) * (one_gx_gy - one_rx_ry))
        / ((one_bx_by - one_rx_ry) * (gx_gy - rx_ry) - (bx_by - rx_ry) * (one_gx_gy - one_rx_ry));
    let gy_s = (wx_wy - rx_ry - by_s * (bx_by - rx_ry)) / (gx_gy - rx_ry);
    let ry_s = 1.0 - gy_s - by_s;

    let ry_ry = ry_s / ry;
    let gy_gy = gy_s / gy;
    let by_by = by_s / by;

    [
        ry_ry * rx,
        ry_s,
        ry_ry * (1.0 - rx - ry),
        gy_gy * gx,
        gy_s,
        gy_gy * (1.0 - gx - gy),
        by_by * bx,
        by_s,
        by_by * (1.0 - bx - by),
    ]
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn chromatic_adaptation_scalar(
    mat: &[f32; 9],
    src_white_xyz: &[f32; 3],
    dst_white_xyz: &[f32; 3],
) -> [f32; 9] {
    let src_lms = mat3_mul_vec3_scalar(mat, *src_white_xyz);
    let dst_lms = mat3_mul_vec3_scalar(mat, *dst_white_xyz);
    let scale = [
        dst_lms[0] / src_lms[0],
        dst_lms[1] / src_lms[1],
        dst_lms[2] / src_lms[2],
    ];
    let scaled_mat = [
        mat[0] * scale[0],
        mat[1] * scale[1],
        mat[2] * scale[2],
        mat[3] * scale[0],
        mat[4] * scale[1],
        mat[5] * scale[2],
        mat[6] * scale[0],
        mat[7] * scale[1],
        mat[8] * scale[2],
    ];
    let inv_mat = mat3_inverse_col_major(mat);
    mat3_mul_scalar(&inv_mat, &scaled_mat)
}

#[inline(always)]
fn mat3_mul_vec3_batch_scalar(m: &[f32; 9], src: *const f32, dst: *mut f32, count: usize) {
    let mut i = 0;
    while i < count {
        let base = i * 3;
        let v = unsafe { [*src.add(base), *src.add(base + 1), *src.add(base + 2)] };
        let out = mat3_mul_vec3_scalar(m, v);
        unsafe {
            *dst.add(base) = out[0];
            *dst.add(base + 1) = out[1];
            *dst.add(base + 2) = out[2];
        }
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn load_col_padded(m: &[f32; 9], col: usize) -> float32x4_t {
        let o = col * 3;
        let arr = [m[o], m[o + 1], m[o + 2], 0.0];
        unsafe { vld1q_f32(arr.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn mat3_mul_vec3_neon(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
        unsafe {
            let c0 = load_col_padded(m, 0);
            let c1 = load_col_padded(m, 1);
            let c2 = load_col_padded(m, 2);
            let acc = vmulq_n_f32(c0, v[0]);
            let acc = vfmaq_n_f32(acc, c1, v[1]);
            let acc = vfmaq_n_f32(acc, c2, v[2]);
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), acc);
            [out[0], out[1], out[2]]
        }
    }

    #[inline(always)]
    pub unsafe fn mat3_mul_neon(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
        unsafe {
            let a0 = load_col_padded(a, 0);
            let a1 = load_col_padded(a, 1);
            let a2 = load_col_padded(a, 2);

            let r0 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a0, b[0]), a1, b[1]), a2, b[2]);
            let r1 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a0, b[3]), a1, b[4]), a2, b[5]);
            let r2 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a0, b[6]), a1, b[7]), a2, b[8]);

            let mut t0 = [0.0f32; 4];
            let mut t1 = [0.0f32; 4];
            let mut t2 = [0.0f32; 4];
            vst1q_f32(t0.as_mut_ptr(), r0);
            vst1q_f32(t1.as_mut_ptr(), r1);
            vst1q_f32(t2.as_mut_ptr(), r2);
            [
                t0[0], t0[1], t0[2], t1[0], t1[1], t1[2], t2[0], t2[1], t2[2],
            ]
        }
    }

    #[inline(always)]
    pub unsafe fn compute_xyz_matrix_neon(p: &[f32; 6], w: &[f32; 2]) -> [f32; 9] {
        unsafe {
            let xs = vld1q_f32([p[0], p[2], p[4], w[0]].as_ptr());
            let ys = vld1q_f32([p[1], p[3], p[5], w[1]].as_ptr());
            let ones = vdupq_n_f32(1.0);
            let x_div_y = vdivq_f32(xs, ys);
            let one_x_y = vdivq_f32(vsubq_f32(ones, xs), ys);

            let mut xy_arr = [0.0f32; 4];
            let mut o_arr = [0.0f32; 4];
            vst1q_f32(xy_arr.as_mut_ptr(), x_div_y);
            vst1q_f32(o_arr.as_mut_ptr(), one_x_y);

            let (rx_ry, gx_gy, bx_by, wx_wy) = (xy_arr[0], xy_arr[1], xy_arr[2], xy_arr[3]);
            let (one_rx_ry, one_gx_gy, one_bx_by, one_wx_wy) =
                (o_arr[0], o_arr[1], o_arr[2], o_arr[3]);

            let by_s = ((one_wx_wy - one_rx_ry) * (gx_gy - rx_ry)
                - (wx_wy - rx_ry) * (one_gx_gy - one_rx_ry))
                / ((one_bx_by - one_rx_ry) * (gx_gy - rx_ry)
                    - (bx_by - rx_ry) * (one_gx_gy - one_rx_ry));
            let gy_s = (wx_wy - rx_ry - by_s * (bx_by - rx_ry)) / (gx_gy - rx_ry);
            let ry_s = 1.0 - gy_s - by_s;

            let ys_scale = vld1q_f32([ry_s, gy_s, by_s, 0.0].as_ptr());
            let y_ratio = vdivq_f32(ys_scale, ys);
            let cx = vmulq_f32(y_ratio, xs);
            let cz = vmulq_f32(y_ratio, vsubq_f32(vsubq_f32(ones, xs), ys));

            let mut rx_out = [0.0f32; 4];
            let mut rz_out = [0.0f32; 4];
            vst1q_f32(rx_out.as_mut_ptr(), cx);
            vst1q_f32(rz_out.as_mut_ptr(), cz);

            [
                rx_out[0], ry_s, rz_out[0], rx_out[1], gy_s, rz_out[1], rx_out[2], by_s, rz_out[2],
            ]
        }
    }

    #[inline(always)]
    pub unsafe fn chromatic_adaptation_neon(
        mat: &[f32; 9],
        src_white_xyz: &[f32; 3],
        dst_white_xyz: &[f32; 3],
    ) -> [f32; 9] {
        unsafe {
            let src_lms = mat3_mul_vec3_neon(mat, *src_white_xyz);
            let dst_lms = mat3_mul_vec3_neon(mat, *dst_white_xyz);
            let src_v = vld1q_f32([src_lms[0], src_lms[1], src_lms[2], 1.0].as_ptr());
            let dst_v = vld1q_f32([dst_lms[0], dst_lms[1], dst_lms[2], 1.0].as_ptr());
            let scale_v = vdivq_f32(dst_v, src_v);

            let c0 = vmulq_f32(load_col_padded(mat, 0), scale_v);
            let c1 = vmulq_f32(load_col_padded(mat, 1), scale_v);
            let c2 = vmulq_f32(load_col_padded(mat, 2), scale_v);

            let mut t0 = [0.0f32; 4];
            let mut t1 = [0.0f32; 4];
            let mut t2 = [0.0f32; 4];
            vst1q_f32(t0.as_mut_ptr(), c0);
            vst1q_f32(t1.as_mut_ptr(), c1);
            vst1q_f32(t2.as_mut_ptr(), c2);
            let scaled_mat = [
                t0[0], t0[1], t0[2], t1[0], t1[1], t1[2], t2[0], t2[1], t2[2],
            ];
            let inv_mat = super::mat3_inverse_col_major(mat);
            mat3_mul_neon(&inv_mat, &scaled_mat)
        }
    }

    #[inline(always)]
    pub unsafe fn mat3_mul_vec3_batch_neon(
        m: &[f32; 9],
        src: *const f32,
        dst: *mut f32,
        count: usize,
    ) {
        unsafe {
            let m00 = vdupq_n_f32(m[0]);
            let m10 = vdupq_n_f32(m[1]);
            let m20 = vdupq_n_f32(m[2]);
            let m01 = vdupq_n_f32(m[3]);
            let m11 = vdupq_n_f32(m[4]);
            let m21 = vdupq_n_f32(m[5]);
            let m02 = vdupq_n_f32(m[6]);
            let m12 = vdupq_n_f32(m[7]);
            let m22 = vdupq_n_f32(m[8]);

            let mut i = 0;
            while i + 4 <= count {
                let offset = i * 3;
                let rgb = vld3q_f32(src.add(offset));
                let r = rgb.0;
                let g = rgb.1;
                let b = rgb.2;

                let out_r = vfmaq_f32(vfmaq_f32(vmulq_f32(m00, r), m01, g), m02, b);
                let out_g = vfmaq_f32(vfmaq_f32(vmulq_f32(m10, r), m11, g), m12, b);
                let out_b = vfmaq_f32(vfmaq_f32(vmulq_f32(m20, r), m21, g), m22, b);

                vst3q_f32(dst.add(offset), float32x4x3_t(out_r, out_g, out_b));
                i += 4;
            }

            if i < count {
                super::mat3_mul_vec3_batch_scalar(
                    m,
                    src.add(i * 3),
                    dst.add(i * 3),
                    count - i,
                );
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_colorspace_compute_xyz_matrix(
    primaries_xy: *const f32,
    white_xy: *const f32,
    out_rgb_to_xyz: *mut f32,
) {
    if primaries_xy.is_null() || white_xy.is_null() || out_rgb_to_xyz.is_null() {
        return;
    }
    let mut p = [0.0f32; 6];
    let mut w = [0.0f32; 2];
    unsafe {
        ptr::copy_nonoverlapping(primaries_xy, p.as_mut_ptr(), 6);
        ptr::copy_nonoverlapping(white_xy, w.as_mut_ptr(), 2);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let res = unsafe { neon::compute_xyz_matrix_neon(&p, &w) };

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let res = compute_xyz_matrix_scalar(&p, &w);

    unsafe {
        ptr::copy_nonoverlapping(res.as_ptr(), out_rgb_to_xyz, 9);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_colorspace_chromatic_adaptation(
    bradford_or_mat: *const f32,
    src_white_xyz: *const f32,
    dst_white_xyz: *const f32,
    out_mat3: *mut f32,
) {
    if src_white_xyz.is_null() || dst_white_xyz.is_null() || out_mat3.is_null() {
        return;
    }
    let mut mat = BRADFORD_COL_MAJOR;
    let mut src_w = [0.0f32; 3];
    let mut dst_w = [0.0f32; 3];
    unsafe {
        if !bradford_or_mat.is_null() {
            ptr::copy_nonoverlapping(bradford_or_mat, mat.as_mut_ptr(), 9);
        }
        ptr::copy_nonoverlapping(src_white_xyz, src_w.as_mut_ptr(), 3);
        ptr::copy_nonoverlapping(dst_white_xyz, dst_w.as_mut_ptr(), 3);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let res = unsafe { neon::chromatic_adaptation_neon(&mat, &src_w, &dst_w) };

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let res = chromatic_adaptation_scalar(&mat, &src_w, &dst_w);

    unsafe {
        ptr::copy_nonoverlapping(res.as_ptr(), out_mat3, 9);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_colorspace_mat3_mul_vec3_batch(
    mat3: *const f32,
    src_rgb: *const f32,
    dst_rgb: *mut f32,
    count: usize,
) {
    if mat3.is_null() || src_rgb.is_null() || dst_rgb.is_null() || count == 0 {
        return;
    }
    let mut m = [0.0f32; 9];
    unsafe {
        ptr::copy_nonoverlapping(mat3, m.as_mut_ptr(), 9);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        neon::mat3_mul_vec3_batch_neon(&m, src_rgb, dst_rgb, count);
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    mat3_mul_vec3_batch_scalar(&m, src_rgb, dst_rgb, count);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_colorspace_eotf_oetf(
    params: *const f32,
    x: f32,
    is_eotf: bool,
) -> f32 {
    if params.is_null() {
        return x;
    }
    let mut p = [0.0f32; 7];
    unsafe {
        ptr::copy_nonoverlapping(params, p.as_mut_ptr(), 7);
    }
    let (g, a, b, c, d, e, f) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
    let full = e != 0.0 || f != 0.0;

    if is_eotf {
        if x >= d {
            let v = unsafe { powf(a * x + b, g) };
            if full { v + e } else { v }
        } else if full {
            c * x + f
        } else {
            c * x
        }
    } else if x >= d * c {
        let base = if full { x - e } else { x };
        let v = unsafe { powf(base, 1.0 / g) };
        (v - b) / a
    } else if full {
        (x - f) / c
    } else {
        x / c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(always)]
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        let diff = if actual >= expected {
            actual - expected
        } else {
            expected - actual
        };
        assert!(diff <= eps, "expected {expected} +/- {eps}, got {actual}");
    }

    #[test]
    fn test_srgb_to_xyz_matrix() {
        let primaries = [0.640f32, 0.330, 0.300, 0.600, 0.150, 0.060];
        let white = [0.3127f32, 0.3290];
        let mut out = [0.0f32; 9];
        unsafe {
            yasvara_ui_colorspace_compute_xyz_matrix(
                primaries.as_ptr(),
                white.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        let expected = [
            0.412391, 0.212639, 0.019331,
            0.357584, 0.715169, 0.119195,
            0.180481, 0.072192, 0.950532,
        ];
        for i in 0..9 {
            assert_near(out[i], expected[i], 1e-5);
        }
    }

    #[test]
    fn test_bradford_d65_to_d50_adaptation() {
        let d65_xyz = [0.3127f32 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        let mut adapt = [0.0f32; 9];
        unsafe {
            yasvara_ui_colorspace_chromatic_adaptation(
                ptr::null(),
                d65_xyz.as_ptr(),
                ILLUMINANT_D50_XYZ.as_ptr(),
                adapt.as_mut_ptr(),
            );
        }
        let mut mapped = [0.0f32; 3];
        unsafe {
            yasvara_ui_colorspace_mat3_mul_vec3_batch(
                adapt.as_ptr(),
                d65_xyz.as_ptr(),
                mapped.as_mut_ptr(),
                1,
            );
        }
        assert_near(mapped[0], ILLUMINANT_D50_XYZ[0], 1e-5);
        assert_near(mapped[1], ILLUMINANT_D50_XYZ[1], 1e-5);
        assert_near(mapped[2], ILLUMINANT_D50_XYZ[2], 1e-5);
    }

    #[test]
    fn test_srgb_eotf_oetf_roundtrip() {
        let srgb_params = [
            2.4f32,
            1.0 / 1.055,
            0.055 / 1.055,
            1.0 / 12.92,
            0.04045,
            0.0,
            0.0,
        ];
        for i in 0..=100 {
            let v = i as f32 * 0.01;
            let lin = unsafe { yasvara_ui_colorspace_eotf_oetf(srgb_params.as_ptr(), v, true) };
            let enc = unsafe { yasvara_ui_colorspace_eotf_oetf(srgb_params.as_ptr(), lin, false) };
            assert_near(enc, v, 1e-5);
        }
    }
}
