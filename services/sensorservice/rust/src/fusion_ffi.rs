// SPDX-License-Identifier: Apache-2.0
//! C-ABI FFI wrapper exposing the NEON128 Extended Kalman Filter (`fusion::Fusion`)
//! to `libsensorservice` (`Fusion.cpp`).

use crate::fusion::{Fusion, FusionMode, Vec3};

const STATUS_OK: i32 = 0;
const STATUS_BAD_VALUE: i32 = -22; // -EINVAL (android::BAD_VALUE)

#[inline]
fn decode_mode(mode: i32) -> FusionMode {
    match mode {
        1 => FusionMode::FusionNoMag,
        2 => FusionMode::FusionNoGyro,
        _ => FusionMode::Fusion9Axis,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ss_rs_fusion_new(mode: i32) -> *mut Fusion {
    Box::into_raw(Box::new(Fusion::new(decode_mode(mode))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_free(ptr: *mut Fusion) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_init(ptr: *mut Fusion, mode: i32) {
    if let Some(f) = unsafe { ptr.as_mut() } {
        f.init(decode_mode(mode));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_handle_gyro(
    ptr: *mut Fusion,
    wx: f32,
    wy: f32,
    wz: f32,
    dt: f32,
) {
    if let Some(f) = unsafe { ptr.as_mut() } {
        f.handle_gyro(Vec3::new(wx, wy, wz), dt);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_handle_acc(
    ptr: *mut Fusion,
    ax: f32,
    ay: f32,
    az: f32,
    _dt: f32,
) -> i32 {
    let Some(f) = (unsafe { ptr.as_mut() }) else {
        return STATUS_BAD_VALUE;
    };
    let had_estimate = f.has_estimate();
    f.handle_acc(Vec3::new(ax, ay, az));
    if had_estimate && f.has_estimate() {
        STATUS_OK
    } else {
        STATUS_BAD_VALUE
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_handle_mag(
    ptr: *mut Fusion,
    mx: f32,
    my: f32,
    mz: f32,
) -> i32 {
    let Some(f) = (unsafe { ptr.as_mut() }) else {
        return STATUS_BAD_VALUE;
    };
    let had_estimate = f.has_estimate();
    f.handle_mag(Vec3::new(mx, my, mz));
    if had_estimate && f.has_estimate() {
        STATUS_OK
    } else {
        STATUS_BAD_VALUE
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_has_estimate(ptr: *const Fusion) -> bool {
    match unsafe { ptr.as_ref() } {
        Some(f) => f.has_estimate(),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_get_attitude(ptr: *const Fusion, out_xyzw: *mut f32) {
    if out_xyzw.is_null() {
        return;
    }
    let q = match unsafe { ptr.as_ref() } {
        Some(f) => f.get_attitude().0,
        None => [0.0, 0.0, 0.0, 1.0],
    };
    unsafe {
        core::ptr::copy_nonoverlapping(q.as_ptr(), out_xyzw, 4);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_get_bias(ptr: *const Fusion, out_xyz: *mut f32) {
    if out_xyz.is_null() {
        return;
    }
    let b = match unsafe { ptr.as_ref() } {
        Some(f) => f.get_bias().0,
        None => [0.0, 0.0, 0.0],
    };
    unsafe {
        core::ptr::copy_nonoverlapping(b.as_ptr(), out_xyz, 3);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ss_rs_fusion_get_rotation_matrix(
    ptr: *const Fusion,
    out_col_major_9: *mut f32,
) {
    if out_col_major_9.is_null() {
        return;
    }
    let m = match unsafe { ptr.as_ref() } {
        Some(f) => f.get_rotation_matrix().0,
        None => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    unsafe {
        for (col_idx, col) in m.iter().enumerate() {
            core::ptr::copy_nonoverlapping(col.as_ptr(), out_col_major_9.add(col_idx * 3), 3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fusion_ffi_roundtrip() {
        unsafe {
            let f = ss_rs_fusion_new(0);
            assert!(!f.is_null());
            assert!(!ss_rs_fusion_has_estimate(f));

            ss_rs_fusion_handle_gyro(f, 0.0, 0.0, 0.0, 0.01);
            let _ = ss_rs_fusion_handle_acc(f, 0.0, 0.0, 9.81, 0.01);
            let _ = ss_rs_fusion_handle_mag(f, 0.0, 40.0, 0.0);
            assert!(ss_rs_fusion_has_estimate(f));

            let mut q = [0.0f32; 4];
            ss_rs_fusion_get_attitude(f, q.as_mut_ptr());
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            assert!((norm - 1.0).abs() < 1e-4);

            let mut r = [0.0f32; 9];
            ss_rs_fusion_get_rotation_matrix(f, r.as_mut_ptr());
            assert!(r.iter().all(|v| v.is_finite()));

            ss_rs_fusion_free(f);
        }
    }
}
