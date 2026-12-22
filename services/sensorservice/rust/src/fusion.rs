//! AOSP SensorFusion & Extended Kalman Filter (EKF) with hand-written AArch64 NEON SIMD.
//!
//! Zero-allocation hot paths, pure `std` + `crate::types::*`, with exact scalar fallbacks
//! for host testing and parity verification.

use crate::types::{fast_map, FastMap, SensorEvent, SensorHandle, TimestampNs};

pub const NOMINAL_GRAVITY: f32 = 9.806_65;
const GYRO_STDEV: f32 = 0.006;
const GYRO_BIAS_STDEV: f32 = 0.0005;
const ACC_STDEV: f32 = 0.015;
const MAG_STDEV: f32 = 0.1;
const INIT_ATTITUDE_VAR: f32 = 1.0;
const INIT_BIAS_VAR: f32 = 1.0e-2;
const NO_GYRO_PROCESS_VAR: f32 = 0.04;
const MAX_DT_SEC: f32 = 0.25;
const MIN_DT_SEC: f32 = 1.0e-6;
const MIN_VALID_ACC_NORM: f32 = 1.0;
const MAX_VALID_ACC_NORM: f32 = 40.0;
const MIN_VALID_MAG_NORM: f32 = 10.0;
const MAX_VALID_MAG_NORM: f32 = 100.0;
const MAX_VALID_BIAS_NORM: f32 = 5.0;
const MAX_VALID_COV_DIAG: f32 = 1.0e5;

pub const DEFAULT_FUSION_PERIOD_NS: TimestampNs = 20_000_000;
pub const MIN_FUSION_PERIOD_NS: TimestampNs = 5_000_000;
pub const MAX_FUSION_PERIOD_NS: TimestampNs = 200_000_000;

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline]
    pub fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        let a4 = [a[0], a[1], a[2], 0.0];
        let b4 = [b[0], b[1], b[2], 0.0];
        unsafe {
            let va = vld1q_f32(a4.as_ptr());
            let vb = vld1q_f32(b4.as_ptr());
            vaddvq_f32(vmulq_f32(va, vb))
        }
    }

    #[inline]
    pub fn vec4_dot(a: [f32; 4], b: [f32; 4]) -> f32 {
        unsafe {
            let va = vld1q_f32(a.as_ptr());
            let vb = vld1q_f32(b.as_ptr());
            vaddvq_f32(vmulq_f32(va, vb))
        }
    }

    #[inline]
    pub fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        let a_yzx = [a[1], a[2], a[0], 0.0];
        let b_zxy = [b[2], b[0], b[1], 0.0];
        let a_zxy = [a[2], a[0], a[1], 0.0];
        let b_yzx = [b[1], b[2], b[0], 0.0];
        let mut out = [0.0f32; 4];
        unsafe {
            let v_ayzx = vld1q_f32(a_yzx.as_ptr());
            let v_bzxy = vld1q_f32(b_zxy.as_ptr());
            let v_azxy = vld1q_f32(a_zxy.as_ptr());
            let v_byzx = vld1q_f32(b_yzx.as_ptr());
            let prod = vmulq_f32(v_ayzx, v_bzxy);
            let res = vfmsq_f32(prod, v_azxy, v_byzx);
            vst1q_f32(out.as_mut_ptr(), res);
        }
        [out[0], out[1], out[2]]
    }

    #[inline]
    pub fn vec3_normalize(v: [f32; 3]) -> [f32; 3] {
        let v4 = [v[0], v[1], v[2], 0.0];
        let mut out = [0.0f32; 4];
        unsafe {
            let vv = vld1q_f32(v4.as_ptr());
            let len_sq = vaddvq_f32(vmulq_f32(vv, vv));
            if !len_sq.is_finite() || len_sq <= 1.0e-24 {
                return [0.0, 0.0, 0.0];
            }
            let inv_len = 1.0 / len_sq.sqrt();
            vst1q_f32(out.as_mut_ptr(), vmulq_n_f32(vv, inv_len));
        }
        [out[0], out[1], out[2]]
    }

    #[inline]
    pub fn vec4_normalize(v: [f32; 4], fallback: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        unsafe {
            let vv = vld1q_f32(v.as_ptr());
            let len_sq = vaddvq_f32(vmulq_f32(vv, vv));
            if !len_sq.is_finite() || len_sq <= 1.0e-24 {
                return fallback;
            }
            let inv_len = 1.0 / len_sq.sqrt();
            vst1q_f32(out.as_mut_ptr(), vmulq_n_f32(vv, inv_len));
        }
        out
    }

    #[inline]
    pub fn mat3_mul_vec3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
        let c0 = [m[0][0], m[0][1], m[0][2], 0.0];
        let c1 = [m[1][0], m[1][1], m[1][2], 0.0];
        let c2 = [m[2][0], m[2][1], m[2][2], 0.0];
        let mut out = [0.0f32; 4];
        unsafe {
            let vc0 = vld1q_f32(c0.as_ptr());
            let vc1 = vld1q_f32(c1.as_ptr());
            let vc2 = vld1q_f32(c2.as_ptr());
            let mut acc = vmulq_f32(vc0, vdupq_n_f32(v[0]));
            acc = vfmaq_f32(acc, vc1, vdupq_n_f32(v[1]));
            acc = vfmaq_f32(acc, vc2, vdupq_n_f32(v[2]));
            vst1q_f32(out.as_mut_ptr(), acc);
        }
        [out[0], out[1], out[2]]
    }

    #[inline]
    pub fn mat3_mul_mat3(lhs: [[f32; 3]; 3], rhs: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let c0 = [lhs[0][0], lhs[0][1], lhs[0][2], 0.0];
        let c1 = [lhs[1][0], lhs[1][1], lhs[1][2], 0.0];
        let c2 = [lhs[2][0], lhs[2][1], lhs[2][2], 0.0];
        let mut result = [[0.0f32; 3]; 3];
        unsafe {
            let vc0 = vld1q_f32(c0.as_ptr());
            let vc1 = vld1q_f32(c1.as_ptr());
            let vc2 = vld1q_f32(c2.as_ptr());
            let mut tmp = [0.0f32; 4];
            for col in 0..3 {
                let mut acc = vmulq_f32(vc0, vdupq_n_f32(rhs[col][0]));
                acc = vfmaq_f32(acc, vc1, vdupq_n_f32(rhs[col][1]));
                acc = vfmaq_f32(acc, vc2, vdupq_n_f32(rhs[col][2]));
                vst1q_f32(tmp.as_mut_ptr(), acc);
                result[col] = [tmp[0], tmp[1], tmp[2]];
            }
        }
        result
    }

    #[inline]
    pub fn quat_mul(p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
        let [px, py, pz, pw] = p;
        let [qx, qy, qz, qw] = q;
        let b1 = [qw, -qz, qy, -qx];
        let b2 = [qz, qw, -qx, -qy];
        let b3 = [-qy, qx, qw, -qz];
        let mut out = [0.0f32; 4];
        unsafe {
            let v0 = vld1q_f32(q.as_ptr());
            let v1 = vld1q_f32(b1.as_ptr());
            let v2 = vld1q_f32(b2.as_ptr());
            let v3 = vld1q_f32(b3.as_ptr());
            let mut acc = vmulq_f32(v0, vdupq_n_f32(pw));
            acc = vfmaq_f32(acc, v1, vdupq_n_f32(px));
            acc = vfmaq_f32(acc, v2, vdupq_n_f32(py));
            acc = vfmaq_f32(acc, v3, vdupq_n_f32(pz));
            vst1q_f32(out.as_mut_ptr(), acc);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(transparent)]
pub struct Vec3(pub [f32; 3]);

impl Vec3 {
    pub const ZERO: Self = Self([0.0, 0.0, 0.0]);
    pub const UNIT_X: Self = Self([1.0, 0.0, 0.0]);
    pub const UNIT_Y: Self = Self([0.0, 1.0, 0.0]);
    pub const UNIT_Z: Self = Self([0.0, 0.0, 1.0]);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self([x, y, z])
    }

    #[inline]
    pub const fn x(self) -> f32 {
        self.0[0]
    }
    #[inline]
    pub const fn y(self) -> f32 {
        self.0[1]
    }
    #[inline]
    pub const fn z(self) -> f32 {
        self.0[2]
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.0[0].is_finite() && self.0[1].is_finite() && self.0[2].is_finite()
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1], self.0[2] + rhs.0[2]])
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1], self.0[2] - rhs.0[2]])
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }

    #[inline]
    pub fn dot_scalar(self, rhs: Self) -> f32 {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1] + self.0[2] * rhs.0[2]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            neon::vec3_dot(self.0, rhs.0)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.dot_scalar(rhs)
        }
    }

    #[inline]
    pub fn cross_scalar(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::vec3_cross(self.0, rhs.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.cross_scalar(rhs)
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalize_scalar(self) -> Self {
        let len_sq = self.dot_scalar(self);
        if !len_sq.is_finite() || len_sq <= 1.0e-24 {
            return Self::ZERO;
        }
        let inv = 1.0 / len_sq.sqrt();
        Self([self.0[0] * inv, self.0[1] * inv, self.0[2] * inv])
    }

    #[inline]
    pub fn normalize(self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::vec3_normalize(self.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.normalize_scalar()
        }
    }

    #[inline]
    pub fn skew(self) -> Mat3 {
        let [x, y, z] = self.0;
        Mat3([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(transparent)]
pub struct Vec4(pub [f32; 4]);

impl Vec4 {
    pub const ZERO: Self = Self([0.0, 0.0, 0.0, 0.0]);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self([x, y, z, w])
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }

    #[inline]
    pub fn dot_scalar(self, rhs: Self) -> f32 {
        self.0[0] * rhs.0[0]
            + self.0[1] * rhs.0[1]
            + self.0[2] * rhs.0[2]
            + self.0[3] * rhs.0[3]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            neon::vec4_dot(self.0, rhs.0)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.dot_scalar(rhs)
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalize_scalar(self) -> Self {
        let len_sq = self.dot_scalar(self);
        if !len_sq.is_finite() || len_sq <= 1.0e-24 {
            return Self::ZERO;
        }
        let inv = 1.0 / len_sq.sqrt();
        Self([
            self.0[0] * inv,
            self.0[1] * inv,
            self.0[2] * inv,
            self.0[3] * inv,
        ])
    }

    #[inline]
    pub fn normalize(self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::vec4_normalize(self.0, [0.0; 4]))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.normalize_scalar()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(transparent)]
pub struct Mat3(pub [[f32; 3]; 3]);

impl Mat3 {
    pub const ZERO: Self = Self([[0.0; 3]; 3]);
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    #[inline]
    pub const fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self([c0.0, c1.0, c2.0])
    }

    #[inline]
    pub const fn diag(d: f32) -> Self {
        Self([[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]])
    }

    #[inline]
    pub const fn get(&self, row: usize, col: usize) -> f32 {
        self.0[col][row]
    }

    #[inline]
    pub const fn col(&self, col: usize) -> Vec3 {
        Vec3(self.0[col])
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.0
            .iter()
            .all(|c| c[0].is_finite() && c[1].is_finite() && c[2].is_finite())
    }

    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = [[0.0f32; 3]; 3];
        for col in 0..3 {
            for row in 0..3 {
                out[col][row] = self.0[col][row] + rhs.0[col][row];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = [[0.0f32; 3]; 3];
        for col in 0..3 {
            for row in 0..3 {
                out[col][row] = self.0[col][row] - rhs.0[col][row];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn scale(&self, s: f32) -> Self {
        let mut out = [[0.0f32; 3]; 3];
        for col in 0..3 {
            for row in 0..3 {
                out[col][row] = self.0[col][row] * s;
            }
        }
        Self(out)
    }

    #[inline]
    pub fn transpose(&self) -> Self {
        Self([
            [self.0[0][0], self.0[1][0], self.0[2][0]],
            [self.0[0][1], self.0[1][1], self.0[2][1]],
            [self.0[0][2], self.0[1][2], self.0[2][2]],
        ])
    }

    #[inline]
    pub fn symmetrize(&self) -> Self {
        let t = self.transpose();
        self.add(&t).scale(0.5)
    }

    #[inline]
    pub fn mul_vec3_scalar(&self, v: Vec3) -> Vec3 {
        Vec3([
            self.0[0][0] * v.0[0] + self.0[1][0] * v.0[1] + self.0[2][0] * v.0[2],
            self.0[0][1] * v.0[0] + self.0[1][1] * v.0[1] + self.0[2][1] * v.0[2],
            self.0[0][2] * v.0[0] + self.0[1][2] * v.0[1] + self.0[2][2] * v.0[2],
        ])
    }

    #[inline]
    pub fn mul_vec3(&self, v: Vec3) -> Vec3 {
        #[cfg(target_arch = "aarch64")]
        {
            Vec3(neon::mat3_mul_vec3(self.0, v.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.mul_vec3_scalar(v)
        }
    }

    #[inline]
    pub fn mul_mat3_scalar(&self, rhs: &Self) -> Self {
        let mut out = [[0.0f32; 3]; 3];
        for col in 0..3 {
            out[col] = self.mul_vec3_scalar(Vec3(rhs.0[col])).0;
        }
        Self(out)
    }

    #[inline]
    pub fn mul_mat3(&self, rhs: &Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::mat3_mul_mat3(self.0, rhs.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.mul_mat3_scalar(rhs)
        }
    }

    #[inline]
    pub fn inverse(&self) -> Option<Self> {
        let c0 = self.col(0);
        let c1 = self.col(1);
        let c2 = self.col(2);
        let r0 = c1.cross(c2);
        let r1 = c2.cross(c0);
        let r2 = c0.cross(c1);
        let det = c0.dot(r0);
        if !det.is_finite() || det.abs() < 1.0e-18 {
            return None;
        }
        let inv_det = 1.0 / det;
        Some(Self([
            [r0.0[0] * inv_det, r1.0[0] * inv_det, r2.0[0] * inv_det],
            [r0.0[1] * inv_det, r1.0[1] * inv_det, r2.0[1] * inv_det],
            [r0.0[2] * inv_det, r1.0[2] * inv_det, r2.0[2] * inv_det],
        ]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Quat(pub [f32; 4]);

impl Default for Quat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self([0.0, 0.0, 0.0, 1.0]);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self([x, y, z, w])
    }
    #[inline]
    pub const fn x(self) -> f32 {
        self.0[0]
    }
    #[inline]
    pub const fn y(self) -> f32 {
        self.0[1]
    }
    #[inline]
    pub const fn z(self) -> f32 {
        self.0[2]
    }
    #[inline]
    pub const fn w(self) -> f32 {
        self.0[3]
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], self.0[3]])
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        Vec4(self.0).norm_sq()
    }

    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalize_scalar(self) -> Self {
        let len_sq = Vec4(self.0).dot_scalar(Vec4(self.0));
        if !len_sq.is_finite() || len_sq <= 1.0e-24 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / len_sq.sqrt();
        Self([
            self.0[0] * inv,
            self.0[1] * inv,
            self.0[2] * inv,
            self.0[3] * inv,
        ])
    }

    #[inline]
    pub fn normalize(self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::vec4_normalize(self.0, Self::IDENTITY.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.normalize_scalar()
        }
    }

    #[inline]
    pub fn canonicalize(self) -> Self {
        if self.0[3] < 0.0 {
            Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
        } else {
            self
        }
    }

    #[inline]
    pub fn mul_scalar(self, rhs: Self) -> Self {
        let [px, py, pz, pw] = self.0;
        let [qx, qy, qz, qw] = rhs.0;
        Self([
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
            pw * qw - px * qx - py * qy - pz * qz,
        ])
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon::quat_mul(self.0, rhs.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.mul_scalar(rhs)
        }
    }

    #[inline]
    pub fn from_rotvec(theta: Vec3) -> Self {
        let angle_sq = theta.norm_sq();
        if !angle_sq.is_finite() {
            return Self::IDENTITY;
        }
        if angle_sq < 1.0e-8 {
            let half = theta.scale(0.5);
            let w = 1.0 - angle_sq * 0.125;
            Self([half.0[0], half.0[1], half.0[2], w]).normalize()
        } else {
            let angle = angle_sq.sqrt();
            let half = 0.5 * angle;
            let s = half.sin() / angle;
            let c = half.cos();
            Self([theta.0[0] * s, theta.0[1] * s, theta.0[2] * s, c]).normalize()
        }
    }

    #[inline]
    pub fn to_mat3(self) -> Mat3 {
        let [x, y, z, w] = self.0;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let xw = x * w;
        let yw = y * w;
        let zw = z * w;

        Mat3([
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw), 2.0 * (xz - yw)],
            [2.0 * (xy - zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw)],
            [2.0 * (xz + yw), 2.0 * (yz - xw), 1.0 - 2.0 * (xx + yy)],
        ])
    }

    #[inline]
    pub fn from_mat3(r: Mat3) -> Self {
        let r00 = r.get(0, 0);
        let r11 = r.get(1, 1);
        let r22 = r.get(2, 2);
        let trace = r00 + r11 + r22;

        let q = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            let inv_s = 1.0 / s;
            Self([
                (r.get(2, 1) - r.get(1, 2)) * inv_s,
                (r.get(0, 2) - r.get(2, 0)) * inv_s,
                (r.get(1, 0) - r.get(0, 1)) * inv_s,
                0.25 * s,
            ])
        } else if r00 > r11 && r00 > r22 {
            let s = (1.0 + r00 - r11 - r22).max(1.0e-12).sqrt() * 2.0;
            let inv_s = 1.0 / s;
            Self([
                0.25 * s,
                (r.get(0, 1) + r.get(1, 0)) * inv_s,
                (r.get(0, 2) + r.get(2, 0)) * inv_s,
                (r.get(2, 1) - r.get(1, 2)) * inv_s,
            ])
        } else if r11 > r22 {
            let s = (1.0 + r11 - r00 - r22).max(1.0e-12).sqrt() * 2.0;
            let inv_s = 1.0 / s;
            Self([
                (r.get(0, 1) + r.get(1, 0)) * inv_s,
                0.25 * s,
                (r.get(1, 2) + r.get(2, 1)) * inv_s,
                (r.get(0, 2) - r.get(2, 0)) * inv_s,
            ])
        } else {
            let s = (1.0 + r22 - r00 - r11).max(1.0e-12).sqrt() * 2.0;
            let inv_s = 1.0 / s;
            Self([
                (r.get(0, 2) + r.get(2, 0)) * inv_s,
                (r.get(1, 2) + r.get(2, 1)) * inv_s,
                0.25 * s,
                (r.get(1, 0) - r.get(0, 1)) * inv_s,
            ])
        };
        q.normalize().canonicalize()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FusionMode {
    Fusion9Axis = 0,
    FusionNoMag = 1,
    FusionNoGyro = 2,
}

impl FusionMode {
    pub const COUNT: usize = 3;
    pub const ALL: [FusionMode; Self::COUNT] = [
        FusionMode::Fusion9Axis,
        FusionMode::FusionNoMag,
        FusionMode::FusionNoGyro,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn uses_gyro(self) -> bool {
        matches!(self, FusionMode::Fusion9Axis | FusionMode::FusionNoMag)
    }

    #[inline]
    pub const fn uses_mag(self) -> bool {
        matches!(self, FusionMode::Fusion9Axis | FusionMode::FusionNoGyro)
    }
}

const INIT_GYRO: u8 = 1 << 0;
const INIT_ACC: u8 = 1 << 1;
const INIT_MAG: u8 = 1 << 2;

#[derive(Debug, Clone)]
pub struct Fusion {
    mode: FusionMode,
    x0: Quat,
    x1: Vec3,
    p00: Mat3,
    p01: Mat3,
    p10: Mat3,
    p11: Mat3,
    init_state: u8,
    initialized: bool,
    init_acc: Vec3,
    init_mag: Vec3,
    gyro_rate: f32,
}

impl Default for Fusion {
    fn default() -> Self {
        let mut f = Self {
            mode: FusionMode::Fusion9Axis,
            x0: Quat::IDENTITY,
            x1: Vec3::ZERO,
            p00: Mat3::diag(INIT_ATTITUDE_VAR),
            p01: Mat3::ZERO,
            p10: Mat3::ZERO,
            p11: Mat3::diag(INIT_BIAS_VAR),
            init_state: 0,
            initialized: false,
            init_acc: Vec3::ZERO,
            init_mag: Vec3::ZERO,
            gyro_rate: 0.0,
        };
        f.init(FusionMode::Fusion9Axis);
        f
    }
}

impl Fusion {
    pub fn new(mode: FusionMode) -> Self {
        let mut f = Self::default();
        f.init(mode);
        f
    }

    pub fn init(&mut self, mode: FusionMode) {
        self.mode = mode;
        self.x0 = Quat::IDENTITY;
        self.x1 = Vec3::ZERO;
        self.p00 = Mat3::diag(INIT_ATTITUDE_VAR);
        self.p01 = Mat3::ZERO;
        self.p10 = Mat3::ZERO;
        self.p11 = if mode.uses_gyro() {
            Mat3::diag(INIT_BIAS_VAR)
        } else {
            Mat3::ZERO
        };
        self.init_state = 0;
        self.initialized = false;
        self.init_acc = Vec3::ZERO;
        self.init_mag = Vec3::ZERO;
        self.gyro_rate = 0.0;
    }

    #[inline]
    pub const fn mode(&self) -> FusionMode {
        self.mode
    }

    #[inline]
    pub const fn has_estimate(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub const fn get_attitude(&self) -> Quat {
        self.x0
    }

    #[inline]
    pub const fn get_bias(&self) -> Vec3 {
        self.x1
    }

    #[inline]
    pub fn get_rotation_matrix(&self) -> Mat3 {
        self.x0.to_mat3()
    }

    pub fn handle_gyro(&mut self, w: Vec3, dt: f32) {
        if !self.mode.uses_gyro() || !w.is_finite() || !dt.is_finite() {
            return;
        }
        if !(MIN_DT_SEC..=MAX_DT_SEC).contains(&dt) {
            return;
        }
        if !self.initialized {
            self.gyro_rate = dt;
            self.init_state |= INIT_GYRO;
            self.try_complete_init();
            return;
        }

        let omega = w.sub(self.x1);
        let dtheta = omega.scale(dt);
        let dq = Quat::from_rotvec(dtheta);
        self.x0 = self.x0.mul(dq).normalize().canonicalize();

        // Propagate 6x6 error-state covariance: F = [[I - [w]_x dt, -I dt], [0, I]]
        let phi00 = Mat3::IDENTITY.sub(&omega.skew().scale(dt));
        let phi01 = Mat3::diag(-dt);

        let q00 = Mat3::diag(GYRO_STDEV * GYRO_STDEV * dt);
        let q11 = Mat3::diag(GYRO_BIAS_STDEV * GYRO_BIAS_STDEV * dt);

        // P_next = F P F^T + Q
        let fp00 = phi00.mul_mat3(&self.p00).add(&phi01.mul_mat3(&self.p10));
        let fp01 = phi00.mul_mat3(&self.p01).add(&phi01.mul_mat3(&self.p11));

        let new_p00 = fp00
            .mul_mat3(&phi00.transpose())
            .add(&fp01.mul_mat3(&phi01.transpose()))
            .add(&q00)
            .symmetrize();
        let new_p01 = fp01;
        let new_p10 = new_p01.transpose();
        let new_p11 = self.p11.add(&q11).symmetrize();

        self.p00 = new_p00;
        self.p01 = new_p01;
        self.p10 = new_p10;
        self.p11 = new_p11;

        self.check_state();
    }

    pub fn handle_acc(&mut self, acc: Vec3) {
        if !acc.is_finite() {
            return;
        }
        let norm = acc.norm();
        if !(MIN_VALID_ACC_NORM..=MAX_VALID_ACC_NORM).contains(&norm) {
            return;
        }
        let z = acc.scale(1.0 / norm);
        if !self.initialized {
            self.init_acc = z;
            self.init_state |= INIT_ACC;
            self.try_complete_init();
            return;
        }

        if !self.mode.uses_gyro() {
            self.p00 = self.p00.add(&Mat3::diag(NO_GYRO_PROCESS_VAR));
        }
        // World +Z (up / reaction to gravity) expressed in body frame = R_bw^T * [0, 0, 1]
        let r_wb = self.x0.to_mat3().transpose();
        let expected = r_wb.col(2);
        self.update_vector(z, expected, ACC_STDEV * ACC_STDEV);
    }

    pub fn handle_mag(&mut self, mag: Vec3) {
        if !self.mode.uses_mag() || !mag.is_finite() {
            return;
        }
        let norm = mag.norm();
        if !(MIN_VALID_MAG_NORM..=MAX_VALID_MAG_NORM).contains(&norm) {
            return;
        }
        let m = mag.scale(1.0 / norm);
        if !self.initialized {
            self.init_mag = m;
            self.init_state |= INIT_MAG;
            self.try_complete_init();
            return;
        }

        if !self.mode.uses_gyro() {
            self.p00 = self.p00.add(&Mat3::diag(NO_GYRO_PROCESS_VAR));
        }
        // Horizontal East vector in body frame = (m x up_b).normalize()
        let r_wb = self.x0.to_mat3().transpose();
        let up_b = r_wb.col(2);
        let east_meas = m.cross(up_b).normalize();
        if east_meas.norm_sq() < 1.0e-6 {
            return;
        }
        let expected_east = r_wb.col(0);
        self.update_vector(east_meas, expected_east, MAG_STDEV * MAG_STDEV);
    }

    fn try_complete_init(&mut self) {
        let required = match self.mode {
            FusionMode::Fusion9Axis => INIT_GYRO | INIT_ACC | INIT_MAG,
            FusionMode::FusionNoMag => INIT_GYRO | INIT_ACC,
            FusionMode::FusionNoGyro => INIT_ACC | INIT_MAG,
        };
        if (self.init_state & required) != required {
            return;
        }

        let up_b = self.init_acc.normalize();
        if up_b.norm_sq() < 0.5 {
            return;
        }

        let (east_b, north_b) = if self.mode.uses_mag() {
            let e = self.init_mag.cross(up_b).normalize();
            if e.norm_sq() < 0.5 {
                return;
            }
            let n = up_b.cross(e).normalize();
            (e, n)
        } else {
            // Arbitrary heading in FusionNoMag: pick orthogonal horizontal axis
            let ref_axis = if up_b.x().abs() < 0.9 {
                Vec3::UNIT_X
            } else {
                Vec3::UNIT_Y
            };
            let n = up_b.cross(ref_axis).normalize();
            let e = n.cross(up_b).normalize();
            (e, n)
        };

        // R_wb has columns [east_b, north_b, up_b]; R_bw = R_wb^T
        let r_wb = Mat3::from_cols(east_b, north_b, up_b);
        self.x0 = Quat::from_mat3(r_wb.transpose());
        self.initialized = true;
        self.check_state();
    }

    fn update_vector(&mut self, z: Vec3, expected: Vec3, r_var: f32) {
        // Measurement model: z = R_bw^T * v_w -> H_theta = [expected]_x
        let h = expected.skew();
        let ht = h.transpose();

        // Innovation residual: e = z - expected
        let residual = z.sub(expected);

        // Innovation covariance: S = H P00 H^T + R
        let s = h.mul_mat3(&self.p00).mul_mat3(&ht).add(&Mat3::diag(r_var));
        let Some(s_inv) = s.inverse() else {
            return;
        };

        // Kalman gains: K0 = P00 H^T S^-1, K1 = P10 H^T S^-1
        let k0 = self.p00.mul_mat3(&ht).mul_mat3(&s_inv);
        let k1 = self.p10.mul_mat3(&ht).mul_mat3(&s_inv);

        let dx0 = k0.mul_vec3(residual);
        let dx1 = k1.mul_vec3(residual);

        // State update
        self.x0 = self.x0.mul(Quat::from_rotvec(dx0)).normalize().canonicalize();
        if self.mode.uses_gyro() {
            self.x1 = self.x1.add(dx1);
        }

        // Covariance update: (I - K0 H) P
        let i_kh = Mat3::IDENTITY.sub(&k0.mul_mat3(&h));
        let new_p00 = i_kh.mul_mat3(&self.p00).symmetrize();
        let new_p01 = i_kh.mul_mat3(&self.p01);
        let new_p10 = new_p01.transpose();
        let new_p11 = self.p11.sub(&k1.mul_mat3(&h).mul_mat3(&self.p01)).symmetrize();

        self.p00 = new_p00;
        self.p01 = new_p01;
        self.p10 = new_p10;
        self.p11 = new_p11;

        self.check_state();
    }

    /// Sanitizes NaN/Inf, unnormalized quaternions, runaway gyro bias, or
    /// diverging covariance matrices by resetting to a clean state.
    pub fn check_state(&mut self) -> bool {
        let mut healthy = self.x0.is_finite()
            && self.x1.is_finite()
            && self.p00.is_finite()
            && self.p01.is_finite()
            && self.p10.is_finite()
            && self.p11.is_finite();

        if healthy {
            if self.x1.norm() > MAX_VALID_BIAS_NORM {
                healthy = false;
            }
            for i in 0..3 {
                let d0 = self.p00.get(i, i);
                let d1 = self.p11.get(i, i);
                if d0 < -1.0e-3 || d0 > MAX_VALID_COV_DIAG || d1 < -1.0e-3 || d1 > MAX_VALID_COV_DIAG
                {
                    healthy = false;
                    break;
                }
            }
        }

        if !healthy {
            let mode = self.mode;
            self.init(mode);
            return false;
        }

        self.x0 = self.x0.normalize().canonicalize();
        true
    }
}

/// Multi-mode `SensorFusion` manager with per-mode client refcounting and
/// nominal sampling period arbitration.
pub struct SensorFusion {
    fusions: [Fusion; FusionMode::COUNT],
    clients: [FastMap<u64, TimestampNs>; FusionMode::COUNT],
    last_gyro_ts: Option<TimestampNs>,
}

impl Default for SensorFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl SensorFusion {
    pub fn new() -> Self {
        Self {
            fusions: [
                Fusion::new(FusionMode::Fusion9Axis),
                Fusion::new(FusionMode::FusionNoMag),
                Fusion::new(FusionMode::FusionNoGyro),
            ],
            clients: [fast_map(4), fast_map(4), fast_map(4)],
            last_gyro_ts: None,
        }
    }

    pub fn activate(&mut self, mode: FusionMode, client_id: u64, enabled: bool) {
        let idx = mode.index();
        if enabled {
            let was_empty = self.clients[idx].is_empty();
            self.clients[idx]
                .entry(client_id)
                .or_insert(DEFAULT_FUSION_PERIOD_NS);
            if was_empty {
                self.fusions[idx].init(mode);
            }
        } else {
            self.clients[idx].remove(&client_id);
            if self.clients[idx].is_empty() {
                self.fusions[idx].init(mode);
            }
        }
    }

    pub fn set_delay(&mut self, mode: FusionMode, client_id: u64, period_ns: TimestampNs) {
        let clamped = period_ns.clamp(MIN_FUSION_PERIOD_NS, MAX_FUSION_PERIOD_NS);
        self.clients[mode.index()].insert(client_id, clamped);
    }

    #[inline]
    pub fn is_enabled(&self, mode: FusionMode) -> bool {
        !self.clients[mode.index()].is_empty()
    }

    #[inline]
    pub fn client_count(&self, mode: FusionMode) -> usize {
        self.clients[mode.index()].len()
    }

    pub fn nominal_period_ns(&self) -> Option<TimestampNs> {
        self.clients
            .iter()
            .flat_map(|m| m.values().copied())
            .min()
    }

    #[inline]
    pub fn has_estimate(&self, mode: FusionMode) -> bool {
        self.fusions[mode.index()].has_estimate()
    }

    #[inline]
    pub fn get_attitude(&self, mode: FusionMode) -> Quat {
        self.fusions[mode.index()].get_attitude()
    }

    #[inline]
    pub fn get_bias(&self, mode: FusionMode) -> Vec3 {
        self.fusions[mode.index()].get_bias()
    }

    #[inline]
    pub fn get_rotation_matrix(&self, mode: FusionMode) -> Mat3 {
        self.fusions[mode.index()].get_rotation_matrix()
    }

    pub fn process_event(&mut self, event: &SensorEvent, acc_handle: SensorHandle, gyro_handle: SensorHandle, mag_handle: SensorHandle) {
        let v = Vec3::new(event.data[0], event.data[1], event.data[2]);
        if event.sensor == gyro_handle {
            if let Some(prev_ts) = self.last_gyro_ts {
                let dt = (event.timestamp - prev_ts) as f32 * 1.0e-9;
                for mode in FusionMode::ALL {
                    if self.is_enabled(mode) {
                        self.fusions[mode.index()].handle_gyro(v, dt);
                    }
                }
            }
            self.last_gyro_ts = Some(event.timestamp);
        } else if event.sensor == acc_handle {
            for mode in FusionMode::ALL {
                if self.is_enabled(mode) {
                    self.fusions[mode.index()].handle_acc(v);
                }
            }
        } else if event.sensor == mag_handle {
            for mode in FusionMode::ALL {
                if self.is_enabled(mode) {
                    self.fusions[mode.index()].handle_mag(v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_vec3_dot_cross_normalize_parity() {
        let a = Vec3::new(1.5, -2.25, 3.0);
        let b = Vec3::new(-0.5, 4.0, 1.25);
        assert!(approx(a.dot(b), a.dot_scalar(b), 1e-5));
        let c = a.cross(b);
        let cs = a.cross_scalar(b);
        for i in 0..3 {
            assert!(approx(c.0[i], cs.0[i], 1e-5));
        }
        let n = a.normalize();
        let ns = a.normalize_scalar();
        assert!(approx(n.norm(), 1.0, 1e-5));
        for i in 0..3 {
            assert!(approx(n.0[i], ns.0[i], 1e-5));
        }
    }

    #[test]
    fn test_mat3_mul_and_inverse_parity() {
        let m = Mat3([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]]);
        let v = Vec3::new(1.0, 2.0, 3.0);
        let mv = m.mul_vec3(v);
        let mvs = m.mul_vec3_scalar(v);
        for i in 0..3 {
            assert!(approx(mv.0[i], mvs.0[i], 1e-5));
        }
        let inv = m.inverse().expect("matrix is invertible");
        let prod = m.mul_mat3(&inv);
        let prod_s = m.mul_mat3_scalar(&inv);
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(approx(prod.get(r, c), expected, 1e-4));
                assert!(approx(prod.get(r, c), prod_s.get(r, c), 1e-5));
            }
        }
    }

    #[test]
    fn test_quat_mul_and_mat3_roundtrip() {
        let q1 = Quat::from_rotvec(Vec3::new(0.2, -0.3, 0.4));
        let q2 = Quat::from_rotvec(Vec3::new(-0.1, 0.5, -0.2));
        let p = q1.mul(q2);
        let ps = q1.mul_scalar(q2);
        for i in 0..4 {
            assert!(approx(p.0[i], ps.0[i], 1e-5));
        }
        let r = q1.to_mat3();
        let back = Quat::from_mat3(r);
        for i in 0..4 {
            assert!(approx(back.0[i], q1.canonicalize().0[i], 1e-4));
        }
    }

    #[test]
    fn test_ekf_9axis_init_and_static_convergence() {
        let mut f = Fusion::new(FusionMode::Fusion9Axis);
        assert!(!f.has_estimate());
        f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        f.handle_mag(Vec3::new(0.0, 40.0, -20.0));
        f.handle_gyro(Vec3::ZERO, 0.01);
        assert!(f.has_estimate());

        for _ in 0..50 {
            f.handle_gyro(Vec3::ZERO, 0.01);
            f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
            f.handle_mag(Vec3::new(0.0, 40.0, -20.0));
        }
        let q = f.get_attitude();
        assert!(approx(q.norm(), 1.0, 1e-4));
        assert!(approx(q.w(), 1.0, 1e-2));
    }

    #[test]
    fn test_ekf_nomag_init_without_mag() {
        let mut f = Fusion::new(FusionMode::FusionNoMag);
        f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        f.handle_gyro(Vec3::ZERO, 0.01);
        assert!(f.has_estimate());
        let r = f.get_rotation_matrix();
        let up = r.transpose().col(2);
        assert!(approx(up.z(), 1.0, 1e-2));
    }

    #[test]
    fn test_ekf_nogyro_init_without_gyro() {
        let mut f = Fusion::new(FusionMode::FusionNoGyro);
        f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        f.handle_mag(Vec3::new(0.0, 35.0, -10.0));
        assert!(f.has_estimate());
        assert!(approx(f.get_attitude().w(), 1.0, 1e-2));
    }

    #[test]
    fn test_ekf_tracks_yaw_rotation() {
        let mut f = Fusion::new(FusionMode::FusionNoMag);
        f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        f.handle_gyro(Vec3::ZERO, 0.01);
        let q0 = f.get_attitude();

        // Rotate +90 deg around Z at 1 rad/s over pi/2 seconds
        let dt = 0.01;
        let steps = 157;
        for _ in 0..steps {
            f.handle_gyro(Vec3::new(0.0, 0.0, 1.0), dt);
            f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        }
        let q1 = f.get_attitude();
        let rel = q0.conjugate().mul(q1).canonicalize();
        assert!(approx(rel.z().abs(), core::f32::consts::FRAC_1_SQRT_2, 0.05));
    }

    #[test]
    fn test_check_state_sanitizes_nan() {
        let mut f = Fusion::new(FusionMode::Fusion9Axis);
        f.handle_acc(Vec3::new(0.0, 0.0, NOMINAL_GRAVITY));
        f.handle_mag(Vec3::new(0.0, 40.0, 0.0));
        f.handle_gyro(Vec3::ZERO, 0.01);
        assert!(f.has_estimate());

        f.x0 = Quat::new(f32::NAN, 0.0, 0.0, 1.0);
        assert!(!f.check_state());
        assert!(!f.has_estimate());
        assert_eq!(f.get_attitude(), Quat::IDENTITY);
    }

    #[test]
    fn test_sensor_fusion_manager_refcount_and_rate_arbitration() {
        let mut mgr = SensorFusion::new();
        assert!(!mgr.is_enabled(FusionMode::Fusion9Axis));
        assert_eq!(mgr.nominal_period_ns(), None);

        mgr.activate(FusionMode::Fusion9Axis, 1, true);
        mgr.set_delay(FusionMode::Fusion9Axis, 1, 50_000_000);
        mgr.activate(FusionMode::Fusion9Axis, 2, true);
        mgr.set_delay(FusionMode::Fusion9Axis, 2, 10_000_000);

        assert_eq!(mgr.client_count(FusionMode::Fusion9Axis), 2);
        assert_eq!(mgr.nominal_period_ns(), Some(10_000_000));

        mgr.activate(FusionMode::Fusion9Axis, 2, false);
        assert_eq!(mgr.nominal_period_ns(), Some(50_000_000));

        mgr.activate(FusionMode::Fusion9Axis, 1, false);
        assert!(!mgr.is_enabled(FusionMode::Fusion9Axis));
        assert_eq!(mgr.nominal_period_ns(), None);
    }

    #[test]
    fn test_sensor_fusion_event_pipeline() {
        let mut mgr = SensorFusion::new();
        mgr.activate(FusionMode::Fusion9Axis, 1, true);

        let mut acc = SensorEvent { sensor: 1, timestamp: 10_000_000, ..Default::default() };
        acc.data[2] = NOMINAL_GRAVITY;
        let mut mag = SensorEvent { sensor: 2, timestamp: 10_000_000, ..Default::default() };
        mag.data[1] = 40.0;
        let g1 = SensorEvent { sensor: 3, timestamp: 10_000_000, ..Default::default() };
        let g2 = SensorEvent { sensor: 3, timestamp: 20_000_000, ..Default::default() };

        mgr.process_event(&acc, 1, 3, 2);
        mgr.process_event(&mag, 1, 3, 2);
        mgr.process_event(&g1, 1, 3, 2);
        mgr.process_event(&g2, 1, 3, 2);

        assert!(mgr.has_estimate(FusionMode::Fusion9Axis));
        assert!(approx(mgr.get_attitude(FusionMode::Fusion9Axis).norm(), 1.0, 1e-4));
    }
}
