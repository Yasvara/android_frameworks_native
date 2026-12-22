//! Zero-allocation virtual sensor synthesis for Android `sensorservice`.
//!
//! Implements all 9 AOSP virtual sensors with hand-written AArch64 NEON
//! vector/batch kernels and parity-tested scalar fallbacks.

use std::f32::consts::PI;

use crate::types::{
    sensor_type, ReportingMode, SensorEvent, SensorHandle, SensorInfo, TimestampNs,
};

pub const STANDARD_GRAVITY: f32 = 9.80665;
const RAD_TO_DEG: f32 = 180.0 / PI;
const MIN_QUAT_NORM_SQ: f32 = 1.0e-12;
pub const SENSOR_STATUS_ACCURACY_HIGH: i8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VirtualSensorKind {
    Gravity = 0,
    LinearAcceleration = 1,
    RotationVector = 2,
    GameRotationVector = 3,
    GeoMagRotationVector = 4,
    Orientation = 5,
    CorrectedGyro = 6,
    LimitedAxesAccel = 7,
    LimitedAxesGyro = 8,
}

impl VirtualSensorKind {
    pub const COUNT: usize = 9;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Gravity,
        Self::LinearAcceleration,
        Self::RotationVector,
        Self::GameRotationVector,
        Self::GeoMagRotationVector,
        Self::Orientation,
        Self::CorrectedGyro,
        Self::LimitedAxesAccel,
        Self::LimitedAxesGyro,
    ];

    #[inline]
    pub const fn sensor_type(self) -> i32 {
        match self {
            Self::Gravity => sensor_type::GRAVITY,
            Self::LinearAcceleration => sensor_type::LINEAR_ACCELERATION,
            Self::RotationVector => sensor_type::ROTATION_VECTOR,
            Self::GameRotationVector => sensor_type::GAME_ROTATION_VECTOR,
            Self::GeoMagRotationVector => sensor_type::GEOMAGNETIC_ROTATION_VECTOR,
            Self::Orientation => sensor_type::ORIENTATION,
            Self::CorrectedGyro => sensor_type::GYROSCOPE,
            Self::LimitedAxesAccel => sensor_type::ACCELEROMETER_LIMITED_AXES,
            Self::LimitedAxesGyro => sensor_type::GYROSCOPE_LIMITED_AXES,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gravity => "Gravity Sensor",
            Self::LinearAcceleration => "Linear Acceleration Sensor",
            Self::RotationVector => "Rotation Vector Sensor",
            Self::GameRotationVector => "Game Rotation Vector Sensor",
            Self::GeoMagRotationVector => "GeoMag Rotation Vector Sensor",
            Self::Orientation => "Orientation Sensor",
            Self::CorrectedGyro => "Corrected Gyroscope Sensor",
            Self::LimitedAxesAccel => "Accelerometer Limited Axes Sensor",
            Self::LimitedAxesGyro => "Gyroscope Limited Axes Sensor",
        }
    }

    #[inline]
    pub const fn specs(self) -> (f32, f32, f32) {
        match self {
            Self::Gravity => (STANDARD_GRAVITY * 2.0, 1.0e-3, 0.5),
            Self::LinearAcceleration => (STANDARD_GRAVITY * 4.0, 1.0e-3, 0.5),
            Self::RotationVector | Self::GameRotationVector | Self::GeoMagRotationVector => {
                (1.0, 1.0e-5, 0.5)
            }
            Self::Orientation => (360.0, 1.0 / 256.0, 0.5),
            Self::CorrectedGyro | Self::LimitedAxesGyro => (34.906586, 1.0e-4, 0.5),
            Self::LimitedAxesAccel => (STANDARD_GRAVITY * 8.0, 1.0e-3, 0.25),
        }
    }

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

#[inline]
pub fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
pub fn is_finite_quat(q: [f32; 4]) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[2].is_finite() && q[3].is_finite()
}

#[inline]
pub fn normalize_quaternion_canonical(q: [f32; 4]) -> Option<[f32; 4]> {
    if !is_finite_quat(q) {
        return None;
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq < MIN_QUAT_NORM_SQ {
        return None;
    }
    let inv_norm = norm_sq.sqrt().recip();
    let sign = if q[3] < 0.0 { -1.0 } else { 1.0 };
    let scale = inv_norm * sign;
    let out = [q[0] * scale, q[1] * scale, q[2] * scale, q[3] * scale];
    if is_finite_quat(out) {
        Some(out)
    } else {
        None
    }
}

#[inline]
pub fn gravity_from_quaternion_scalar(q: [f32; 4], g: f32) -> [f32; 3] {
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !is_finite_quat(q) || !g.is_finite() || norm_sq < MIN_QUAT_NORM_SQ {
        return [0.0, 0.0, 0.0];
    }
    let inv_norm = norm_sq.sqrt().recip();
    let x = q[0] * inv_norm;
    let y = q[1] * inv_norm;
    let z = q[2] * inv_norm;
    let w = q[3] * inv_norm;

    let gx = g * (2.0 * (x * z - w * y));
    let gy = g * (2.0 * (y * z + w * x));
    let gz = g * (1.0 - 2.0 * (x * x + y * y));
    [gx, gy, gz]
}

#[inline]
pub fn gravity_from_quaternion_batch4_scalar(qs: &[[f32; 4]; 4], g: f32) -> [[f32; 3]; 4] {
    [
        gravity_from_quaternion_scalar(qs[0], g),
        gravity_from_quaternion_scalar(qs[1], g),
        gravity_from_quaternion_scalar(qs[2], g),
        gravity_from_quaternion_scalar(qs[3], g),
    ]
}

#[inline]
pub fn linear_accel_sub_scalar(accel: [f32; 3], gravity: [f32; 3]) -> [f32; 3] {
    [
        accel[0] - gravity[0],
        accel[1] - gravity[1],
        accel[2] - gravity[2],
    ]
}

#[inline]
pub fn corrected_gyro_sub_scalar(uncal: [f32; 3], bias: [f32; 3]) -> [f32; 3] {
    [uncal[0] - bias[0], uncal[1] - bias[1], uncal[2] - bias[2]]
}

#[inline]
pub fn quaternion_to_orientation_deg_scalar(q: [f32; 4]) -> [f32; 3] {
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !is_finite_quat(q) || norm_sq < MIN_QUAT_NORM_SQ {
        return [0.0, 0.0, 0.0];
    }
    let inv_norm = norm_sq.sqrt().recip();
    let x = q[0] * inv_norm;
    let y = q[1] * inv_norm;
    let z = q[2] * inv_norm;
    let w = q[3] * inv_norm;

    let r01 = 2.0 * (x * y - w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);

    let mut azimuth = r01.atan2(r11) * RAD_TO_DEG;
    if azimuth < 0.0 {
        azimuth += 360.0;
    }
    if azimuth >= 360.0 {
        azimuth = 0.0;
    }
    let pitch = (-r21).atan2(r22) * RAD_TO_DEG;
    let roll = (-r20).clamp(-1.0, 1.0).asin() * RAD_TO_DEG;

    [azimuth, pitch, roll]
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{is_finite_quat, MIN_QUAT_NORM_SQ, RAD_TO_DEG};

    #[inline]
    pub fn gravity_from_quaternion(q: [f32; 4], g: f32) -> [f32; 3] {
        if !is_finite_quat(q) || !g.is_finite() {
            return [0.0, 0.0, 0.0];
        }
        unsafe {
            let qv = vld1q_f32(q.as_ptr());
            let norm_sq = vaddvq_f32(vmulq_f32(qv, qv));
            if !norm_sq.is_finite() || norm_sq < MIN_QUAT_NORM_SQ {
                return [0.0, 0.0, 0.0];
            }
            let inv_norm = vdivq_f32(vdupq_n_f32(1.0), vsqrtq_f32(vdupq_n_f32(norm_sq)));
            let qn = vmulq_f32(qv, inv_norm);

            let x = vgetq_lane_f32::<0>(qn);
            let y = vgetq_lane_f32::<1>(qn);
            let z = vgetq_lane_f32::<2>(qn);
            let w = vgetq_lane_f32::<3>(qn);

            let ab = vmulq_f32(
                vld1q_f32([x, y, x, 0.0].as_ptr()),
                vld1q_f32([z, z, x, 0.0].as_ptr()),
            );
            let cd = vmulq_f32(
                vld1q_f32([w, w, y, 0.0].as_ptr()),
                vld1q_f32([y, x, y, 0.0].as_ptr()),
            );

            let r20 = 2.0 * (vgetq_lane_f32::<0>(ab) - vgetq_lane_f32::<0>(cd));
            let r21 = 2.0 * (vgetq_lane_f32::<1>(ab) + vgetq_lane_f32::<1>(cd));
            let r22 = 1.0 - 2.0 * (vgetq_lane_f32::<2>(ab) + vgetq_lane_f32::<2>(cd));

            let scaled = vmulq_f32(vld1q_f32([r20, r21, r22, 0.0].as_ptr()), vdupq_n_f32(g));
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), scaled);
            [out[0], out[1], out[2]]
        }
    }

    #[inline]
    pub fn gravity_from_quaternion_batch4(qs: &[[f32; 4]; 4], g: f32) -> [[f32; 3]; 4] {
        if !g.is_finite() {
            return [[0.0; 3]; 4];
        }
        unsafe {
            let mut x = vld1q_f32([qs[0][0], qs[1][0], qs[2][0], qs[3][0]].as_ptr());
            let mut y = vld1q_f32([qs[0][1], qs[1][1], qs[2][1], qs[3][1]].as_ptr());
            let mut z = vld1q_f32([qs[0][2], qs[1][2], qs[2][2], qs[3][2]].as_ptr());
            let mut w = vld1q_f32([qs[0][3], qs[1][3], qs[2][3], qs[3][3]].as_ptr());

            let norm_sq = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(x, x), y, y), z, z),
                w,
                w,
            );
            let inv_norm = vdivq_f32(vdupq_n_f32(1.0), vsqrtq_f32(norm_sq));
            x = vmulq_f32(x, inv_norm);
            y = vmulq_f32(y, inv_norm);
            z = vmulq_f32(z, inv_norm);
            w = vmulq_f32(w, inv_norm);

            let two = vdupq_n_f32(2.0);
            let one = vdupq_n_f32(1.0);
            let gv = vdupq_n_f32(g);
            let two_g = vmulq_f32(two, gv);

            let gx = vmulq_f32(two_g, vfmsq_f32(vmulq_f32(x, z), w, y));
            let gy = vmulq_f32(two_g, vfmaq_f32(vmulq_f32(y, z), w, x));
            let xx_yy = vfmaq_f32(vmulq_f32(x, x), y, y);
            let gz = vmulq_f32(gv, vfmsq_f32(one, two, xx_yy));

            let mut gx_out = [0.0f32; 4];
            let mut gy_out = [0.0f32; 4];
            let mut gz_out = [0.0f32; 4];
            vst1q_f32(gx_out.as_mut_ptr(), gx);
            vst1q_f32(gy_out.as_mut_ptr(), gy);
            vst1q_f32(gz_out.as_mut_ptr(), gz);

            let mut res = [[0.0f32; 3]; 4];
            for i in 0..4 {
                if is_finite_quat(qs[i])
                    && gx_out[i].is_finite()
                    && gy_out[i].is_finite()
                    && gz_out[i].is_finite()
                {
                    let n2 = qs[i][0] * qs[i][0]
                        + qs[i][1] * qs[i][1]
                        + qs[i][2] * qs[i][2]
                        + qs[i][3] * qs[i][3];
                    if n2 >= MIN_QUAT_NORM_SQ {
                        res[i] = [gx_out[i], gy_out[i], gz_out[i]];
                    }
                }
            }
            res
        }
    }

    #[inline]
    pub fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        unsafe {
            let va = vld1q_f32([a[0], a[1], a[2], 0.0].as_ptr());
            let vb = vld1q_f32([b[0], b[1], b[2], 0.0].as_ptr());
            let diff = vsubq_f32(va, vb);
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), diff);
            [out[0], out[1], out[2]]
        }
    }

    #[inline]
    pub fn quaternion_to_orientation_deg(q: [f32; 4]) -> [f32; 3] {
        if !is_finite_quat(q) {
            return [0.0, 0.0, 0.0];
        }
        unsafe {
            let qv = vld1q_f32(q.as_ptr());
            let norm_sq = vaddvq_f32(vmulq_f32(qv, qv));
            if !norm_sq.is_finite() || norm_sq < MIN_QUAT_NORM_SQ {
                return [0.0, 0.0, 0.0];
            }
            let inv_norm = vdivq_f32(vdupq_n_f32(1.0), vsqrtq_f32(vdupq_n_f32(norm_sq)));
            let qn = vmulq_f32(qv, inv_norm);

            let x = vgetq_lane_f32::<0>(qn);
            let y = vgetq_lane_f32::<1>(qn);
            let z = vgetq_lane_f32::<2>(qn);
            let w = vgetq_lane_f32::<3>(qn);

            let p1 = vmulq_f32(
                vld1q_f32([x, x, y, x].as_ptr()),
                vld1q_f32([y, z, z, x].as_ptr()),
            );
            let p2 = vmulq_f32(
                vld1q_f32([w, w, w, y].as_ptr()),
                vld1q_f32([z, y, x, y].as_ptr()),
            );

            let zz = z * z;
            let r01 = 2.0 * (vgetq_lane_f32::<0>(p1) - vgetq_lane_f32::<0>(p2));
            let r20 = 2.0 * (vgetq_lane_f32::<1>(p1) - vgetq_lane_f32::<1>(p2));
            let r21 = 2.0 * (vgetq_lane_f32::<2>(p1) + vgetq_lane_f32::<2>(p2));
            let xx = vgetq_lane_f32::<3>(p1);
            let yy = vgetq_lane_f32::<3>(p2);
            let r11 = 1.0 - 2.0 * (xx + zz);
            let r22 = 1.0 - 2.0 * (xx + yy);

            let rad = vld1q_f32(
                [
                    r01.atan2(r11),
                    (-r21).atan2(r22),
                    (-r20).clamp(-1.0, 1.0).asin(),
                    0.0,
                ]
                .as_ptr(),
            );
            let deg = vmulq_f32(rad, vdupq_n_f32(RAD_TO_DEG));
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), deg);

            let mut azimuth = out[0];
            if azimuth < 0.0 {
                azimuth += 360.0;
            }
            if azimuth >= 360.0 {
                azimuth = 0.0;
            }
            [azimuth, out[1], out[2]]
        }
    }
}

#[inline]
pub fn gravity_from_quaternion(q: [f32; 4], g: f32) -> [f32; 3] {
    #[cfg(target_arch = "aarch64")]
    {
        neon::gravity_from_quaternion(q, g)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        gravity_from_quaternion_scalar(q, g)
    }
}

#[inline]
pub fn gravity_from_quaternion_batch4(qs: &[[f32; 4]; 4], g: f32) -> [[f32; 3]; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        neon::gravity_from_quaternion_batch4(qs, g)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        gravity_from_quaternion_batch4_scalar(qs, g)
    }
}

#[inline]
pub fn linear_accel_sub(accel: [f32; 3], gravity: [f32; 3]) -> [f32; 3] {
    #[cfg(target_arch = "aarch64")]
    {
        neon::vec3_sub(accel, gravity)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        linear_accel_sub_scalar(accel, gravity)
    }
}

#[inline]
pub fn corrected_gyro_sub(uncal: [f32; 3], bias: [f32; 3]) -> [f32; 3] {
    #[cfg(target_arch = "aarch64")]
    {
        neon::vec3_sub(uncal, bias)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        corrected_gyro_sub_scalar(uncal, bias)
    }
}

#[inline]
pub fn quaternion_to_orientation_deg(q: [f32; 4]) -> [f32; 3] {
    #[cfg(target_arch = "aarch64")]
    {
        neon::quaternion_to_orientation_deg(q)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        quaternion_to_orientation_deg_scalar(q)
    }
}

#[derive(Debug, Clone)]
pub struct VirtualSensorProcessor {
    handles: [SensorHandle; VirtualSensorKind::COUNT],
    gravity_earth: f32,
    last_gravity: Option<[f32; 3]>,
    limited_accel_axes: [bool; 3],
    limited_gyro_axes: [bool; 3],
}

impl Default for VirtualSensorProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualSensorProcessor {
    pub const DEFAULT_HANDLE_BASE: SensorHandle = 0x4000_0000;

    pub const fn new() -> Self {
        Self {
            handles: [
                Self::DEFAULT_HANDLE_BASE,
                Self::DEFAULT_HANDLE_BASE + 1,
                Self::DEFAULT_HANDLE_BASE + 2,
                Self::DEFAULT_HANDLE_BASE + 3,
                Self::DEFAULT_HANDLE_BASE + 4,
                Self::DEFAULT_HANDLE_BASE + 5,
                Self::DEFAULT_HANDLE_BASE + 6,
                Self::DEFAULT_HANDLE_BASE + 7,
                Self::DEFAULT_HANDLE_BASE + 8,
            ],
            gravity_earth: STANDARD_GRAVITY,
            last_gravity: None,
            limited_accel_axes: [true, true, true],
            limited_gyro_axes: [true, true, true],
        }
    }

    #[inline]
    pub fn set_handle(&mut self, kind: VirtualSensorKind, handle: SensorHandle) {
        self.handles[kind.index()] = handle;
    }

    #[inline]
    pub const fn handle_for(&self, kind: VirtualSensorKind) -> SensorHandle {
        self.handles[kind.index()]
    }

    #[inline]
    pub fn set_limited_accel_axes(&mut self, axes: [bool; 3]) {
        self.limited_accel_axes = axes;
    }

    #[inline]
    pub fn set_limited_gyro_axes(&mut self, axes: [bool; 3]) {
        self.limited_gyro_axes = axes;
    }

    #[inline]
    pub const fn last_gravity(&self) -> Option<[f32; 3]> {
        self.last_gravity
    }

    pub fn sensor_info(&self, kind: VirtualSensorKind) -> SensorInfo {
        let (max_range, resolution, power_ma) = kind.specs();
        SensorInfo {
            handle: self.handle_for(kind),
            sensor_type: kind.sensor_type(),
            name: kind.name().to_string(),
            vendor: "AOSP".to_string(),
            version: 1,
            max_range,
            resolution,
            power_ma,
            min_delay_us: 5_000,
            max_delay_us: 200_000,
            reporting_mode: ReportingMode::Continuous,
            is_virtual: true,
            ..Default::default()
        }
    }

    #[inline]
    fn make_event(
        &self,
        kind: VirtualSensorKind,
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> SensorEvent {
        SensorEvent {
            sensor: self.handle_for(kind),
            sensor_type: kind.sensor_type(),
            timestamp,
            status: accuracy,
            flags: 0,
            ..Default::default()
        }
    }

    pub fn process_gravity(
        &mut self,
        quat: [f32; 4],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        let q = normalize_quaternion_canonical(quat)?;
        let g = gravity_from_quaternion(q, self.gravity_earth);
        if !is_finite_vec3(g) {
            return None;
        }
        self.last_gravity = Some(g);

        let mut ev = self.make_event(VirtualSensorKind::Gravity, timestamp, accuracy);
        ev.data[0] = g[0];
        ev.data[1] = g[1];
        ev.data[2] = g[2];
        Some(ev)
    }

    pub fn process_linear_acceleration(
        &self,
        accel: [f32; 3],
        gravity: [f32; 3],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        if !is_finite_vec3(accel) || !is_finite_vec3(gravity) {
            return None;
        }
        let lin = linear_accel_sub(accel, gravity);
        if !is_finite_vec3(lin) {
            return None;
        }

        let mut ev = self.make_event(VirtualSensorKind::LinearAcceleration, timestamp, accuracy);
        ev.data[0] = lin[0];
        ev.data[1] = lin[1];
        ev.data[2] = lin[2];
        Some(ev)
    }

    pub fn process_linear_acceleration_from_quat(
        &mut self,
        accel: [f32; 3],
        quat: [f32; 4],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        if !is_finite_vec3(accel) {
            return None;
        }
        let q = normalize_quaternion_canonical(quat)?;
        let g = gravity_from_quaternion(q, self.gravity_earth);
        if !is_finite_vec3(g) {
            return None;
        }
        self.last_gravity = Some(g);
        self.process_linear_acceleration(accel, g, timestamp, accuracy)
    }

    pub fn process_rotation_vector(
        &self,
        kind: VirtualSensorKind,
        quat: [f32; 4],
        heading_accuracy_rad: f32,
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        match kind {
            VirtualSensorKind::RotationVector
            | VirtualSensorKind::GameRotationVector
            | VirtualSensorKind::GeoMagRotationVector => {}
            _ => return None,
        }
        if !heading_accuracy_rad.is_finite() {
            return None;
        }
        let q = normalize_quaternion_canonical(quat)?;

        let mut ev = self.make_event(kind, timestamp, accuracy);
        ev.data[0] = q[0];
        ev.data[1] = q[1];
        ev.data[2] = q[2];
        ev.data[3] = q[3];
        ev.data[4] = match kind {
            VirtualSensorKind::GameRotationVector => 0.0,
            _ => heading_accuracy_rad.clamp(0.0, PI),
        };
        Some(ev)
    }

    pub fn process_orientation(
        &self,
        quat: [f32; 4],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        let q = normalize_quaternion_canonical(quat)?;
        let angles = quaternion_to_orientation_deg(q);
        if !is_finite_vec3(angles) {
            return None;
        }

        let mut ev = self.make_event(VirtualSensorKind::Orientation, timestamp, accuracy);
        ev.data[0] = angles[0];
        ev.data[1] = angles[1];
        ev.data[2] = angles[2];
        Some(ev)
    }

    pub fn process_corrected_gyro(
        &self,
        uncal_gyro: [f32; 3],
        bias: [f32; 3],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        if !is_finite_vec3(uncal_gyro) || !is_finite_vec3(bias) {
            return None;
        }
        let corr = corrected_gyro_sub(uncal_gyro, bias);
        if !is_finite_vec3(corr) {
            return None;
        }
        let mut ev = self.make_event(VirtualSensorKind::CorrectedGyro, timestamp, accuracy);
        ev.data[0] = corr[0];
        ev.data[1] = corr[1];
        ev.data[2] = corr[2];
        Some(ev)
    }

    pub fn process_limited_axes_accel(
        &self,
        accel: [f32; 3],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        if !is_finite_vec3(accel) {
            return None;
        }
        let mut ev = self.make_event(VirtualSensorKind::LimitedAxesAccel, timestamp, accuracy);
        for i in 0..3 {
            let supported = self.limited_accel_axes[i];
            ev.data[i] = if supported { accel[i] } else { 0.0 };
            ev.data[i + 3] = if supported { 1.0 } else { 0.0 };
        }
        Some(ev)
    }

    pub fn process_limited_axes_gyro(
        &self,
        gyro: [f32; 3],
        timestamp: TimestampNs,
        accuracy: i8,
    ) -> Option<SensorEvent> {
        if !is_finite_vec3(gyro) {
            return None;
        }
        let mut ev = self.make_event(VirtualSensorKind::LimitedAxesGyro, timestamp, accuracy);
        for i in 0..3 {
            let supported = self.limited_gyro_axes[i];
            ev.data[i] = if supported { gyro[i] } else { 0.0 };
            ev.data[i + 3] = if supported { 1.0 } else { 0.0 };
        }
        Some(ev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_gravity_identity_quaternion() {
        let mut proc = VirtualSensorProcessor::new();
        let ev = proc
            .process_gravity([0.0, 0.0, 0.0, 1.0], 1000, SENSOR_STATUS_ACCURACY_HIGH)
            .unwrap();
        assert_eq!(ev.sensor_type, sensor_type::GRAVITY);
        assert!(approx_eq(ev.data[0], 0.0, 1e-5));
        assert!(approx_eq(ev.data[1], 0.0, 1e-5));
        assert!(approx_eq(ev.data[2], STANDARD_GRAVITY, 1e-4));
        assert!(proc.last_gravity().is_some());
    }

    #[test]
    fn test_gravity_90deg_pitch_and_batch4_parity() {
        let s = (PI / 4.0).sin();
        let c = (PI / 4.0).cos();
        let qs = [
            [0.0, 0.0, 0.0, 1.0],
            [s, 0.0, 0.0, c],
            [0.0, s, 0.0, c],
            [0.0, 0.0, s, c],
        ];
        let simd = gravity_from_quaternion_batch4(&qs, STANDARD_GRAVITY);
        let scalar = gravity_from_quaternion_batch4_scalar(&qs, STANDARD_GRAVITY);
        for i in 0..4 {
            for j in 0..3 {
                assert!(approx_eq(simd[i][j], scalar[i][j], 1e-4));
            }
        }
        // 90 deg about X puts gravity along +Y
        assert!(approx_eq(simd[1][1], STANDARD_GRAVITY, 1e-3));
        assert!(approx_eq(simd[1][2], 0.0, 1e-3));
    }

    #[test]
    fn test_linear_acceleration_from_quat() {
        let mut proc = VirtualSensorProcessor::new();
        let ev = proc
            .process_linear_acceleration_from_quat(
                [1.5, -0.5, STANDARD_GRAVITY + 2.0],
                [0.0, 0.0, 0.0, 1.0],
                2000,
                SENSOR_STATUS_ACCURACY_HIGH,
            )
            .unwrap();
        assert_eq!(ev.sensor_type, sensor_type::LINEAR_ACCELERATION);
        assert!(approx_eq(ev.data[0], 1.5, 1e-5));
        assert!(approx_eq(ev.data[1], -0.5, 1e-5));
        assert!(approx_eq(ev.data[2], 2.0, 1e-4));
    }

    #[test]
    fn test_rotation_vector_canonicalization_and_game_rv_accuracy() {
        let proc = VirtualSensorProcessor::new();
        let ev = proc
            .process_rotation_vector(
                VirtualSensorKind::RotationVector,
                [0.0, 0.0, 0.0, -2.0],
                0.25,
                3000,
                SENSOR_STATUS_ACCURACY_HIGH,
            )
            .unwrap();
        assert_eq!(ev.sensor_type, sensor_type::ROTATION_VECTOR);
        assert!(approx_eq(ev.data[3], 1.0, 1e-5));
        assert!(approx_eq(ev.data[4], 0.25, 1e-5));

        let game = proc
            .process_rotation_vector(
                VirtualSensorKind::GameRotationVector,
                [0.0, 0.0, 0.0, 1.0],
                0.9,
                3001,
                SENSOR_STATUS_ACCURACY_HIGH,
            )
            .unwrap();
        assert_eq!(game.data[4], 0.0);
    }

    #[test]
    fn test_orientation_euler_angles() {
        let proc = VirtualSensorProcessor::new();
        let ev = proc
            .process_orientation([0.0, 0.0, 0.0, 1.0], 4000, SENSOR_STATUS_ACCURACY_HIGH)
            .unwrap();
        assert_eq!(ev.sensor_type, sensor_type::ORIENTATION);
        assert!(approx_eq(ev.data[0], 0.0, 1e-3));
        assert!(approx_eq(ev.data[1], 0.0, 1e-3));
        assert!(approx_eq(ev.data[2], 0.0, 1e-3));
    }

    #[test]
    fn test_corrected_gyro() {
        let proc = VirtualSensorProcessor::new();
        let ev = proc
            .process_corrected_gyro([0.5, -0.2, 1.0], [0.05, -0.02, 0.1], 5000, 3)
            .unwrap();
        assert_eq!(ev.sensor_type, sensor_type::GYROSCOPE);
        assert!(approx_eq(ev.data[0], 0.45, 1e-5));
        assert!(approx_eq(ev.data[1], -0.18, 1e-5));
        assert!(approx_eq(ev.data[2], 0.9, 1e-5));
    }

    #[test]
    fn test_limited_axes_accel_and_gyro() {
        let mut proc = VirtualSensorProcessor::new();
        proc.set_limited_accel_axes([true, false, true]);
        let ev = proc.process_limited_axes_accel([1.0, 2.0, 3.0], 6000, 3).unwrap();
        assert_eq!(ev.sensor_type, sensor_type::ACCELEROMETER_LIMITED_AXES);
        assert_eq!(&ev.data[..6], &[1.0, 0.0, 3.0, 1.0, 0.0, 1.0]);

        proc.set_limited_gyro_axes([false, true, false]);
        let gev = proc.process_limited_axes_gyro([1.0, 2.0, 3.0], 6001, 3).unwrap();
        assert_eq!(gev.sensor_type, sensor_type::GYROSCOPE_LIMITED_AXES);
        assert_eq!(&gev.data[..6], &[0.0, 2.0, 0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_nan_inf_and_zero_quat_guards() {
        let mut proc = VirtualSensorProcessor::new();
        assert!(proc.process_gravity([f32::NAN, 0.0, 0.0, 1.0], 1, 3).is_none());
        assert!(proc.process_gravity([0.0, 0.0, 0.0, 0.0], 1, 3).is_none());
        assert!(proc
            .process_linear_acceleration([f32::INFINITY, 0.0, 0.0], [0.0, 0.0, 9.8], 1, 3)
            .is_none());
        assert!(proc
            .process_corrected_gyro([0.0, f32::NAN, 0.0], [0.0, 0.0, 0.0], 1, 3)
            .is_none());
    }

    #[test]
    fn test_all_sensor_info_descriptors() {
        let proc = VirtualSensorProcessor::new();
        for kind in VirtualSensorKind::ALL {
            let info = proc.sensor_info(kind);
            assert_eq!(info.sensor_type, kind.sensor_type());
            assert!(info.is_virtual);
            assert!(!info.name.is_empty());
        }
    }
}
