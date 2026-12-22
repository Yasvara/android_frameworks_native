// SPDX-License-Identifier: Apache-2.0
//! Shared zero-overhead core types, constants, and ARMv9.2 hardware-CRC32C
//! `FastMap` for Yasvara Rust `sensorservice`.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

pub type SensorHandle = i32;
pub type Uid = u32;
pub type Pid = i32;
pub type TimestampNs = i64;

/// Standard Android sensor type IDs (`hardware/sensors-base.h`).
pub mod sensor_type {
    pub const META_DATA: i32 = 0;
    pub const ACCELEROMETER: i32 = 1;
    pub const MAGNETIC_FIELD: i32 = 2;
    pub const ORIENTATION: i32 = 3;
    pub const GYROSCOPE: i32 = 4;
    pub const LIGHT: i32 = 5;
    pub const PRESSURE: i32 = 6;
    pub const PROXIMITY: i32 = 8;
    pub const GRAVITY: i32 = 9;
    pub const LINEAR_ACCELERATION: i32 = 10;
    pub const ROTATION_VECTOR: i32 = 11;
    pub const RELATIVE_HUMIDITY: i32 = 12;
    pub const AMBIENT_TEMPERATURE: i32 = 13;
    pub const MAGNETIC_FIELD_UNCALIBRATED: i32 = 14;
    pub const GAME_ROTATION_VECTOR: i32 = 15;
    pub const GYROSCOPE_UNCALIBRATED: i32 = 16;
    pub const SIGNIFICANT_MOTION: i32 = 17;
    pub const STEP_DETECTOR: i32 = 18;
    pub const STEP_COUNTER: i32 = 19;
    pub const GEOMAGNETIC_ROTATION_VECTOR: i32 = 20;
    pub const HEART_RATE: i32 = 21;
    pub const TILT_DETECTOR: i32 = 22;
    pub const WAKE_GESTURE: i32 = 23;
    pub const GLANCE_GESTURE: i32 = 24;
    pub const PICK_UP_GESTURE: i32 = 25;
    pub const WRIST_TILT_GESTURE: i32 = 26;
    pub const DEVICE_ORIENTATION: i32 = 27;
    pub const POSE_6DOF: i32 = 28;
    pub const STATIONARY_DETECT: i32 = 29;
    pub const MOTION_DETECT: i32 = 30;
    pub const HEART_BEAT: i32 = 31;
    pub const DYNAMIC_SENSOR_META: i32 = 32;
    pub const ADDITIONAL_INFO: i32 = 33;
    pub const LOW_LATENCY_OFFBODY_DETECT: i32 = 34;
    pub const ACCELEROMETER_UNCALIBRATED: i32 = 35;
    pub const HINGE_ANGLE: i32 = 36;
    pub const HEAD_TRACKER: i32 = 37;
    pub const ACCELEROMETER_LIMITED_AXES: i32 = 38;
    pub const GYROSCOPE_LIMITED_AXES: i32 = 39;
    pub const ACCELEROMETER_LIMITED_AXES_UNCALIBRATED: i32 = 40;
    pub const GYROSCOPE_LIMITED_AXES_UNCALIBRATED: i32 = 41;
    pub const HEADING: i32 = 42;
}

pub const META_DATA_FLUSH_COMPLETE: i32 = 1;
pub const SENSOR_STATUS_UNRELIABLE: i8 = 0;
pub const SENSOR_STATUS_ACCURACY_LOW: i8 = 1;
pub const SENSOR_STATUS_ACCURACY_MEDIUM: i8 = 2;
pub const SENSOR_STATUS_ACCURACY_HIGH: i8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ReportingMode {
    Continuous = 0,
    OnChange = 1,
    OneShot = 2,
    SpecialTrigger = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    Ok = 0,
    BadValue = -22,
    PermissionDenied = -1,
    NoMemory = -12,
    NameNotFound = -2,
    InvalidOperation = -38,
    WouldBlock = -11,
    DeadObject = -32,
}

impl Status {
    #[inline]
    pub const fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            -1 => Self::PermissionDenied,
            -2 => Self::NameNotFound,
            -11 => Self::WouldBlock,
            -12 => Self::NoMemory,
            -22 => Self::BadValue,
            -32 => Self::DeadObject,
            _ => Self::InvalidOperation,
        }
    }
}

pub type SensorResult<T> = Result<T, Status>;

/// Compact, 64-byte-aligned sensor event matching AOSP `sensors_event_t`
/// hot-path fields (zero heap allocation, copyable in 1–2 cache lines).
#[derive(Debug, Clone, Copy)]
#[repr(C, align(16))]
pub struct SensorEvent {
    pub sensor: SensorHandle,
    pub sensor_type: i32,
    pub timestamp: TimestampNs,
    pub status: i8,
    pub flags: u8,
    pub _pad: [u8; 6],
    /// Up to 16 `f32` payload values (covers 3-axis, 6-axis uncal, 5-element
    /// rotation vector, 15-element pose 6DOF, and meta_data.what in `data[0]`).
    pub data: [f32; 16],
    /// Optional 64-bit integer payload (e.g. `step_counter`, `u64` fields).
    pub u64_data: [u64; 2],
}

impl Default for SensorEvent {
    #[inline]
    fn default() -> Self {
        Self {
            sensor: 0,
            sensor_type: 0,
            timestamp: 0,
            status: 0,
            flags: 0,
            _pad: [0; 6],
            data: [0.0; 16],
            u64_data: [0; 2],
        }
    }
}

impl SensorEvent {
    #[inline]
    pub fn flush_complete(sensor: SensorHandle) -> Self {
        let mut ev = Self {
            sensor,
            sensor_type: sensor_type::META_DATA,
            ..Self::default()
        };
        ev.u64_data[0] = META_DATA_FLUSH_COMPLETE as u64;
        ev
    }

    #[inline]
    pub fn is_flush_complete(&self) -> bool {
        self.sensor_type == sensor_type::META_DATA
            && self.u64_data[0] == META_DATA_FLUSH_COMPLETE as u64
    }
}

/// Static + dynamic metadata for a registered sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorInfo {
    pub handle: SensorHandle,
    pub name: String,
    pub vendor: String,
    pub version: i32,
    pub sensor_type: i32,
    pub string_type: String,
    pub required_permission: String,
    pub required_app_op: i32,
    pub min_delay_us: i32,
    pub max_delay_us: i32,
    pub fifo_reserved_event_count: u32,
    pub fifo_max_event_count: u32,
    pub max_range: f32,
    pub resolution: f32,
    pub power_ma: f32,
    pub reporting_mode: ReportingMode,
    pub is_wake_up: bool,
    pub is_dynamic: bool,
    pub is_virtual: bool,
    pub flags: u32,
    pub highest_direct_report_rate_level: u8,
    pub direct_channel_memory_flags: u32,
}

impl Default for SensorInfo {
    fn default() -> Self {
        Self {
            handle: 0,
            name: String::new(),
            vendor: String::new(),
            version: 1,
            sensor_type: 0,
            string_type: String::new(),
            required_permission: String::new(),
            required_app_op: -1,
            min_delay_us: 5_000,
            max_delay_us: 1_000_000,
            fifo_reserved_event_count: 0,
            fifo_max_event_count: 0,
            max_range: 1.0,
            resolution: 0.001,
            power_ma: 0.1,
            reporting_mode: ReportingMode::Continuous,
            is_wake_up: false,
            is_dynamic: false,
            is_virtual: false,
            flags: 0,
            highest_direct_report_rate_level: 0,
            direct_channel_memory_flags: 0,
        }
    }
}

/// Hardware CRC32C (ARMv9.2 via `yasvara_hw`) / FxHash hasher for O(1) maps.
const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
pub struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher { state: 0 }
    }
}

pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.state = (self.state.rotate_left(5) ^ v).wrapping_mul(FX_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state ^ (self.state >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        #[cfg(feature = "yasvara_hw")]
        {
            let h = yasvara_hw::simd::crc32c_hw(self.state as u32, bytes) as u64;
            self.mix(h);
            return;
        }
        #[cfg(not(feature = "yasvara_hw"))]
        {
            for chunk in bytes.chunks_exact(8) {
                self.mix(u64::from_ne_bytes(chunk.try_into().unwrap()));
            }
            let rem = bytes.chunks_exact(8).remainder();
            if !rem.is_empty() {
                let mut tail = 0u64;
                for (i, &b) in rem.iter().enumerate() {
                    tail |= (b as u64) << (i * 8);
                }
                self.mix(tail ^ ((rem.len() as u64) << 56));
            }
        }
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u32 as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

pub type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

#[inline]
pub fn fast_map<K, V>(cap: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FastBuildHasher)
}
