//! Direct sensor report channel connection (`SensorDirectConnection`).

use std::fmt::{self, Write as _};

use crate::types::{fast_map, FastMap, SensorHandle, SensorInfo, SensorResult, Status, Uid};

pub const DIRECT_CHANNEL_FLAG_ASHMEM: u32 = 1 << 0;
pub const DIRECT_CHANNEL_FLAG_HARDWARE_BUFFER: u32 = 1 << 1;
pub const AOSP_SENSOR_FLAG_DIRECT_CHANNEL_ASHMEM: u32 = 1 << 10;
pub const AOSP_SENSOR_FLAG_DIRECT_CHANNEL_GRALLOC: u32 = 1 << 11;
pub const WILDCARD_SENSOR_HANDLE: SensorHandle = -1;

const INITIAL_ACTIVE_SENSORS_CAP: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DirectChannelType {
    Ashmem = 1,
    HardwareBuffer = 2,
}

impl DirectChannelType {
    #[inline]
    pub const fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Ashmem),
            2 => Some(Self::HardwareBuffer),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn memory_flag(self) -> u32 {
        match self {
            Self::Ashmem => DIRECT_CHANNEL_FLAG_ASHMEM,
            Self::HardwareBuffer => DIRECT_CHANNEL_FLAG_HARDWARE_BUFFER,
        }
    }

    #[inline]
    pub const fn is_supported_by(self, direct_channel_memory_flags: u32) -> bool {
        let mask = match self {
            Self::Ashmem => DIRECT_CHANNEL_FLAG_ASHMEM | AOSP_SENSOR_FLAG_DIRECT_CHANNEL_ASHMEM,
            Self::HardwareBuffer => {
                DIRECT_CHANNEL_FLAG_HARDWARE_BUFFER | AOSP_SENSOR_FLAG_DIRECT_CHANNEL_GRALLOC
            }
        };
        (direct_channel_memory_flags & mask) != 0
    }
}

impl fmt::Display for DirectChannelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ashmem => f.write_str("ashmem"),
            Self::HardwareBuffer => f.write_str("hardware_buffer"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DirectRateLevel {
    Stop = 0,
    Normal = 1,
    Fast = 2,
    VeryFast = 3,
}

impl DirectRateLevel {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Stop),
            1 => Some(Self::Normal),
            2 => Some(Self::Fast),
            3 => Some(Self::VeryFast),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Stop),
            1 => Some(Self::Normal),
            2 => Some(Self::Fast),
            3 => Some(Self::VeryFast),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn nominal_hz(self) -> u32 {
        match self {
            Self::Stop => 0,
            Self::Normal => 50,
            Self::Fast => 200,
            Self::VeryFast => 800,
        }
    }

    #[inline]
    pub const fn capped_to_normal(self) -> Self {
        match self {
            Self::Fast | Self::VeryFast => Self::Normal,
            other => other,
        }
    }
}

impl fmt::Display for DirectRateLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stop => f.write_str("STOP"),
            Self::Normal => f.write_str("NORMAL"),
            Self::Fast => f.write_str("FAST"),
            Self::VeryFast => f.write_str("VERY_FAST"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectChannelConfig {
    pub hal_channel_handle: i32,
    pub uid: Uid,
    pub package_name: String,
    pub channel_type: DirectChannelType,
    pub size: usize,
    pub memory_id: u64,
    pub is_rate_capped: bool,
}

impl DirectChannelConfig {
    pub fn new(
        hal_channel_handle: i32,
        uid: Uid,
        package_name: impl Into<String>,
        channel_type: DirectChannelType,
        size: usize,
    ) -> Self {
        Self {
            hal_channel_handle,
            uid,
            package_name: package_name.into(),
            channel_type,
            size,
            memory_id: 0,
            is_rate_capped: false,
        }
    }

    #[inline]
    pub const fn with_memory_id(mut self, memory_id: u64) -> Self {
        self.memory_id = memory_id;
        self
    }

    #[inline]
    pub const fn with_rate_capped(mut self, is_rate_capped: bool) -> Self {
        self.is_rate_capped = is_rate_capped;
        self
    }
}

pub trait DirectHalChannelOps {
    fn configure_direct_report(
        &mut self,
        channel_handle: i32,
        sensor_handle: SensorHandle,
        rate_level: DirectRateLevel,
    ) -> SensorResult<i32>;

    fn unregister_direct_channel(&mut self, channel_handle: i32);
}

#[derive(Debug)]
pub struct SensorDirectConnection {
    hal_channel_handle: i32,
    uid: Uid,
    package_name: String,
    channel_type: DirectChannelType,
    size: usize,
    memory_id: u64,
    is_rate_capped: bool,
    destroyed: bool,
    active_sensors: FastMap<SensorHandle, (DirectRateLevel, i32)>,
}

impl SensorDirectConnection {
    pub fn new(config: DirectChannelConfig) -> Self {
        Self {
            hal_channel_handle: config.hal_channel_handle,
            uid: config.uid,
            package_name: config.package_name,
            channel_type: config.channel_type,
            size: config.size,
            memory_id: config.memory_id,
            is_rate_capped: config.is_rate_capped,
            destroyed: false,
            active_sensors: fast_map(INITIAL_ACTIVE_SENSORS_CAP),
        }
    }

    #[inline]
    pub const fn hal_channel_handle(&self) -> i32 {
        self.hal_channel_handle
    }

    #[inline]
    pub const fn uid(&self) -> Uid {
        self.uid
    }

    #[inline]
    pub fn package_name(&self) -> &str {
        &self.package_name
    }

    #[inline]
    pub const fn channel_type(&self) -> DirectChannelType {
        self.channel_type
    }

    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub const fn is_rate_capped(&self) -> bool {
        self.is_rate_capped
    }

    #[inline]
    pub fn set_rate_capped(&mut self, capped: bool) {
        self.is_rate_capped = capped;
    }

    #[inline]
    pub const fn is_destroyed(&self) -> bool {
        self.destroyed
    }

    #[inline]
    pub fn active_sensors_count(&self) -> usize {
        self.active_sensors.len()
    }

    #[inline]
    pub fn active_report(&self, sensor_handle: SensorHandle) -> Option<(DirectRateLevel, i32)> {
        self.active_sensors.get(&sensor_handle).copied()
    }

    #[inline]
    pub fn active_sensors(&self) -> &FastMap<SensorHandle, (DirectRateLevel, i32)> {
        &self.active_sensors
    }

    pub fn configure_report<H: DirectHalChannelOps>(
        &mut self,
        hal: &mut H,
        info: &SensorInfo,
        rate_level: DirectRateLevel,
        cap_to_normal: bool,
    ) -> SensorResult<i32> {
        if self.destroyed {
            return Err(Status::InvalidOperation);
        }

        if rate_level == DirectRateLevel::Stop {
            if info.handle == WILDCARD_SENSOR_HANDLE {
                self.stop_all(hal);
                return Ok(0);
            }
            if self.active_sensors.contains_key(&info.handle) {
                hal.configure_direct_report(
                    self.hal_channel_handle,
                    info.handle,
                    DirectRateLevel::Stop,
                )?;
                self.active_sensors.remove(&info.handle);
            }
            return Ok(0);
        }

        if !self
            .channel_type
            .is_supported_by(info.direct_channel_memory_flags)
        {
            return Err(Status::BadValue);
        }

        if info.highest_direct_report_rate_level == 0 {
            return Err(Status::BadValue);
        }

        let effective_rate = if cap_to_normal || self.is_rate_capped {
            rate_level.capped_to_normal()
        } else {
            rate_level
        };

        if effective_rate.as_u8() > info.highest_direct_report_rate_level {
            return Err(Status::BadValue);
        }

        if let Some(&(existing_rate, existing_token)) = self.active_sensors.get(&info.handle) {
            if existing_rate == effective_rate {
                return Ok(existing_token);
            }
        }

        let report_token =
            hal.configure_direct_report(self.hal_channel_handle, info.handle, effective_rate)?;
        if report_token <= 0 {
            return Err(Status::BadValue);
        }

        self.active_sensors
            .insert(info.handle, (effective_rate, report_token));
        Ok(report_token)
    }

    pub fn stop_all<H: DirectHalChannelOps>(&mut self, hal: &mut H) {
        let channel_handle = self.hal_channel_handle;
        for (sensor_handle, _) in self.active_sensors.drain() {
            let _ = hal.configure_direct_report(
                channel_handle,
                sensor_handle,
                DirectRateLevel::Stop,
            );
        }
    }

    pub fn destroy<H: DirectHalChannelOps>(&mut self, hal: &mut H) {
        if self.destroyed {
            return;
        }
        self.stop_all(hal);
        hal.unregister_direct_channel(self.hal_channel_handle);
        self.destroyed = true;
    }

    pub fn is_equivalent(&self, other: &Self) -> bool {
        if self.destroyed || other.destroyed {
            return false;
        }
        if self.uid != other.uid
            || self.channel_type != other.channel_type
            || self.size != other.size
        {
            return false;
        }
        if self.hal_channel_handle == other.hal_channel_handle {
            return true;
        }
        self.memory_id != 0 && self.memory_id == other.memory_id
    }

    pub fn dump(&self) -> String {
        let mut out = String::with_capacity(192 + self.active_sensors.len() * 48);
        let _ = writeln!(
            out,
            "DirectConnection(hal_handle={}, uid={}, pkg={}, type={}, size={}B, rate_capped={}, destroyed={}, active={})",
            self.hal_channel_handle,
            self.uid,
            self.package_name,
            self.channel_type,
            self.size,
            self.is_rate_capped,
            self.destroyed,
            self.active_sensors.len(),
        );

        let mut entries: Vec<(SensorHandle, DirectRateLevel, i32)> = self
            .active_sensors
            .iter()
            .map(|(&handle, &(rate, token))| (handle, rate, token))
            .collect();
        entries.sort_unstable_by_key(|&(handle, _, _)| handle);

        for (handle, rate, token) in entries {
            let _ = writeln!(
                out,
                "  sensor=0x{:08x} ({}) rate={} (~{}Hz) token={}",
                handle,
                handle,
                rate,
                rate.nominal_hz(),
                token,
            );
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct MockDirectHal {
        next_token: i32,
        calls: Vec<(i32, SensorHandle, DirectRateLevel)>,
        unregistered: Vec<i32>,
        forced_error: Option<Status>,
        forced_token: Option<i32>,
    }

    impl MockDirectHal {
        fn new() -> Self {
            Self {
                next_token: 1,
                ..Self::default()
            }
        }
    }

    impl DirectHalChannelOps for MockDirectHal {
        fn configure_direct_report(
            &mut self,
            channel_handle: i32,
            sensor_handle: SensorHandle,
            rate_level: DirectRateLevel,
        ) -> SensorResult<i32> {
            self.calls.push((channel_handle, sensor_handle, rate_level));
            if let Some(err) = self.forced_error {
                return Err(err);
            }
            if rate_level == DirectRateLevel::Stop {
                return Ok(0);
            }
            if let Some(tok) = self.forced_token {
                return Ok(tok);
            }
            let token = self.next_token;
            self.next_token += 1;
            Ok(token)
        }

        fn unregister_direct_channel(&mut self, channel_handle: i32) {
            self.unregistered.push(channel_handle);
        }
    }

    fn make_sensor(
        handle: SensorHandle,
        name: &str,
        highest_rate: u8,
        memory_flags: u32,
    ) -> SensorInfo {
        SensorInfo {
            handle,
            name: name.to_string(),
            highest_direct_report_rate_level: highest_rate,
            direct_channel_memory_flags: memory_flags,
            ..Default::default()
        }
    }

    fn make_conn(channel_type: DirectChannelType) -> SensorDirectConnection {
        SensorDirectConnection::new(DirectChannelConfig::new(
            42,
            10123,
            "com.example.sensors",
            channel_type,
            65536,
        ))
    }

    #[test]
    fn test_configure_reconfigure_and_stop() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::Ashmem);
        let accel = make_sensor(1, "accel", 3, DIRECT_CHANNEL_FLAG_ASHMEM);

        let tok1 = conn
            .configure_report(&mut hal, &accel, DirectRateLevel::Normal, false)
            .expect("normal configure should succeed");
        assert_eq!(tok1, 1);
        assert_eq!(conn.active_sensors_count(), 1);
        assert_eq!(conn.active_report(1), Some((DirectRateLevel::Normal, 1)));
        assert_eq!(hal.calls.len(), 1);

        let tok1_cached = conn
            .configure_report(&mut hal, &accel, DirectRateLevel::Normal, false)
            .expect("cached reconfigure should succeed");
        assert_eq!(tok1_cached, 1);
        assert_eq!(hal.calls.len(), 1);

        let tok2 = conn
            .configure_report(&mut hal, &accel, DirectRateLevel::Fast, false)
            .expect("fast reconfigure should succeed");
        assert_eq!(tok2, 2);
        assert_eq!(conn.active_report(1), Some((DirectRateLevel::Fast, 2)));
        assert_eq!(hal.calls.len(), 2);

        let stop_res = conn
            .configure_report(&mut hal, &accel, DirectRateLevel::Stop, false)
            .expect("stop should succeed");
        assert_eq!(stop_res, 0);
        assert_eq!(conn.active_sensors_count(), 0);
        assert_eq!(conn.active_report(1), None);
        assert_eq!(hal.calls.len(), 3);
        assert_eq!(hal.calls[2], (42, 1, DirectRateLevel::Stop));

        let stop_again = conn
            .configure_report(&mut hal, &accel, DirectRateLevel::Stop, false)
            .expect("redundant stop should succeed");
        assert_eq!(stop_again, 0);
        assert_eq!(hal.calls.len(), 3);
    }

    #[test]
    fn test_rate_capping_enforces_normal_ceiling() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::Ashmem);
        let gyro = make_sensor(2, "gyro", 3, DIRECT_CHANNEL_FLAG_ASHMEM);

        let tok = conn
            .configure_report(&mut hal, &gyro, DirectRateLevel::VeryFast, true)
            .expect("capped VeryFast should succeed at Normal");
        assert_eq!(tok, 1);
        assert_eq!(conn.active_report(2), Some((DirectRateLevel::Normal, 1)));
        assert_eq!(hal.calls[0], (42, 2, DirectRateLevel::Normal));

        conn.set_rate_capped(true);
        let tok_same = conn
            .configure_report(&mut hal, &gyro, DirectRateLevel::Fast, false)
            .expect("connection-capped Fast should match existing Normal");
        assert_eq!(tok_same, 1);
        assert_eq!(hal.calls.len(), 1);
    }

    #[test]
    fn test_memory_flag_mismatch_rejected() {
        let mut hal = MockDirectHal::new();
        let mut ashmem_conn = make_conn(DirectChannelType::Ashmem);
        let mut hwbuf_conn = make_conn(DirectChannelType::HardwareBuffer);

        let hwbuf_only = make_sensor(3, "hwbuf_sensor", 3, DIRECT_CHANNEL_FLAG_HARDWARE_BUFFER);
        let ashmem_only = make_sensor(4, "ashmem_sensor", 3, DIRECT_CHANNEL_FLAG_ASHMEM);
        let no_direct = make_sensor(5, "no_direct", 3, 0);
        let aosp_gralloc = make_sensor(6, "aosp_gralloc", 2, AOSP_SENSOR_FLAG_DIRECT_CHANNEL_GRALLOC);

        assert_eq!(
            ashmem_conn.configure_report(&mut hal, &hwbuf_only, DirectRateLevel::Normal, false),
            Err(Status::BadValue)
        );
        assert_eq!(
            ashmem_conn.configure_report(&mut hal, &no_direct, DirectRateLevel::Normal, false),
            Err(Status::BadValue)
        );
        assert_eq!(
            hwbuf_conn.configure_report(&mut hal, &ashmem_only, DirectRateLevel::Normal, false),
            Err(Status::BadValue)
        );
        assert!(hal.calls.is_empty());

        let tok = hwbuf_conn
            .configure_report(&mut hal, &aosp_gralloc, DirectRateLevel::Fast, false)
            .expect("AOSP gralloc bit should be accepted");
        assert_eq!(tok, 1);
    }

    #[test]
    fn test_rate_above_sensor_max_and_unsupported_direct_rejected() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::Ashmem);

        let max_normal = make_sensor(7, "slow_sensor", 1, DIRECT_CHANNEL_FLAG_ASHMEM);
        let zero_rate = make_sensor(8, "unsupported_rate", 0, DIRECT_CHANNEL_FLAG_ASHMEM);

        assert_eq!(
            conn.configure_report(&mut hal, &max_normal, DirectRateLevel::Fast, false),
            Err(Status::BadValue)
        );
        assert_eq!(
            conn.configure_report(&mut hal, &zero_rate, DirectRateLevel::Normal, false),
            Err(Status::BadValue)
        );
        assert!(hal.calls.is_empty());

        let tok = conn
            .configure_report(&mut hal, &max_normal, DirectRateLevel::Fast, true)
            .expect("capped rate within sensor max should succeed");
        assert_eq!(tok, 1);
    }

    #[test]
    fn test_stop_all_cleans_up_all_active_sensors() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::Ashmem);

        let s1 = make_sensor(10, "s1", 3, DIRECT_CHANNEL_FLAG_ASHMEM);
        let s2 = make_sensor(20, "s2", 3, DIRECT_CHANNEL_FLAG_ASHMEM);
        let s3 = make_sensor(30, "s3", 3, DIRECT_CHANNEL_FLAG_ASHMEM);

        assert_eq!(conn.configure_report(&mut hal, &s1, DirectRateLevel::Normal, false), Ok(1));
        assert_eq!(conn.configure_report(&mut hal, &s2, DirectRateLevel::Fast, false), Ok(2));
        assert_eq!(conn.configure_report(&mut hal, &s3, DirectRateLevel::VeryFast, false), Ok(3));
        assert_eq!(conn.active_sensors_count(), 3);

        conn.stop_all(&mut hal);
        assert_eq!(conn.active_sensors_count(), 0);

        let mut stopped: Vec<SensorHandle> = hal
            .calls
            .iter()
            .filter(|&&(_, _, rate)| rate == DirectRateLevel::Stop)
            .map(|&(_, handle, _)| handle)
            .collect();
        stopped.sort_unstable();
        assert_eq!(stopped, vec![10, 20, 30]);
        assert!(hal.unregistered.is_empty());
    }

    #[test]
    fn test_destroy_stops_unregisters_and_blocks_future_reports() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::HardwareBuffer);
        let s1 = make_sensor(11, "s1", 2, DIRECT_CHANNEL_FLAG_HARDWARE_BUFFER);

        assert_eq!(conn.configure_report(&mut hal, &s1, DirectRateLevel::Normal, false), Ok(1));

        conn.destroy(&mut hal);
        assert!(conn.is_destroyed());
        assert_eq!(conn.active_sensors_count(), 0);
        assert_eq!(hal.unregistered, vec![42]);

        conn.destroy(&mut hal);
        assert_eq!(hal.unregistered, vec![42]);

        assert_eq!(
            conn.configure_report(&mut hal, &s1, DirectRateLevel::Normal, false),
            Err(Status::InvalidOperation)
        );
    }

    #[test]
    fn test_report_token_tracking_and_invalid_hal_token_rejected() {
        let mut hal = MockDirectHal::new();
        let mut conn = make_conn(DirectChannelType::Ashmem);
        let s1 = make_sensor(100, "s100", 3, DIRECT_CHANNEL_FLAG_ASHMEM);
        let s2 = make_sensor(200, "s200", 3, DIRECT_CHANNEL_FLAG_ASHMEM);

        hal.forced_token = Some(0);
        assert_eq!(
            conn.configure_report(&mut hal, &s1, DirectRateLevel::Normal, false),
            Err(Status::BadValue)
        );
        assert_eq!(conn.active_sensors_count(), 0);

        hal.forced_token = None;
        let t1 = conn
            .configure_report(&mut hal, &s1, DirectRateLevel::Normal, false)
            .expect("s1 should succeed");
        let t2 = conn
            .configure_report(&mut hal, &s2, DirectRateLevel::Fast, false)
            .expect("s2 should succeed");
        assert_eq!(t1, 1);
        assert_eq!(t2, 2);
        assert_eq!(conn.active_sensors_count(), 2);

        let dump = conn.dump();
        assert!(dump.contains("com.example.sensors"));
        assert!(dump.contains("token=1"));
        assert!(dump.contains("token=2"));
    }

    #[test]
    fn test_wildcard_stop_and_equivalence() {
        let mut hal = MockDirectHal::new();
        let mut c1 = SensorDirectConnection::new(
            DirectChannelConfig::new(10, 1000, "pkg.a", DirectChannelType::Ashmem, 4096)
                .with_memory_id(0xABCD),
        );
        let c2 = SensorDirectConnection::new(
            DirectChannelConfig::new(11, 1000, "pkg.a", DirectChannelType::Ashmem, 4096)
                .with_memory_id(0xABCD),
        );
        assert!(c1.is_equivalent(&c2));

        let s1 = make_sensor(1, "s1", 3, DIRECT_CHANNEL_FLAG_ASHMEM);
        c1.configure_report(&mut hal, &s1, DirectRateLevel::Normal, false).unwrap();
        let wildcard = make_sensor(WILDCARD_SENSOR_HANDLE, "", 0, 0);
        assert_eq!(
            c1.configure_report(&mut hal, &wildcard, DirectRateLevel::Stop, false),
            Ok(0)
        );
        assert_eq!(c1.active_sensors_count(), 0);
    }
}
