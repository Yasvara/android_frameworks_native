//! Sensor registry, active per-sensor client records, and registration audit log.

use std::collections::VecDeque;
use std::fmt;

use crate::types::{fast_map, FastMap, Pid, SensorHandle, SensorInfo, TimestampNs, Uid};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConnectionId(pub u64);

impl fmt::Display for ConnectionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "conn#{}", self.0)
    }
}

#[derive(Debug, Clone)]
pub struct SensorList {
    sensors: FastMap<SensorHandle, SensorInfo>,
    default_sensors: FastMap<i32, SensorHandle>,
    order: Vec<SensorHandle>,
}

impl Default for SensorList {
    fn default() -> Self {
        Self::new()
    }
}

impl SensorList {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            sensors: fast_map(cap),
            default_sensors: fast_map(cap),
            order: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn default_priority(info: &SensorInfo) -> (bool, bool, bool) {
        (info.is_virtual, info.is_dynamic, info.is_wake_up)
    }

    pub fn add(&mut self, info: SensorInfo) -> bool {
        let handle = info.handle;
        if self.sensors.contains_key(&handle) {
            return false;
        }

        let sensor_type = info.sensor_type;
        let new_prio = Self::default_priority(&info);
        let should_replace = match self.default_sensors.get(&sensor_type) {
            None => true,
            Some(&existing_handle) => self
                .sensors
                .get(&existing_handle)
                .map(|existing| new_prio < Self::default_priority(existing))
                .unwrap_or(true),
        };

        self.sensors.insert(handle, info);
        self.order.push(handle);
        if should_replace {
            self.default_sensors.insert(sensor_type, handle);
        }
        true
    }

    pub fn add_dynamic(&mut self, mut info: SensorInfo) -> bool {
        info.is_dynamic = true;
        self.add(info)
    }

    pub fn remove(&mut self, handle: SensorHandle) -> Option<SensorInfo> {
        let removed = self.sensors.remove(&handle)?;
        self.order.retain(|&h| h != handle);
        if self.default_sensors.get(&removed.sensor_type) == Some(&handle) {
            self.recompute_default(removed.sensor_type);
        }
        Some(removed)
    }

    pub fn remove_dynamic(&mut self, handle: SensorHandle) -> Option<SensorInfo> {
        match self.sensors.get(&handle) {
            Some(info) if info.is_dynamic => self.remove(handle),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, handle: SensorHandle) -> Option<&SensorInfo> {
        self.sensors.get(&handle)
    }

    #[inline]
    pub fn get_mut(&mut self, handle: SensorHandle) -> Option<&mut SensorInfo> {
        self.sensors.get_mut(&handle)
    }

    #[inline]
    pub fn contains(&self, handle: SensorHandle) -> bool {
        self.sensors.contains_key(&handle)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.sensors.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sensors.is_empty()
    }

    #[inline]
    pub fn get_name(&self, handle: SensorHandle) -> Option<&str> {
        self.sensors.get(&handle).map(|s| s.name.as_str())
    }

    #[inline]
    pub fn default_sensor(&self, sensor_type: i32) -> Option<&SensorInfo> {
        let handle = self.default_sensors.get(&sensor_type)?;
        self.sensors.get(handle)
    }

    #[inline]
    pub fn default_sensor_handle(&self, sensor_type: i32) -> Option<SensorHandle> {
        self.default_sensors.get(&sensor_type).copied()
    }

    pub fn sensors_by_type(&self, sensor_type: i32) -> Vec<&SensorInfo> {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .filter(|s| s.sensor_type == sensor_type)
            .collect()
    }

    pub fn all_sensors(&self) -> Vec<&SensorInfo> {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .collect()
    }

    pub fn user_sensors(&self) -> Vec<&SensorInfo> {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .filter(|s| !s.is_virtual && !s.is_dynamic)
            .collect()
    }

    pub fn dynamic_sensors(&self) -> Vec<&SensorInfo> {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .filter(|s| s.is_dynamic)
            .collect()
    }

    pub fn virtual_sensors(&self) -> Vec<&SensorInfo> {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .filter(|s| s.is_virtual)
            .collect()
    }

    pub fn list_filtered<F>(
        &self,
        include_virtual: bool,
        include_dynamic: bool,
        has_permission: F,
    ) -> Vec<&SensorInfo>
    where
        F: Fn(&str) -> bool,
    {
        self.order
            .iter()
            .filter_map(|h| self.sensors.get(h))
            .filter(|s| {
                if s.is_virtual && !include_virtual {
                    return false;
                }
                if s.is_dynamic && !include_dynamic {
                    return false;
                }
                if !s.required_permission.is_empty() && !has_permission(&s.required_permission) {
                    return false;
                }
                true
            })
            .collect()
    }

    fn recompute_default(&mut self, sensor_type: i32) {
        let mut best: Option<(SensorHandle, (bool, bool, bool))> = None;
        for &h in &self.order {
            if let Some(info) = self.sensors.get(&h) {
                if info.sensor_type != sensor_type {
                    continue;
                }
                let prio = Self::default_priority(info);
                if best.map_or(true, |(_, best_prio)| prio < best_prio) {
                    best = Some((h, prio));
                }
            }
        }
        match best {
            Some((h, _)) => {
                self.default_sensors.insert(sensor_type, h);
            }
            None => {
                self.default_sensors.remove(&sensor_type);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SensorRecord {
    handle: SensorHandle,
    connections: FastMap<ConnectionId, (i64, i64)>,
    pending_flushes: VecDeque<ConnectionId>,
}

impl SensorRecord {
    pub fn new(handle: SensorHandle) -> Self {
        Self::with_capacity(handle, 4)
    }

    pub fn with_capacity(handle: SensorHandle, cap: usize) -> Self {
        Self {
            handle,
            connections: fast_map(cap),
            pending_flushes: VecDeque::new(),
        }
    }

    #[inline]
    pub fn handle(&self) -> SensorHandle {
        self.handle
    }

    pub fn add_connection(
        &mut self,
        conn: ConnectionId,
        sampling_period_ns: i64,
        max_report_latency_ns: i64,
    ) -> bool {
        self.connections
            .insert(conn, (sampling_period_ns, max_report_latency_ns))
            .is_none()
    }

    pub fn update_connection(
        &mut self,
        conn: ConnectionId,
        sampling_period_ns: i64,
        max_report_latency_ns: i64,
    ) -> bool {
        if let Some(entry) = self.connections.get_mut(&conn) {
            *entry = (sampling_period_ns, max_report_latency_ns);
            true
        } else {
            false
        }
    }

    pub fn remove_connection(&mut self, conn: ConnectionId) -> bool {
        let removed = self.connections.remove(&conn).is_some();
        if removed {
            self.clear_pending_flushes_for(conn);
        }
        removed
    }

    #[inline]
    pub fn has_connection(&self, conn: ConnectionId) -> bool {
        self.connections.contains_key(&conn)
    }

    #[inline]
    pub fn connection_params(&self, conn: ConnectionId) -> Option<(i64, i64)> {
        self.connections.get(&conn).copied()
    }

    #[inline]
    pub fn num_connections(&self) -> usize {
        self.connections.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.connections.is_empty()
    }

    pub fn connections(&self) -> impl Iterator<Item = (ConnectionId, i64, i64)> + '_ {
        self.connections
            .iter()
            .map(|(&id, &(period, latency))| (id, period, latency))
    }

    pub fn min_sampling_period_ns(&self) -> Option<i64> {
        self.connections.values().map(|&(p, _)| p).min()
    }

    pub fn min_max_report_latency_ns(&self) -> Option<i64> {
        self.connections.values().map(|&(_, l)| l).min()
    }

    pub fn arbitrated_batch_params(&self) -> Option<(i64, i64)> {
        let mut iter = self.connections.values();
        let &(mut min_period, mut min_latency) = iter.next()?;
        for &(period, latency) in iter {
            if period < min_period {
                min_period = period;
            }
            if latency < min_latency {
                min_latency = latency;
            }
        }
        Some((min_period, min_latency))
    }

    pub fn add_pending_flush(&mut self, conn: ConnectionId) {
        self.pending_flushes.push_back(conn);
    }

    pub fn pop_pending_flush(&mut self) -> Option<ConnectionId> {
        self.pending_flushes.pop_front()
    }

    #[inline]
    pub fn peek_pending_flush(&self) -> Option<ConnectionId> {
        self.pending_flushes.front().copied()
    }

    #[inline]
    pub fn pending_flush_count(&self) -> usize {
        self.pending_flushes.len()
    }

    #[inline]
    pub fn has_pending_flushes(&self) -> bool {
        !self.pending_flushes.is_empty()
    }

    pub fn clear_pending_flushes_for(&mut self, conn: ConnectionId) -> usize {
        let before = self.pending_flushes.len();
        self.pending_flushes.retain(|&c| c != conn);
        before - self.pending_flushes.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorRegistrationInfo {
    pub handle: SensorHandle,
    pub package_name: String,
    pub pid: Pid,
    pub uid: Uid,
    pub activated: bool,
    pub sampling_rate_us: i64,
    pub max_report_latency_us: i64,
    pub timestamp_ns: TimestampNs,
}

impl SensorRegistrationInfo {
    #[allow(clippy::too_many_arguments)]
    pub fn activated(
        handle: SensorHandle,
        package_name: impl Into<String>,
        pid: Pid,
        uid: Uid,
        sampling_rate_us: i64,
        max_report_latency_us: i64,
        timestamp_ns: TimestampNs,
    ) -> Self {
        Self {
            handle,
            package_name: package_name.into(),
            pid,
            uid,
            activated: true,
            sampling_rate_us,
            max_report_latency_us,
            timestamp_ns,
        }
    }

    pub fn deactivated(
        handle: SensorHandle,
        package_name: impl Into<String>,
        pid: Pid,
        uid: Uid,
        timestamp_ns: TimestampNs,
    ) -> Self {
        Self {
            handle,
            package_name: package_name.into(),
            pid,
            uid,
            activated: false,
            sampling_rate_us: -1,
            max_report_latency_us: -1,
            timestamp_ns,
        }
    }

    pub fn dump(&self) -> String {
        let total_secs = self.timestamp_ns.div_euclid(1_000_000_000);
        let secs_in_day = total_secs.rem_euclid(86_400);
        let hour = secs_in_day / 3_600;
        let min = (secs_in_day % 3_600) / 60;
        let sec = secs_in_day % 60;

        if self.activated {
            format!(
                "{:02}:{:02}:{:02} + 0x{:08x} pid={:5} uid={:5} package={} samplingPeriod={}us batchingPeriod={}us",
                hour,
                min,
                sec,
                self.handle as u32,
                self.pid,
                self.uid,
                self.package_name,
                self.sampling_rate_us,
                self.max_report_latency_us,
            )
        } else {
            format!(
                "{:02}:{:02}:{:02} - 0x{:08x} pid={:5} uid={:5} package={}",
                hour,
                min,
                sec,
                self.handle as u32,
                self.pid,
                self.uid,
                self.package_name,
            )
        }
    }
}

impl fmt::Display for SensorRegistrationInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.dump())
    }
}

#[derive(Debug, Clone)]
pub struct RegistrationLog {
    entries: VecDeque<SensorRegistrationInfo>,
    max_entries: usize,
}

impl RegistrationLog {
    pub const DEFAULT_CAPACITY: usize = 200;

    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
        }
    }

    pub fn record(&mut self, info: SensorRegistrationInfo) {
        if self.max_entries == 0 {
            return;
        }
        if self.entries.len() == self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(info);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &SensorRegistrationInfo> {
        self.entries.iter()
    }

    pub fn dump_all(&self) -> String {
        let mut out = String::new();
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            out.push_str(&entry.dump());
        }
        out
    }
}

impl Default for RegistrationLog {
    fn default() -> Self {
        Self::new(Self::DEFAULT_CAPACITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ReportingMode;

    fn make_sensor(
        handle: SensorHandle,
        name: &str,
        sensor_type: i32,
        is_wake_up: bool,
        is_dynamic: bool,
        is_virtual: bool,
        permission: &str,
    ) -> SensorInfo {
        SensorInfo {
            handle,
            name: name.to_string(),
            vendor: "Yasvara".to_string(),
            version: 1,
            sensor_type,
            string_type: format!("android.sensor.type_{sensor_type}"),
            required_permission: permission.to_string(),
            required_app_op: -1,
            min_delay_us: 5_000,
            max_delay_us: 500_000,
            fifo_reserved_event_count: 0,
            fifo_max_event_count: 100,
            max_range: 100.0,
            resolution: 0.01,
            power_ma: 0.25,
            reporting_mode: ReportingMode::Continuous,
            is_wake_up,
            is_dynamic,
            is_virtual,
            flags: 0,
            highest_direct_report_rate_level: 0,
            direct_channel_memory_flags: 0,
        }
    }

    #[test]
    fn test_sensor_list_add_get_remove() {
        let mut list = SensorList::new();
        assert!(list.is_empty());

        let accel = make_sensor(1, "Accelerometer", 1, false, false, false, "");
        assert!(list.add(accel.clone()));
        assert!(!list.add(accel));
        assert_eq!(list.len(), 1);
        assert!(list.contains(1));
        assert_eq!(list.get_name(1), Some("Accelerometer"));
        assert_eq!(list.get(1).map(|s| s.sensor_type), Some(1));

        let removed = list.remove(1);
        assert!(removed.is_some());
        assert!(list.is_empty());
        assert!(list.get(1).is_none());
        assert!(list.remove(1).is_none());
    }

    #[test]
    fn test_default_sensor_prefers_non_wakeup() {
        let mut list = SensorList::new();
        assert!(list.add(make_sensor(10, "Accel Wakeup", 1, true, false, false, "")));
        assert_eq!(list.default_sensor_handle(1), Some(10));

        assert!(list.add(make_sensor(20, "Accel NonWakeup 1", 1, false, false, false, "")));
        assert_eq!(list.default_sensor_handle(1), Some(20));

        assert!(list.add(make_sensor(30, "Accel NonWakeup 2", 1, false, false, false, "")));
        assert_eq!(list.default_sensor_handle(1), Some(20));

        list.remove(20);
        assert_eq!(list.default_sensor_handle(1), Some(30));

        list.remove(30);
        assert_eq!(list.default_sensor_handle(1), Some(10));

        list.remove(10);
        assert_eq!(list.default_sensor(1), None);
    }

    #[test]
    fn test_default_sensor_static_beats_dynamic_and_virtual() {
        let mut list = SensorList::new();
        assert!(list.add(make_sensor(1, "Virtual Gyro", 4, false, false, true, "")));
        assert_eq!(list.default_sensor_handle(4), Some(1));

        assert!(list.add_dynamic(make_sensor(2, "Dynamic Gyro", 4, false, false, false, "")));
        assert_eq!(list.default_sensor_handle(4), Some(2));

        assert!(list.add(make_sensor(3, "Hardware Gyro", 4, false, false, false, "")));
        assert_eq!(list.default_sensor_handle(4), Some(3));
    }

    #[test]
    fn test_dynamic_sensor_add_and_safe_remove() {
        let mut list = SensorList::new();
        assert!(list.add(make_sensor(1, "Static Accel", 1, false, false, false, "")));
        assert!(list.add_dynamic(make_sensor(100, "BT IMU", 1, false, false, false, "")));

        assert!(list.get(100).unwrap().is_dynamic);
        assert_eq!(list.dynamic_sensors().len(), 1);
        assert_eq!(list.user_sensors().len(), 1);

        assert!(list.remove_dynamic(1).is_none());
        assert!(list.contains(1));

        let removed = list.remove_dynamic(100);
        assert_eq!(removed.map(|s| s.handle), Some(100));
        assert!(list.dynamic_sensors().is_empty());
    }

    #[test]
    fn test_filtered_listing_permission_virtual_and_dynamic() {
        let mut list = SensorList::new();
        list.add(make_sensor(1, "Accel", 1, false, false, false, ""));
        list.add(make_sensor(
            2,
            "HeartRate",
            21,
            false,
            false,
            false,
            "android.permission.BODY_SENSORS",
        ));
        list.add(make_sensor(3, "RotationVector", 11, false, false, true, ""));
        list.add_dynamic(make_sensor(4, "DynamicMag", 2, false, true, false, ""));

        let basic = list.list_filtered(false, false, |_| false);
        assert_eq!(basic.iter().map(|s| s.handle).collect::<Vec<_>>(), vec![1]);

        let with_perm = list.list_filtered(true, false, |p| p == "android.permission.BODY_SENSORS");
        assert_eq!(
            with_perm.iter().map(|s| s.handle).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        let all = list.list_filtered(true, true, |_| true);
        assert_eq!(
            all.iter().map(|s| s.handle).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(list.virtual_sensors().len(), 1);
    }

    #[test]
    fn test_sensor_record_connection_lifecycle() {
        let mut rec = SensorRecord::new(42);
        assert_eq!(rec.handle(), 42);
        assert!(rec.is_empty());

        let c1 = ConnectionId(1);
        let c2 = ConnectionId(2);

        assert!(rec.add_connection(c1, 20_000_000, 100_000_000));
        assert!(!rec.add_connection(c1, 10_000_000, 50_000_000));
        assert_eq!(rec.connection_params(c1), Some((10_000_000, 50_000_000)));
        assert!(rec.has_connection(c1));
        assert!(!rec.has_connection(c2));

        assert!(!rec.update_connection(c2, 5_000_000, 0));
        assert!(rec.add_connection(c2, 5_000_000, 0));
        assert_eq!(rec.num_connections(), 2);

        assert!(rec.remove_connection(c1));
        assert!(!rec.remove_connection(c1));
        assert_eq!(rec.num_connections(), 1);

        assert!(rec.remove_connection(c2));
        assert!(rec.is_empty());
    }

    #[test]
    fn test_sensor_record_multi_client_min_arbitration_and_flushes() {
        let mut rec = SensorRecord::new(7);
        assert_eq!(rec.arbitrated_batch_params(), None);

        let c1 = ConnectionId(1);
        let c2 = ConnectionId(2);
        let c3 = ConnectionId(3);

        rec.add_connection(c1, 5_000_000, 200_000_000);
        rec.add_connection(c2, 20_000_000, 10_000_000);
        rec.add_connection(c3, 66_667_000, 500_000_000);

        assert_eq!(rec.min_sampling_period_ns(), Some(5_000_000));
        assert_eq!(rec.min_max_report_latency_ns(), Some(10_000_000));
        assert_eq!(rec.arbitrated_batch_params(), Some((5_000_000, 10_000_000)));

        rec.add_pending_flush(c1);
        rec.add_pending_flush(c2);
        rec.add_pending_flush(c1);
        assert_eq!(rec.pending_flush_count(), 3);
        assert_eq!(rec.pop_pending_flush(), Some(c1));

        // Removing c1 purges remaining pending flushes for c1.
        rec.remove_connection(c1);
        assert_eq!(rec.pending_flush_count(), 1);
        assert_eq!(rec.pop_pending_flush(), Some(c2));
        assert!(!rec.has_pending_flushes());
    }

    #[test]
    fn test_registration_info_and_log_dump() {
        let mut log = RegistrationLog::new(2);
        let a = SensorRegistrationInfo::activated(1, "com.a", 100, 10001, 5000, 0, 3_661_000_000_000);
        let b = SensorRegistrationInfo::deactivated(1, "com.a", 100, 10001, 3_662_000_000_000);
        let c = SensorRegistrationInfo::activated(2, "com.b", 200, 10002, 10000, 50000, 3_663_000_000_000);

        assert!(a.dump().contains("01:01:01 + 0x00000001"));
        assert!(b.dump().contains("01:01:02 - 0x00000001"));

        log.record(a);
        log.record(b);
        log.record(c);
        assert_eq!(log.len(), 2);
        let dumped = log.dump_all();
        assert!(!dumped.contains("01:01:01"));
        assert!(dumped.contains("01:01:02"));
        assert!(dumped.contains("01:01:03"));
    }
}
