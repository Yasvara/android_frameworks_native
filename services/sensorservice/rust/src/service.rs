//! Core SensorService event routing, mode enforcement, wake-lock tracking,
//! and diagnostic state formatting.

use std::fmt::{self, Write as _};

use crate::types::{
    fast_map, sensor_type, FastMap, SensorEvent, SensorHandle, SensorInfo, SensorResult, Status,
    TimestampNs, Uid,
};

pub const META_DATA_FLUSH_COMPLETE: i32 = 1;
pub const DEFAULT_BATCH_CAPACITY: usize = 256;
pub const DEFAULT_SENSOR_CAPACITY: usize = 64;
pub const DEFAULT_WAKE_LOCK_TIMEOUT_NS: i64 = 200_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum SensorServiceMode {
    #[default]
    Normal = 0,
    Restricted = 1,
    DataInjection = 2,
    ReplayDataInjection = 3,
}

impl SensorServiceMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::Restricted => "RESTRICTED",
            Self::DataInjection => "DATA_INJECTION",
            Self::ReplayDataInjection => "REPLAY_DATA_INJECTION",
        }
    }

    #[inline]
    pub const fn is_injection_mode(self) -> bool {
        matches!(self, Self::DataInjection | Self::ReplayDataInjection)
    }
}

impl fmt::Display for SensorServiceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub trait EventSink {
    fn is_wake_up_sensor(&self, handle: SensorHandle) -> bool;
    fn on_dynamic_sensor_meta(&mut self, event: &SensorEvent);
    fn dispatch_events(&mut self, events: &[SensorEvent], is_wake_up: bool) -> usize;
    fn acquire_wake_lock(&mut self);
    fn release_wake_lock(&mut self);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionRecord {
    pub uid: Uid,
    pub package_name: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DispatchStats {
    pub total_events_dispatched: u64,
    pub dropped_events: u64,
    pub dropped_invalid_timestamp: u64,
    pub dropped_stale_timestamp: u64,
    pub dropped_privacy: u64,
    pub dropped_restricted: u64,
    pub dropped_injection_mode: u64,
    pub flush_complete_events: u64,
    pub dynamic_sensor_meta_events: u64,
    pub wake_lock_timeouts: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DispatchReport {
    pub dispatched_wake_up: usize,
    pub dispatched_non_wake_up: usize,
    pub dropped: usize,
    pub flush_completes: usize,
    pub dynamic_sensor_metas: usize,
    pub wake_lock_timed_out: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DumpsysFormatter<'a> {
    pub active_connections: usize,
    pub mode: SensorServiceMode,
    pub white_listed_package: Option<&'a str>,
    pub sensor_privacy_enabled: bool,
    pub total_events_dispatched: u64,
    pub dropped_events: u64,
    pub wake_lock_refcount: u32,
    pub stats: DispatchStats,
}

impl<'a> DumpsysFormatter<'a> {
    pub fn format(&self) -> String {
        let mut out = String::with_capacity(384);
        let wl_pkg = self.white_listed_package.unwrap_or("<none>");
        let _ = writeln!(out, "SensorServiceEngine State:");
        let _ = writeln!(out, "  mode: {}", self.mode);
        let _ = writeln!(out, "  white_listed_package: {wl_pkg}");
        let _ = writeln!(out, "  sensor_privacy_enabled: {}", self.sensor_privacy_enabled);
        let _ = writeln!(out, "  active_connections: {}", self.active_connections);
        let _ = writeln!(out, "  wake_lock_refcount: {}", self.wake_lock_refcount);
        let _ = writeln!(
            out,
            "  total_events_dispatched: {}",
            self.total_events_dispatched
        );
        let _ = writeln!(out, "  dropped_events: {}", self.dropped_events);
        let _ = writeln!(
            out,
            "  drops_breakdown: invalid_ts={} stale_ts={} privacy={} restricted={} injection_mode={}",
            self.stats.dropped_invalid_timestamp,
            self.stats.dropped_stale_timestamp,
            self.stats.dropped_privacy,
            self.stats.dropped_restricted,
            self.stats.dropped_injection_mode,
        );
        let _ = writeln!(
            out,
            "  meta_events: flush_complete={} dynamic_sensor_meta={} wake_lock_timeouts={}",
            self.stats.flush_complete_events,
            self.stats.dynamic_sensor_meta_events,
            self.stats.wake_lock_timeouts,
        );
        out
    }
}

impl fmt::Display for DumpsysFormatter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format())
    }
}

#[inline]
fn meta_data_what(event: &SensorEvent) -> i32 {
    if event.u64_data[0] == META_DATA_FLUSH_COMPLETE as u64 {
        META_DATA_FLUSH_COMPLETE
    } else {
        event.data[0].to_bits() as i32
    }
}

#[inline]
fn meta_data_target_sensor(event: &SensorEvent) -> SensorHandle {
    let target = event.data[1].to_bits() as SensorHandle;
    if target != 0 {
        target
    } else if event.u64_data[1] != 0 {
        event.u64_data[1] as SensorHandle
    } else {
        event.sensor
    }
}

pub struct SensorServiceEngine {
    mode: SensorServiceMode,
    white_listed_package: Option<String>,
    sensor_privacy_enabled: bool,

    active_connections: FastMap<u64, ConnectionRecord>,
    sensors: FastMap<SensorHandle, SensorInfo>,
    last_timestamps: FastMap<SensorHandle, TimestampNs>,

    batch_capacity: usize,
    wake_up_scratch: Vec<SensorEvent>,
    non_wake_up_scratch: Vec<SensorEvent>,

    wake_lock_refcount: u32,
    wake_lock_acquired_at_ns: Option<TimestampNs>,
    wake_lock_timeout_ns: i64,

    stats: DispatchStats,
}

impl Default for SensorServiceEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SensorServiceEngine {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_BATCH_CAPACITY, DEFAULT_SENSOR_CAPACITY)
    }

    pub fn with_capacity(batch_capacity: usize, sensor_capacity: usize) -> Self {
        let batch_cap = batch_capacity.max(1);
        let sensor_cap = sensor_capacity.max(8);
        Self {
            mode: SensorServiceMode::Normal,
            white_listed_package: None,
            sensor_privacy_enabled: false,
            active_connections: fast_map(32),
            sensors: fast_map(sensor_cap),
            last_timestamps: fast_map(sensor_cap),
            batch_capacity: batch_cap,
            wake_up_scratch: Vec::with_capacity(batch_cap),
            non_wake_up_scratch: Vec::with_capacity(batch_cap),
            wake_lock_refcount: 0,
            wake_lock_acquired_at_ns: None,
            wake_lock_timeout_ns: DEFAULT_WAKE_LOCK_TIMEOUT_NS,
            stats: DispatchStats::default(),
        }
    }

    #[inline]
    pub const fn mode(&self) -> SensorServiceMode {
        self.mode
    }

    #[inline]
    pub fn white_listed_package(&self) -> Option<&str> {
        self.white_listed_package.as_deref()
    }

    pub fn set_mode(
        &mut self,
        mode: SensorServiceMode,
        white_listed_package: Option<&str>,
    ) -> SensorResult<()> {
        match mode {
            SensorServiceMode::Normal => {
                self.mode = SensorServiceMode::Normal;
                self.white_listed_package = None;
                Ok(())
            }
            SensorServiceMode::Restricted
            | SensorServiceMode::DataInjection
            | SensorServiceMode::ReplayDataInjection => {
                let pkg = white_listed_package
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                self.mode = mode;
                self.white_listed_package = pkg.map(str::to_owned);
                Ok(())
            }
        }
    }

    #[inline]
    pub fn set_sensor_privacy_enabled(&mut self, enabled: bool) {
        self.sensor_privacy_enabled = enabled;
    }

    #[inline]
    pub const fn is_sensor_privacy_enabled(&self) -> bool {
        self.sensor_privacy_enabled
    }

    #[inline]
    pub fn set_wake_lock_timeout_ns(&mut self, timeout_ns: i64) {
        self.wake_lock_timeout_ns = timeout_ns.max(1);
    }

    pub fn register_sensor(&mut self, handle: SensorHandle, info: SensorInfo) {
        self.sensors.insert(handle, info);
        self.last_timestamps.entry(handle).or_insert(0);
    }

    pub fn unregister_sensor(&mut self, handle: SensorHandle) -> Option<SensorInfo> {
        self.last_timestamps.remove(&handle);
        self.sensors.remove(&handle)
    }

    pub fn register_connection(
        &mut self,
        connection_id: u64,
        uid: Uid,
        package_name: impl Into<String>,
    ) -> SensorResult<()> {
        let pkg = package_name.into();
        if pkg.is_empty() {
            return Err(Status::BadValue);
        }
        self.active_connections.insert(
            connection_id,
            ConnectionRecord {
                uid,
                package_name: pkg,
            },
        );
        Ok(())
    }

    pub fn unregister_connection(&mut self, connection_id: u64) -> Option<ConnectionRecord> {
        self.active_connections.remove(&connection_id)
    }

    #[inline]
    pub fn active_connection_count(&self) -> usize {
        self.active_connections.len()
    }

    #[inline]
    pub fn is_package_allowed(&self, package_name: &str) -> bool {
        match self.mode {
            SensorServiceMode::Normal => true,
            SensorServiceMode::Restricted
            | SensorServiceMode::DataInjection
            | SensorServiceMode::ReplayDataInjection => {
                self.white_listed_package.as_deref() == Some(package_name)
            }
        }
    }

    #[inline]
    pub const fn wake_lock_refcount(&self) -> u32 {
        self.wake_lock_refcount
    }

    #[inline]
    pub const fn stats(&self) -> DispatchStats {
        self.stats
    }

    pub fn ack_wake_up_events(&mut self, ack_count: u32, sink: &mut impl EventSink) {
        if self.wake_lock_refcount == 0 || ack_count == 0 {
            return;
        }
        self.wake_lock_refcount = self.wake_lock_refcount.saturating_sub(ack_count);
        if self.wake_lock_refcount == 0 {
            self.wake_lock_acquired_at_ns = None;
            sink.release_wake_lock();
        }
    }

    pub fn check_wake_lock_timeout(
        &mut self,
        now_ns: TimestampNs,
        sink: &mut impl EventSink,
    ) -> bool {
        if self.wake_lock_refcount == 0 {
            return false;
        }
        let Some(acquired_at) = self.wake_lock_acquired_at_ns else {
            return false;
        };
        if now_ns.saturating_sub(acquired_at) >= self.wake_lock_timeout_ns {
            self.wake_lock_refcount = 0;
            self.wake_lock_acquired_at_ns = None;
            self.stats.wake_lock_timeouts += 1;
            sink.release_wake_lock();
            return true;
        }
        false
    }

    pub fn process_hal_events(
        &mut self,
        events: &[SensorEvent],
        sink: &mut impl EventSink,
    ) -> DispatchReport {
        self.process_events_internal(events, sink, false)
    }

    pub fn process_injected_events(
        &mut self,
        source_package: &str,
        events: &[SensorEvent],
        sink: &mut impl EventSink,
    ) -> SensorResult<DispatchReport> {
        if !self.mode.is_injection_mode() {
            return Err(Status::InvalidOperation);
        }
        if !self.is_package_allowed(source_package) {
            return Err(Status::PermissionDenied);
        }
        Ok(self.process_events_internal(events, sink, true))
    }

    pub fn dumpsys_formatter(&self) -> DumpsysFormatter<'_> {
        DumpsysFormatter {
            active_connections: self.active_connections.len(),
            mode: self.mode,
            white_listed_package: self.white_listed_package.as_deref(),
            sensor_privacy_enabled: self.sensor_privacy_enabled,
            total_events_dispatched: self.stats.total_events_dispatched,
            dropped_events: self.stats.dropped_events,
            wake_lock_refcount: self.wake_lock_refcount,
            stats: self.stats,
        }
    }

    pub fn dump_summary(&self) -> String {
        self.dumpsys_formatter().format()
    }

    fn restricted_mode_allows_dispatch(&self) -> bool {
        let Some(wl) = self.white_listed_package.as_deref() else {
            return false;
        };
        if self.active_connections.is_empty() {
            return true;
        }
        self.active_connections
            .values()
            .any(|conn| conn.package_name == wl)
    }

    #[inline]
    fn acquire_wake_lock_internal(
        &mut self,
        sink: &mut impl EventSink,
        now_ns: Option<TimestampNs>,
    ) {
        let was_zero = self.wake_lock_refcount == 0;
        self.wake_lock_refcount = self.wake_lock_refcount.saturating_add(1);
        if was_zero {
            self.wake_lock_acquired_at_ns = now_ns;
            sink.acquire_wake_lock();
        }
    }

    #[inline]
    fn release_one_wake_lock_internal(&mut self, sink: &mut impl EventSink) {
        if self.wake_lock_refcount == 0 {
            return;
        }
        self.wake_lock_refcount -= 1;
        if self.wake_lock_refcount == 0 {
            self.wake_lock_acquired_at_ns = None;
            sink.release_wake_lock();
        }
    }

    fn process_events_internal(
        &mut self,
        events: &[SensorEvent],
        sink: &mut impl EventSink,
        is_injected: bool,
    ) -> DispatchReport {
        let mut report = DispatchReport::default();
        if events.is_empty() {
            return report;
        }

        let restricted_allowed = match self.mode {
            SensorServiceMode::Restricted => self.restricted_mode_allows_dispatch(),
            _ => true,
        };

        for chunk in events.chunks(self.batch_capacity) {
            self.wake_up_scratch.clear();
            self.non_wake_up_scratch.clear();
            let mut latest_valid_ts: Option<TimestampNs> = None;

            for event in chunk {
                if event.timestamp > 0 {
                    latest_valid_ts = Some(match latest_valid_ts {
                        Some(prev) if prev >= event.timestamp => prev,
                        _ => event.timestamp,
                    });
                }

                if event.sensor_type == sensor_type::DYNAMIC_SENSOR_META {
                    sink.on_dynamic_sensor_meta(event);
                    self.stats.dynamic_sensor_meta_events += 1;
                    report.dynamic_sensor_metas += 1;
                    if sink.is_wake_up_sensor(event.sensor) {
                        self.wake_up_scratch.push(*event);
                    } else {
                        self.non_wake_up_scratch.push(*event);
                    }
                    continue;
                }

                if event.sensor_type == sensor_type::META_DATA {
                    if meta_data_what(event) == META_DATA_FLUSH_COMPLETE {
                        let target_handle = meta_data_target_sensor(event);
                        self.stats.flush_complete_events += 1;
                        report.flush_completes += 1;
                        if sink.is_wake_up_sensor(target_handle) {
                            self.wake_up_scratch.push(*event);
                        } else {
                            self.non_wake_up_scratch.push(*event);
                        }
                    } else {
                        self.stats.dropped_events += 1;
                        report.dropped += 1;
                    }
                    continue;
                }

                if self.sensor_privacy_enabled {
                    self.stats.dropped_events += 1;
                    self.stats.dropped_privacy += 1;
                    report.dropped += 1;
                    continue;
                }

                if !is_injected && self.mode.is_injection_mode() {
                    self.stats.dropped_events += 1;
                    self.stats.dropped_injection_mode += 1;
                    report.dropped += 1;
                    continue;
                }
                if self.mode == SensorServiceMode::Restricted && !restricted_allowed {
                    self.stats.dropped_events += 1;
                    self.stats.dropped_restricted += 1;
                    report.dropped += 1;
                    continue;
                }

                if event.timestamp <= 0 {
                    self.stats.dropped_events += 1;
                    self.stats.dropped_invalid_timestamp += 1;
                    report.dropped += 1;
                    continue;
                }

                if let Some(last_ts) = self.last_timestamps.get_mut(&event.sensor) {
                    if event.timestamp < *last_ts {
                        self.stats.dropped_events += 1;
                        self.stats.dropped_stale_timestamp += 1;
                        report.dropped += 1;
                        continue;
                    }
                    *last_ts = event.timestamp;
                } else if self.last_timestamps.len() < self.last_timestamps.capacity() {
                    self.last_timestamps.insert(event.sensor, event.timestamp);
                }

                if sink.is_wake_up_sensor(event.sensor) {
                    self.wake_up_scratch.push(*event);
                } else {
                    self.non_wake_up_scratch.push(*event);
                }
            }

            if let Some(now_ns) = latest_valid_ts {
                if self.check_wake_lock_timeout(now_ns, sink) {
                    report.wake_lock_timed_out = true;
                }
            }

            if !self.non_wake_up_scratch.is_empty() {
                let dispatched = sink.dispatch_events(&self.non_wake_up_scratch, false);
                self.stats.total_events_dispatched += dispatched as u64;
                report.dispatched_non_wake_up += dispatched;
            }

            if !self.wake_up_scratch.is_empty() {
                self.acquire_wake_lock_internal(sink, latest_valid_ts);
                let dispatched = sink.dispatch_events(&self.wake_up_scratch, true);
                if dispatched > 0 {
                    self.stats.total_events_dispatched += dispatched as u64;
                    report.dispatched_wake_up += dispatched;
                } else {
                    self.release_one_wake_lock_internal(sink);
                }
            }
        }

        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSink {
        wake_up_handles: Vec<SensorHandle>,
        wake_up_batches: Vec<Vec<SensorEvent>>,
        non_wake_up_batches: Vec<Vec<SensorEvent>>,
        dynamic_meta_events: Vec<SensorEvent>,
        wake_lock_acquires: u32,
        wake_lock_releases: u32,
        wake_lock_held: bool,
        accept_wake_up: bool,
    }

    impl MockSink {
        fn new(wake_up_handles: &[SensorHandle]) -> Self {
            Self {
                wake_up_handles: wake_up_handles.to_vec(),
                wake_up_batches: Vec::new(),
                non_wake_up_batches: Vec::new(),
                dynamic_meta_events: Vec::new(),
                wake_lock_acquires: 0,
                wake_lock_releases: 0,
                wake_lock_held: false,
                accept_wake_up: true,
            }
        }
    }

    impl EventSink for MockSink {
        fn is_wake_up_sensor(&self, handle: SensorHandle) -> bool {
            self.wake_up_handles.contains(&handle)
        }

        fn on_dynamic_sensor_meta(&mut self, event: &SensorEvent) {
            self.dynamic_meta_events.push(*event);
        }

        fn dispatch_events(&mut self, events: &[SensorEvent], is_wake_up: bool) -> usize {
            if is_wake_up {
                if !self.accept_wake_up {
                    return 0;
                }
                self.wake_up_batches.push(events.to_vec());
            } else {
                self.non_wake_up_batches.push(events.to_vec());
            }
            events.len()
        }

        fn acquire_wake_lock(&mut self) {
            self.wake_lock_acquires += 1;
            self.wake_lock_held = true;
        }

        fn release_wake_lock(&mut self) {
            self.wake_lock_releases += 1;
            self.wake_lock_held = false;
        }
    }

    fn make_event(sensor: SensorHandle, sensor_type: i32, timestamp: TimestampNs) -> SensorEvent {
        SensorEvent {
            sensor,
            sensor_type,
            timestamp,
            ..SensorEvent::default()
        }
    }

    fn make_flush_complete(target_sensor: SensorHandle) -> SensorEvent {
        let mut ev = SensorEvent {
            sensor: 0,
            sensor_type: sensor_type::META_DATA,
            timestamp: 0,
            ..SensorEvent::default()
        };
        ev.data[0] = f32::from_bits(META_DATA_FLUSH_COMPLETE as u32);
        ev.data[1] = f32::from_bits(target_sensor as u32);
        ev
    }

    #[test]
    fn test_batch_dispatch_and_stats() {
        let mut engine = SensorServiceEngine::new();
        let mut sink = MockSink::new(&[]);
        let events = [
            make_event(1, 1, 1_000),
            make_event(1, 1, 2_000),
            make_event(2, 4, 2_500),
        ];

        let r = engine.process_hal_events(&events, &mut sink);
        assert_eq!(r.dispatched_non_wake_up, 3);
        assert_eq!(r.dispatched_wake_up, 0);
        assert_eq!(engine.stats().total_events_dispatched, 3);
        assert!(!sink.wake_lock_held);
    }

    #[test]
    fn test_wake_up_split_and_wakelock_refcount() {
        let mut engine = SensorServiceEngine::new();
        let mut sink = MockSink::new(&[10]);
        let events = [
            make_event(1, 1, 1_000),
            make_event(10, 8, 2_000),
        ];

        let r = engine.process_hal_events(&events, &mut sink);
        assert_eq!(r.dispatched_non_wake_up, 1);
        assert_eq!(r.dispatched_wake_up, 1);
        assert_eq!(engine.wake_lock_refcount(), 1);
        assert!(sink.wake_lock_held);

        engine.ack_wake_up_events(1, &mut sink);
        assert_eq!(engine.wake_lock_refcount(), 0);
        assert!(!sink.wake_lock_held);
        assert_eq!(sink.wake_lock_releases, 1);
    }

    #[test]
    fn test_wake_lock_timeout_auto_release() {
        let mut engine = SensorServiceEngine::new();
        engine.set_wake_lock_timeout_ns(100_000);
        let mut sink = MockSink::new(&[10]);

        engine.process_hal_events(&[make_event(10, 8, 1_000)], &mut sink);
        assert!(sink.wake_lock_held);

        assert!(engine.check_wake_lock_timeout(200_000, &mut sink));
        assert!(!sink.wake_lock_held);
        assert_eq!(engine.stats().wake_lock_timeouts, 1);
    }

    #[test]
    fn test_privacy_drops_data_but_keeps_flush_and_dynamic_meta() {
        let mut engine = SensorServiceEngine::new();
        engine.set_sensor_privacy_enabled(true);
        let mut sink = MockSink::new(&[10]);

        let events = [
            make_event(1, 1, 1_000),
            make_flush_complete(10),
            make_event(99, sensor_type::DYNAMIC_SENSOR_META, 2_000),
        ];
        let r = engine.process_hal_events(&events, &mut sink);
        assert_eq!(r.dropped, 1);
        assert_eq!(r.flush_completes, 1);
        assert_eq!(r.dynamic_sensor_metas, 1);
        assert_eq!(sink.dynamic_meta_events.len(), 1);
        assert_eq!(engine.stats().dropped_privacy, 1);
    }

    #[test]
    fn test_restricted_mode_filtering() {
        let mut engine = SensorServiceEngine::new();
        engine.register_connection(1, 10001, "com.other.app").unwrap();
        engine
            .set_mode(SensorServiceMode::Restricted, Some("com.trusted.app"))
            .unwrap();
        let mut sink = MockSink::new(&[]);

        let r = engine.process_hal_events(&[make_event(1, 1, 1_000)], &mut sink);
        assert_eq!(r.dropped, 1);
        assert_eq!(engine.stats().dropped_restricted, 1);

        engine.register_connection(2, 10002, "com.trusted.app").unwrap();
        let r2 = engine.process_hal_events(&[make_event(1, 1, 2_000)], &mut sink);
        assert_eq!(r2.dispatched_non_wake_up, 1);
    }

    #[test]
    fn test_data_injection_mode() {
        let mut engine = SensorServiceEngine::new();
        engine
            .set_mode(SensorServiceMode::DataInjection, Some("com.injector"))
            .unwrap();
        let mut sink = MockSink::new(&[]);

        // Live HAL events suppressed in DataInjection mode.
        let r = engine.process_hal_events(&[make_event(1, 1, 1_000)], &mut sink);
        assert_eq!(r.dropped, 1);
        assert_eq!(engine.stats().dropped_injection_mode, 1);

        // Unauthorized injector rejected.
        assert_eq!(
            engine.process_injected_events("com.evil", &[make_event(1, 1, 2_000)], &mut sink),
            Err(Status::PermissionDenied)
        );

        // Whitelisted injector succeeds.
        let r2 = engine
            .process_injected_events("com.injector", &[make_event(1, 1, 2_000)], &mut sink)
            .unwrap();
        assert_eq!(r2.dispatched_non_wake_up, 1);
    }

    #[test]
    fn test_invalid_and_stale_timestamp_dropped() {
        let mut engine = SensorServiceEngine::new();
        engine.register_sensor(1, SensorInfo::default());
        let mut sink = MockSink::new(&[]);

        let events = [
            make_event(1, 1, 0),
            make_event(1, 1, 5_000),
            make_event(1, 1, 4_000),
            make_event(1, 1, 6_000),
        ];
        let r = engine.process_hal_events(&events, &mut sink);
        assert_eq!(r.dispatched_non_wake_up, 2);
        assert_eq!(engine.stats().dropped_invalid_timestamp, 1);
        assert_eq!(engine.stats().dropped_stale_timestamp, 1);
    }

    #[test]
    fn test_dump_summary_contains_key_fields() {
        let mut engine = SensorServiceEngine::new();
        engine
            .set_mode(SensorServiceMode::Restricted, Some("com.sys.test"))
            .unwrap();
        engine.register_connection(1, 1000, "com.sys.test").unwrap();
        let dump = engine.dump_summary();
        assert!(dump.contains("mode: RESTRICTED"));
        assert!(dump.contains("white_listed_package: com.sys.test"));
        assert!(dump.contains("active_connections: 1"));
    }
}
