//! Zero-allocation sensor event ring buffers, recent event logging, and
//! dumpsys formatting utilities for Android SensorService.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::types::{SensorEvent, SensorHandle, TimestampNs};

pub const LOG_SIZE_NORMAL: usize = 10;
pub const LOG_SIZE_LARGE: usize = 30;

#[derive(Clone, Debug)]
pub struct RingBuffer<T: Copy + Default, const N: usize> {
    buf: [T; N],
    write_pos: usize,
    len: usize,
}

impl<T: Copy + Default, const N: usize> Default for RingBuffer<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> RingBuffer<T, N> {
    #[inline]
    pub fn new() -> Self {
        Self {
            buf: [T::default(); N],
            write_pos: 0,
            len: 0,
        }
    }

    #[inline(always)]
    const fn wrap_index(idx: usize) -> usize {
        if N == 0 {
            0
        } else if N.is_power_of_two() {
            idx & (N - 1)
        } else {
            idx % N
        }
    }

    #[inline]
    pub fn push(&mut self, item: T) {
        if N == 0 {
            return;
        }
        self.buf[self.write_pos] = item;
        self.write_pos = Self::wrap_index(self.write_pos + 1);
        if self.len < N {
            self.len += 1;
        }
    }

    #[inline]
    pub fn latest(&self) -> Option<&T> {
        if self.len == 0 || N == 0 {
            return None;
        }
        let idx = if self.write_pos == 0 {
            N - 1
        } else {
            self.write_pos - 1
        };
        Some(&self.buf[idx])
    }

    #[inline]
    pub fn latest_mut(&mut self) -> Option<&mut T> {
        if self.len == 0 || N == 0 {
            return None;
        }
        let idx = if self.write_pos == 0 {
            N - 1
        } else {
            self.write_pos - 1
        };
        Some(&mut self.buf[idx])
    }

    #[inline]
    pub fn iter(&self) -> RingBufferIter<'_, T, N> {
        let oldest = if self.len < N { 0 } else { self.write_pos };
        RingBufferIter {
            buf: &self.buf,
            front: oldest,
            remaining: self.len,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len == N
    }
}

pub struct RingBufferIter<'a, T: Copy + Default, const N: usize> {
    buf: &'a [T; N],
    front: usize,
    remaining: usize,
}

impl<'a, T: Copy + Default, const N: usize> Iterator for RingBufferIter<'a, T, N> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || N == 0 {
            return None;
        }
        let item = &self.buf[self.front];
        self.front = RingBuffer::<T, N>::wrap_index(self.front + 1);
        self.remaining -= 1;
        Some(item)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<T: Copy + Default, const N: usize> ExactSizeIterator for RingBufferIter<'_, T, N> {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<T: Copy + Default, const N: usize> DoubleEndedIterator for RingBufferIter<'_, T, N> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || N == 0 {
            return None;
        }
        self.remaining -= 1;
        let back = RingBuffer::<T, N>::wrap_index(self.front + self.remaining);
        Some(&self.buf[back])
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct LoggedEvent {
    pub wall_time_ns: TimestampNs,
    pub event: SensorEvent,
}

#[derive(Clone, Debug)]
enum EventStorage {
    Normal(RingBuffer<LoggedEvent, LOG_SIZE_NORMAL>),
    Large(RingBuffer<LoggedEvent, LOG_SIZE_LARGE>),
}

#[derive(Clone, Debug)]
pub struct RecentEventLogger {
    sensor_type: i32,
    storage: EventStorage,
    last_event_valid: bool,
}

impl RecentEventLogger {
    #[inline]
    pub fn new(sensor_type: i32) -> Self {
        Self::new_with_large_buffer(sensor_type, Self::uses_large_buffer(sensor_type))
    }

    #[inline]
    pub fn new_with_large_buffer(sensor_type: i32, use_large: bool) -> Self {
        let storage = if use_large {
            EventStorage::Large(RingBuffer::new())
        } else {
            EventStorage::Normal(RingBuffer::new())
        };
        Self {
            sensor_type,
            storage,
            last_event_valid: false,
        }
    }

    #[inline]
    pub const fn uses_large_buffer(sensor_type: i32) -> bool {
        matches!(
            sensor_type,
            5 | 8 | 17 | 18 | 19 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 29 | 30 | 31 | 34 | 36
        )
    }

    #[inline]
    pub fn add_event(&mut self, event: &SensorEvent) {
        self.add_event_with_wall_time(event, SensorServiceUtils::wall_time_ns());
    }

    #[inline]
    pub fn add_event_with_wall_time(&mut self, event: &SensorEvent, wall_time_ns: TimestampNs) {
        let entry = LoggedEvent {
            wall_time_ns,
            event: *event,
        };
        match &mut self.storage {
            EventStorage::Normal(rb) => rb.push(entry),
            EventStorage::Large(rb) => rb.push(entry),
        }
        self.last_event_valid = true;
    }

    #[inline]
    pub fn populate_last_event(&self, out: &mut SensorEvent) -> bool {
        if !self.last_event_valid {
            return false;
        }
        let latest = match &self.storage {
            EventStorage::Normal(rb) => rb.latest(),
            EventStorage::Large(rb) => rb.latest(),
        };
        match latest {
            Some(entry) => {
                *out = entry.event;
                true
            }
            None => false,
        }
    }

    #[inline]
    pub fn set_last_event_as_stale(&mut self) {
        self.last_event_valid = false;
    }

    #[inline]
    pub const fn is_last_event_stale(&self) -> bool {
        !self.last_event_valid
    }

    #[inline]
    pub const fn len(&self) -> usize {
        match &self.storage {
            EventStorage::Normal(rb) => rb.len(),
            EventStorage::Large(rb) => rb.len(),
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        match &self.storage {
            EventStorage::Normal(rb) => rb.capacity(),
            EventStorage::Large(rb) => rb.capacity(),
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn sensor_type(&self) -> i32 {
        self.sensor_type
    }

    #[inline]
    pub fn clear(&mut self) {
        match &mut self.storage {
            EventStorage::Normal(rb) => rb.clear(),
            EventStorage::Large(rb) => rb.clear(),
        }
        self.last_event_valid = false;
    }

    pub fn dump(&self, sensor_name: &str) -> String {
        let count = self.len();
        let mut out = String::with_capacity(64 + count * 96);

        if count == 0 {
            let _ = writeln!(out, "{sensor_name}: last 0 events");
            return out;
        }

        let stale_suffix = if self.last_event_valid { "" } else { " (stale)" };
        let _ = writeln!(out, "{sensor_name}: last {count} events{stale_suffix}");

        let mut format_entry = |idx: usize, entry: &LoggedEvent| {
            let _ = write!(
                out,
                "\t{:>2} (ts={:.9}s, wall=",
                idx + 1,
                entry.event.timestamp as f64 * 1e-9
            );
            SensorServiceUtils::format_wall_time_utc(entry.wall_time_ns, &mut out);
            out.push_str(") ");
            SensorServiceUtils::format_sensor_event(&entry.event, &mut out);
            out.push('\n');
        };

        match &self.storage {
            EventStorage::Normal(rb) => {
                for (i, entry) in rb.iter().enumerate() {
                    format_entry(i, entry);
                }
            }
            EventStorage::Large(rb) => {
                for (i, entry) in rb.iter().enumerate() {
                    format_entry(i, entry);
                }
            }
        }

        out
    }
}

#[inline]
pub fn elapsed_realtime_ns() -> TimestampNs {
    SensorServiceUtils::elapsed_realtime_ns()
}

#[inline]
pub const fn event_value_count(sensor_type: i32) -> usize {
    SensorServiceUtils::event_value_count(sensor_type)
}

pub struct SensorServiceUtils;

impl SensorServiceUtils {
    #[inline]
    pub fn elapsed_realtime_ns() -> TimestampNs {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            use std::ffi::{c_int, c_long};

            const CLOCK_BOOTTIME: c_int = 7;

            #[repr(C)]
            struct Timespec {
                tv_sec: c_long,
                tv_nsec: c_long,
            }

            unsafe extern "C" {
                fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
            }

            let mut ts = Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            let rc = unsafe { clock_gettime(CLOCK_BOOTTIME, &mut ts) };
            if rc == 0 {
                return (ts.tv_sec as i64)
                    .saturating_mul(1_000_000_000)
                    .saturating_add(ts.tv_nsec as i64);
            }
        }

        Self::fallback_monotonic_ns()
    }

    #[inline]
    fn fallback_monotonic_ns() -> TimestampNs {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        let elapsed = EPOCH.get_or_init(Instant::now).elapsed();
        elapsed.as_nanos().min(i64::MAX as u128) as TimestampNs
    }

    #[inline]
    pub fn wall_time_ns() -> TimestampNs {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos().min(i64::MAX as u128) as TimestampNs,
            Err(_) => 0,
        }
    }

    #[inline]
    pub const fn event_value_count(sensor_type: i32) -> usize {
        match sensor_type {
            5 | 6 | 7 | 8 | 12 | 13 | 17 | 18 | 19 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 29
            | 30 | 31 | 34 | 36 => 1,
            32 | 42 => 2,
            1 | 2 | 3 | 4 | 9 | 10 => 3,
            15 => 4,
            11 | 20 => 5,
            14 | 16 | 35 | 37 | 38 | 39 => 6,
            40 | 41 => 9,
            28 => 15,
            33 => 16,
            _ => 3,
        }
    }

    #[inline]
    pub const fn is_u64_sensor_type(sensor_type: i32) -> bool {
        sensor_type == 19
    }

    pub fn format_wall_time_utc(wall_time_ns: TimestampNs, out: &mut String) {
        let total_ms = if wall_time_ns <= 0 {
            0u64
        } else {
            (wall_time_ns as u64) / 1_000_000
        };
        let ms = total_ms % 1_000;
        let total_secs = total_ms / 1_000;
        let secs = total_secs % 60;
        let mins = (total_secs / 60) % 60;
        let hours = (total_secs / 3_600) % 24;
        let _ = write!(out, "{hours:02}:{mins:02}:{secs:02}.{ms:03}");
    }

    pub fn format_sensor_event(event: &SensorEvent, out: &mut String) {
        if Self::is_u64_sensor_type(event.sensor_type) {
            let _ = write!(out, "{},", event.u64_data[0]);
            return;
        }
        let count = Self::event_value_count(event.sensor_type).min(event.data.len());
        for (i, val) in event.data[..count].iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{val:.2}");
        }
    }

    pub fn format_dumpsys_header(
        handle: SensorHandle,
        name: &str,
        event_count: usize,
        out: &mut String,
    ) {
        let _ = writeln!(out, "{name} (handle=0x{handle:08x}): {event_count} events");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_event(
        sensor: SensorHandle,
        sensor_type: i32,
        timestamp: TimestampNs,
        x: f32,
    ) -> SensorEvent {
        let mut ev = SensorEvent::default();
        ev.sensor = sensor;
        ev.sensor_type = sensor_type;
        ev.timestamp = timestamp;
        ev.data[0] = x;
        ev.data[1] = x + 1.0;
        ev.data[2] = x + 2.0;
        ev
    }

    #[test]
    fn ring_buffer_empty_and_basic_push() {
        let mut rb = RingBuffer::<u32, 4>::new();
        assert!(rb.is_empty());
        assert!(!rb.is_full());
        assert_eq!(rb.len(), 0);
        assert_eq!(rb.capacity(), 4);
        assert_eq!(rb.latest(), None);
        assert_eq!(rb.iter().count(), 0);

        rb.push(10);
        rb.push(20);
        assert!(!rb.is_empty());
        assert_eq!(rb.len(), 2);
        assert_eq!(rb.latest(), Some(&20));
        let items: Vec<u32> = rb.iter().copied().collect();
        assert_eq!(items, vec![10, 20]);
    }

    #[test]
    fn ring_buffer_power_of_two_wraparound_oldest_to_newest() {
        let mut rb = RingBuffer::<u32, 4>::new();
        for v in 1..=7 {
            rb.push(v);
        }
        assert!(rb.is_full());
        assert_eq!(rb.len(), 4);
        assert_eq!(rb.latest(), Some(&7));
        let items: Vec<u32> = rb.iter().copied().collect();
        assert_eq!(items, vec![4, 5, 6, 7]);
    }

    #[test]
    fn ring_buffer_non_power_of_two_wraparound_oldest_to_newest() {
        let mut rb = RingBuffer::<u32, 10>::new();
        for v in 0..25 {
            rb.push(v);
        }
        assert!(rb.is_full());
        assert_eq!(rb.len(), 10);
        assert_eq!(rb.latest(), Some(&24));
        let items: Vec<u32> = rb.iter().copied().collect();
        assert_eq!(items, (15..25).collect::<Vec<u32>>());
    }

    #[test]
    fn ring_buffer_double_ended_iter_and_exact_size() {
        let mut rb = RingBuffer::<u32, 4>::new();
        for v in 1..=6 {
            rb.push(v);
        }
        let mut it = rb.iter();
        assert_eq!(it.len(), 4);
        assert_eq!(it.next(), Some(&3));
        assert_eq!(it.next_back(), Some(&6));
        assert_eq!(it.len(), 2);
        assert_eq!(it.next(), Some(&4));
        assert_eq!(it.next_back(), Some(&5));
        assert_eq!(it.next(), None);
        assert_eq!(it.next_back(), None);
    }

    #[test]
    fn ring_buffer_clear_resets_state() {
        let mut rb = RingBuffer::<u32, 4>::new();
        for v in 1..=5 {
            rb.push(v);
        }
        rb.clear();
        assert!(rb.is_empty());
        assert_eq!(rb.len(), 0);
        assert_eq!(rb.latest(), None);
        assert_eq!(rb.iter().count(), 0);

        rb.push(99);
        assert_eq!(rb.len(), 1);
        assert_eq!(rb.latest(), Some(&99));
        let items: Vec<u32> = rb.iter().copied().collect();
        assert_eq!(items, vec![99]);
    }

    #[test]
    fn recent_event_logger_capacities_normal_and_large() {
        let accel = RecentEventLogger::new(1);
        assert_eq!(accel.capacity(), LOG_SIZE_NORMAL);
        assert_eq!(accel.sensor_type(), 1);

        let sig_motion = RecentEventLogger::new(17);
        assert_eq!(sig_motion.capacity(), LOG_SIZE_LARGE);

        let prox = RecentEventLogger::new(8);
        assert_eq!(prox.capacity(), LOG_SIZE_LARGE);

        let explicit = RecentEventLogger::new_with_large_buffer(1, true);
        assert_eq!(explicit.capacity(), LOG_SIZE_LARGE);
    }

    #[test]
    fn recent_event_logger_populate_last_event_and_stale() {
        let mut logger = RecentEventLogger::new(1);
        let mut out = SensorEvent::default();

        assert!(!logger.populate_last_event(&mut out));
        assert!(logger.is_last_event_stale());

        let ev1 = make_event(7, 1, 1_000_000_000, 9.81);
        logger.add_event_with_wall_time(&ev1, 1_700_000_000_000_000_000);
        assert!(!logger.is_last_event_stale());
        assert!(logger.populate_last_event(&mut out));
        assert_eq!(out.sensor, 7);
        assert_eq!(out.timestamp, 1_000_000_000);
        assert!((out.data[0] - 9.81).abs() < 1e-5);

        logger.set_last_event_as_stale();
        assert!(logger.is_last_event_stale());
        assert_eq!(logger.len(), 1);
        let mut sentinel = make_event(99, 1, 42, -1.0);
        assert!(!logger.populate_last_event(&mut sentinel));
        assert_eq!(sentinel.sensor, 99);

        let ev2 = make_event(7, 1, 2_000_000_000, 1.25);
        logger.add_event_with_wall_time(&ev2, 1_700_000_001_000_000_000);
        assert!(!logger.is_last_event_stale());
        assert!(logger.populate_last_event(&mut out));
        assert_eq!(out.timestamp, 2_000_000_000);
        assert!((out.data[0] - 1.25).abs() < 1e-5);
    }

    #[test]
    fn recent_event_logger_dump_float_and_stale_marker() {
        let mut logger = RecentEventLogger::new(1);
        let empty_dump = logger.dump("Accelerometer");
        assert!(empty_dump.contains("Accelerometer: last 0 events"));

        for i in 0..12 {
            let ev = make_event(1, 1, (i + 1) * 1_000_000_000, i as f32);
            logger.add_event_with_wall_time(&ev, (i as i64) * 1_000_000_000);
        }
        assert_eq!(logger.len(), LOG_SIZE_NORMAL);

        logger.set_last_event_as_stale();
        let dump = logger.dump("Accelerometer");
        assert!(dump.contains("Accelerometer: last 10 events (stale)"));
        assert!(dump.contains(" 1 (ts=3.000000000s, wall=00:00:02.000) 2.00, 3.00, 4.00"));
        assert!(dump.contains("10 (ts=12.000000000s, wall=00:00:11.000) 11.00, 12.00, 13.00"));
    }

    #[test]
    fn recent_event_logger_dump_step_counter_u64() {
        let mut logger = RecentEventLogger::new(19);
        assert_eq!(logger.capacity(), LOG_SIZE_LARGE);

        let mut ev = SensorEvent::default();
        ev.sensor = 5;
        ev.sensor_type = 19;
        ev.timestamp = 5_500_000_000;
        ev.u64_data[0] = 12345;

        logger.add_event_with_wall_time(&ev, 3_661_234_000_000);
        let dump = logger.dump("Step Counter");
        assert!(dump.contains("Step Counter: last 1 events"));
        assert!(dump.contains("wall=01:01:01.234) 12345,"));
    }

    #[test]
    fn utils_event_value_count_and_dumpsys_header() {
        assert_eq!(event_value_count(1), 3);
        assert_eq!(event_value_count(5), 1);
        assert_eq!(event_value_count(11), 5);
        assert_eq!(event_value_count(14), 6);
        assert_eq!(event_value_count(15), 4);
        assert_eq!(event_value_count(28), 15);
        assert_eq!(event_value_count(33), 16);
        assert_eq!(event_value_count(40), 9);
        assert_eq!(event_value_count(65536), 3);

        let mut header = String::new();
        SensorServiceUtils::format_dumpsys_header(0x2a, "Gyro", 10, &mut header);
        assert_eq!(header, "Gyro (handle=0x0000002a): 10 events\n");
    }

    #[test]
    fn utils_elapsed_realtime_ns_is_monotonic() {
        let t1 = elapsed_realtime_ns();
        let t2 = elapsed_realtime_ns();
        assert!(t1 >= 0);
        assert!(t2 >= t1);
    }
}
