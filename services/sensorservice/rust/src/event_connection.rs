//! Per-client sensor event connection, BitTube transport, bounded event caching,
//! wake-up acknowledgment accounting, flush-complete tracking, and rate decimation.

use std::collections::VecDeque;

use crate::types::{fast_map, FastMap, Pid, SensorEvent, SensorHandle, TimestampNs, Uid};

pub const MAX_EVENT_CACHE_SIZE: usize = 1024;
pub const DEFAULT_SCRATCH_CAPACITY: usize = 64;
pub const DEFAULT_SOCKET_BUFFER_SIZE: usize = 4 * 1024;
pub const SENSOR_TYPE_META_DATA: i32 = 0;
pub const META_DATA_FLUSH_COMPLETE: u64 = 1;

pub const EAGAIN: isize = 11;
pub const EPIPE: isize = 32;
pub const ECONNRESET: isize = 104;

pub trait BitTubeTransport {
    fn send_events(&mut self, events: &[SensorEvent]) -> isize;
    fn recv_ack(&mut self) -> Option<u32>;
}

#[cfg(target_os = "linux")]
pub struct LinuxBitTube {
    send_fd: std::os::fd::RawFd,
    recv_fd: std::os::fd::RawFd,
}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::{c_int, c_void};

    pub const AF_UNIX: c_int = 1;
    pub const SOCK_SEQPACKET: c_int = 5;
    pub const SOCK_NONBLOCK: c_int = 0o4000;
    pub const SOCK_CLOEXEC: c_int = 0o2000000;
    pub const SOL_SOCKET: c_int = 1;
    pub const SO_SNDBUF: c_int = 7;
    pub const SO_RCVBUF: c_int = 8;
    pub const MSG_DONTWAIT: c_int = 0x40;
    pub const MSG_NOSIGNAL: c_int = 0x4000;
    pub const EINTR: c_int = 4;

    unsafe extern "C" {
        pub fn socketpair(domain: c_int, ty: c_int, protocol: c_int, sv: *mut c_int) -> c_int;
        pub fn setsockopt(
            sockfd: c_int,
            level: c_int,
            optname: c_int,
            optval: *const c_void,
            optlen: u32,
        ) -> c_int;
        pub fn send(sockfd: c_int, buf: *const c_void, len: usize, flags: c_int) -> isize;
        pub fn recv(sockfd: c_int, buf: *mut c_void, len: usize, flags: c_int) -> isize;
        pub fn close(fd: c_int) -> c_int;
    }
}

#[cfg(target_os = "linux")]
impl LinuxBitTube {
    const MIN_SOCKET_BUFFER_SIZE: usize = 4 * 1024;
    const MAX_SOCKET_BUFFER_SIZE: usize = 256 * 1024;

    pub fn new(buffer_size: usize) -> std::io::Result<Self> {
        let mut fds = [-1 as std::ffi::c_int; 2];
        let rc = unsafe {
            sys::socketpair(
                sys::AF_UNIX,
                sys::SOCK_SEQPACKET | sys::SOCK_NONBLOCK | sys::SOCK_CLOEXEC,
                0,
                fds.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }

        let tube = Self {
            send_fd: fds[0],
            recv_fd: fds[1],
        };

        let clamped = buffer_size.clamp(Self::MIN_SOCKET_BUFFER_SIZE, Self::MAX_SOCKET_BUFFER_SIZE)
            as std::ffi::c_int;
        let optlen = std::mem::size_of::<std::ffi::c_int>() as u32;

        unsafe {
            let val_ptr = &clamped as *const std::ffi::c_int as *const std::ffi::c_void;
            sys::setsockopt(tube.send_fd, sys::SOL_SOCKET, sys::SO_SNDBUF, val_ptr, optlen);
            sys::setsockopt(tube.send_fd, sys::SOL_SOCKET, sys::SO_RCVBUF, val_ptr, optlen);
            sys::setsockopt(tube.recv_fd, sys::SOL_SOCKET, sys::SO_SNDBUF, val_ptr, optlen);
            sys::setsockopt(tube.recv_fd, sys::SOL_SOCKET, sys::SO_RCVBUF, val_ptr, optlen);
        }

        Ok(tube)
    }

    pub fn with_default_size() -> std::io::Result<Self> {
        Self::new(DEFAULT_SOCKET_BUFFER_SIZE)
    }

    #[inline]
    pub fn send_fd(&self) -> std::os::fd::RawFd {
        self.send_fd
    }

    #[inline]
    pub fn recv_fd(&self) -> std::os::fd::RawFd {
        self.recv_fd
    }

    pub fn take_recv_fd(&mut self) -> Option<std::os::fd::RawFd> {
        if self.recv_fd < 0 {
            None
        } else {
            let fd = self.recv_fd;
            self.recv_fd = -1;
            Some(fd)
        }
    }

    pub fn send_ack_from_client(&self, count: u32) -> std::io::Result<()> {
        if self.recv_fd < 0 {
            return Err(std::io::Error::from_raw_os_error(EPIPE as i32));
        }
        let size = std::mem::size_of::<u32>();
        loop {
            let ret = unsafe {
                sys::send(
                    self.recv_fd,
                    &count as *const u32 as *const std::ffi::c_void,
                    size,
                    sys::MSG_DONTWAIT | sys::MSG_NOSIGNAL,
                )
            };
            if ret == size as isize {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(sys::EINTR) {
                continue;
            }
            return Err(err);
        }
    }
}

#[cfg(target_os = "linux")]
impl BitTubeTransport for LinuxBitTube {
    fn send_events(&mut self, events: &[SensorEvent]) -> isize {
        if events.is_empty() {
            return 0;
        }
        if self.send_fd < 0 {
            return -EPIPE;
        }
        let event_size = std::mem::size_of::<SensorEvent>();
        if event_size == 0 {
            return 0;
        }
        let byte_len = match events.len().checked_mul(event_size) {
            Some(n) => n,
            None => return -EAGAIN,
        };

        loop {
            let ret = unsafe {
                sys::send(
                    self.send_fd,
                    events.as_ptr() as *const std::ffi::c_void,
                    byte_len,
                    sys::MSG_DONTWAIT | sys::MSG_NOSIGNAL,
                )
            };
            if ret >= 0 {
                return (ret as usize / event_size) as isize;
            }
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(EPIPE as i32);
            if err == sys::EINTR {
                continue;
            }
            return -(err as isize);
        }
    }

    fn recv_ack(&mut self) -> Option<u32> {
        if self.send_fd < 0 {
            return None;
        }
        let mut ack: u32 = 0;
        let size = std::mem::size_of::<u32>();
        loop {
            let ret = unsafe {
                sys::recv(
                    self.send_fd,
                    &mut ack as *mut u32 as *mut std::ffi::c_void,
                    size,
                    sys::MSG_DONTWAIT | sys::MSG_NOSIGNAL,
                )
            };
            if ret == size as isize {
                return Some(ack);
            }
            if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(sys::EINTR) {
                continue;
            }
            return None;
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxBitTube {
    fn drop(&mut self) {
        unsafe {
            if self.send_fd >= 0 {
                sys::close(self.send_fd);
                self.send_fd = -1;
            }
            if self.recv_fd >= 0 {
                sys::close(self.recv_fd);
                self.recv_fd = -1;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FlushInfo {
    pub pending_flush_events: u32,
    pub first_flush_pending: bool,
    pub min_period_ns: TimestampNs,
    pub last_sent_ts: TimestampNs,
}

impl FlushInfo {
    #[inline]
    pub const fn new(min_period_ns: TimestampNs) -> Self {
        Self {
            pending_flush_events: 0,
            first_flush_pending: false,
            min_period_ns,
            last_sent_ts: 0,
        }
    }
}

#[inline]
fn flush_complete_target(ev: &SensorEvent) -> Option<SensorHandle> {
    if ev.sensor_type != SENSOR_TYPE_META_DATA {
        return None;
    }
    if ev.sensor != 0 {
        return Some(ev.sensor);
    }
    if ev.u64_data[0] == META_DATA_FLUSH_COMPLETE && ev.u64_data[1] != 0 {
        return Some(ev.u64_data[1] as SensorHandle);
    }
    None
}

pub struct SensorEventConnection<T: BitTubeTransport> {
    uid: Uid,
    pid: Pid,
    package_name: String,
    transport: T,
    sensor_info: FastMap<SensorHandle, FlushInfo>,
    event_cache: VecDeque<SensorEvent>,
    scratch: Vec<SensorEvent>,
    wake_up_events_sent: u64,
    wake_up_acks_received: u64,
    dropped_events: u64,
    dead: bool,
}

impl<T: BitTubeTransport> SensorEventConnection<T> {
    pub fn new(uid: Uid, pid: Pid, package_name: impl Into<String>, transport: T) -> Self {
        Self {
            uid,
            pid,
            package_name: package_name.into(),
            transport,
            sensor_info: fast_map(8),
            event_cache: VecDeque::new(),
            scratch: Vec::with_capacity(DEFAULT_SCRATCH_CAPACITY),
            wake_up_events_sent: 0,
            wake_up_acks_received: 0,
            dropped_events: 0,
            dead: false,
        }
    }

    #[inline]
    pub fn uid(&self) -> Uid {
        self.uid
    }

    #[inline]
    pub fn pid(&self) -> Pid {
        self.pid
    }

    #[inline]
    pub fn package_name(&self) -> &str {
        &self.package_name
    }

    #[inline]
    pub fn is_dead(&self) -> bool {
        self.dead
    }

    #[inline]
    pub fn cache_len(&self) -> usize {
        self.event_cache.len()
    }

    #[inline]
    pub fn dropped_events(&self) -> u64 {
        self.dropped_events
    }

    #[inline]
    pub fn transport(&self) -> &T {
        &self.transport
    }

    #[inline]
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    #[inline]
    pub fn is_capped_for_uid(_uid: Uid, active_for_uid: usize, max_per_uid: usize) -> bool {
        active_for_uid >= max_per_uid
    }

    pub fn add_sensor(&mut self, handle: SensorHandle, min_period_ns: TimestampNs) -> bool {
        if let Some(info) = self.sensor_info.get_mut(&handle) {
            info.min_period_ns = min_period_ns;
            false
        } else {
            self.sensor_info.insert(handle, FlushInfo::new(min_period_ns));
            true
        }
    }

    pub fn set_min_period_ns(&mut self, handle: SensorHandle, min_period_ns: TimestampNs) -> bool {
        if let Some(info) = self.sensor_info.get_mut(&handle) {
            info.min_period_ns = min_period_ns;
            true
        } else {
            false
        }
    }

    pub fn remove_sensor(&mut self, handle: SensorHandle) -> Option<FlushInfo> {
        self.sensor_info.remove(&handle)
    }

    #[inline]
    pub fn has_sensor(&self, handle: SensorHandle) -> bool {
        self.sensor_info.contains_key(&handle)
    }

    #[inline]
    pub fn sensor_info(&self, handle: SensorHandle) -> Option<&FlushInfo> {
        self.sensor_info.get(&handle)
    }

    #[inline]
    pub fn active_sensor_count(&self) -> usize {
        self.sensor_info.len()
    }

    pub fn set_first_flush_pending(&mut self, handle: SensorHandle, pending: bool) -> bool {
        if let Some(info) = self.sensor_info.get_mut(&handle) {
            info.first_flush_pending = pending;
            true
        } else {
            false
        }
    }

    pub fn add_pending_flush(&mut self, handle: SensorHandle) -> bool {
        if let Some(info) = self.sensor_info.get_mut(&handle) {
            info.pending_flush_events = info.pending_flush_events.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn count_flush_complete_events_locked(&self, events: &[SensorEvent]) -> usize {
        events
            .iter()
            .filter(|ev| flush_complete_target(ev).is_some())
            .count()
    }

    #[inline]
    pub fn wake_up_events_sent(&self) -> u64 {
        self.wake_up_events_sent
    }

    #[inline]
    pub fn wake_up_acks_received(&self) -> u64 {
        self.wake_up_acks_received
    }

    #[inline]
    pub fn pending_wake_up_acks(&self) -> u64 {
        self.wake_up_events_sent
            .saturating_sub(self.wake_up_acks_received)
    }

    #[inline]
    pub fn has_pending_wake_up_acks(&self) -> bool {
        self.pending_wake_up_acks() > 0
    }

    pub fn ack_received(&mut self, count: u32) -> u64 {
        self.wake_up_acks_received = self
            .wake_up_acks_received
            .saturating_add(count as u64)
            .min(self.wake_up_events_sent);
        self.pending_wake_up_acks()
    }

    pub fn poll_acks(&mut self) -> u32 {
        let mut total: u32 = 0;
        while let Some(count) = self.transport.recv_ack() {
            total = total.saturating_add(count);
            self.ack_received(count);
        }
        total
    }

    pub fn send_events(
        &mut self,
        events: &[SensorEvent],
        is_wake_up: impl Fn(SensorHandle) -> bool,
    ) -> usize {
        if self.dead {
            return 0;
        }

        self.scratch.clear();

        for ev in events {
            if let Some(target_handle) = flush_complete_target(ev) {
                if let Some(info) = self.sensor_info.get_mut(&target_handle) {
                    if info.first_flush_pending {
                        info.first_flush_pending = false;
                    } else if info.pending_flush_events > 0 {
                        info.pending_flush_events -= 1;
                        self.scratch.push(*ev);
                    }
                }
                continue;
            }

            let Some(info) = self.sensor_info.get_mut(&ev.sensor) else {
                continue;
            };

            if info.min_period_ns > 0 && info.last_sent_ts != 0 {
                if ev.timestamp.saturating_sub(info.last_sent_ts) < info.min_period_ns {
                    continue;
                }
            }

            info.last_sent_ts = ev.timestamp;
            self.scratch.push(*ev);
        }

        if !self.event_cache.is_empty() {
            for ev in self.scratch.drain(..) {
                Self::enqueue_bounded(&mut self.event_cache, &mut self.dropped_events, ev);
            }

            let slice = self.event_cache.make_contiguous();
            let ret = self.transport.send_events(slice);
            if ret > 0 {
                let sent = (ret as usize).min(self.event_cache.len());
                for ev in self.event_cache.drain(..sent) {
                    if ev.sensor_type != SENSOR_TYPE_META_DATA && is_wake_up(ev.sensor) {
                        self.wake_up_events_sent = self.wake_up_events_sent.saturating_add(1);
                    }
                }
                return sent;
            }
            if ret == 0 || ret == -EAGAIN {
                return 0;
            }
            self.dead = true;
            self.dropped_events = self
                .dropped_events
                .saturating_add(self.event_cache.len() as u64);
            self.event_cache.clear();
            return 0;
        }

        if self.scratch.is_empty() {
            return 0;
        }

        let ret = self.transport.send_events(&self.scratch);
        if ret > 0 {
            let sent = (ret as usize).min(self.scratch.len());
            for ev in &self.scratch[..sent] {
                if ev.sensor_type != SENSOR_TYPE_META_DATA && is_wake_up(ev.sensor) {
                    self.wake_up_events_sent = self.wake_up_events_sent.saturating_add(1);
                }
            }
            if sent < self.scratch.len() {
                for ev in self.scratch.drain(sent..) {
                    Self::enqueue_bounded(&mut self.event_cache, &mut self.dropped_events, ev);
                }
            }
            return sent;
        }
        if ret == 0 || ret == -EAGAIN {
            for ev in self.scratch.drain(..) {
                Self::enqueue_bounded(&mut self.event_cache, &mut self.dropped_events, ev);
            }
            return 0;
        }

        self.dead = true;
        self.dropped_events = self
            .dropped_events
            .saturating_add(self.scratch.len() as u64);
        self.scratch.clear();
        0
    }

    pub fn drain_cache(&mut self, is_wake_up: impl Fn(SensorHandle) -> bool) -> usize {
        self.send_events(&[], is_wake_up)
    }

    #[inline]
    fn enqueue_bounded(cache: &mut VecDeque<SensorEvent>, dropped: &mut u64, ev: SensorEvent) {
        if cache.len() >= MAX_EVENT_CACHE_SIZE {
            cache.pop_front();
            *dropped = dropped.saturating_add(1);
        }
        cache.push_back(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockBitTube {
        sent: Vec<SensorEvent>,
        send_behavior: VecDeque<isize>,
        acks: VecDeque<u32>,
    }

    impl MockBitTube {
        fn new() -> Self {
            Self::default()
        }

        fn push_send_result(&mut self, res: isize) {
            self.send_behavior.push_back(res);
        }

        fn push_ack(&mut self, count: u32) {
            self.acks.push_back(count);
        }
    }

    impl BitTubeTransport for MockBitTube {
        fn send_events(&mut self, events: &[SensorEvent]) -> isize {
            if let Some(scripted) = self.send_behavior.pop_front() {
                if scripted <= 0 {
                    return scripted;
                }
                let n = (scripted as usize).min(events.len());
                self.sent.extend_from_slice(&events[..n]);
                return n as isize;
            }
            self.sent.extend_from_slice(events);
            events.len() as isize
        }

        fn recv_ack(&mut self) -> Option<u32> {
            self.acks.pop_front()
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

    fn make_flush_complete(handle: SensorHandle, timestamp: TimestampNs) -> SensorEvent {
        let mut ev = make_event(0, SENSOR_TYPE_META_DATA, timestamp);
        ev.u64_data[0] = META_DATA_FLUSH_COMPLETE;
        ev.u64_data[1] = handle as u64;
        ev
    }

    #[test]
    fn test_batch_delivery_and_subscription_filtering() {
        let mut conn = SensorEventConnection::new(10001, 4200, "com.example.app", MockBitTube::new());
        assert!(conn.add_sensor(1, 0));
        assert!(conn.add_sensor(3, 0));

        let batch = [
            make_event(1, 1, 100),
            make_event(2, 4, 200),
            make_event(3, 2, 300),
        ];

        let sent = conn.send_events(&batch, |_| false);
        assert_eq!(sent, 2);
        assert_eq!(conn.cache_len(), 0);
        assert_eq!(conn.transport().sent.len(), 2);
        assert_eq!(conn.transport().sent[0].sensor, 1);
        assert_eq!(conn.transport().sent[1].sensor, 3);
    }

    #[test]
    fn test_eagain_cache_and_fifo_drain() {
        let mut mock = MockBitTube::new();
        mock.push_send_result(-EAGAIN);
        let mut conn = SensorEventConnection::new(10002, 4201, "com.example.stall", mock);
        conn.add_sensor(10, 0);

        let batch1 = [make_event(10, 1, 1_000), make_event(10, 1, 2_000)];
        assert_eq!(conn.send_events(&batch1, |_| false), 0);
        assert_eq!(conn.cache_len(), 2);

        let batch2 = [make_event(10, 1, 3_000)];
        assert_eq!(conn.send_events(&batch2, |_| false), 3);
        assert_eq!(conn.cache_len(), 0);
        let ts: Vec<TimestampNs> = conn.transport().sent.iter().map(|e| e.timestamp).collect();
        assert_eq!(ts, vec![1_000, 2_000, 3_000]);
    }

    #[test]
    fn test_partial_write_caches_remainder_and_drains() {
        let mut mock = MockBitTube::new();
        mock.push_send_result(2);
        let mut conn = SensorEventConnection::new(10003, 4202, "com.example.partial", mock);
        conn.add_sensor(5, 0);

        let batch = [
            make_event(5, 1, 10),
            make_event(5, 1, 20),
            make_event(5, 1, 30),
            make_event(5, 1, 40),
        ];

        assert_eq!(conn.send_events(&batch, |h| h == 5), 2);
        assert_eq!(conn.cache_len(), 2);
        assert_eq!(conn.wake_up_events_sent(), 2);

        assert_eq!(conn.drain_cache(|h| h == 5), 2);
        assert_eq!(conn.cache_len(), 0);
        assert_eq!(conn.wake_up_events_sent(), 4);
    }

    #[test]
    fn test_bounded_cache_evicts_oldest_without_oom() {
        let mut mock = MockBitTube::new();
        mock.push_send_result(-EAGAIN);
        let mut conn = SensorEventConnection::new(10004, 4203, "com.example.oom", mock);
        conn.add_sensor(1, 0);

        let events: Vec<SensorEvent> = (1..=(MAX_EVENT_CACHE_SIZE as i64 + 50))
            .map(|i| make_event(1, 1, i * 1_000))
            .collect();
        assert_eq!(conn.send_events(&events, |_| false), 0);
        assert_eq!(conn.cache_len(), MAX_EVENT_CACHE_SIZE);
        assert_eq!(conn.dropped_events(), 50);
    }

    #[test]
    fn test_rate_decimation() {
        let mut conn = SensorEventConnection::new(10005, 4204, "com.example.rate", MockBitTube::new());
        conn.add_sensor(1, 10_000);

        let events = [
            make_event(1, 1, 10_000),
            make_event(1, 1, 15_000), // decimated
            make_event(1, 1, 20_000), // sent
            make_event(1, 1, 25_000), // decimated
            make_event(1, 1, 35_000), // sent
        ];
        assert_eq!(conn.send_events(&events, |_| false), 3);
        let ts: Vec<i64> = conn.transport().sent.iter().map(|e| e.timestamp).collect();
        assert_eq!(ts, vec![10_000, 20_000, 35_000]);
    }

    #[test]
    fn test_flush_complete_first_flush_and_pending() {
        let mut conn = SensorEventConnection::new(10006, 4205, "com.example.flush", MockBitTube::new());
        conn.add_sensor(7, 0);
        conn.set_first_flush_pending(7, true);
        conn.add_pending_flush(7);

        let f1 = make_flush_complete(7, 100);
        let f2 = make_flush_complete(7, 200);
        let f3 = make_flush_complete(7, 300);
        assert_eq!(conn.count_flush_complete_events_locked(&[f1, f2, f3]), 3);

        // First flush absorbed, second forwarded, third dropped (no pending flush left).
        assert_eq!(conn.send_events(&[f1, f2, f3], |_| false), 1);
        assert_eq!(conn.transport().sent[0].timestamp, 200);
    }

    #[test]
    fn test_wake_up_acks_and_fatal_epipe() {
        let mut mock = MockBitTube::new();
        mock.push_ack(2);
        mock.push_ack(5); // exceeds sent -> clamped
        let mut conn = SensorEventConnection::new(10007, 4206, "com.example.wake", mock);
        conn.add_sensor(9, 0);

        let batch = [make_event(9, 8, 100), make_event(9, 8, 200), make_event(9, 8, 300)];
        assert_eq!(conn.send_events(&batch, |h| h == 9), 3);
        assert!(conn.has_pending_wake_up_acks());
        assert_eq!(conn.pending_wake_up_acks(), 3);

        assert_eq!(conn.poll_acks(), 7);
        assert!(!conn.has_pending_wake_up_acks());
        assert_eq!(conn.wake_up_acks_received(), 3);

        conn.transport_mut().push_send_result(-EPIPE);
        assert_eq!(conn.send_events(&[make_event(9, 8, 400)], |h| h == 9), 0);
        assert!(conn.is_dead());
        assert_eq!(conn.dropped_events(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_linux_bittube_socketpair_roundtrip() {
        let mut tube = LinuxBitTube::with_default_size().expect("socketpair should succeed");
        assert!(tube.send_fd() >= 0);
        assert!(tube.recv_fd() >= 0);

        let ev = make_event(1, 1, 999);
        assert_eq!(tube.send_events(&[ev]), 1);

        tube.send_ack_from_client(4).expect("client ack should send");
        assert_eq!(tube.recv_ack(), Some(4));
        assert_eq!(tube.recv_ack(), None);
    }
}
