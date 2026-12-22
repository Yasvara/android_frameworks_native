//! UID activity policy, global sensor privacy gating, high-sampling-rate
//! capping, and reference-counted BatteryStats power accounting for
//! `sensorservice`.
//!
//! Pure `std` implementation with zero external crate dependencies.

use crate::types::{fast_map, FastMap, SensorHandle, SensorInfo, Uid};

/// Minimum sampling period (5 ms = 200 Hz) enforced for unprivileged apps that
/// do not hold `android.permission.HIGH_SAMPLING_RATE_SENSORS`.
pub const HIGH_SAMPLING_RATE_CAP_NS: i64 = 5_000_000;

/// First Android application UID (`AID_APP_START`). UIDs strictly below this
/// threshold belong to root/system/native services and are exempt from
/// background idle blocking and the 200 Hz sampling-rate cap.
pub const FIRST_APPLICATION_UID: Uid = 10_000;

/// Root UID (`AID_ROOT`).
pub const AID_ROOT: Uid = 0;

/// System server UID (`AID_SYSTEM`).
pub const AID_SYSTEM: Uid = 1_000;

/// Lifecycle activity state of an Android UID as reported by ActivityManager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UidState {
    /// UID is in the foreground or otherwise permitted to receive sensor events.
    Active,
    /// UID is backgrounded/idle and should be blocked from receiving sensor events
    /// unless exempted by system UID rules or the allowlist.
    Idle,
}

/// Enforces UID activity policy, allowlist exemptions, global sensor privacy,
/// and 200 Hz high-sampling-rate capping.
#[derive(Debug, Clone)]
pub struct UidPolicy {
    uid_states: FastMap<Uid, UidState>,
    allowlisted_uids: FastMap<Uid, ()>,
    sensor_privacy_enabled: bool,
}

impl Default for UidPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl UidPolicy {
    /// Creates a new `UidPolicy` with empty UID state/allowlist maps and global
    /// sensor privacy disabled.
    pub fn new() -> Self {
        Self {
            uid_states: fast_map(64),
            allowlisted_uids: fast_map(16),
            sensor_privacy_enabled: false,
        }
    }

    /// Returns `true` if `uid` is a system/native UID (`uid < FIRST_APPLICATION_UID`).
    #[inline]
    pub const fn is_system_uid(uid: Uid) -> bool {
        uid < FIRST_APPLICATION_UID
    }

    /// Updates the tracked activity state for `uid`.
    pub fn set_uid_state(&mut self, uid: Uid, state: UidState) {
        self.uid_states.insert(uid, state);
    }

    /// Removes tracked activity state for `uid` (e.g., on `UID_GONE`).
    pub fn remove_uid(&mut self, uid: Uid) -> Option<UidState> {
        self.uid_states.remove(&uid)
    }

    /// Adds `uid` to the background-delivery and rate-cap allowlist.
    pub fn add_allowlisted_uid(&mut self, uid: Uid) {
        self.allowlisted_uids.insert(uid, ());
    }

    /// Removes `uid` from the allowlist. Returns `true` if it was present.
    pub fn remove_allowlisted_uid(&mut self, uid: Uid) -> bool {
        self.allowlisted_uids.remove(&uid).is_some()
    }

    /// Returns `true` if `uid` is explicitly allowlisted.
    #[inline]
    pub fn is_allowlisted(&self, uid: Uid) -> bool {
        self.allowlisted_uids.contains_key(&uid)
    }

    /// Sets global sensor privacy ("Sensors Off") state.
    pub fn set_sensor_privacy_enabled(&mut self, enabled: bool) {
        self.sensor_privacy_enabled = enabled;
    }

    /// Returns whether global sensor privacy is currently enabled.
    #[inline]
    pub const fn is_sensor_privacy_enabled(&self) -> bool {
        self.sensor_privacy_enabled
    }

    /// Returns `true` if `uid` is considered active for sensor access.
    #[inline]
    pub fn is_uid_active(&self, uid: Uid) -> bool {
        if Self::is_system_uid(uid) || self.is_allowlisted(uid) {
            return true;
        }
        matches!(self.uid_states.get(&uid), Some(UidState::Active))
    }

    /// Returns `true` if `uid` is permitted to receive events for `sensor_info`.
    #[inline]
    pub fn can_receive_events(&self, uid: Uid, _sensor_info: &SensorInfo) -> bool {
        if self.sensor_privacy_enabled {
            return false;
        }
        self.is_uid_active(uid)
    }

    /// Computes the effective sampling period in nanoseconds for a request from `uid`.
    #[inline]
    pub fn effective_sampling_period_ns(
        &self,
        uid: Uid,
        has_high_sampling_perm: bool,
        requested_ns: i64,
        _sensor_info: &SensorInfo,
    ) -> i64 {
        let requested = requested_ns.max(0);
        if has_high_sampling_perm || Self::is_system_uid(uid) || self.is_allowlisted(uid) {
            requested
        } else {
            requested.max(HIGH_SAMPLING_RATE_CAP_NS)
        }
    }
}

/// Sink for forwarding sensor power-state transitions to Android `BatteryStats`.
pub trait BatteryNotifier {
    /// Called once when `(uid, handle)` transitions from 0 to 1 active session.
    fn note_start_sensor(&mut self, uid: Uid, handle: SensorHandle);

    /// Called once when `(uid, handle)` transitions from 1 to 0 active sessions.
    fn note_stop_sensor(&mut self, uid: Uid, handle: SensorHandle);
}

/// No-op [`BatteryNotifier`] useful for headless tests or detached operation.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopBatteryNotifier;

impl BatteryNotifier for NoopBatteryNotifier {
    fn note_start_sensor(&mut self, _uid: Uid, _handle: SensorHandle) {}
    fn note_stop_sensor(&mut self, _uid: Uid, _handle: SensorHandle) {}
}

/// Reference-counted `(Uid, SensorHandle)` power accounting tracker.
#[derive(Debug)]
pub struct BatteryTracker<N: BatteryNotifier> {
    activations: FastMap<(Uid, SensorHandle), u32>,
    notifier: N,
}

impl<N: BatteryNotifier> BatteryTracker<N> {
    pub fn new(notifier: N) -> Self {
        Self {
            activations: fast_map(64),
            notifier,
        }
    }

    pub fn enable_sensor(&mut self, uid: Uid, handle: SensorHandle) -> u32 {
        let key = (uid, handle);
        if let Some(count) = self.activations.get_mut(&key) {
            *count = count.saturating_add(1);
            *count
        } else {
            self.activations.insert(key, 1);
            self.notifier.note_start_sensor(uid, handle);
            1
        }
    }

    pub fn disable_sensor(&mut self, uid: Uid, handle: SensorHandle) -> u32 {
        let key = (uid, handle);
        match self.activations.get_mut(&key) {
            Some(count) if *count > 1 => {
                *count -= 1;
                *count
            }
            Some(_) => {
                self.activations.remove(&key);
                self.notifier.note_stop_sensor(uid, handle);
                0
            }
            None => 0,
        }
    }

    pub fn cleanup_uid(&mut self, uid: Uid) -> usize {
        let mut handles: Vec<SensorHandle> = self
            .activations
            .keys()
            .filter_map(|&(u, h)| if u == uid { Some(h) } else { None })
            .collect();

        handles.sort_unstable();

        for &handle in &handles {
            self.activations.remove(&(uid, handle));
            self.notifier.note_stop_sensor(uid, handle);
        }

        handles.len()
    }

    #[inline]
    pub fn refcount(&self, uid: Uid, handle: SensorHandle) -> u32 {
        self.activations.get(&(uid, handle)).copied().unwrap_or(0)
    }

    #[inline]
    pub fn active_session_count(&self) -> usize {
        self.activations.len()
    }

    #[inline]
    pub fn notifier(&self) -> &N {
        &self.notifier
    }

    #[inline]
    pub fn notifier_mut(&mut self) -> &mut N {
        &mut self.notifier
    }

    #[inline]
    pub fn into_notifier(self) -> N {
        self.notifier
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct MockNotifier {
        events: Vec<(bool, Uid, SensorHandle)>,
    }

    impl BatteryNotifier for MockNotifier {
        fn note_start_sensor(&mut self, uid: Uid, handle: SensorHandle) {
            self.events.push((true, uid, handle));
        }

        fn note_stop_sensor(&mut self, uid: Uid, handle: SensorHandle) {
            self.events.push((false, uid, handle));
        }
    }

    #[test]
    fn test_idle_uid_blocking() {
        let mut policy = UidPolicy::new();
        let sensor = SensorInfo::default();
        let app_uid: Uid = 10_123;

        assert!(!policy.is_uid_active(app_uid));
        assert!(!policy.can_receive_events(app_uid, &sensor));

        policy.set_uid_state(app_uid, UidState::Active);
        assert!(policy.is_uid_active(app_uid));
        assert!(policy.can_receive_events(app_uid, &sensor));

        policy.set_uid_state(app_uid, UidState::Idle);
        assert!(!policy.is_uid_active(app_uid));
        assert!(!policy.can_receive_events(app_uid, &sensor));

        assert_eq!(policy.remove_uid(app_uid), Some(UidState::Idle));
        assert!(!policy.is_uid_active(app_uid));
    }

    #[test]
    fn test_system_uid_exemption() {
        let mut policy = UidPolicy::new();
        let sensor = SensorInfo::default();

        for sys_uid in [AID_ROOT, AID_SYSTEM, FIRST_APPLICATION_UID - 1] {
            assert!(UidPolicy::is_system_uid(sys_uid));
            assert!(policy.is_uid_active(sys_uid));
            assert!(policy.can_receive_events(sys_uid, &sensor));

            policy.set_uid_state(sys_uid, UidState::Idle);
            assert!(policy.is_uid_active(sys_uid));
            assert!(policy.can_receive_events(sys_uid, &sensor));
        }

        assert!(!UidPolicy::is_system_uid(FIRST_APPLICATION_UID));
        assert!(!policy.is_uid_active(FIRST_APPLICATION_UID));
    }

    #[test]
    fn test_allowlisted_uid_exemption() {
        let mut policy = UidPolicy::new();
        let sensor = SensorInfo::default();
        let app_uid: Uid = 10_250;

        policy.set_uid_state(app_uid, UidState::Idle);
        assert!(!policy.can_receive_events(app_uid, &sensor));

        policy.add_allowlisted_uid(app_uid);
        assert!(policy.is_allowlisted(app_uid));
        assert!(policy.is_uid_active(app_uid));
        assert!(policy.can_receive_events(app_uid, &sensor));

        assert!(policy.remove_allowlisted_uid(app_uid));
        assert!(!policy.remove_allowlisted_uid(app_uid));
        assert!(!policy.can_receive_events(app_uid, &sensor));
    }

    #[test]
    fn test_global_sensor_privacy_gating() {
        let mut policy = UidPolicy::new();
        let sensor = SensorInfo::default();
        let active_app: Uid = 10_300;
        let allowlisted_app: Uid = 10_301;

        policy.set_uid_state(active_app, UidState::Active);
        policy.add_allowlisted_uid(allowlisted_app);

        assert!(!policy.is_sensor_privacy_enabled());
        assert!(policy.can_receive_events(AID_SYSTEM, &sensor));
        assert!(policy.can_receive_events(active_app, &sensor));
        assert!(policy.can_receive_events(allowlisted_app, &sensor));

        policy.set_sensor_privacy_enabled(true);
        assert!(policy.is_sensor_privacy_enabled());
        assert!(!policy.can_receive_events(AID_SYSTEM, &sensor));
        assert!(!policy.can_receive_events(active_app, &sensor));
        assert!(!policy.can_receive_events(allowlisted_app, &sensor));

        policy.set_sensor_privacy_enabled(false);
        assert!(policy.can_receive_events(AID_SYSTEM, &sensor));
        assert!(policy.can_receive_events(active_app, &sensor));
        assert!(policy.can_receive_events(allowlisted_app, &sensor));
    }

    #[test]
    fn test_rate_capping_for_unprivileged_app() {
        let policy = UidPolicy::new();
        let sensor = SensorInfo::default();
        let app_uid: Uid = 10_400;

        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, false, 1_000_000, &sensor),
            HIGH_SAMPLING_RATE_CAP_NS
        );
        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, false, 0, &sensor),
            HIGH_SAMPLING_RATE_CAP_NS
        );
        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, false, -500, &sensor),
            HIGH_SAMPLING_RATE_CAP_NS
        );
        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, false, 20_000_000, &sensor),
            20_000_000
        );
    }

    #[test]
    fn test_rate_capping_exemptions() {
        let mut policy = UidPolicy::new();
        let sensor = SensorInfo::default();
        let app_uid: Uid = 10_401;
        let allowlisted_uid: Uid = 10_402;
        policy.add_allowlisted_uid(allowlisted_uid);

        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, true, 1_000_000, &sensor),
            1_000_000
        );
        assert_eq!(
            policy.effective_sampling_period_ns(app_uid, true, -100, &sensor),
            0
        );
        assert_eq!(
            policy.effective_sampling_period_ns(AID_SYSTEM, false, 500_000, &sensor),
            500_000
        );
        assert_eq!(
            policy.effective_sampling_period_ns(allowlisted_uid, false, 500_000, &sensor),
            500_000
        );
    }

    #[test]
    fn test_battery_tracker_refcount_prevents_double_counting() {
        let mut tracker = BatteryTracker::new(MockNotifier::default());
        let uid: Uid = 10_500;
        let handle: SensorHandle = 7;

        assert_eq!(tracker.enable_sensor(uid, handle), 1);
        assert_eq!(tracker.enable_sensor(uid, handle), 2);
        assert_eq!(tracker.enable_sensor(uid, handle), 3);
        assert_eq!(tracker.refcount(uid, handle), 3);
        assert_eq!(tracker.active_session_count(), 1);
        assert_eq!(tracker.notifier().events, vec![(true, uid, handle)]);

        assert_eq!(tracker.disable_sensor(uid, handle), 2);
        assert_eq!(tracker.disable_sensor(uid, handle), 1);
        assert_eq!(tracker.notifier().events, vec![(true, uid, handle)]);

        assert_eq!(tracker.disable_sensor(uid, handle), 0);
        assert_eq!(tracker.refcount(uid, handle), 0);
        assert_eq!(tracker.active_session_count(), 0);
        assert_eq!(
            tracker.notifier().events,
            vec![(true, uid, handle), (false, uid, handle)]
        );
    }

    #[test]
    fn test_battery_tracker_disable_underflow_is_noop() {
        let mut tracker = BatteryTracker::new(MockNotifier::default());
        let uid: Uid = 10_501;
        let handle: SensorHandle = 3;

        assert_eq!(tracker.disable_sensor(uid, handle), 0);
        assert!(tracker.notifier().events.is_empty());

        tracker.enable_sensor(uid, handle);
        tracker.disable_sensor(uid, handle);
        assert_eq!(tracker.disable_sensor(uid, handle), 0);
        assert_eq!(
            tracker.notifier().events,
            vec![(true, uid, handle), (false, uid, handle)]
        );
    }

    #[test]
    fn test_battery_tracker_independent_uids_and_handles() {
        let mut tracker = BatteryTracker::new(MockNotifier::default());
        let uid_a: Uid = 10_600;
        let uid_b: Uid = 10_601;

        tracker.enable_sensor(uid_a, 1);
        tracker.enable_sensor(uid_a, 2);
        tracker.enable_sensor(uid_b, 1);
        assert_eq!(tracker.active_session_count(), 3);

        tracker.disable_sensor(uid_a, 1);
        assert_eq!(tracker.refcount(uid_a, 1), 0);
        assert_eq!(tracker.refcount(uid_a, 2), 1);
        assert_eq!(tracker.refcount(uid_b, 1), 1);
        assert_eq!(tracker.active_session_count(), 2);
    }

    #[test]
    fn test_battery_tracker_crash_cleanup_uid() {
        let mut tracker = BatteryTracker::new(MockNotifier::default());
        let crashed_uid: Uid = 10_700;
        let healthy_uid: Uid = 10_701;

        tracker.enable_sensor(crashed_uid, 4);
        tracker.enable_sensor(crashed_uid, 4);
        tracker.enable_sensor(crashed_uid, 1);
        tracker.enable_sensor(healthy_uid, 4);

        let stopped = tracker.cleanup_uid(crashed_uid);
        assert_eq!(stopped, 2);
        assert_eq!(tracker.refcount(crashed_uid, 1), 0);
        assert_eq!(tracker.refcount(crashed_uid, 4), 0);
        assert_eq!(tracker.refcount(healthy_uid, 4), 1);
        assert_eq!(tracker.active_session_count(), 1);
        assert_eq!(tracker.cleanup_uid(crashed_uid), 0);

        let notifier = tracker.into_notifier();
        assert_eq!(
            notifier.events,
            vec![
                (true, crashed_uid, 4),
                (true, crashed_uid, 1),
                (true, healthy_uid, 4),
                (false, crashed_uid, 1),
                (false, crashed_uid, 4),
            ]
        );
    }

    #[test]
    fn test_noop_battery_notifier() {
        let mut tracker = BatteryTracker::new(NoopBatteryNotifier);
        assert_eq!(tracker.enable_sensor(10_800, 9), 1);
        assert_eq!(tracker.cleanup_uid(10_800), 1);
        assert_eq!(tracker.active_session_count(), 0);
    }
}
