//! AOSP-compatible `SensorDevice` hardware abstraction and multi-client batch arbitration.

use std::sync::{Mutex, MutexGuard};

use crate::types::{
    fast_map, FastMap, ReportingMode, SensorEvent, SensorHandle, SensorInfo, SensorResult, Status,
};

pub const DEFAULT_SAMPLING_PERIOD_NS: i64 = 200_000_000;
pub const DEFAULT_MAX_REPORT_LATENCY_NS: i64 = 0;
pub const SENSORS_BATCH_DRY_RUN: i32 = 1 << 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum OperationMode {
    #[default]
    Normal = 0,
    DataInjection = 1,
    ReplayDataInjection = 2,
}

impl TryFrom<i32> for OperationMode {
    type Error = Status;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Normal),
            1 => Ok(Self::DataInjection),
            2 => Ok(Self::ReplayDataInjection),
            _ => Err(Status::BadValue),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchParams {
    pub sampling_period_ns: i64,
    pub max_report_latency_ns: i64,
}

impl BatchParams {
    #[inline]
    pub const fn new(sampling_period_ns: i64, max_report_latency_ns: i64) -> Self {
        Self {
            sampling_period_ns,
            max_report_latency_ns,
        }
    }

    #[inline]
    pub fn merge_min(self, other: Self) -> Self {
        Self {
            sampling_period_ns: self.sampling_period_ns.min(other.sampling_period_ns),
            max_report_latency_ns: self.max_report_latency_ns.min(other.max_report_latency_ns),
        }
    }
}

impl Default for BatchParams {
    fn default() -> Self {
        Self {
            sampling_period_ns: i64::MAX,
            max_report_latency_ns: i64::MAX,
        }
    }
}

pub trait SensorHalWrapper: Send + Sync {
    fn get_sensors_list(&self) -> SensorResult<Vec<SensorInfo>>;
    fn activate(&self, handle: SensorHandle, enabled: bool) -> SensorResult<()>;
    fn batch(
        &self,
        handle: SensorHandle,
        sampling_period_ns: i64,
        max_report_latency_ns: i64,
    ) -> SensorResult<()>;
    fn flush(&self, handle: SensorHandle) -> SensorResult<()>;
    fn set_operation_mode(&self, mode: OperationMode) -> SensorResult<()>;
    fn inject_sensor_data(&self, event: &SensorEvent) -> SensorResult<()>;
    fn poll_events(&self, buf: &mut [SensorEvent]) -> SensorResult<usize>;
}

#[derive(Debug, Clone)]
pub struct ActivationInfo {
    pub batch_params: FastMap<u64, BatchParams>,
    pub best_batch_params: BatchParams,
    pub is_active: bool,
    pub total_disabled_count: u64,
    applied_batch_params: Option<BatchParams>,
}

impl ActivationInfo {
    pub fn new() -> Self {
        Self {
            batch_params: fast_map(4),
            best_batch_params: BatchParams::default(),
            is_active: false,
            total_disabled_count: 0,
            applied_batch_params: None,
        }
    }

    pub fn select_best_batch_params(&self) -> Option<BatchParams> {
        let mut iter = self.batch_params.values().copied();
        let first = iter.next()?;
        Some(iter.fold(first, BatchParams::merge_min))
    }

    #[inline]
    pub fn client_count(&self) -> usize {
        self.batch_params.len()
    }
}

impl Default for ActivationInfo {
    fn default() -> Self {
        Self::new()
    }
}

struct DeviceState {
    sensors: FastMap<SensorHandle, SensorInfo>,
    activations: FastMap<SensorHandle, ActivationInfo>,
    mode: OperationMode,
}

pub struct SensorDevice<H: SensorHalWrapper> {
    hal: H,
    state: Mutex<DeviceState>,
}

impl<H: SensorHalWrapper> SensorDevice<H> {
    pub fn new(hal: H) -> SensorResult<Self> {
        let list = hal.get_sensors_list()?;
        let cap = list.len().max(8);
        let mut sensors = fast_map(cap);
        let mut activations = fast_map(cap);

        for info in list {
            let handle = info.handle;
            sensors.insert(handle, info);
            activations.insert(handle, ActivationInfo::new());
        }

        Ok(Self {
            hal,
            state: Mutex::new(DeviceState {
                sensors,
                activations,
                mode: OperationMode::Normal,
            }),
        })
    }

    #[inline]
    pub fn hal(&self) -> &H {
        &self.hal
    }

    pub fn mode(&self) -> OperationMode {
        self.lock_state().mode
    }

    pub fn sensor_info(&self, handle: SensorHandle) -> Option<SensorInfo> {
        self.lock_state().sensors.get(&handle).cloned()
    }

    pub fn sensors_list(&self) -> Vec<SensorInfo> {
        self.lock_state().sensors.values().cloned().collect()
    }

    pub fn activation_info(&self, handle: SensorHandle) -> Option<ActivationInfo> {
        self.lock_state().activations.get(&handle).cloned()
    }

    pub fn batch(
        &self,
        ident: u64,
        handle: SensorHandle,
        flags: i32,
        sampling_period_ns: i64,
        max_report_latency_ns: i64,
    ) -> SensorResult<()> {
        if sampling_period_ns < 0 || max_report_latency_ns < 0 {
            return Err(Status::BadValue);
        }

        let mut state = self.lock_state();
        let sensor = state.sensors.get(&handle).ok_or(Status::BadValue)?;
        let clamped_period = clamp_sampling_period_ns(sensor, sampling_period_ns);

        if (flags & SENSORS_BATCH_DRY_RUN) != 0 {
            return Ok(());
        }

        let new_params = BatchParams::new(clamped_period, max_report_latency_ns);
        let activation = state
            .activations
            .entry(handle)
            .or_insert_with(ActivationInfo::new);

        let prev_client_params = activation.batch_params.insert(ident, new_params);
        let prev_best = activation.best_batch_params;
        let new_best = activation
            .select_best_batch_params()
            .unwrap_or(new_params);

        if activation.applied_batch_params != Some(new_best) {
            if let Err(err) = self.hal.batch(
                handle,
                new_best.sampling_period_ns,
                new_best.max_report_latency_ns,
            ) {
                match prev_client_params {
                    Some(prev) => {
                        activation.batch_params.insert(ident, prev);
                    }
                    None => {
                        activation.batch_params.remove(&ident);
                    }
                }
                activation.best_batch_params = prev_best;
                return Err(err);
            }
            activation.applied_batch_params = Some(new_best);
        }

        activation.best_batch_params = new_best;
        Ok(())
    }

    pub fn activate(&self, ident: u64, handle: SensorHandle, enabled: bool) -> SensorResult<()> {
        let mut state = self.lock_state();
        let sensor = state.sensors.get(&handle).ok_or(Status::BadValue)?;
        let default_period = clamp_sampling_period_ns(sensor, DEFAULT_SAMPLING_PERIOD_NS);

        let activation = state
            .activations
            .entry(handle)
            .or_insert_with(ActivationInfo::new);

        if enabled {
            let inserted_default = if !activation.batch_params.contains_key(&ident) {
                activation.batch_params.insert(
                    ident,
                    BatchParams::new(default_period, DEFAULT_MAX_REPORT_LATENCY_NS),
                );
                true
            } else {
                false
            };

            let prev_best = activation.best_batch_params;
            let best = activation
                .select_best_batch_params()
                .unwrap_or_else(|| BatchParams::new(default_period, DEFAULT_MAX_REPORT_LATENCY_NS));

            if activation.applied_batch_params != Some(best) {
                if let Err(err) =
                    self.hal
                        .batch(handle, best.sampling_period_ns, best.max_report_latency_ns)
                {
                    if inserted_default {
                        activation.batch_params.remove(&ident);
                    }
                    activation.best_batch_params = prev_best;
                    return Err(err);
                }
                activation.applied_batch_params = Some(best);
            }
            activation.best_batch_params = best;

            if !activation.is_active {
                if let Err(err) = self.hal.activate(handle, true) {
                    if inserted_default {
                        activation.batch_params.remove(&ident);
                        activation.best_batch_params =
                            activation.select_best_batch_params().unwrap_or_default();
                    }
                    return Err(err);
                }
                activation.is_active = true;
            }
            Ok(())
        } else {
            let removed = activation.batch_params.remove(&ident);
            if removed.is_none() {
                return Ok(());
            }

            if activation.batch_params.is_empty() {
                if activation.is_active {
                    if let Err(err) = self.hal.activate(handle, false) {
                        if let Some(prev) = removed {
                            activation.batch_params.insert(ident, prev);
                        }
                        return Err(err);
                    }
                    activation.is_active = false;
                    activation.total_disabled_count += 1;
                }
                activation.best_batch_params = BatchParams::default();
                activation.applied_batch_params = None;
            } else {
                let best = activation
                    .select_best_batch_params()
                    .unwrap_or_default();
                if activation.applied_batch_params != Some(best) {
                    if let Err(err) = self.hal.batch(
                        handle,
                        best.sampling_period_ns,
                        best.max_report_latency_ns,
                    ) {
                        if let Some(prev) = removed {
                            activation.batch_params.insert(ident, prev);
                        }
                        return Err(err);
                    }
                    activation.applied_batch_params = Some(best);
                }
                activation.best_batch_params = best;
            }
            Ok(())
        }
    }

    pub fn flush(&self, ident: u64, handle: SensorHandle) -> SensorResult<()> {
        let state = self.lock_state();
        let sensor = state.sensors.get(&handle).ok_or(Status::BadValue)?;
        if sensor.reporting_mode == ReportingMode::OneShot {
            return Err(Status::BadValue);
        }

        let activation = state
            .activations
            .get(&handle)
            .ok_or(Status::InvalidOperation)?;
        if !activation.is_active || !activation.batch_params.contains_key(&ident) {
            return Err(Status::InvalidOperation);
        }

        self.hal.flush(handle)
    }

    pub fn set_mode(&self, mode: OperationMode) -> SensorResult<()> {
        let mut state = self.lock_state();
        if state.mode == mode {
            return Ok(());
        }
        self.hal.set_operation_mode(mode)?;
        state.mode = mode;
        Ok(())
    }

    pub fn inject_sensor_data(&self, event: &SensorEvent) -> SensorResult<()> {
        let state = self.lock_state();
        match state.mode {
            OperationMode::DataInjection | OperationMode::ReplayDataInjection => {
                self.hal.inject_sensor_data(event)
            }
            OperationMode::Normal => Err(Status::InvalidOperation),
        }
    }

    pub fn poll_events(&self, buf: &mut [SensorEvent]) -> SensorResult<usize> {
        self.hal.poll_events(buf)
    }

    pub fn disable_all_sensors(&self) -> SensorResult<()> {
        let mut state = self.lock_state();
        let mut first_err: Option<Status> = None;

        for (&handle, activation) in state.activations.iter_mut() {
            if activation.is_active {
                match self.hal.activate(handle, false) {
                    Ok(()) => {
                        activation.is_active = false;
                        activation.total_disabled_count += 1;
                        activation.applied_batch_params = None;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    pub fn auto_disable(&self, ident: u64, handle: SensorHandle) -> SensorResult<()> {
        let mut state = self.lock_state();
        let sensor = state.sensors.get(&handle).ok_or(Status::BadValue)?;
        if sensor.reporting_mode != ReportingMode::OneShot {
            return Err(Status::InvalidOperation);
        }

        let activation = match state.activations.get_mut(&handle) {
            Some(info) => info,
            None => return Ok(()),
        };

        activation.batch_params.remove(&ident);
        if activation.batch_params.is_empty() {
            if activation.is_active {
                activation.is_active = false;
                activation.total_disabled_count += 1;
            }
            activation.best_batch_params = BatchParams::default();
            activation.applied_batch_params = None;
        } else {
            activation.best_batch_params = activation
                .select_best_batch_params()
                .unwrap_or_default();
        }
        Ok(())
    }

    #[inline]
    fn lock_state(&self) -> MutexGuard<'_, DeviceState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[inline]
fn clamp_sampling_period_ns(sensor: &SensorInfo, sampling_period_ns: i64) -> i64 {
    let min_delay_ns = (sensor.min_delay_us as i64).saturating_mul(1_000);
    let max_delay_ns = (sensor.max_delay_us as i64).saturating_mul(1_000);

    let mut clamped = sampling_period_ns;
    if min_delay_ns > 0 && clamped < min_delay_ns {
        clamped = min_delay_ns;
    }
    if max_delay_ns > 0 && max_delay_ns >= min_delay_ns && clamped > max_delay_ns {
        clamped = max_delay_ns;
    }
    clamped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum HalCall {
        Activate(SensorHandle, bool),
        Batch(SensorHandle, i64, i64),
        Flush(SensorHandle),
        SetMode(OperationMode),
        Inject,
    }

    struct MockHalState {
        sensors: Vec<SensorInfo>,
        calls: Vec<HalCall>,
        poll_queue: Vec<SensorEvent>,
        fail_next_batch: Option<Status>,
        fail_next_activate: Option<Status>,
    }

    struct MockHal {
        inner: Mutex<MockHalState>,
    }

    impl MockHal {
        fn new(sensors: Vec<SensorInfo>) -> Self {
            Self {
                inner: Mutex::new(MockHalState {
                    sensors,
                    calls: Vec::new(),
                    poll_queue: Vec::new(),
                    fail_next_batch: None,
                    fail_next_activate: None,
                }),
            }
        }

        fn calls(&self) -> Vec<HalCall> {
            self.inner.lock().unwrap().calls.clone()
        }

        fn clear_calls(&self) {
            self.inner.lock().unwrap().calls.clear();
        }

        fn push_poll_event(&self, event: SensorEvent) {
            self.inner.lock().unwrap().poll_queue.push(event);
        }

        fn fail_next_batch(&self, status: Status) {
            self.inner.lock().unwrap().fail_next_batch = Some(status);
        }

        fn fail_next_activate(&self, status: Status) {
            self.inner.lock().unwrap().fail_next_activate = Some(status);
        }
    }

    impl SensorHalWrapper for MockHal {
        fn get_sensors_list(&self) -> SensorResult<Vec<SensorInfo>> {
            Ok(self.inner.lock().unwrap().sensors.clone())
        }

        fn activate(&self, handle: SensorHandle, enabled: bool) -> SensorResult<()> {
            let mut guard = self.inner.lock().unwrap();
            if let Some(err) = guard.fail_next_activate.take() {
                return Err(err);
            }
            guard.calls.push(HalCall::Activate(handle, enabled));
            Ok(())
        }

        fn batch(
            &self,
            handle: SensorHandle,
            sampling_period_ns: i64,
            max_report_latency_ns: i64,
        ) -> SensorResult<()> {
            let mut guard = self.inner.lock().unwrap();
            if let Some(err) = guard.fail_next_batch.take() {
                return Err(err);
            }
            guard
                .calls
                .push(HalCall::Batch(handle, sampling_period_ns, max_report_latency_ns));
            Ok(())
        }

        fn flush(&self, handle: SensorHandle) -> SensorResult<()> {
            self.inner.lock().unwrap().calls.push(HalCall::Flush(handle));
            Ok(())
        }

        fn set_operation_mode(&self, mode: OperationMode) -> SensorResult<()> {
            self.inner
                .lock()
                .unwrap()
                .calls
                .push(HalCall::SetMode(mode));
            Ok(())
        }

        fn inject_sensor_data(&self, _event: &SensorEvent) -> SensorResult<()> {
            self.inner.lock().unwrap().calls.push(HalCall::Inject);
            Ok(())
        }

        fn poll_events(&self, buf: &mut [SensorEvent]) -> SensorResult<usize> {
            let mut guard = self.inner.lock().unwrap();
            let count = buf.len().min(guard.poll_queue.len());
            for (slot, ev) in buf.iter_mut().zip(guard.poll_queue.drain(..count)) {
                *slot = ev;
            }
            Ok(count)
        }
    }

    fn make_sensor(
        handle: SensorHandle,
        min_delay_us: i32,
        max_delay_us: i32,
        reporting_mode: ReportingMode,
    ) -> SensorInfo {
        SensorInfo {
            handle,
            min_delay_us,
            max_delay_us,
            reporting_mode,
            ..SensorInfo::default()
        }
    }

    #[test]
    fn test_refcounted_activate_deactivate() {
        let hal = MockHal::new(vec![make_sensor(1, 5_000, 1_000_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        dev.batch(10, 1, 0, 20_000_000, 0).unwrap();
        dev.activate(10, 1, true).unwrap();
        dev.batch(20, 1, 0, 20_000_000, 0).unwrap();
        dev.activate(20, 1, true).unwrap();

        assert_eq!(
            dev.hal().calls(),
            vec![
                HalCall::Batch(1, 20_000_000, 0),
                HalCall::Activate(1, true),
            ]
        );
        let info = dev.activation_info(1).unwrap();
        assert!(info.is_active);
        assert_eq!(info.client_count(), 2);

        dev.hal().clear_calls();
        dev.activate(10, 1, false).unwrap();
        assert!(dev.hal().calls().is_empty());
        assert!(dev.activation_info(1).unwrap().is_active);

        dev.activate(20, 1, false).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Activate(1, false)]);
        let info = dev.activation_info(1).unwrap();
        assert!(!info.is_active);
        assert_eq!(info.total_disabled_count, 1);
    }

    #[test]
    fn test_min_period_and_latency_arbitration_across_three_clients() {
        let hal = MockHal::new(vec![make_sensor(1, 1_000, 1_000_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        dev.batch(1, 1, 0, 50_000_000, 100_000_000).unwrap();
        dev.activate(1, 1, true).unwrap();
        dev.batch(2, 1, 0, 10_000_000, 200_000_000).unwrap();
        dev.activate(2, 1, true).unwrap();
        dev.batch(3, 1, 0, 30_000_000, 25_000_000).unwrap();
        dev.activate(3, 1, true).unwrap();

        assert_eq!(
            dev.activation_info(1).unwrap().best_batch_params,
            BatchParams::new(10_000_000, 25_000_000)
        );

        dev.hal().clear_calls();
        dev.activate(2, 1, false).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Batch(1, 30_000_000, 25_000_000)]);

        dev.hal().clear_calls();
        dev.activate(3, 1, false).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Batch(1, 50_000_000, 100_000_000)]);

        dev.hal().clear_calls();
        dev.activate(1, 1, false).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Activate(1, false)]);
    }

    #[test]
    fn test_redundant_hal_call_suppression() {
        let hal = MockHal::new(vec![make_sensor(1, 5_000, 500_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        dev.batch(1, 1, 0, 10_000_000, 0).unwrap();
        dev.activate(1, 1, true).unwrap();
        dev.hal().clear_calls();

        dev.batch(1, 1, 0, 10_000_000, 0).unwrap();
        dev.activate(1, 1, true).unwrap();
        dev.batch(2, 1, 0, 50_000_000, 100_000_000).unwrap();
        assert!(dev.hal().calls().is_empty());
    }

    #[test]
    fn test_clamping_and_dry_run() {
        let hal = MockHal::new(vec![make_sensor(1, 5_000, 100_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        dev.batch(1, 1, SENSORS_BATCH_DRY_RUN, 1_000, 0).unwrap();
        assert!(dev.hal().calls().is_empty());

        dev.batch(1, 1, 0, 1_000, 0).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Batch(1, 5_000_000, 0)]);

        dev.hal().clear_calls();
        dev.batch(1, 1, 0, 999_000_000, 0).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::Batch(1, 100_000_000, 0)]);
    }

    #[test]
    fn test_flush_and_one_shot_auto_disable() {
        let hal = MockHal::new(vec![
            make_sensor(1, 5_000, 100_000, ReportingMode::Continuous),
            make_sensor(2, 0, 0, ReportingMode::OneShot),
        ]);
        let dev = SensorDevice::new(hal).unwrap();

        assert_eq!(dev.flush(10, 1), Err(Status::InvalidOperation));
        dev.activate(10, 1, true).unwrap();
        dev.flush(10, 1).unwrap();
        assert!(dev.hal().calls().contains(&HalCall::Flush(1)));

        dev.activate(10, 2, true).unwrap();
        assert_eq!(dev.flush(10, 2), Err(Status::BadValue));

        dev.hal().clear_calls();
        dev.auto_disable(10, 2).unwrap();
        assert!(dev.hal().calls().is_empty());
        assert!(!dev.activation_info(2).unwrap().is_active);
        assert_eq!(dev.activation_info(2).unwrap().total_disabled_count, 1);
    }

    #[test]
    fn test_mode_injection_and_poll() {
        let hal = MockHal::new(vec![make_sensor(1, 5_000, 100_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        let ev = SensorEvent {
            sensor: 1,
            timestamp: 12345,
            ..SensorEvent::default()
        };
        assert_eq!(dev.inject_sensor_data(&ev), Err(Status::InvalidOperation));

        dev.set_mode(OperationMode::DataInjection).unwrap();
        dev.set_mode(OperationMode::DataInjection).unwrap();
        assert_eq!(dev.hal().calls(), vec![HalCall::SetMode(OperationMode::DataInjection)]);

        dev.inject_sensor_data(&ev).unwrap();
        assert!(dev.hal().calls().contains(&HalCall::Inject));

        dev.hal().push_poll_event(ev);
        let mut buf = [SensorEvent::default(); 4];
        assert_eq!(dev.poll_events(&mut buf).unwrap(), 1);
        assert_eq!(buf[0].timestamp, 12345);
    }

    #[test]
    fn test_disable_all_sensors() {
        let hal = MockHal::new(vec![
            make_sensor(1, 5_000, 100_000, ReportingMode::Continuous),
            make_sensor(2, 5_000, 100_000, ReportingMode::Continuous),
        ]);
        let dev = SensorDevice::new(hal).unwrap();
        dev.activate(1, 1, true).unwrap();
        dev.activate(1, 2, true).unwrap();
        dev.hal().clear_calls();

        dev.disable_all_sensors().unwrap();
        assert!(!dev.activation_info(1).unwrap().is_active);
        assert!(!dev.activation_info(2).unwrap().is_active);
    }

    #[test]
    fn test_hal_failure_rollback() {
        let hal = MockHal::new(vec![make_sensor(1, 5_000, 100_000, ReportingMode::Continuous)]);
        let dev = SensorDevice::new(hal).unwrap();

        dev.hal().fail_next_batch(Status::BadValue);
        assert_eq!(dev.batch(1, 1, 0, 10_000_000, 0), Err(Status::BadValue));
        assert_eq!(dev.activation_info(1).unwrap().client_count(), 0);

        dev.hal().fail_next_activate(Status::InvalidOperation);
        assert_eq!(dev.activate(1, 1, true), Err(Status::InvalidOperation));
        assert!(!dev.activation_info(1).unwrap().is_active);
    }
}
