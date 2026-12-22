//! FFI bridge between the Rust `sensorservice` core and the AOSP C++ Binder / AIDL HAL layer.

use crate::types::{SensorEvent, SensorHandle, TimestampNs};

#[cfg(feature = "binder_bridge")]
use crate::types::{SensorResult, Status};

/// ABI-safe C representation of [`crate::types::SensorEvent`] (`#[repr(C, align(16))]`, 112 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsEventC {
    pub sensor: SensorHandle,
    pub sensor_type: i32,
    pub timestamp: TimestampNs,
    pub status: i8,
    pub flags: u8,
    pub _pad: [u8; 6],
    pub data: [f32; 16],
    pub u64_data: [u64; 2],
}

impl Default for SsEventC {
    #[inline]
    fn default() -> Self {
        Self {
            sensor: 0,
            sensor_type: 0,
            timestamp: 0,
            status: 0,
            flags: 0,
            _pad: [0u8; 6],
            data: [0.0f32; 16],
            u64_data: [0u64; 2],
        }
    }
}

/// Fixed-size ABI-safe sensor descriptor returned by the C++ HAL bridge.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct SsSensorInfoC {
    pub handle: SensorHandle,
    pub sensor_type: i32,
    pub version: i32,
    pub min_delay_us: i32,
    pub max_delay_us: i32,
    pub fifo_reserved_event_count: u32,
    pub fifo_max_event_count: u32,
    pub flags: u32,
    pub max_range: f32,
    pub resolution: f32,
    pub power_ma: f32,
    pub _reserved: u32,
    pub name: [u8; 64],
    pub vendor: [u8; 64],
    pub string_type: [u8; 64],
    pub required_permission: [u8; 64],
}

impl From<SensorEvent> for SsEventC {
    #[inline]
    fn from(ev: SensorEvent) -> Self {
        Self {
            sensor: ev.sensor,
            sensor_type: ev.sensor_type,
            timestamp: ev.timestamp,
            status: ev.status,
            flags: ev.flags,
            _pad: ev._pad,
            data: ev.data,
            u64_data: ev.u64_data,
        }
    }
}

impl From<SsEventC> for SensorEvent {
    #[inline]
    fn from(ev: SsEventC) -> Self {
        Self {
            sensor: ev.sensor,
            sensor_type: ev.sensor_type,
            timestamp: ev.timestamp,
            status: ev.status,
            flags: ev.flags,
            _pad: ev._pad,
            data: ev.data,
            u64_data: ev.u64_data,
        }
    }
}

#[cfg(feature = "binder_bridge")]
mod ffi {
    use super::SsEventC;

    unsafe extern "C" {
        pub fn ss_bridge_init_hal() -> i32;
        pub fn ss_bridge_poll_events(out: *mut SsEventC, max_count: usize) -> i32;
        pub fn ss_bridge_activate(handle: i32, enabled: bool) -> i32;
        pub fn ss_bridge_batch(handle: i32, period_ns: i64, latency_ns: i64) -> i32;
        pub fn ss_bridge_flush(handle: i32) -> i32;
        pub fn ss_bridge_set_operation_mode(mode: u32) -> i32;
        pub fn ss_bridge_inject_event(event: *const SsEventC) -> i32;
        pub fn ss_bridge_start_binder_service() -> i32;
        pub fn ss_bridge_acquire_wakelock() -> i32;
        pub fn ss_bridge_release_wakelock() -> i32;
    }
}

#[cfg(feature = "binder_bridge")]
#[inline]
fn map_status(rc: i32) -> SensorResult<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Status::from_code(rc))
    }
}

#[cfg(feature = "binder_bridge")]
pub fn init_hal() -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_init_hal() })
}

#[cfg(feature = "binder_bridge")]
pub fn poll_events(out: &mut [SensorEvent]) -> SensorResult<usize> {
    if out.is_empty() {
        return Ok(0);
    }
    const _: () = {
        assert!(core::mem::size_of::<SsEventC>() == core::mem::size_of::<SensorEvent>());
        assert!(core::mem::align_of::<SsEventC>() == core::mem::align_of::<SensorEvent>());
    };
    let rc = unsafe { ffi::ss_bridge_poll_events(out.as_mut_ptr().cast::<SsEventC>(), out.len()) };
    if rc < 0 {
        Err(Status::from_code(rc))
    } else {
        Ok(rc as usize)
    }
}

#[cfg(feature = "binder_bridge")]
pub fn activate(handle: SensorHandle, enabled: bool) -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_activate(handle, enabled) })
}

#[cfg(feature = "binder_bridge")]
pub fn batch(handle: SensorHandle, period_ns: i64, latency_ns: i64) -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_batch(handle, period_ns, latency_ns) })
}

#[cfg(feature = "binder_bridge")]
pub fn flush(handle: SensorHandle) -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_flush(handle) })
}

#[cfg(feature = "binder_bridge")]
pub fn set_operation_mode(mode: u32) -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_set_operation_mode(mode) })
}

#[cfg(feature = "binder_bridge")]
pub fn inject_event(event: &SensorEvent) -> SensorResult<()> {
    let c_event = SsEventC::from(*event);
    map_status(unsafe { ffi::ss_bridge_inject_event(&c_event as *const SsEventC) })
}

#[cfg(feature = "binder_bridge")]
pub fn start_binder_service() -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_start_binder_service() })
}

#[cfg(feature = "binder_bridge")]
pub fn acquire_wakelock() -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_acquire_wakelock() })
}

#[cfg(feature = "binder_bridge")]
pub fn release_wakelock() -> SensorResult<()> {
    map_status(unsafe { ffi::ss_bridge_release_wakelock() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_size_and_align_parity() {
        assert_eq!(size_of::<SsEventC>(), size_of::<SensorEvent>());
        assert_eq!(align_of::<SsEventC>(), align_of::<SensorEvent>());
        assert_eq!(align_of::<SsEventC>(), 16);
        assert_eq!(size_of::<SsEventC>(), 112);
    }

    #[test]
    fn abi_field_offset_parity() {
        assert_eq!(offset_of!(SsEventC, sensor), offset_of!(SensorEvent, sensor));
        assert_eq!(
            offset_of!(SsEventC, sensor_type),
            offset_of!(SensorEvent, sensor_type)
        );
        assert_eq!(
            offset_of!(SsEventC, timestamp),
            offset_of!(SensorEvent, timestamp)
        );
        assert_eq!(offset_of!(SsEventC, status), offset_of!(SensorEvent, status));
        assert_eq!(offset_of!(SsEventC, flags), offset_of!(SensorEvent, flags));
        assert_eq!(offset_of!(SsEventC, _pad), offset_of!(SensorEvent, _pad));
        assert_eq!(offset_of!(SsEventC, data), offset_of!(SensorEvent, data));
        assert_eq!(
            offset_of!(SsEventC, u64_data),
            offset_of!(SensorEvent, u64_data)
        );

        assert_eq!(offset_of!(SsEventC, sensor), 0);
        assert_eq!(offset_of!(SsEventC, sensor_type), 4);
        assert_eq!(offset_of!(SsEventC, timestamp), 8);
        assert_eq!(offset_of!(SsEventC, status), 16);
        assert_eq!(offset_of!(SsEventC, flags), 17);
        assert_eq!(offset_of!(SsEventC, _pad), 18);
        assert_eq!(offset_of!(SsEventC, data), 24);
        assert_eq!(offset_of!(SsEventC, u64_data), 88);
    }

    #[test]
    fn round_trip_event_conversion() {
        let mut data = [0.0f32; 16];
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = (i as f32) * 1.25 - 4.5;
        }

        let original = SensorEvent {
            sensor: 42,
            sensor_type: 1,
            timestamp: 1_234_567_890_123,
            status: 3,
            flags: 0x05,
            _pad: [1, 2, 3, 4, 5, 6],
            data,
            u64_data: [0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF],
        };

        let c_ev: SsEventC = original.into();
        let back: SensorEvent = c_ev.into();

        assert_eq!(back.sensor, original.sensor);
        assert_eq!(back.sensor_type, original.sensor_type);
        assert_eq!(back.timestamp, original.timestamp);
        assert_eq!(back.status, original.status);
        assert_eq!(back.flags, original.flags);
        assert_eq!(back._pad, original._pad);
        assert_eq!(back.data, original.data);
        assert_eq!(back.u64_data, original.u64_data);
    }

    #[test]
    fn default_ss_event_is_zeroed() {
        let ev = SsEventC::default();
        assert_eq!(ev.sensor, 0);
        assert_eq!(ev.sensor_type, 0);
        assert_eq!(ev.timestamp, 0);
        assert_eq!(ev.status, 0);
        assert_eq!(ev.flags, 0);
        assert_eq!(ev._pad, [0u8; 6]);
        assert_eq!(ev.data, [0.0f32; 16]);
        assert_eq!(ev.u64_data, [0u64; 2]);
    }
}
