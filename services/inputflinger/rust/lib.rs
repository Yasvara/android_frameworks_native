/*
 * Copyright 2023 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! # The rust component of InputFlinger
//!
//! We use cxxbridge to create IInputFlingerRust - the Rust component of inputflinger - and
//! pass it back to C++ as a local AIDL interface.

mod bounce_keys_filter;
mod input_filter;
mod input_filter_thread;
mod neon_coord_transform;
mod slow_keys_filter;
mod sticky_keys_filter;
mod thp_shm_consumer;

use crate::input_filter::InputFilter;
use binder::{
    unstable_api::{new_spibinder, AIBinder},
    BinderFeatures, Interface, StatusCode, Strong,
};
use com_android_server_inputflinger::aidl::com::android::server::inputflinger::{
    IInputFilter::{BnInputFilter, IInputFilter, IInputFilterCallbacks::IInputFilterCallbacks},
    IInputFlingerRust::{
        BnInputFlingerRust, IInputFlingerRust,
        IInputFlingerRustBootstrapCallback::IInputFlingerRustBootstrapCallback,
    },
};
use log::debug;

const LOG_TAG: &str = "inputflinger_bootstrap";

#[cxx::bridge]
#[allow(unsafe_op_in_unsafe_fn)]
mod ffi {
    /// 2D affine coordinate transform with viewport clamping, passed from C++
    /// `InputReader` into the Rust NEON batch transformer.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct ShmAffineTransform {
        a: f32,
        b: f32,
        tx: f32,
        c: f32,
        d: f32,
        ty: f32,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
    }

    /// Single transformed touch contact point exported to C++ `InputReader`.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct ShmTouchPointOut {
        x: f32,
        y: f32,
        tracking_id: i32,
        major: u16,
        minor: u16,
        pressure: u16,
        slot: u8,
        action: u8,
        tool_type: u8,
        flags: u8,
    }

    /// Single drained and coordinate-transformed touch frame exported to C++.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct ShmTouchFrameOut {
        ts_ns: u64,
        count: u16,
        flags: u16,
        points: [ShmTouchPointOut; 10],
    }

    extern "C++" {
        include!("InputFlingerBootstrap.h");
        type IInputFlingerRustBootstrapCallbackAIBinder;
    }

    extern "Rust" {
        unsafe fn create_inputflinger_rust(
            callback: *mut IInputFlingerRustBootstrapCallbackAIBinder,
        );

        unsafe fn thp_shm_drain_batch(
            ring_ptr: *mut u8,
            tf: &ShmAffineTransform,
            out_frames: &mut [ShmTouchFrameOut],
        ) -> usize;

        unsafe fn thp_shm_set_sleeping(ring_ptr: *mut u8, sleeping: bool) -> bool;

        unsafe fn thp_shm_update_heartbeat(ring_ptr: *mut u8, now_ns: u64);

        unsafe fn thp_shm_is_valid(ring_ptr: *mut u8) -> bool;
    }
}

/// Drains up to `out_frames.len()` frames from the mapped `ThpShmRing` at
/// `ring_ptr`, applies `tf` via the ARM64 NEON (or scalar fallback) batch
/// transformer, and writes C++-ready [`ffi::ShmTouchFrameOut`] structs.
///
/// # Safety
/// - `ring_ptr`, if non-null and 64-byte aligned, must point to a valid mapped
///   `thp_shm_ring::ThpShmRing`.
/// - Only one consumer thread may drain a given ring concurrently.
unsafe fn thp_shm_drain_batch(
    ring_ptr: *mut u8,
    tf: &ffi::ShmAffineTransform,
    out_frames: &mut [ffi::ShmTouchFrameOut],
) -> usize {
    use crate::neon_coord_transform::AffineTransform2D;
    use crate::thp_shm_consumer::{shm_drain_batch, ShmTouchFrame, MAX_SWEEP_FRAMES};
    use thp_shm_ring::{ThpShmRing, THP_SHM_MAX_POINTS};

    if out_frames.is_empty() {
        return 0;
    }

    let affine = AffineTransform2D {
        a: tf.a,
        b: tf.b,
        tx: tf.tx,
        c: tf.c,
        d: tf.d,
        ty: tf.ty,
        min_x: tf.min_x,
        max_x: tf.max_x,
        min_y: tf.min_y,
        max_y: tf.max_y,
    };

    let ring = ring_ptr as *mut ThpShmRing;
    let mut total = 0usize;
    let mut scratch = [ShmTouchFrame::default(); MAX_SWEEP_FRAMES];

    while total < out_frames.len() {
        let want = (out_frames.len() - total).min(MAX_SWEEP_FRAMES);
        // SAFETY: Caller guarantees valid single-consumer ring access.
        let n = unsafe { shm_drain_batch(ring, &affine, &mut scratch[..want], want) };
        if n == 0 {
            break;
        }

        for i in 0..n {
            let src = &scratch[i];
            let count = (src.count as usize).min(THP_SHM_MAX_POINTS);
            let mut dst = ffi::ShmTouchFrameOut {
                ts_ns: src.ts_ns,
                count: count as u16,
                flags: src.flags,
                points: [ffi::ShmTouchPointOut::default(); 10],
            };
            for p in 0..count {
                dst.points[p] = ffi::ShmTouchPointOut {
                    x: src.x[p],
                    y: src.y[p],
                    tracking_id: src.tracking_id[p],
                    major: src.major[p],
                    minor: src.minor[p],
                    pressure: src.pressure[p],
                    slot: src.slot[p],
                    action: src.action[p],
                    tool_type: src.tool_type[p],
                    flags: 0,
                };
            }
            out_frames[total + i] = dst;
        }

        total += n;
        if n < want {
            break;
        }
    }

    total
}

/// Updates the consumer sleeping state on `ring_ptr`.
///
/// When `sleeping` is `true`, returns `true` if the ring is still empty after
/// the `SeqCst` handshake and the caller may safely block; returns `false` if
/// new frames arrived or the ring pointer is invalid.
///
/// # Safety
/// `ring_ptr`, if non-null and 64-byte aligned, must point to a valid mapped
/// `thp_shm_ring::ThpShmRing`.
unsafe fn thp_shm_set_sleeping(ring_ptr: *mut u8, sleeping: bool) -> bool {
    let ring = ring_ptr as *mut thp_shm_ring::ThpShmRing;
    // SAFETY: Caller guarantees valid mapped ring if non-null and aligned.
    unsafe { crate::thp_shm_consumer::shm_set_consumer_sleeping(ring, sleeping) }
}

/// Updates the consumer monotonic heartbeat timestamp (ns) on `ring_ptr`.
///
/// # Safety
/// `ring_ptr`, if non-null and 64-byte aligned, must point to a valid mapped
/// `thp_shm_ring::ThpShmRing`.
unsafe fn thp_shm_update_heartbeat(ring_ptr: *mut u8, now_ns: u64) {
    let ring = ring_ptr as *mut thp_shm_ring::ThpShmRing;
    // SAFETY: Caller guarantees valid mapped ring if non-null and aligned.
    unsafe { crate::thp_shm_consumer::shm_update_heartbeat(ring, now_ns) }
}

/// Validates that `ring_ptr` points to an initialized, ABI-compatible
/// `thp_shm_ring::ThpShmRing`.
///
/// # Safety
/// `ring_ptr`, if non-null and 64-byte aligned, must point to readable memory
/// of at least `size_of::<thp_shm_ring::ThpShmHeader>()` bytes.
unsafe fn thp_shm_is_valid(ring_ptr: *mut u8) -> bool {
    let ring = ring_ptr as *mut thp_shm_ring::ThpShmRing;
    // SAFETY: Caller guarantees readable header memory if non-null and aligned.
    unsafe { crate::thp_shm_consumer::shm_is_valid(ring) }
}

/// Create the IInputFlingerRust implementation.
/// This is the singular entry point from C++ into Rust.
/// The `callback` parameter must be a valid pointer to an AIBinder implementation of
/// the `IInputFlingerRustBootstrapCallback` interface. The IInputFlingerRust implementation that
/// is created will be passed back through the callback from within this function.
/// NOTE: This function must not hold a strong reference to the callback beyond its scope.
///
/// # Safety
///
/// The provided `callback` must be a valid pointer to an `AIBinder` interface of type
/// `IInputFlingerRustBootstrapCallback`, and the caller must give this function ownership of one
/// strong refcount to the interface. See `binder::unstable_api::new_spibinder`.
unsafe fn create_inputflinger_rust(callback: *mut ffi::IInputFlingerRustBootstrapCallbackAIBinder) {
    logger::init(
        logger::Config::default()
            .with_tag_on_device(LOG_TAG)
            .with_max_level(log::LevelFilter::Trace),
    );

    let callback = callback as *mut AIBinder;
    if callback.is_null() {
        panic!("create_inputflinger_rust cannot be called with a null callback");
    }

    // SAFETY: Our caller guaranteed that `callback` is a valid pointer to an `AIBinder` and its
    // reference count has been incremented..
    let Some(callback) = (unsafe { new_spibinder(callback) }) else {
        panic!("Failed to get SpAIBinder from raw callback pointer");
    };

    let callback: Result<Strong<dyn IInputFlingerRustBootstrapCallback>, StatusCode> =
        callback.into_interface();
    match callback {
        Ok(callback) => {
            debug!("Creating InputFlingerRust");
            let service =
                BnInputFlingerRust::new_binder(InputFlingerRust {}, BinderFeatures::default());
            callback.onProvideInputFlingerRust(&service).unwrap();
        }
        Err(status) => {
            panic!("Failed to convert AIBinder into the callback interface: {}", status);
        }
    }
}

struct InputFlingerRust {}

impl Interface for InputFlingerRust {}

impl IInputFlingerRust for InputFlingerRust {
    fn createInputFilter(
        &self,
        callbacks: &Strong<dyn IInputFilterCallbacks>,
    ) -> binder::Result<Strong<dyn IInputFilter>> {
        debug!("Creating InputFilter");
        let filter = BnInputFilter::new_binder(
            InputFilter::new(callbacks.clone()),
            BinderFeatures::default(),
        );
        Result::Ok(filter)
    }
}

impl Drop for InputFlingerRust {
    fn drop(&mut self) {
        debug!("Destroying InputFlingerRust");
    }
}