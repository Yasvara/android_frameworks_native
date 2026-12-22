// SPDX-License-Identifier: Apache-2.0
//! Yasvara OS native Rust `sensorservice` core library.
//!
//! Zero external crate dependencies, hand-written AArch64 NEON SIMD fusion &
//! virtual sensor synthesis, ARMv9.2 hardware CRC32C maps (`yasvara_hw`), and
//! zero-allocation event dispatch pipelines.

pub mod bridge;
pub mod direct_connection;
pub mod event_connection;
pub mod event_log;
pub mod fusion;
#[cfg(feature = "fusion_ffi")]
pub mod fusion_ffi;
pub mod policy;
pub mod sensor_device;
pub mod sensor_registry;
pub mod service;
pub mod types;
pub mod virtual_sensors;
