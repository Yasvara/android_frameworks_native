// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Pure `#![no_std]` Rust Edition 2024 + handwritten baseline AArch64 NEON128
//! hotpath core for `frameworks/native/libs/binder`.

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

pub mod ipc_state;
pub mod obj_stability;
pub mod parcel_objects;
pub mod parcel_utf;
