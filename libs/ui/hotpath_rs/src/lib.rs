// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Pure `#![no_std]` Rust Edition 2024 + handwritten baseline AArch64 NEON128
//! hot-path kernels for `frameworks/native/libs/ui` (`libui` & `libui-types`).

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

/// ABI-compatible mirror of `android::Rect` / `ARect` (`{ int32_t left, top, right, bottom; }`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UiRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl UiRect {
    pub const EMPTY: Self = Self {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };

    #[inline(always)]
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.left >= self.right || self.top >= self.bottom
    }
}

/// ABI-compatible mirror of `android::FloatRect` (`{ float left, top, right, bottom; }`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UiFloatRect {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

pub mod colorspace;
pub mod debug_dep;
pub mod fence_time;
pub mod graphic_buffer;
pub mod pixel_format;
pub mod rect;
pub mod region_bool;
pub mod region_xform;
pub mod transform;
