//! `libinstalld_rs` — Native SM8735-optimized Rust FFI core for AOSP `installd`.
//!
//! Zero external crate dependencies (pure `std` + Linux syscalls/libc + AArch64 NEON/CRC32C/LSE).

#![allow(clippy::all)]
#![allow(clippy::undocumented_unsafe_blocks)]
#![allow(unsafe_op_in_unsafe_fn)]

pub mod cache_evict;
pub mod dexopt_guard;
pub mod f2fs_ioctl;
pub mod parallel_walk;
pub mod quota_engine;
pub mod safe_fd;
pub mod simd_path;
pub mod snapshot_copy;
pub mod xattr_selinux;

#[cfg(feature = "daemon")]
pub mod daemon;
#[cfg(feature = "daemon")]
pub mod paths;
#[cfg(feature = "daemon")]
pub mod selinux_ffi;
#[cfg(feature = "daemon")]
pub mod service;
