// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// selinux_ffi.rs — Safe Rust bindings to Android `libselinux`, system properties,
// and NEON-accelerated lazy restorecon with crash-resilient xattr fence.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::io;
use std::ptr;

use crate::xattr_selinux::bytes_eq_fast;

pub const SELINUX_ANDROID_RESTORECON_RECURSE: u32 = 4;
const SELINUX_CB_LOG: c_int = 0;

const K_XATTR_RESTORECON_IN_PROGRESS: &[u8] = b"trusted.restorecon_in_progress\0";

extern "C" {
    fn is_selinux_enabled() -> c_int;
    fn selinux_status_open(fallback: c_int) -> c_int;
    fn selinux_set_callback(cb_type: c_int, cb: SelinuxCallback);
    fn selinux_log_callback(cb_type: c_int, fmt: *const c_char, ...) -> c_int;
    fn selinux_android_restorecon(file: *const c_char, flags: c_uint) -> c_int;
    fn selinux_android_restorecon_pkgdir(
        pkgdir: *const c_char,
        seinfo: *const c_char,
        uid: libc::uid_t,
        flags: c_uint,
    ) -> c_int;
    fn lgetfilecon(path: *const c_char, con: *mut *mut c_char) -> c_int;
    fn lsetfilecon(path: *const c_char, con: *const c_char) -> c_int;
    fn freecon(con: *mut c_char);
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

#[repr(C)]
union SelinuxCallback {
    func_log: unsafe extern "C" fn(c_int, *const c_char, ...) -> c_int,
}

const ANDROID_LOG_INFO: c_int = 4;
const ANDROID_LOG_WARN: c_int = 5;
const ANDROID_LOG_ERROR: c_int = 6;
const LOG_TAG_CSTR: &[u8] = b"installd\0";

#[inline]
pub fn log_info(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe {
            __android_log_write(ANDROID_LOG_INFO, LOG_TAG_CSTR.as_ptr().cast(), c.as_ptr());
        }
    }
}

#[inline]
pub fn log_warn(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe {
            __android_log_write(ANDROID_LOG_WARN, LOG_TAG_CSTR.as_ptr().cast(), c.as_ptr());
        }
    }
}

#[inline]
pub fn log_error(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe {
            __android_log_write(ANDROID_LOG_ERROR, LOG_TAG_CSTR.as_ptr().cast(), c.as_ptr());
        }
    }
}

pub fn get_sysprop(key: &str) -> String {
    let Ok(ckey) = CString::new(key) else {
        return String::new();
    };
    let mut buf = [0u8; 96];
    let len = unsafe { __system_property_get(ckey.as_ptr(), buf.as_mut_ptr().cast::<c_char>()) };
    if len <= 0 {
        return String::new();
    }
    let slice = &buf[..(len as usize).min(95)];
    std::str::from_utf8(slice).unwrap_or("").to_string()
}

pub fn get_bool_prop(key: &str, default: bool) -> bool {
    match get_sysprop(key).as_str() {
        "1" | "y" | "yes" | "on" | "true" => true,
        "0" | "n" | "no" | "off" | "false" => false,
        _ => default,
    }
}

pub fn init_selinux() -> Result<(), i32> {
    unsafe {
        selinux_set_callback(
            SELINUX_CB_LOG,
            SelinuxCallback {
                func_log: selinux_log_callback,
            },
        );
        if is_selinux_enabled() > 0 && selinux_status_open(1) < 0 {
            return Err(io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO));
        }
    }
    Ok(())
}

pub fn restorecon(path: &str, flags: u32) -> Result<(), i32> {
    let cpath = CString::new(path).map_err(|_| libc::EINVAL)?;
    let rc = unsafe { selinux_android_restorecon(cpath.as_ptr(), flags) };
    if rc < 0 {
        Err(io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO))
    } else {
        Ok(())
    }
}

pub fn restorecon_pkgdir(path: &str, seinfo: &str, uid: u32, flags: u32) -> Result<(), i32> {
    let cpath = CString::new(path).map_err(|_| libc::EINVAL)?;
    let cseinfo = CString::new(seinfo).map_err(|_| libc::EINVAL)?;
    let rc = unsafe { selinux_android_restorecon_pkgdir(cpath.as_ptr(), cseinfo.as_ptr(), uid, flags) };
    if rc < 0 {
        Err(io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO))
    } else {
        Ok(())
    }
}

/// RAII guard for heap-allocated SELinux context strings returned by `lgetfilecon`.
/// Guarantees `freecon` is invoked on every exit path, including early returns and panics.
struct SelinuxConGuard(*mut c_char);

impl Drop for SelinuxConGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { freecon(self.0) };
        }
    }
}

pub fn get_lfilecon(path: &str) -> Option<Vec<u8>> {
    let cpath = CString::new(path).ok()?;
    let mut con: *mut c_char = ptr::null_mut();
    let rc = unsafe { lgetfilecon(cpath.as_ptr(), &mut con) };
    let guard = SelinuxConGuard(con);
    if rc < 0 || guard.0.is_null() {
        return None;
    }
    let bytes = unsafe { CStr::from_ptr(guard.0).to_bytes().to_vec() };
    Some(bytes)
}

pub fn set_lfilecon(path: &str, con: &[u8]) -> Result<(), i32> {
    let cpath = CString::new(path).map_err(|_| libc::EINVAL)?;
    let ccon = CString::new(con).map_err(|_| libc::EINVAL)?;
    let rc = unsafe { lsetfilecon(cpath.as_ptr(), ccon.as_ptr()) };
    if rc < 0 {
        Err(io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO))
    } else {
        Ok(())
    }
}

fn get_restorecon_in_progress(path: &str) -> bool {
    let Ok(cpath) = CString::new(path) else {
        return false;
    };
    let rc = unsafe {
        libc::lgetxattr(
            cpath.as_ptr(),
            K_XATTR_RESTORECON_IN_PROGRESS.as_ptr().cast::<c_char>(),
            ptr::null_mut(),
            0,
        )
    };
    rc >= 0
}

struct RestoreconInProgressFence {
    cpath: CString,
}

impl RestoreconInProgressFence {
    fn new(path: &str) -> Option<Self> {
        let cpath = CString::new(path).ok()?;
        let val: u8 = 1;
        unsafe {
            libc::lsetxattr(
                cpath.as_ptr(),
                K_XATTR_RESTORECON_IN_PROGRESS.as_ptr().cast::<c_char>(),
                (&val as *const u8).cast::<c_void>(),
                1,
                0,
            );
        }
        Some(Self { cpath })
    }
}

impl Drop for RestoreconInProgressFence {
    fn drop(&mut self) {
        unsafe {
            libc::lremovexattr(
                self.cpath.as_ptr(),
                K_XATTR_RESTORECON_IN_PROGRESS.as_ptr().cast::<c_char>(),
            );
        }
    }
}

/// Lazy restorecon matching AOSP `restorecon_app_data_lazy`, using NEON `bytes_eq_fast`
/// for label comparison and an RAII xattr fence to resume interrupted recursive relabels.
pub fn restorecon_app_data_lazy(
    path: &str,
    seinfo: &str,
    uid: u32,
    existing: bool,
) -> Result<(), i32> {
    if !existing {
        return restorecon_pkgdir(path, seinfo, uid, SELINUX_ANDROID_RESTORECON_RECURSE);
    }

    let in_progress = get_restorecon_in_progress(path);
    let mut changed = false;

    if !in_progress {
        let before = get_lfilecon(path).ok_or(libc::EIO)?;
        restorecon_pkgdir(path, seinfo, uid, 0)?;
        let after = get_lfilecon(path).ok_or(libc::EIO)?;
        changed = !bytes_eq_fast(&before, &after);
    }

    if in_progress || changed {
        let path_owned = path.to_string();
        let seinfo_owned = seinfo.to_string();
        let run = move || -> Result<(), i32> {
            let _fence = RestoreconInProgressFence::new(&path_owned);
            restorecon_pkgdir(
                &path_owned,
                &seinfo_owned,
                uid,
                SELINUX_ANDROID_RESTORECON_RECURSE,
            )
        };
        if in_progress {
            std::thread::spawn(move || {
                if let Err(e) = run() {
                    log_error(&format!("Async resume restorecon failed: errno={e}"));
                }
            });
        } else {
            run()?;
        }
    }

    Ok(())
}
