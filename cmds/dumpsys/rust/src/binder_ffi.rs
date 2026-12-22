// Copyright (C) 2026 Yasvara OS
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Raw FFI to `libbinder_ndk`, Linux `/dev/binder` ioctl client (for `IServiceManager::listServices`,
//! `checkService` handle lookup, and `DEBUG_PID_TRANSACTION`), and `/dev/binderfs/binder_logs`
//! parsing (replacing `libbinderdebug`). Zero external crates.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::raw::{c_char, c_int, c_ulong, c_void};
use std::ptr;

pub const STATUS_OK: i32 = 0;
pub const STATUS_UNKNOWN_ERROR: i32 = i32::MIN;
pub const STATUS_NO_MEMORY: i32 = -12; // -ENOMEM
pub const STATUS_INVALID_OPERATION: i32 = -38; // -ENOSYS
pub const STATUS_BAD_VALUE: i32 = -22; // -EINVAL
pub const STATUS_BAD_TYPE: i32 = STATUS_UNKNOWN_ERROR + 1;
pub const STATUS_NAME_NOT_FOUND: i32 = -2; // -ENOENT
pub const STATUS_PERMISSION_DENIED: i32 = -1; // -EPERM
pub const STATUS_NO_INIT: i32 = -19; // -ENODEV
pub const STATUS_ALREADY_EXISTS: i32 = -17; // -EEXIST
pub const STATUS_DEAD_OBJECT: i32 = -32; // -EPIPE
pub const STATUS_FAILED_TRANSACTION: i32 = STATUS_UNKNOWN_ERROR + 2;
pub const STATUS_BAD_INDEX: i32 = -75; // -EOVERFLOW
pub const STATUS_NOT_ENOUGH_DATA: i32 = -61; // -ENODATA
pub const STATUS_WOULD_BLOCK: i32 = -11; // -EWOULDBLOCK
pub const STATUS_TIMED_OUT: i32 = -110; // -ETIMEDOUT
pub const STATUS_UNKNOWN_TRANSACTION: i32 = -74; // -EBADMSG
pub const STATUS_FDS_NOT_ALLOWED: i32 = STATUS_UNKNOWN_ERROR + 7;
pub const STATUS_UNEXPECTED_NULL: i32 = STATUS_UNKNOWN_ERROR + 8;

/// IServiceManager dump priority flags (matching `android/os/IServiceManager.aidl`).
pub const DUMP_FLAG_PRIORITY_CRITICAL: i32 = 1 << 0;
pub const DUMP_FLAG_PRIORITY_HIGH: i32 = 1 << 1;
pub const DUMP_FLAG_PRIORITY_NORMAL: i32 = 1 << 2;
pub const DUMP_FLAG_PRIORITY_DEFAULT: i32 = 1 << 3;
pub const DUMP_FLAG_PRIORITY_ALL: i32 = DUMP_FLAG_PRIORITY_CRITICAL
    | DUMP_FLAG_PRIORITY_HIGH
    | DUMP_FLAG_PRIORITY_NORMAL
    | DUMP_FLAG_PRIORITY_DEFAULT;
pub const DUMP_FLAG_PROTO: i32 = 1 << 4;

/// Opaque NDK binder handle.
#[repr(C)]
pub struct AIBinder {
    _private: [u8; 0],
}

extern "C" {
    pub fn ABinderProcess_startThreadPool();
    pub fn AServiceManager_checkService(instance: *const c_char) -> *mut AIBinder;
    pub fn AServiceManager_waitForService(instance: *const c_char) -> *mut AIBinder;
    pub fn AIBinder_dump(
        binder: *mut AIBinder,
        fd: c_int,
        args: *const *const c_char,
        num_args: u32,
    ) -> i32;
    pub fn AIBinder_decStrong(binder: *mut AIBinder);
    pub fn AIBinder_isRemote(binder: *const AIBinder) -> bool;
    pub fn AIBinder_requiresVintfDeclaration(binder: *mut AIBinder) -> bool;
    pub fn AIBinder_isSystemStable(binder: *mut AIBinder) -> bool;
    pub fn AIBinder_isVendorStable(binder: *mut AIBinder) -> bool;
}

/// Owned RAII wrapper around `AIBinder*`.
pub struct ServiceBinder {
    ptr: *mut AIBinder,
}

// AIBinder* is reference-counted and thread-safe for cross-thread binder calls.
unsafe impl Send for ServiceBinder {}
unsafe impl Sync for ServiceBinder {}

impl ServiceBinder {
    pub fn check_service(name: &str) -> Option<Self> {
        let c_name = CString::new(name).ok()?;
        let ptr = unsafe { AServiceManager_checkService(c_name.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub fn wait_for_service(name: &str) -> Option<Self> {
        let c_name = CString::new(name).ok()?;
        let ptr = unsafe { AServiceManager_waitForService(c_name.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub fn dump(&self, fd: c_int, args: &[String]) -> i32 {
        let mut c_args: Vec<CString> = Vec::with_capacity(args.len());
        for arg in args {
            match CString::new(arg.as_str()) {
                Ok(s) => c_args.push(s),
                Err(_) => return STATUS_BAD_VALUE,
            }
        }
        let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
        let args_ptr = if ptrs.is_empty() {
            ptr::null()
        } else {
            ptrs.as_ptr()
        };
        unsafe { AIBinder_dump(self.ptr, fd, args_ptr, ptrs.len() as u32) }
    }

    pub fn is_remote(&self) -> bool {
        unsafe { AIBinder_isRemote(self.ptr) }
    }

    /// Mirrors `android::internal::Stability::debugToString`.
    pub fn stability_string(&self) -> &'static str {
        unsafe {
            if AIBinder_requiresVintfDeclaration(self.ptr) {
                "vintf stability"
            } else if AIBinder_isSystemStable(self.ptr) {
                "system stability"
            } else if AIBinder_isVendorStable(self.ptr) {
                "vendor stability"
            } else {
                "undeclared stability"
            }
        }
    }
}

impl Drop for ServiceBinder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { AIBinder_decStrong(self.ptr) };
        }
    }
}

pub fn start_thread_pool() {
    unsafe { ABinderProcess_startThreadPool() };
}

pub fn status_to_string(status: i32) -> String {
    match status {
        STATUS_OK => "OK".to_string(),
        STATUS_UNKNOWN_ERROR => "UNKNOWN_ERROR".to_string(),
        STATUS_NO_MEMORY => "NO_MEMORY".to_string(),
        STATUS_INVALID_OPERATION => "INVALID_OPERATION".to_string(),
        STATUS_BAD_VALUE => "BAD_VALUE".to_string(),
        STATUS_BAD_TYPE => "BAD_TYPE".to_string(),
        STATUS_NAME_NOT_FOUND => "NAME_NOT_FOUND".to_string(),
        STATUS_PERMISSION_DENIED => "PERMISSION_DENIED".to_string(),
        STATUS_NO_INIT => "NO_INIT".to_string(),
        STATUS_ALREADY_EXISTS => "ALREADY_EXISTS".to_string(),
        STATUS_DEAD_OBJECT => "DEAD_OBJECT".to_string(),
        STATUS_FAILED_TRANSACTION => "FAILED_TRANSACTION".to_string(),
        STATUS_BAD_INDEX => "BAD_INDEX".to_string(),
        STATUS_NOT_ENOUGH_DATA => "NOT_ENOUGH_DATA".to_string(),
        STATUS_WOULD_BLOCK => "WOULD_BLOCK".to_string(),
        STATUS_TIMED_OUT => "TIMED_OUT".to_string(),
        STATUS_UNKNOWN_TRANSACTION => "UNKNOWN_TRANSACTION".to_string(),
        STATUS_FDS_NOT_ALLOWED => "FDS_NOT_ALLOWED".to_string(),
        STATUS_UNEXPECTED_NULL => "UNEXPECTED_NULL".to_string(),
        other => {
            if other < 0 {
                let err = -other;
                let msg = errno_string(err);
                format!("{other} ({msg})")
            } else {
                format!("{other}")
            }
        }
    }
}

// ============================================================================
// Direct Linux `/dev/binder` (or `/dev/vndbinder`) ioctl client for operations
// not exposed by `libbinder_ndk`:
//   - `IServiceManager::listServices(dumpPriority)`
//   - `IServiceManager::checkService(name)` -> kernel binder handle
//   - `DEBUG_PID_TRANSACTION` (`_PID`)
// ============================================================================

const O_RDWR: c_int = 2;
const O_CLOEXEC: c_int = 0o2000000;
const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const EINTR: c_int = 4;

const BINDER_MMAP_SIZE: usize = 128 * 1024;
const BINDER_WRITE_READ: c_ulong = 0xC030_6201;
const BINDER_SET_MAX_THREADS: c_ulong = 0x4004_6205;

const BC_TRANSACTION: u32 = 0x4040_6300;
const BC_FREE_BUFFER: u32 = 0x4008_6303;
const BC_RELEASE: u32 = 0x4004_6305;

const BR_ERROR: u32 = 0x8004_7200;
const BR_OK: u32 = 0x0000_7201;
const BR_TRANSACTION: u32 = 0x8040_7202;
const BR_REPLY: u32 = 0x8040_7203;
const BR_DEAD_REPLY: u32 = 0x0000_7205;
const BR_TRANSACTION_COMPLETE: u32 = 0x0000_7206;
const BR_INCREFS: u32 = 0x8010_7207;
const BR_ACQUIRE: u32 = 0x8010_7208;
const BR_RELEASE: u32 = 0x8010_7209;
const BR_DECREFS: u32 = 0x8010_720A;
const BR_NOOP: u32 = 0x0000_720C;
const BR_SPAWN_LOOPER: u32 = 0x0000_720D;
const BR_FAILED_REPLY: u32 = 0x0000_7211;
const BR_FROZEN_REPLY: u32 = 0x0000_7212;
const BR_ONEWAY_SPAM_SUSPECT: u32 = 0x0000_7213;

const BINDER_TYPE_HANDLE: u32 = 0x7368_2A85; // B_PACK_CHARS('s', 'h', '*', 0x85)
const DEBUG_PID_TRANSACTION: u32 = 0x5F50_4944; // B_PACK_CHARS('_', 'P', 'I', 'D')

// IServiceManager AIDL transaction codes (1-based from FIRST_CALL_TRANSACTION = 1).
const SM_CHECK_SERVICE_TRANSACTION: u32 = 3;
const SM_LIST_SERVICES_TRANSACTION: u32 = 6;

const STRICT_MODE_PENALTY_GATHER: i32 = i32::MIN; // 1 << 31
const UNSET_WORK_SOURCE: i32 = -1;

#[cfg(feature = "vendor")]
const BINDER_DEVICE_PATH: &[u8] = b"/dev/vndbinder\0";
#[cfg(not(feature = "vendor"))]
const BINDER_DEVICE_PATH: &[u8] = b"/dev/binder\0";

#[cfg(feature = "vendor")]
const PARCEL_HEADER_TAG: i32 = 0x564E_4452; // 'VNDR'
#[cfg(not(feature = "vendor"))]
const PARCEL_HEADER_TAG: i32 = 0x5359_5354; // 'SYST'

#[cfg(feature = "vendor")]
const BINDER_CONTEXT_NAME: &str = "vndbinder";
#[cfg(not(feature = "vendor"))]
const BINDER_CONTEXT_NAME: &str = "binder";

#[repr(C)]
#[derive(Default)]
struct BinderWriteRead {
    write_size: u64,
    write_consumed: u64,
    write_buffer: u64,
    read_size: u64,
    read_consumed: u64,
    read_buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BinderTransactionData {
    target_handle: u64, // union { __u32 handle; binder_uintptr_t ptr; }
    cookie: u64,
    code: u32,
    flags: u32,
    sender_pid: i32,
    sender_euid: u32,
    data_size: u64,
    offsets_size: u64,
    data_buffer: u64,
    offsets_buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlatBinderObject {
    obj_type: u32,
    flags: u32,
    handle: u64, // union { binder_uintptr_t binder; __u32 handle; }
    cookie: u64,
}

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn strerror(errnum: c_int) -> *const c_char;
    pub fn getpid() -> c_int;
    #[cfg_attr(target_os = "android", link_name = "__errno")]
    #[cfg_attr(not(target_os = "android"), link_name = "__errno_location")]
    fn errno_location() -> *mut c_int;
}

pub fn last_errno() -> c_int {
    unsafe { *errno_location() }
}

pub fn errno_string(err: c_int) -> String {
    unsafe {
        let ptr = strerror(err);
        if ptr.is_null() {
            format!("Unknown error {err}")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub struct BinderIoctlClient {
    fd: c_int,
    map: *mut c_void,
}

impl BinderIoctlClient {
    pub fn open() -> Result<Self, i32> {
        let fd = unsafe { open(BINDER_DEVICE_PATH.as_ptr() as *const c_char, O_RDWR | O_CLOEXEC) };
        if fd < 0 {
            return Err(-last_errno());
        }

        let max_threads: u32 = 0;
        let _ = unsafe { ioctl(fd, BINDER_SET_MAX_THREADS, &max_threads as *const u32) };

        let map = unsafe {
            mmap(
                ptr::null_mut(),
                BINDER_MMAP_SIZE,
                PROT_READ,
                MAP_PRIVATE,
                fd,
                0,
            )
        };
        if map == MAP_FAILED {
            let err = -last_errno();
            unsafe { close(fd) };
            return Err(err);
        }

        Ok(Self { fd, map })
    }

    fn write_read(&self, write_buf: &[u8], read_buf: &mut [u8]) -> Result<usize, i32> {
        let mut bwr = BinderWriteRead {
            write_size: write_buf.len() as u64,
            write_consumed: 0,
            write_buffer: if write_buf.is_empty() {
                0
            } else {
                write_buf.as_ptr() as u64
            },
            read_size: read_buf.len() as u64,
            read_consumed: 0,
            read_buffer: if read_buf.is_empty() {
                0
            } else {
                read_buf.as_mut_ptr() as u64
            },
        };

        loop {
            let rc = unsafe { ioctl(self.fd, BINDER_WRITE_READ, &mut bwr as *mut BinderWriteRead) };
            if rc >= 0 {
                return Ok(bwr.read_consumed as usize);
            }
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            return Err(-err);
        }
    }

    fn free_buffer(&self, buffer_ptr: u64) {
        let mut cmd = [0u8; 12];
        cmd[0..4].copy_from_slice(&BC_FREE_BUFFER.to_ne_bytes());
        cmd[4..12].copy_from_slice(&buffer_ptr.to_ne_bytes());
        let mut empty = [];
        let _ = self.write_read(&cmd, &mut empty);
    }

    pub fn release_handle(&self, handle: u32) {
        let mut cmd = [0u8; 8];
        cmd[0..4].copy_from_slice(&BC_RELEASE.to_ne_bytes());
        cmd[4..8].copy_from_slice(&handle.to_ne_bytes());
        let mut empty = [];
        let _ = self.write_read(&cmd, &mut empty);
    }

    fn transact(&self, target_handle: u32, code: u32, payload: &[u8]) -> Result<Vec<u8>, i32> {
        let tr = BinderTransactionData {
            target_handle: target_handle as u64,
            cookie: 0,
            code,
            flags: 0,
            sender_pid: 0,
            sender_euid: 0,
            data_size: payload.len() as u64,
            offsets_size: 0,
            data_buffer: if payload.is_empty() {
                0
            } else {
                payload.as_ptr() as u64
            },
            offsets_buffer: 0,
        };

        let mut write_buf = [0u8; 4 + std::mem::size_of::<BinderTransactionData>()];
        write_buf[0..4].copy_from_slice(&BC_TRANSACTION.to_ne_bytes());
        unsafe {
            ptr::copy_nonoverlapping(
                &tr as *const BinderTransactionData as *const u8,
                write_buf.as_mut_ptr().add(4),
                std::mem::size_of::<BinderTransactionData>(),
            );
        }

        let mut read_buf = [0u8; 256];
        let mut pending_write: &[u8] = &write_buf;

        loop {
            let consumed = self.write_read(pending_write, &mut read_buf)?;
            pending_write = &[];

            let mut off = 0usize;
            while off + 4 <= consumed {
                let cmd = u32::from_ne_bytes(read_buf[off..off + 4].try_into().unwrap());
                off += 4;
                match cmd {
                    BR_NOOP | BR_OK | BR_TRANSACTION_COMPLETE | BR_SPAWN_LOOPER
                    | BR_ONEWAY_SPAM_SUSPECT => {}
                    BR_ERROR => {
                        if off + 4 > consumed {
                            return Err(STATUS_BAD_VALUE);
                        }
                        let err = i32::from_ne_bytes(read_buf[off..off + 4].try_into().unwrap());
                        return Err(if err == 0 { STATUS_UNKNOWN_ERROR } else { err });
                    }
                    BR_DEAD_REPLY => return Err(STATUS_DEAD_OBJECT),
                    BR_FAILED_REPLY | BR_FROZEN_REPLY => return Err(STATUS_FAILED_TRANSACTION),
                    BR_INCREFS | BR_ACQUIRE | BR_RELEASE | BR_DECREFS => {
                        off += 16; // binder_ptr_cookie
                    }
                    BR_TRANSACTION => {
                        off += std::mem::size_of::<BinderTransactionData>();
                    }
                    BR_REPLY => {
                        let tr_size = std::mem::size_of::<BinderTransactionData>();
                        if off + tr_size > consumed {
                            return Err(STATUS_NOT_ENOUGH_DATA);
                        }
                        let reply_tr = unsafe {
                            ptr::read_unaligned(
                                read_buf.as_ptr().add(off) as *const BinderTransactionData
                            )
                        };
                        let data_len = reply_tr.data_size as usize;
                        let reply_bytes = if data_len > 0 && reply_tr.data_buffer != 0 {
                            let slice = unsafe {
                                std::slice::from_raw_parts(
                                    reply_tr.data_buffer as *const u8,
                                    data_len,
                                )
                            };
                            slice.to_vec()
                        } else {
                            Vec::new()
                        };
                        if reply_tr.data_buffer != 0 {
                            self.free_buffer(reply_tr.data_buffer);
                        }
                        return Ok(reply_bytes);
                    }
                    _ => return Err(STATUS_UNKNOWN_ERROR),
                }
            }
        }
    }

    /// Calls `IServiceManager::listServices(dump_priority)` on handle 0.
    pub fn list_services(&self, dump_priority: i32) -> Result<Vec<String>, i32> {
        let mut parcel = ParcelWriter::new();
        parcel.write_interface_token("android.os.IServiceManager");
        parcel.write_i32(dump_priority);

        let reply = self.transact(0, SM_LIST_SERVICES_TRANSACTION, parcel.as_slice())?;
        let mut reader = ParcelReader::new(&reply);
        let exception = reader.read_i32()?;
        if exception != 0 {
            return Err(STATUS_FAILED_TRANSACTION);
        }
        let count = reader.read_i32()?;
        if count <= 0 {
            return Ok(Vec::new());
        }
        let mut services = Vec::with_capacity(count as usize);
        for _ in 0..count {
            if let Some(s) = reader.read_string16()? {
                services.push(s);
            }
        }
        Ok(services)
    }

    /// Calls `IServiceManager::checkService(name)` on handle 0 and returns the remote handle.
    pub fn check_service_handle(&self, name: &str) -> Result<Option<u32>, i32> {
        let mut parcel = ParcelWriter::new();
        parcel.write_interface_token("android.os.IServiceManager");
        parcel.write_string16(name);

        let reply = self.transact(0, SM_CHECK_SERVICE_TRANSACTION, parcel.as_slice())?;
        let mut reader = ParcelReader::new(&reply);
        let exception = reader.read_i32()?;
        if exception != 0 {
            return Err(STATUS_FAILED_TRANSACTION);
        }
        if reader.remaining() < std::mem::size_of::<FlatBinderObject>() {
            return Ok(None);
        }
        let obj = reader.read_flat_binder_object()?;
        if obj.obj_type == BINDER_TYPE_HANDLE {
            Ok(Some(obj.handle as u32))
        } else {
            Ok(None)
        }
    }

    /// Sends `DEBUG_PID_TRANSACTION` (`_PID`) to a remote binder handle.
    pub fn get_debug_pid(&self, handle: u32) -> Result<i32, i32> {
        let reply = self.transact(handle, DEBUG_PID_TRANSACTION, &[])?;
        let mut reader = ParcelReader::new(&reply);
        let pid = reader.read_i32()?;
        if pid < 0 {
            return Err(STATUS_BAD_VALUE);
        }
        Ok(pid)
    }
}

impl Drop for BinderIoctlClient {
    fn drop(&mut self) {
        unsafe {
            if !self.map.is_null() && self.map != MAP_FAILED {
                munmap(self.map, BINDER_MMAP_SIZE);
            }
            if self.fd >= 0 {
                close(self.fd);
            }
        }
    }
}

struct ParcelWriter {
    buf: Vec<u8>,
}

impl ParcelWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
        }
    }

    fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_ne_bytes());
    }

    fn write_string16(&mut self, s: &str) {
        let utf16: Vec<u16> = s.encode_utf16().collect();
        self.write_i32(utf16.len() as i32);
        for unit in utf16 {
            self.buf.extend_from_slice(&unit.to_ne_bytes());
        }
        // NUL terminator
        self.buf.extend_from_slice(&0u16.to_ne_bytes());
        // Pad to 4-byte boundary
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn write_interface_token(&mut self, iface: &str) {
        self.write_i32(STRICT_MODE_PENALTY_GATHER);
        self.write_i32(UNSET_WORK_SOURCE);
        self.write_i32(PARCEL_HEADER_TAG);
        self.write_string16(iface);
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

struct ParcelReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ParcelReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_i32(&mut self) -> Result<i32, i32> {
        if self.pos + 4 > self.buf.len() {
            return Err(STATUS_NOT_ENOUGH_DATA);
        }
        let v = i32::from_ne_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_string16(&mut self) -> Result<Option<String>, i32> {
        let len = self.read_i32()?;
        if len < 0 {
            return Ok(None);
        }
        let count = len as usize;
        let byte_len = (count + 1) * 2;
        let padded = (byte_len + 3) & !3;
        if self.pos + padded > self.buf.len() {
            return Err(STATUS_NOT_ENOUGH_DATA);
        }
        let mut units = Vec::with_capacity(count);
        for i in 0..count {
            let off = self.pos + i * 2;
            units.push(u16::from_ne_bytes([self.buf[off], self.buf[off + 1]]));
        }
        self.pos += padded;
        Ok(Some(String::from_utf16_lossy(&units)))
    }

    fn read_flat_binder_object(&mut self) -> Result<FlatBinderObject, i32> {
        let sz = std::mem::size_of::<FlatBinderObject>();
        if self.pos + sz > self.buf.len() {
            return Err(STATUS_NOT_ENOUGH_DATA);
        }
        let obj = unsafe {
            ptr::read_unaligned(self.buf.as_ptr().add(self.pos) as *const FlatBinderObject)
        };
        self.pos += sz;
        Ok(obj)
    }
}

// ============================================================================
// Pure-Rust `/dev/binderfs/binder_logs/proc/<pid>` parser (replaces libbinderdebug)
// ============================================================================

#[derive(Default, Debug)]
pub struct BinderPidInfo {
    pub thread_usage: u32,
    pub thread_count: u32,
}

fn open_binder_proc_log(pid: i32) -> Result<File, i32> {
    let primary = format!("/dev/binderfs/binder_logs/proc/{pid}");
    match File::open(&primary) {
        Ok(f) => Ok(f),
        Err(_) => {
            let fallback = format!("/d/binder/proc/{pid}");
            File::open(&fallback).map_err(|e| -e.raw_os_error().unwrap_or(2))
        }
    }
}

fn scan_binder_context<F>(pid: i32, context_name: &str, mut on_line: F) -> i32
where
    F: FnMut(&str),
{
    let file = match open_binder_proc_log(pid) {
        Ok(f) => f,
        Err(status) => return status,
    };
    let reader = BufReader::new(file);
    let mut is_desired_context = false;

    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            break;
        };
        if line.starts_with("context") {
            is_desired_context = line.split(' ').next_back() == Some(context_name);
            continue;
        }
        if !is_desired_context {
            continue;
        }
        on_line(&line);
    }
    STATUS_OK
}

/// Mirrors `android::getBinderPidInfo` for `--thread`.
pub fn get_binder_pid_info(pid: i32) -> Result<BinderPidInfo, i32> {
    let mut info = BinderPidInfo::default();
    let status = scan_binder_context(pid, BINDER_CONTEXT_NAME, |line| {
        if line.starts_with("  thread ") {
            if let Some(pos) = line.find("l ") {
                let bytes = line.as_bytes();
                if pos + 3 < bytes.len() {
                    let is_in_use = bytes[pos + 2] != b'1';
                    let is_binder_thread = bytes[pos + 3] != b'0';
                    if !is_binder_thread {
                        return;
                    }
                    if is_in_use {
                        info.thread_usage += 1;
                    }
                    info.thread_count += 1;
                }
            }
        }
    });
    if status != STATUS_OK {
        return Err(status);
    }
    Ok(info)
}

/// Mirrors `android::getBinderClientPids` for `--clients`.
pub fn get_binder_client_pids(my_pid: i32, service_pid: i32, handle: u32) -> Result<Vec<i32>, i32> {
    let mut target_node: i32 = -1;
    let status = scan_binder_context(my_pid, BINDER_CONTEXT_NAME, |line| {
        if !line.starts_with("  ref ") {
            return;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() > 5 {
            if let Ok(desc) = tokens[3].parse::<u32>() {
                if desc == handle {
                    if let Ok(node) = tokens[5].parse::<i32>() {
                        target_node = node;
                    }
                }
            }
        }
    });
    if status != STATUS_OK || target_node < 0 {
        return if status != STATUS_OK {
            Err(status)
        } else {
            Ok(Vec::new())
        };
    }

    let mut pids = Vec::new();
    let status = scan_binder_context(service_pid, BINDER_CONTEXT_NAME, |line| {
        if !line.starts_with("  node ") {
            return;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 2 || tokens[1] == "work" {
            return;
        }
        let node_str = tokens[1].trim_end_matches(':');
        let Ok(matched_node) = node_str.parse::<i32>() else {
            return;
        };
        if matched_node != target_node {
            return;
        }
        let mut in_proc = false;
        for token in tokens {
            if token == "proc" {
                in_proc = true;
            } else if in_proc {
                if let Ok(client_pid) = token.parse::<i32>() {
                    pids.push(client_pid);
                } else {
                    return;
                }
            }
        }
    });
    if status != STATUS_OK {
        return Err(status);
    }
    pids.retain(|&p| p != my_pid);
    Ok(pids)
}
