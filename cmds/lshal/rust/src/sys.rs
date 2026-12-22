// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Raw libc / Linux kernel syscall bindings and 64-bit Binder ABI definitions.
//! Zero external crates — `std` + `extern "C"` libc only.

#![allow(dead_code, non_camel_case_types, non_upper_case_globals)]

use std::ffi::{CStr, CString};
use std::io;
use std::os::raw::{c_char, c_int, c_long, c_ulong, c_void};

pub type pid_t = i32;
pub type uid_t = u32;
pub type gid_t = u32;
pub type ssize_t = isize;
pub type size_t = usize;
pub type off_t = i64;
pub type binder_size_t = u64;
pub type binder_uintptr_t = u64;

pub const AID_SHELL: u32 = 2000;

pub const O_RDWR: c_int = 2;
pub const O_CLOEXEC: c_int = 0o2000000;

pub const PROT_READ: c_int = 1;
pub const MAP_PRIVATE: c_int = 2;
pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

pub const F_OK: c_int = 0;
pub const R_OK: c_int = 4;
pub const W_OK: c_int = 2;

pub const POLLIN: i16 = 0x0001;
pub const POLLERR: i16 = 0x0008;
pub const POLLHUP: i16 = 0x0010;
pub const POLLNVAL: i16 = 0x0020;

pub const EINTR: c_int = 4;
pub const SIGINT: c_int = 2;

pub const _SC_PAGESIZE: c_int = 30;

// ---------------------------------------------------------------------------
// Linux ioctl encoding helpers (generic asm-generic/ioctl.h, used by aarch64 & x86_64)
// ---------------------------------------------------------------------------
const _IOC_NRBITS: u32 = 8;
const _IOC_TYPEBITS: u32 = 8;
const _IOC_SIZEBITS: u32 = 14;
const _IOC_NRSHIFT: u32 = 0;
const _IOC_TYPESHIFT: u32 = _IOC_NRSHIFT + _IOC_NRBITS;
const _IOC_SIZESHIFT: u32 = _IOC_TYPESHIFT + _IOC_TYPEBITS;
const _IOC_DIRSHIFT: u32 = _IOC_SIZESHIFT + _IOC_SIZEBITS;

const _IOC_NONE: u32 = 0;
const _IOC_WRITE: u32 = 1;
const _IOC_READ: u32 = 2;

const fn _ioc(dir: u32, ty: u32, nr: u32, size: usize) -> c_ulong {
    (((dir) << _IOC_DIRSHIFT)
        | ((ty) << _IOC_TYPESHIFT)
        | ((nr) << _IOC_NRSHIFT)
        | ((size as u32) << _IOC_SIZESHIFT)) as c_ulong
}

const fn _iow(ty: u8, nr: u32, size: usize) -> c_ulong {
    _ioc(_IOC_WRITE, ty as u32, nr, size)
}

const fn _ior(ty: u8, nr: u32, size: usize) -> c_ulong {
    _ioc(_IOC_READ, ty as u32, nr, size)
}

const fn _iowr(ty: u8, nr: u32, size: usize) -> c_ulong {
    _ioc(_IOC_READ | _IOC_WRITE, ty as u32, nr, size)
}

// ---------------------------------------------------------------------------
// 64-bit Binder kernel ABI (linux/android/binder.h, BINDER_IPC_32BIT unset)
// ---------------------------------------------------------------------------
pub const BINDER_CURRENT_PROTOCOL_VERSION: i32 = 8;

pub const BINDER_WRITE_READ: c_ulong = _iowr(b'b', 1, std::mem::size_of::<binder_write_read>());
pub const BINDER_SET_MAX_THREADS: c_ulong = _iow(b'b', 5, std::mem::size_of::<u32>());
pub const BINDER_VERSION: c_ulong = _iowr(b'b', 9, std::mem::size_of::<binder_version>());

const fn b_pack_chars(c1: u8, c2: u8, c3: u8, c4: u8) -> u32 {
    ((c1 as u32) << 24) | ((c2 as u32) << 16) | ((c3 as u32) << 8) | (c4 as u32)
}

pub const BINDER_TYPE_BINDER: u32 = b_pack_chars(b's', b'b', b'*', 0x85);
pub const BINDER_TYPE_WEAK_BINDER: u32 = b_pack_chars(b'w', b'b', b'*', 0x85);
pub const BINDER_TYPE_HANDLE: u32 = b_pack_chars(b's', b'h', b'*', 0x85);
pub const BINDER_TYPE_WEAK_HANDLE: u32 = b_pack_chars(b'w', b'h', b'*', 0x85);
pub const BINDER_TYPE_FD: u32 = b_pack_chars(b'f', b'd', b'*', 0x85);
pub const BINDER_TYPE_FDA: u32 = b_pack_chars(b'f', b'd', b'a', 0x85);
pub const BINDER_TYPE_PTR: u32 = b_pack_chars(b'p', b't', b'*', 0x85);

pub const BINDER_BUFFER_FLAG_HAS_PARENT: u64 = 0x01;

pub const TF_ONE_WAY: u32 = 0x01;
pub const TF_ACCEPT_FDS: u32 = 0x10;

// Binder command protocol (BC_*)
pub const BC_TRANSACTION: u32 = _iow(b'c', 0, std::mem::size_of::<binder_transaction_data>()) as u32;
pub const BC_FREE_BUFFER: u32 = _iow(b'c', 3, std::mem::size_of::<binder_uintptr_t>()) as u32;
pub const BC_INCREFS: u32 = _iow(b'c', 4, std::mem::size_of::<u32>()) as u32;
pub const BC_ACQUIRE: u32 = _iow(b'c', 5, std::mem::size_of::<u32>()) as u32;
pub const BC_RELEASE: u32 = _iow(b'c', 6, std::mem::size_of::<u32>()) as u32;
pub const BC_DECREFS: u32 = _iow(b'c', 7, std::mem::size_of::<u32>()) as u32;
pub const BC_TRANSACTION_SG: u32 =
    _iow(b'c', 17, std::mem::size_of::<binder_transaction_data_sg>()) as u32;

// Binder return protocol (BR_*)
pub const BR_ERROR: u32 = _ior(b'r', 0, std::mem::size_of::<i32>()) as u32;
pub const BR_OK: u32 = _ioc(_IOC_NONE, b'r' as u32, 1, 0) as u32;
pub const BR_TRANSACTION: u32 = _ior(b'r', 2, std::mem::size_of::<binder_transaction_data>()) as u32;
pub const BR_REPLY: u32 = _ior(b'r', 3, std::mem::size_of::<binder_transaction_data>()) as u32;
pub const BR_DEAD_REPLY: u32 = _ioc(_IOC_NONE, b'r' as u32, 5, 0) as u32;
pub const BR_TRANSACTION_COMPLETE: u32 = _ioc(_IOC_NONE, b'r' as u32, 6, 0) as u32;
pub const BR_INCREFS: u32 = _ior(b'r', 7, std::mem::size_of::<binder_ptr_cookie>()) as u32;
pub const BR_ACQUIRE: u32 = _ior(b'r', 8, std::mem::size_of::<binder_ptr_cookie>()) as u32;
pub const BR_RELEASE: u32 = _ior(b'r', 9, std::mem::size_of::<binder_ptr_cookie>()) as u32;
pub const BR_DECREFS: u32 = _ior(b'r', 10, std::mem::size_of::<binder_ptr_cookie>()) as u32;
pub const BR_NOOP: u32 = _ioc(_IOC_NONE, b'r' as u32, 12, 0) as u32;
pub const BR_SPAWN_LOOPER: u32 = _ioc(_IOC_NONE, b'r' as u32, 13, 0) as u32;
pub const BR_DEAD_BINDER: u32 = _ior(b'r', 15, std::mem::size_of::<binder_uintptr_t>()) as u32;
pub const BR_CLEAR_DEATH_NOTIFICATION_DONE: u32 =
    _ior(b'r', 16, std::mem::size_of::<binder_uintptr_t>()) as u32;
pub const BR_FAILED_REPLY: u32 = _ioc(_IOC_NONE, b'r' as u32, 17, 0) as u32;
pub const BR_FROZEN_REPLY: u32 = _ioc(_IOC_NONE, b'r' as u32, 18, 0) as u32;
pub const BR_ONEWAY_SPAM_SUSPECT: u32 = _ioc(_IOC_NONE, b'r' as u32, 19, 0) as u32;

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_version {
    pub protocol_version: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_write_read {
    pub write_size: binder_size_t,
    pub write_consumed: binder_size_t,
    pub write_buffer: binder_uintptr_t,
    pub read_size: binder_size_t,
    pub read_consumed: binder_size_t,
    pub read_buffer: binder_uintptr_t,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_ptr_cookie {
    pub ptr: binder_uintptr_t,
    pub cookie: binder_uintptr_t,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union binder_transaction_target {
    pub handle: u32,
    pub ptr: binder_uintptr_t,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct binder_transaction_data_ptr {
    pub buffer: binder_uintptr_t,
    pub offsets: binder_uintptr_t,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union binder_transaction_data_buf {
    pub ptr: binder_transaction_data_ptr,
    pub buf: [u8; 8],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct binder_transaction_data {
    pub target: binder_transaction_target,
    pub cookie: binder_uintptr_t,
    pub code: u32,
    pub flags: u32,
    pub sender_pid: pid_t,
    pub sender_euid: uid_t,
    pub data_size: binder_size_t,
    pub offsets_size: binder_size_t,
    pub data: binder_transaction_data_buf,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct binder_transaction_data_sg {
    pub transaction_data: binder_transaction_data,
    pub buffers_size: binder_size_t,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_object_header {
    pub ty: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct flat_binder_object {
    pub hdr: binder_object_header,
    pub flags: u32,
    pub binder_or_handle: u64,
    pub cookie: binder_uintptr_t,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_buffer_object {
    pub hdr: binder_object_header,
    pub flags: u32,
    pub buffer: binder_uintptr_t,
    pub length: binder_size_t,
    pub parent: binder_size_t,
    pub parent_offset: binder_size_t,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct binder_fd_array_object {
    pub hdr: binder_object_header,
    pub pad: u32,
    pub num_fds: binder_size_t,
    pub parent: binder_size_t,
    pub parent_offset: binder_size_t,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct pollfd {
    pub fd: c_int,
    pub events: i16,
    pub revents: i16,
}

/// Native handle layout for a single FD (numFds = 1, numInts = 0).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NativeHandle1Fd {
    pub version: c_int, // sizeof(native_handle_t) == 12
    pub num_fds: c_int,
    pub num_ints: c_int,
    pub fd0: c_int,
}

impl NativeHandle1Fd {
    pub fn new(fd: c_int) -> Self {
        Self {
            version: 12,
            num_fds: 1,
            num_ints: 0,
            fd0: fd,
        }
    }
}

extern "C" {
    pub fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn read(fd: c_int, buf: *mut c_void, count: size_t) -> ssize_t;
    pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    pub fn mmap(
        addr: *mut c_void,
        length: size_t,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: off_t,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, length: size_t) -> c_int;
    pub fn pipe(fds: *mut c_int) -> c_int;
    pub fn poll(fds: *mut pollfd, nfds: c_ulong, timeout: c_int) -> c_int;
    pub fn chown(pathname: *const c_char, owner: uid_t, group: gid_t) -> c_int;
    pub fn access(pathname: *const c_char, mode: c_int) -> c_int;
    pub fn getpid() -> pid_t;
    pub fn sysconf(name: c_int) -> c_long;
    pub fn signal(signum: c_int, handler: extern "C" fn(c_int)) -> usize;
    pub fn pthread_exit(retval: *mut c_void) -> !;
    pub fn _exit(status: c_int) -> !;
}

/// Safe RAII wrapper for a raw file descriptor.
pub struct OwnedFd {
    fd: c_int,
}

impl OwnedFd {
    pub fn new(fd: c_int) -> Self {
        Self { fd }
    }

    pub fn raw(&self) -> c_int {
        self.fd
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                close(self.fd);
            }
            self.fd = -1;
        }
    }
}

pub fn create_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as c_int; 2];
    let rc = unsafe { pipe(fds.as_mut_ptr()) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((OwnedFd::new(fds[0]), OwnedFd::new(fds[1])))
}

pub fn read_fd_retry(fd: c_int, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(n as usize);
    }
}

pub fn poll_two(fd0: c_int, events0: i16, fd1: c_int, events1: i16) -> io::Result<(i16, i16)> {
    let mut pfds = [
        pollfd {
            fd: fd0,
            events: events0,
            revents: 0,
        },
        pollfd {
            fd: fd1,
            events: events1,
            revents: 0,
        },
    ];
    let rc = unsafe { poll(pfds.as_mut_ptr(), 2, -1) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((pfds[0].revents, pfds[1].revents))
}

pub fn access_rw(path: &str) -> bool {
    let Ok(cpath) = CString::new(path) else {
        return false;
    };
    unsafe { access(cpath.as_ptr(), F_OK | R_OK | W_OK) == 0 }
}

pub fn chown_shell(path: &str) {
    if let Ok(cpath) = CString::new(path) {
        unsafe {
            let _ = chown(cpath.as_ptr(), AID_SHELL, AID_SHELL);
        }
    }
}

pub fn current_pid() -> i32 {
    unsafe { getpid() }
}

pub fn page_size() -> usize {
    let ps = unsafe { sysconf(_SC_PAGESIZE) };
    if ps > 0 {
        ps as usize
    } else {
        4096
    }
}

extern "C" fn sigint_handler(sig: c_int) {
    if sig == SIGINT {
        let mut ret_val: c_int = 0;
        unsafe {
            pthread_exit(&mut ret_val as *mut c_int as *mut c_void);
        }
    }
}

pub fn install_sigint_handler() {
    unsafe {
        let _ = signal(SIGINT, sigint_handler);
    }
}

pub fn exit_immediate(code: i32) -> ! {
    unsafe { _exit(code) }
}

pub unsafe fn cstr_from_ptr_bounded(ptr: *const u8, max_len: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let slice = std::slice::from_raw_parts(ptr, max_len);
    let nul_pos = slice.iter().position(|&b| b == 0)?;
    let cstr = CStr::from_bytes_with_nul(&slice[..=nul_pos]).ok()?;
    Some(cstr.to_string_lossy().into_owned())
}
