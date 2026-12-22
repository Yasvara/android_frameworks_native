// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `/dev/hwbinder` scatter-gather ioctl client (IServiceManager@1.0 + IBase@1.0)
//! and Pure Rust passthrough HAL library enumerator (`PassthroughServiceManager` equivalent).
//! Zero external crates, zero C++ shim.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::io;
use std::mem::{size_of, zeroed};
use std::os::raw::{c_int, c_void};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::proc_inspect::scan_proc_maps_for_libs;
use crate::sys::{
    self, binder_buffer_object, binder_fd_array_object, binder_ptr_cookie, binder_size_t,
    binder_transaction_data, binder_transaction_data_buf, binder_transaction_data_ptr,
    binder_transaction_data_sg, binder_uintptr_t, binder_version, binder_write_read,
    flat_binder_object, NativeHandle1Fd, BC_ACQUIRE, BC_FREE_BUFFER, BC_RELEASE, BC_TRANSACTION_SG,
    BINDER_BUFFER_FLAG_HAS_PARENT, BINDER_CURRENT_PROTOCOL_VERSION, BINDER_SET_MAX_THREADS,
    BINDER_TYPE_BINDER, BINDER_TYPE_FDA, BINDER_TYPE_HANDLE, BINDER_TYPE_PTR, BINDER_VERSION,
    BINDER_WRITE_READ, BR_ACQUIRE, BR_CLEAR_DEATH_NOTIFICATION_DONE, BR_DEAD_BINDER, BR_DEAD_REPLY,
    BR_DECREFS, BR_ERROR, BR_FAILED_REPLY, BR_FROZEN_REPLY, BR_INCREFS, BR_NOOP, BR_OK,
    BR_ONEWAY_SPAM_SUSPECT, BR_RELEASE, BR_REPLY, BR_SPAWN_LOOPER, BR_TRANSACTION,
    BR_TRANSACTION_COMPLETE, MAP_FAILED, MAP_PRIVATE, O_CLOEXEC, O_RDWR, PROT_READ, TF_ACCEPT_FDS,
};
use crate::table::{Arch, NO_PID};

// ---------------------------------------------------------------------------
// HIDL interface descriptors and transaction codes (system/libhwbinder/IBinder.h)
// ---------------------------------------------------------------------------

const IFACE_SERVICE_MANAGER_1_0: &str = "android.hidl.manager@1.0::IServiceManager";
const IFACE_BASE_1_0: &str = "android.hidl.base@1.0::IBase";

const TX_SM_GET: u32 = 1;
const TX_SM_LIST: u32 = 4;
const TX_SM_DEBUG_DUMP: u32 = 7;

const fn pack_hidl_tx(c1: u8, c2: u8, c3: u8, c4: u8) -> u32 {
    ((c1 as u32) << 24) | ((c2 as u32) << 16) | ((c3 as u32) << 8) | (c4 as u32)
}

#[allow(dead_code)]
pub const HIDL_PING_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'P', b'N', b'G');
pub const HIDL_DESCRIPTOR_CHAIN_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'C', b'H', b'N');
pub const HIDL_GET_DESCRIPTOR_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'D', b'S', b'C');
pub const HIDL_GET_REF_INFO_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'R', b'E', b'F');
pub const HIDL_DEBUG_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'D', b'B', b'G');
pub const HIDL_HASH_CHAIN_TRANSACTION: u32 = pack_hidl_tx(0x0f, b'H', b'S', b'H');

// ---------------------------------------------------------------------------
// HIDL wire structs (matching system/libhidl/base/include/hidl/HidlSupport.h)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct HidlStringWire {
    buffer: u64,
    size: u32,
    owns_buffer: u8,
    pad: [u8; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct HidlVecWire {
    buffer: u64,
    size: u32,
    owns_buffer: u8,
    pad: [u8; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DebugInfoWire {
    pid: i32,
    pad0: u32,
    ptr: u64,
    arch: i32,
    pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct InstanceDebugInfoWire {
    interface_name: HidlStringWire,
    instance_name: HidlStringWire,
    pid: i32,
    pad0: u32,
    client_pids: HidlVecWire,
    arch: i32,
    pad1: u32,
}

#[derive(Clone, Debug)]
pub struct DebugInfo {
    pub pid: i32,
    pub ptr: u64,
    pub arch: Arch,
}

#[derive(Clone, Debug)]
pub struct InstanceDebugInfo {
    pub interface_name: String,
    pub instance_name: String,
    #[allow(dead_code)]
    pub pid: i32,
    pub client_pids: Vec<i32>,
    pub arch: Arch,
}

#[derive(Clone, Debug)]
pub struct HwBinderError {
    pub message: String,
    #[allow(dead_code)]
    pub timed_out: bool,
}

impl HwBinderError {
    fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            timed_out: false,
        }
    }

    fn timeout() -> Self {
        Self {
            message: "Status(EX_TRANSACTION_FAILED): 'TIMED_OUT: '".to_string(),
            timed_out: true,
        }
    }
}

impl fmt::Display for HwBinderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

// ---------------------------------------------------------------------------
// Scatter-Gather Parcel Writer
// ---------------------------------------------------------------------------

struct ParcelWriter {
    data: Vec<u8>,
    objects: Vec<binder_size_t>,
    /// Keeps scatter-gather heap buffers alive until `ioctl(BINDER_WRITE_READ)` finishes.
    pinned_buffers: Vec<Vec<u8>>,
    total_sg_bytes: u64,
}

impl ParcelWriter {
    fn new() -> Self {
        Self {
            data: Vec::with_capacity(256),
            objects: Vec::with_capacity(16),
            pinned_buffers: Vec::with_capacity(16),
            total_sg_bytes: 0,
        }
    }

    fn pad4(len: usize) -> usize {
        (len + 3) & !3
    }

    fn pad8(len: u64) -> u64 {
        (len + 7) & !7
    }

    fn write_bytes_padded(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        let padded = Self::pad4(bytes.len());
        if padded > bytes.len() {
            self.data.resize(self.data.len() + (padded - bytes.len()), 0);
        }
    }

    fn write_interface_token(&mut self, iface: &str) {
        let mut buf = Vec::with_capacity(iface.len() + 1);
        buf.extend_from_slice(iface.as_bytes());
        buf.push(0);
        self.write_bytes_padded(&buf);
    }

    fn write_u64(&mut self, val: u64) {
        self.data.extend_from_slice(&val.to_ne_bytes());
    }

    fn write_object<T: Copy>(&mut self, obj: &T) -> usize {
        let pos = self.data.len() as binder_size_t;
        let obj_index = self.objects.len();
        let bytes = unsafe {
            std::slice::from_raw_parts(obj as *const T as *const u8, size_of::<T>())
        };
        self.data.extend_from_slice(bytes);
        self.objects.push(pos);
        obj_index
    }

    fn write_buffer(&mut self, buf: Vec<u8>) -> usize {
        let len = buf.len() as binder_size_t;
        let ptr = buf.as_ptr() as binder_uintptr_t;
        self.pinned_buffers.push(buf);
        self.total_sg_bytes += Self::pad8(len);
        let bbo = binder_buffer_object {
            hdr: sys::binder_object_header {
                ty: BINDER_TYPE_PTR,
            },
            flags: 0,
            buffer: ptr,
            length: len,
            parent: 0,
            parent_offset: 0,
        };
        self.write_object(&bbo)
    }

    fn write_embedded_buffer(
        &mut self,
        buf: Vec<u8>,
        parent_handle: usize,
        parent_offset: usize,
    ) -> usize {
        let len = buf.len() as binder_size_t;
        let ptr = buf.as_ptr() as binder_uintptr_t;
        self.pinned_buffers.push(buf);
        self.total_sg_bytes += Self::pad8(len);
        let bbo = binder_buffer_object {
            hdr: sys::binder_object_header {
                ty: BINDER_TYPE_PTR,
            },
            flags: BINDER_BUFFER_FLAG_HAS_PARENT as u32,
            buffer: ptr,
            length: len,
            parent: parent_handle as binder_size_t,
            parent_offset: parent_offset as binder_size_t,
        };
        self.write_object(&bbo)
    }

    fn write_hidl_string(&mut self, s: &str) {
        let wire = HidlStringWire {
            buffer: 0,
            size: s.len() as u32,
            owns_buffer: 0,
            pad: [0; 3],
        };
        let wire_bytes = unsafe {
            std::slice::from_raw_parts(
                &wire as *const HidlStringWire as *const u8,
                size_of::<HidlStringWire>(),
            )
        }
        .to_vec();
        let parent = self.write_buffer(wire_bytes);

        let mut str_buf = Vec::with_capacity(s.len() + 1);
        str_buf.extend_from_slice(s.as_bytes());
        str_buf.push(0);
        self.write_embedded_buffer(str_buf, parent, 0);
    }

    fn write_hidl_string_vec(&mut self, items: &[String]) {
        let vec_wire = HidlVecWire {
            buffer: 0,
            size: items.len() as u32,
            owns_buffer: 0,
            pad: [0; 3],
        };
        let vec_bytes = unsafe {
            std::slice::from_raw_parts(
                &vec_wire as *const HidlVecWire as *const u8,
                size_of::<HidlVecWire>(),
            )
        }
        .to_vec();
        let vec_handle = self.write_buffer(vec_bytes);

        let mut arr_bytes = Vec::with_capacity((items.len() * size_of::<HidlStringWire>()).max(1));
        for s in items {
            let sw = HidlStringWire {
                buffer: 0,
                size: s.len() as u32,
                owns_buffer: 0,
                pad: [0; 3],
            };
            let b = unsafe {
                std::slice::from_raw_parts(
                    &sw as *const HidlStringWire as *const u8,
                    size_of::<HidlStringWire>(),
                )
            };
            arr_bytes.extend_from_slice(b);
        }
        // Keep non-empty backing slice pointer even for 0-length vec
        let arr_handle = self.write_embedded_buffer(arr_bytes, vec_handle, 0);

        for (i, s) in items.iter().enumerate() {
            let mut str_buf = Vec::with_capacity(s.len() + 1);
            str_buf.extend_from_slice(s.as_bytes());
            str_buf.push(0);
            self.write_embedded_buffer(str_buf, arr_handle, i * size_of::<HidlStringWire>());
        }
    }

    fn write_native_handle_fd(&mut self, fd: c_int) {
        let nh = NativeHandle1Fd::new(fd);
        let nh_size = size_of::<NativeHandle1Fd>();
        self.write_u64(nh_size as u64);

        let nh_bytes = unsafe {
            std::slice::from_raw_parts(&nh as *const NativeHandle1Fd as *const u8, nh_size)
        }
        .to_vec();
        let buf_handle = self.write_buffer(nh_bytes);

        let fda = binder_fd_array_object {
            hdr: sys::binder_object_header {
                ty: BINDER_TYPE_FDA,
            },
            pad: 0,
            num_fds: 1,
            parent: buf_handle as binder_size_t,
            parent_offset: 12, // offsetof(native_handle_t, data)
        };
        self.write_object(&fda);
    }
}

// ---------------------------------------------------------------------------
// Parcel Reply Reader (validates all scatter-gather pointers into binder mmap)
// ---------------------------------------------------------------------------

struct RawHwDriver {
    fd: c_int,
    mmap_ptr: *mut u8,
    mmap_size: usize,
}

unsafe impl Send for RawHwDriver {}
unsafe impl Sync for RawHwDriver {}

impl Drop for RawHwDriver {
    fn drop(&mut self) {
        if !self.mmap_ptr.is_null() {
            unsafe {
                sys::munmap(self.mmap_ptr as *mut c_void, self.mmap_size);
            }
            self.mmap_ptr = std::ptr::null_mut();
        }
        if self.fd >= 0 {
            unsafe {
                sys::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

struct ParcelReply<'a> {
    driver: &'a RawHwDriver,
    buffer_ptr: binder_uintptr_t,
    data: &'a [u8],
    pos: usize,
}

impl<'a> Drop for ParcelReply<'a> {
    fn drop(&mut self) {
        if self.buffer_ptr != 0 {
            let _ = self.driver.free_buffer(self.buffer_ptr);
        }
    }
}

impl<'a> ParcelReply<'a> {
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], HwBinderError> {
        let padded = ParcelWriter::pad4(len);
        if self.pos + padded > self.data.len() {
            return Err(HwBinderError::new("NOT_ENOUGH_DATA in hwbinder reply"));
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += padded;
        Ok(slice)
    }

    fn read_i32(&mut self) -> Result<i32, HwBinderError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_struct<T: Copy>(&mut self) -> Result<T, HwBinderError> {
        let b = self.read_bytes(size_of::<T>())?;
        let mut val: T = unsafe { zeroed() };
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), &mut val as *mut T as *mut u8, size_of::<T>());
        }
        Ok(val)
    }

    fn read_status(&mut self) -> Result<(), HwBinderError> {
        let ex = self.read_i32()?;
        if ex == 0 {
            return Ok(());
        }
        // Read optional UTF-16 exception message
        let len = self.read_i32().unwrap_or(-1);
        let msg = if len > 0 && (len as usize) < 4096 {
            if let Ok(raw) = self.read_bytes((len as usize + 1) * 2) {
                let mut u16s = Vec::with_capacity(len as usize);
                for chunk in raw[..(len as usize) * 2].chunks_exact(2) {
                    u16s.push(u16::from_ne_bytes([chunk[0], chunk[1]]));
                }
                String::from_utf16_lossy(&u16s)
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        Err(HwBinderError::new(format!(
            "Status(exception={}): '{}'",
            ex, msg
        )))
    }

    fn validate_mmap_slice(&self, addr: u64, len: usize) -> Result<&'a [u8], HwBinderError> {
        if len == 0 {
            return Ok(&[]);
        }
        let base = self.driver.mmap_ptr as usize;
        let end = base.saturating_add(self.driver.mmap_size);
        let ptr = addr as usize;
        if ptr < base || ptr.checked_add(len).map_or(true, |e| e > end) {
            return Err(HwBinderError::new("Out-of-bounds binder buffer pointer"));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
    }

    fn read_buffer_object(&mut self) -> Result<&'a [u8], HwBinderError> {
        let bbo: binder_buffer_object = self.read_struct()?;
        if bbo.hdr.ty != BINDER_TYPE_PTR {
            return Err(HwBinderError::new("Expected BINDER_TYPE_PTR in reply"));
        }
        self.validate_mmap_slice(bbo.buffer, bbo.length as usize)
    }

    fn decode_hidl_string(&self, wire: &HidlStringWire) -> Result<String, HwBinderError> {
        let len = wire.size as usize;
        if len == 0 {
            return Ok(String::new());
        }
        let slice = self.validate_mmap_slice(wire.buffer, len + 1)?;
        Ok(String::from_utf8_lossy(&slice[..len]).into_owned())
    }

    fn read_strong_binder_handle(&mut self) -> Result<Option<u32>, HwBinderError> {
        let fbo: flat_binder_object = self.read_struct()?;
        match fbo.hdr.ty {
            BINDER_TYPE_HANDLE => Ok(Some(fbo.binder_or_handle as u32)),
            BINDER_TYPE_BINDER if fbo.binder_or_handle == 0 => Ok(None),
            other => Err(HwBinderError::new(format!(
                "Unexpected binder object type 0x{:08x}",
                other
            ))),
        }
    }
}

impl RawHwDriver {
    fn open() -> Result<Self, HwBinderError> {
        if !sys::access_rw("/dev/hwbinder") {
            return Err(HwBinderError::new("/dev/hwbinder is not accessible"));
        }
        let cpath = CString::new("/dev/hwbinder").unwrap();
        let fd = unsafe { sys::open(cpath.as_ptr(), O_RDWR | O_CLOEXEC) };
        if fd < 0 {
            return Err(HwBinderError::new(format!(
                "Failed to open /dev/hwbinder: {}",
                io::Error::last_os_error()
            )));
        }

        let mut vers = binder_version::default();
        let rc = unsafe { sys::ioctl(fd, BINDER_VERSION, &mut vers) };
        if rc < 0 || vers.protocol_version != BINDER_CURRENT_PROTOCOL_VERSION {
            unsafe { sys::close(fd) };
            return Err(HwBinderError::new(format!(
                "Unsupported hwbinder protocol version: {}",
                vers.protocol_version
            )));
        }

        let max_threads: u32 = 0;
        let _ = unsafe { sys::ioctl(fd, BINDER_SET_MAX_THREADS, &max_threads) };

        let mmap_size = (1024 * 1024) - sys::page_size() * 2;
        let ptr = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                mmap_size,
                PROT_READ,
                MAP_PRIVATE,
                fd,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            let err = io::Error::last_os_error();
            unsafe { sys::close(fd) };
            return Err(HwBinderError::new(format!(
                "Failed to mmap /dev/hwbinder: {}",
                err
            )));
        }

        Ok(Self {
            fd,
            mmap_ptr: ptr as *mut u8,
            mmap_size,
        })
    }

    fn write_cmd(&self, cmd_buf: &[u8]) -> Result<(), HwBinderError> {
        let mut bwr = binder_write_read {
            write_size: cmd_buf.len() as binder_size_t,
            write_consumed: 0,
            write_buffer: cmd_buf.as_ptr() as binder_uintptr_t,
            read_size: 0,
            read_consumed: 0,
            read_buffer: 0,
        };
        let rc = unsafe { sys::ioctl(self.fd, BINDER_WRITE_READ, &mut bwr) };
        if rc < 0 {
            return Err(HwBinderError::new(format!(
                "hwbinder write ioctl failed: {}",
                io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn free_buffer(&self, ptr: binder_uintptr_t) -> Result<(), HwBinderError> {
        let mut buf = [0u8; 4 + size_of::<binder_uintptr_t>()];
        buf[0..4].copy_from_slice(&BC_FREE_BUFFER.to_ne_bytes());
        buf[4..].copy_from_slice(&ptr.to_ne_bytes());
        self.write_cmd(&buf)
    }

    fn acquire_handle(&self, handle: u32) -> Result<(), HwBinderError> {
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&BC_ACQUIRE.to_ne_bytes());
        buf[4..8].copy_from_slice(&handle.to_ne_bytes());
        self.write_cmd(&buf)
    }

    fn release_handle(&self, handle: u32) -> Result<(), HwBinderError> {
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&BC_RELEASE.to_ne_bytes());
        buf[4..8].copy_from_slice(&handle.to_ne_bytes());
        self.write_cmd(&buf)
    }

    fn transact<'a>(
        &'a self,
        handle: u32,
        code: u32,
        parcel: &ParcelWriter,
    ) -> Result<ParcelReply<'a>, HwBinderError> {
        let tr_sg = binder_transaction_data_sg {
            transaction_data: binder_transaction_data {
                target: sys::binder_transaction_target { handle },
                cookie: 0,
                code,
                flags: TF_ACCEPT_FDS,
                sender_pid: 0,
                sender_euid: 0,
                data_size: parcel.data.len() as binder_size_t,
                offsets_size: (parcel.objects.len() * size_of::<binder_size_t>()) as binder_size_t,
                data: binder_transaction_data_buf {
                    ptr: binder_transaction_data_ptr {
                        buffer: parcel.data.as_ptr() as binder_uintptr_t,
                        offsets: parcel.objects.as_ptr() as binder_uintptr_t,
                    },
                },
            },
            buffers_size: parcel.total_sg_bytes,
        };

        let mut write_buf = Vec::with_capacity(4 + size_of::<binder_transaction_data_sg>());
        write_buf.extend_from_slice(&BC_TRANSACTION_SG.to_ne_bytes());
        let tr_bytes = unsafe {
            std::slice::from_raw_parts(
                &tr_sg as *const binder_transaction_data_sg as *const u8,
                size_of::<binder_transaction_data_sg>(),
            )
        };
        write_buf.extend_from_slice(tr_bytes);

        let mut read_buf = [0u8; 256];
        let mut write_pos = 0usize;

        loop {
            let mut bwr = binder_write_read {
                write_size: (write_buf.len() - write_pos) as binder_size_t,
                write_consumed: 0,
                write_buffer: if write_pos < write_buf.len() {
                    unsafe { write_buf.as_ptr().add(write_pos) as binder_uintptr_t }
                } else {
                    0
                },
                read_size: read_buf.len() as binder_size_t,
                read_consumed: 0,
                read_buffer: read_buf.as_mut_ptr() as binder_uintptr_t,
            };

            let rc = unsafe { sys::ioctl(self.fd, BINDER_WRITE_READ, &mut bwr) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(sys::EINTR) {
                    continue;
                }
                return Err(HwBinderError::new(format!(
                    "hwbinder transact ioctl failed: {}",
                    err
                )));
            }
            write_pos += bwr.write_consumed as usize;

            let mut rpos = 0usize;
            let rlen = bwr.read_consumed as usize;
            while rpos + 4 <= rlen {
                let cmd = u32::from_ne_bytes([
                    read_buf[rpos],
                    read_buf[rpos + 1],
                    read_buf[rpos + 2],
                    read_buf[rpos + 3],
                ]);
                rpos += 4;
                match cmd {
                    BR_NOOP | BR_OK | BR_TRANSACTION_COMPLETE | BR_SPAWN_LOOPER
                    | BR_ONEWAY_SPAM_SUSPECT => {}
                    BR_INCREFS | BR_ACQUIRE | BR_RELEASE | BR_DECREFS => {
                        rpos += size_of::<binder_ptr_cookie>();
                    }
                    BR_DEAD_BINDER | BR_CLEAR_DEATH_NOTIFICATION_DONE => {
                        rpos += size_of::<binder_uintptr_t>();
                    }
                    BR_TRANSACTION => {
                        rpos += size_of::<binder_transaction_data>();
                    }
                    BR_ERROR => {
                        let err_code = if rpos + 4 <= rlen {
                            i32::from_ne_bytes([
                                read_buf[rpos],
                                read_buf[rpos + 1],
                                read_buf[rpos + 2],
                                read_buf[rpos + 3],
                            ])
                        } else {
                            -1
                        };
                        return Err(HwBinderError::new(format!("BR_ERROR: {}", err_code)));
                    }
                    BR_DEAD_REPLY => {
                        return Err(HwBinderError::new("DEAD_OBJECT (BR_DEAD_REPLY)"));
                    }
                    BR_FAILED_REPLY => {
                        return Err(HwBinderError::new("FAILED_TRANSACTION (BR_FAILED_REPLY)"));
                    }
                    BR_FROZEN_REPLY => {
                        return Err(HwBinderError::new("FAILED_TRANSACTION (BR_FROZEN_REPLY)"));
                    }
                    BR_REPLY => {
                        if rpos + size_of::<binder_transaction_data>() > rlen {
                            return Err(HwBinderError::new("Truncated BR_REPLY"));
                        }
                        let mut tr: binder_transaction_data = unsafe { zeroed() };
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                read_buf.as_ptr().add(rpos),
                                &mut tr as *mut binder_transaction_data as *mut u8,
                                size_of::<binder_transaction_data>(),
                            );
                        }
                        let buf_ptr = unsafe { tr.data.ptr.buffer };
                        let data_size = tr.data_size as usize;
                        let base = self.mmap_ptr as usize;
                        let end = base.saturating_add(self.mmap_size);
                        let p = buf_ptr as usize;
                        if data_size > 0
                            && (p < base || p.checked_add(data_size).map_or(true, |e| e > end))
                        {
                            let _ = self.free_buffer(buf_ptr);
                            return Err(HwBinderError::new("Invalid BR_REPLY data pointer"));
                        }
                        let slice = if data_size == 0 {
                            &[]
                        } else {
                            unsafe { std::slice::from_raw_parts(p as *const u8, data_size) }
                        };
                        return Ok(ParcelReply {
                            driver: self,
                            buffer_ptr: buf_ptr,
                            data: slice,
                            pos: 0,
                        });
                    }
                    other => {
                        return Err(HwBinderError::new(format!(
                            "Unexpected binder return command 0x{:08x}",
                            other
                        )));
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Level Thread-Safe HwBinder Client with Timeout IPC
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct HwBinderClient {
    driver: Arc<Mutex<RawHwDriver>>,
}

pub struct HwHandle {
    pub handle: u32,
    client: HwBinderClient,
}

impl Drop for HwHandle {
    fn drop(&mut self) {
        if let Ok(drv) = self.client.driver.lock() {
            let _ = drv.release_handle(self.handle);
        }
    }
}

fn run_with_timeout<T: Send + 'static, F>(timeout: Duration, f: F) -> Result<T, HwBinderError>
where
    F: FnOnce() -> Result<T, HwBinderError> + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let res = f();
        let _ = tx.send(res);
    });
    match rx.recv_timeout(timeout) {
        Ok(res) => res,
        Err(_) => Err(HwBinderError::timeout()),
    }
}

impl HwBinderClient {
    pub fn open() -> Result<Self, HwBinderError> {
        let drv = RawHwDriver::open()?;
        Ok(Self {
            driver: Arc::new(Mutex::new(drv)),
        })
    }

    pub fn sm_list(&self, timeout: Duration) -> Result<Vec<String>, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_SERVICE_MANAGER_1_0);
            let mut reply = drv.transact(0, TX_SM_LIST, &pw)?;
            reply.read_status()?;
            let vec_bytes = reply.read_buffer_object()?;
            if vec_bytes.len() < size_of::<HidlVecWire>() {
                return Err(HwBinderError::new("Short hidl_vec in sm_list"));
            }
            let vec_wire = unsafe { *(vec_bytes.as_ptr() as *const HidlVecWire) };
            let count = vec_wire.size as usize;
            let elem_slice =
                reply.validate_mmap_slice(vec_wire.buffer, count * size_of::<HidlStringWire>())?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let sw = unsafe {
                    *(elem_slice.as_ptr().add(i * size_of::<HidlStringWire>())
                        as *const HidlStringWire)
                };
                out.push(reply.decode_hidl_string(&sw)?);
            }
            Ok(out)
        })
    }

    pub fn sm_debug_dump(
        &self,
        timeout: Duration,
    ) -> Result<Vec<InstanceDebugInfo>, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_SERVICE_MANAGER_1_0);
            let mut reply = drv.transact(0, TX_SM_DEBUG_DUMP, &pw)?;
            reply.read_status()?;
            let vec_bytes = reply.read_buffer_object()?;
            if vec_bytes.len() < size_of::<HidlVecWire>() {
                return Err(HwBinderError::new("Short hidl_vec in sm_debug_dump"));
            }
            let vec_wire = unsafe { *(vec_bytes.as_ptr() as *const HidlVecWire) };
            let count = vec_wire.size as usize;
            let elem_slice = reply.validate_mmap_slice(
                vec_wire.buffer,
                count * size_of::<InstanceDebugInfoWire>(),
            )?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let item = unsafe {
                    *(elem_slice
                        .as_ptr()
                        .add(i * size_of::<InstanceDebugInfoWire>())
                        as *const InstanceDebugInfoWire)
                };
                let iface = reply.decode_hidl_string(&item.interface_name)?;
                let inst = reply.decode_hidl_string(&item.instance_name)?;
                let pid_count = item.client_pids.size as usize;
                let pid_bytes =
                    reply.validate_mmap_slice(item.client_pids.buffer, pid_count * 4)?;
                let mut client_pids = Vec::with_capacity(pid_count);
                for chunk in pid_bytes.chunks_exact(4) {
                    client_pids.push(i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                out.push(InstanceDebugInfo {
                    interface_name: iface,
                    instance_name: inst,
                    pid: item.pid,
                    client_pids,
                    arch: Arch::from_debug_arch(item.arch),
                });
            }
            Ok(out)
        })
    }

    pub fn sm_get(
        &self,
        fq_name: &str,
        instance: &str,
        timeout: Duration,
    ) -> Result<Option<HwHandle>, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        let client = self.clone();
        let fq = fq_name.to_string();
        let inst = instance.to_string();
        let handle_opt = run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_SERVICE_MANAGER_1_0);
            pw.write_hidl_string(&fq);
            pw.write_hidl_string(&inst);
            let mut reply = drv.transact(0, TX_SM_GET, &pw)?;
            reply.read_status()?;
            let h = reply.read_strong_binder_handle()?;
            if let Some(handle_id) = h {
                let _ = drv.acquire_handle(handle_id);
            }
            Ok(h)
        })?;
        Ok(handle_opt.map(|handle| HwHandle { handle, client }))
    }

    pub fn base_get_debug_info(
        &self,
        handle: u32,
        timeout: Duration,
    ) -> Result<DebugInfo, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_BASE_1_0);
            let mut reply = drv.transact(handle, HIDL_GET_REF_INFO_TRANSACTION, &pw)?;
            reply.read_status()?;
            let bytes = reply.read_buffer_object()?;
            if bytes.len() < size_of::<DebugInfoWire>() {
                return Err(HwBinderError::new("Short DebugInfo in reply"));
            }
            let wire = unsafe { *(bytes.as_ptr() as *const DebugInfoWire) };
            Ok(DebugInfo {
                pid: wire.pid,
                ptr: wire.ptr,
                arch: Arch::from_debug_arch(wire.arch),
            })
        })
    }

    pub fn base_interface_chain(
        &self,
        handle: u32,
        timeout: Duration,
    ) -> Result<Vec<String>, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_BASE_1_0);
            let mut reply = drv.transact(handle, HIDL_DESCRIPTOR_CHAIN_TRANSACTION, &pw)?;
            reply.read_status()?;
            let vec_bytes = reply.read_buffer_object()?;
            if vec_bytes.len() < size_of::<HidlVecWire>() {
                return Err(HwBinderError::new("Short hidl_vec in interfaceChain"));
            }
            let vec_wire = unsafe { *(vec_bytes.as_ptr() as *const HidlVecWire) };
            let count = vec_wire.size as usize;
            let elem_slice =
                reply.validate_mmap_slice(vec_wire.buffer, count * size_of::<HidlStringWire>())?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let sw = unsafe {
                    *(elem_slice.as_ptr().add(i * size_of::<HidlStringWire>())
                        as *const HidlStringWire)
                };
                out.push(reply.decode_hidl_string(&sw)?);
            }
            Ok(out)
        })
    }

    pub fn base_interface_descriptor(
        &self,
        handle: u32,
        timeout: Duration,
    ) -> Result<String, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_BASE_1_0);
            let mut reply = drv.transact(handle, HIDL_GET_DESCRIPTOR_TRANSACTION, &pw)?;
            reply.read_status()?;
            let str_bytes = reply.read_buffer_object()?;
            if str_bytes.len() < size_of::<HidlStringWire>() {
                return Err(HwBinderError::new("Short hidl_string in interfaceDescriptor"));
            }
            let sw = unsafe { *(str_bytes.as_ptr() as *const HidlStringWire) };
            reply.decode_hidl_string(&sw)
        })
    }

    pub fn base_get_hash_chain(
        &self,
        handle: u32,
        timeout: Duration,
    ) -> Result<Vec<[u8; 32]>, HwBinderError> {
        let driver = Arc::clone(&self.driver);
        run_with_timeout(timeout, move || {
            let drv = driver.lock().map_err(|_| HwBinderError::new("mutex poisoned"))?;
            let mut pw = ParcelWriter::new();
            pw.write_interface_token(IFACE_BASE_1_0);
            let mut reply = drv.transact(handle, HIDL_HASH_CHAIN_TRANSACTION, &pw)?;
            reply.read_status()?;
            let vec_bytes = reply.read_buffer_object()?;
            if vec_bytes.len() < size_of::<HidlVecWire>() {
                return Err(HwBinderError::new("Short hidl_vec in getHashChain"));
            }
            let vec_wire = unsafe { *(vec_bytes.as_ptr() as *const HidlVecWire) };
            let count = vec_wire.size as usize;
            let elem_slice = reply.validate_mmap_slice(vec_wire.buffer, count * 32)?;
            let mut out = Vec::with_capacity(count);
            for chunk in elem_slice.chunks_exact(32) {
                let mut arr = [0u8; 32];
                arr.copy_from_slice(chunk);
                out.push(arr);
            }
            Ok(out)
        })
    }

    pub fn base_debug(
        &self,
        handle: u32,
        fd: c_int,
        options: &[String],
    ) -> Result<(), HwBinderError> {
        let drv = self
            .driver
            .lock()
            .map_err(|_| HwBinderError::new("mutex poisoned"))?;
        let mut pw = ParcelWriter::new();
        pw.write_interface_token(IFACE_BASE_1_0);
        pw.write_native_handle_fd(fd);
        pw.write_hidl_string_vec(options);
        let mut reply = drv.transact(handle, HIDL_DEBUG_TRANSACTION, &pw)?;
        reply.read_status()
    }
}

// ---------------------------------------------------------------------------
// Pure Rust Passthrough HAL Library Enumerator (`PassthroughServiceManager::debugDump`)
// ---------------------------------------------------------------------------

fn match_passthrough_lib_name(filename: &str) -> Option<(String, String)> {
    // Matches `(<pkg>@<major>.<minor>)-impl(<suffix>).so`
    let stem = filename.strip_suffix(".so")?;
    let (pkg_ver, impl_suffix) = stem.split_once("-impl")?;
    let (pkg, ver) = pkg_ver.split_once('@')?;
    if pkg.is_empty() || !pkg.split('.').all(is_valid_pkg_component) {
        return None;
    }
    let (maj, min) = ver.split_once('.')?;
    if maj.is_empty()
        || min.is_empty()
        || !maj.bytes().all(|b| b.is_ascii_digit())
        || !min.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((format!("{}::I*", pkg_ver), impl_suffix.to_string()))
}

fn is_valid_pkg_component(s: &str) -> bool {
    let mut b = s.bytes();
    let Some(first) = b.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    b.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Enumerate all passthrough `-impl*.so` libraries in 64-bit and 32-bit HAL directories
/// and resolve active client PIDs via `/proc/<pid>/maps`.
pub fn enumerate_passthrough_libraries() -> Vec<InstanceDebugInfo> {
    let search_dirs: &[(Arch, &[&str])] = &[
        (
            Arch::Arch64,
            &[
                "/odm/lib64/hw/",
                "/vendor/lib64/hw/",
                "/vendor/lib64/vndk-sp/",
                "/system/lib64/hw/",
            ],
        ),
        (
            Arch::Arch32,
            &[
                "/odm/lib/hw/",
                "/vendor/lib/hw/",
                "/vendor/lib/vndk-sp/",
                "/system/lib/hw/",
            ],
        ),
    ];

    let mut discovered: BTreeMap<String, InstanceDebugInfo> = BTreeMap::new();
    let mut all_lib_paths: BTreeSet<String> = BTreeSet::new();

    for &(arch, dirs) in search_dirs {
        for &dir in dirs {
            let Ok(rd) = fs::read_dir(dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let fname = entry.file_name();
                let Some(lib) = fname.to_str() else {
                    continue;
                };
                if !lib.ends_with(".so") {
                    continue;
                }
                if let Some((matched_name, impl_name)) = match_passthrough_lib_name(lib) {
                    let mut instance_name = format!("* ({})", dir);
                    if !impl_name.is_empty() {
                        instance_name.push_str(&format!(" ({})", impl_name));
                    }
                    let full_path = format!("{}{}", dir, lib);
                    all_lib_paths.insert(full_path.clone());
                    discovered.entry(full_path).or_insert(InstanceDebugInfo {
                        interface_name: matched_name,
                        instance_name,
                        pid: NO_PID,
                        client_pids: Vec::new(),
                        arch,
                    });
                }
            }
        }
    }

    let pid_map = scan_proc_maps_for_libs(&all_lib_paths);
    for (full_path, info) in &mut discovered {
        if let Some(pids) = pid_map.get(full_path) {
            info.client_pids = pids.clone();
        }
    }

    discovered.into_values().collect()
}
