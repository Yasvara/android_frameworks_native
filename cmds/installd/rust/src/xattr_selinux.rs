//! Zero-allocation, fd-only extended attribute & permission diff-only engine
//! for AOSP `installd` (`libinstalld_rs`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::FromRawFd;
use std::ptr;
use std::slice;

const XATTR_STACK_BUF_LEN: usize = 512;
const XATTR_NAME_STACK_LEN: usize = 256;
const MODE_PERM_MASK: u32 = 0o7777;
const CACHE_TOMBSTONE_XATTR: &[u8] = b"user.cache_tombstone\0";

const EIO: i32 = 5;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const ENODATA: i32 = 61;

pub const DIFF_NONE: u32 = 0;
pub const DIFF_CHOWNED: u32 = 1;
pub const DIFF_CHMODDED: u32 = 2;

extern "C" {
    fn fgetxattr(fd: c_int, name: *const c_char, value: *mut c_void, size: usize) -> isize;
    fn fsetxattr(
        fd: c_int,
        name: *const c_char,
        value: *const c_void,
        size: usize,
        flags: c_int,
    ) -> c_int;
    fn fchown(fd: c_int, owner: c_uint, group: c_uint) -> c_int;
    fn fchmod(fd: c_int, mode: c_uint) -> c_int;
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(EIO)
}

#[inline]
fn bytes_eq_scalar(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut chunks_a = a.chunks_exact(8);
    let mut chunks_b = b.chunks_exact(8);
    for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
        let wa = u64::from_ne_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let wb = u64::from_ne_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        if wa != wb {
            return false;
        }
    }
    for (&ba, &bb) in chunks_a.remainder().iter().zip(chunks_b.remainder().iter()) {
        if ba != bb {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn bytes_eq_fast(a: &[u8], b: &[u8]) -> bool {
    use core::arch::aarch64::{vceqq_u8, vld1q_u8, vminvq_u8};

    let len = a.len();
    if len != b.len() {
        return false;
    }
    if len == 0 {
        return true;
    }
    if len >= 16 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut offset = 0usize;
        let limit = len - 16;
        unsafe {
            while offset < limit {
                let va = vld1q_u8(pa.add(offset));
                let vb = vld1q_u8(pb.add(offset));
                if vminvq_u8(vceqq_u8(va, vb)) != 0xFF {
                    return false;
                }
                offset += 16;
            }
            let va = vld1q_u8(pa.add(limit));
            let vb = vld1q_u8(pb.add(limit));
            return vminvq_u8(vceqq_u8(va, vb)) == 0xFF;
        }
    }
    bytes_eq_scalar(a, b)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn bytes_eq_fast(a: &[u8], b: &[u8]) -> bool {
    bytes_eq_scalar(a, b)
}

pub fn fgetxattr_stack(fd: i32, name: &CStr, out_buf: &mut [u8]) -> Result<usize, i32> {
    if fd < 0 {
        return Err(EBADF);
    }
    let (buf_ptr, buf_len) = if out_buf.is_empty() {
        (ptr::null_mut(), 0)
    } else {
        (out_buf.as_mut_ptr().cast::<c_void>(), out_buf.len())
    };
    let rc = unsafe { fgetxattr(fd as c_int, name.as_ptr(), buf_ptr, buf_len) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(rc as usize)
    }
}

pub fn fsetxattr_if_changed(fd: i32, name: &CStr, value: &[u8]) -> Result<bool, i32> {
    if fd < 0 {
        return Err(EBADF);
    }
    let mut cur_buf = [0u8; XATTR_STACK_BUF_LEN];
    match fgetxattr_stack(fd, name, &mut cur_buf) {
        Ok(cur_len) => {
            if cur_len == value.len() && bytes_eq_fast(&cur_buf[..cur_len], value) {
                return Ok(false);
            }
        }
        Err(ENODATA) | Err(ERANGE) => {}
        Err(err) => return Err(err),
    }
    let val_ptr = if value.is_empty() {
        ptr::null()
    } else {
        value.as_ptr().cast::<c_void>()
    };
    let rc = unsafe { fsetxattr(fd as c_int, name.as_ptr(), val_ptr, value.len(), 0) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(true)
    }
}

pub fn fchown_chmod_if_needed(fd: i32, uid: u32, gid: u32, mode: u32) -> Result<u32, i32> {
    if fd < 0 {
        return Err(EBADF);
    }
    let borrowed = ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
    let meta = borrowed
        .metadata()
        .map_err(|e| e.raw_os_error().unwrap_or(EIO))?;

    let st_uid = meta.uid();
    let st_gid = meta.gid();
    let st_mode = meta.mode();
    let mut mask = DIFF_NONE;

    if uid != u32::MAX && gid != u32::MAX && (st_uid != uid || st_gid != gid) {
        let rc = unsafe { fchown(fd as c_int, uid as c_uint, gid as c_uint) };
        if rc < 0 {
            return Err(last_errno());
        }
        mask |= DIFF_CHOWNED;
    }

    if mode != u32::MAX && (st_mode & MODE_PERM_MASK) != (mode & MODE_PERM_MASK) {
        let rc = unsafe { fchmod(fd as c_int, (mode & MODE_PERM_MASK) as c_uint) };
        if rc < 0 {
            return Err(last_errno());
        }
        mask |= DIFF_CHMODDED;
    }

    Ok(mask)
}

#[inline]
pub fn has_cache_tombstone(fd: i32) -> bool {
    if fd < 0 {
        return false;
    }
    let rc = unsafe {
        fgetxattr(
            fd as c_int,
            CACHE_TOMBSTONE_XATTR.as_ptr().cast::<c_char>(),
            ptr::null_mut(),
            0,
        )
    };
    rc >= 0
}

#[inline]
fn copy_xattr_name_to_stack<'a>(
    name_ptr: *const u8,
    name_len: usize,
    stack_buf: &'a mut [u8; XATTR_NAME_STACK_LEN],
) -> Result<&'a CStr, i32> {
    if name_ptr.is_null() || name_len == 0 || name_len >= XATTR_NAME_STACK_LEN {
        return Err(EINVAL);
    }
    let raw = unsafe { slice::from_raw_parts(name_ptr, name_len) };
    if raw.contains(&0) {
        return Err(EINVAL);
    }
    stack_buf[..name_len].copy_from_slice(raw);
    stack_buf[name_len] = 0;
    CStr::from_bytes_with_nul(&stack_buf[..=name_len]).map_err(|_| EINVAL)
}

#[no_mangle]
pub extern "C" fn installd_rs_fsetxattr_if_changed(
    fd: i32,
    name_ptr: *const u8,
    name_len: usize,
    val_ptr: *const u8,
    val_len: usize,
    out_changed: *mut bool,
) -> i32 {
    if fd < 0 {
        return -EBADF;
    }
    if val_len > 0 && val_ptr.is_null() {
        return -EINVAL;
    }
    let mut name_buf = [0u8; XATTR_NAME_STACK_LEN];
    let name = match copy_xattr_name_to_stack(name_ptr, name_len, &mut name_buf) {
        Ok(cstr) => cstr,
        Err(errno) => return -errno,
    };
    let value = if val_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(val_ptr, val_len) }
    };
    match fsetxattr_if_changed(fd, name, value) {
        Ok(changed) => {
            if !out_changed.is_null() {
                unsafe {
                    *out_changed = changed;
                }
            }
            0
        }
        Err(errno) => -errno,
    }
}

#[no_mangle]
pub extern "C" fn installd_rs_fgetxattr_buf(
    fd: i32,
    name_ptr: *const u8,
    name_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> isize {
    if fd < 0 {
        return -(EBADF as isize);
    }
    if out_cap > 0 && out_buf.is_null() {
        return -(EINVAL as isize);
    }
    let mut name_buf = [0u8; XATTR_NAME_STACK_LEN];
    let name = match copy_xattr_name_to_stack(name_ptr, name_len, &mut name_buf) {
        Ok(cstr) => cstr,
        Err(errno) => return -(errno as isize),
    };
    let out_slice = if out_cap == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(out_buf, out_cap) }
    };
    match fgetxattr_stack(fd, name, out_slice) {
        Ok(n) => n as isize,
        Err(errno) => -(errno as isize),
    }
}

#[no_mangle]
pub extern "C" fn installd_rs_fchown_chmod_if_needed(
    fd: i32,
    uid: u32,
    gid: u32,
    mode: u32,
    out_mask: *mut u32,
) -> i32 {
    match fchown_chmod_if_needed(fd, uid, gid, mode) {
        Ok(mask) => {
            if !out_mask.is_null() {
                unsafe {
                    *out_mask = mask;
                }
            }
            0
        }
        Err(errno) => -errno,
    }
}

#[no_mangle]
pub extern "C" fn installd_rs_has_cache_tombstone(fd: i32) -> bool {
    has_cache_tombstone(fd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::os::unix::io::AsRawFd;

    #[test]
    fn bytes_eq_fast_varied_lengths() {
        for len in [0usize, 1, 7, 15, 16, 17, 32, 63, 128] {
            let a: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
            let mut b = a.clone();
            assert!(bytes_eq_fast(&a, &b));
            if len > 0 {
                b[len - 1] ^= 1;
                assert!(!bytes_eq_fast(&a, &b));
            }
        }
    }

    #[test]
    fn fchown_chmod_and_tombstone_temp_file() {
        let p = std::env::temp_dir().join(format!("installd_rs_xattr_{}", std::process::id()));
        let f = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&p).unwrap();
        let meta = f.metadata().unwrap();
        let cur_mode = meta.mode() & MODE_PERM_MASK;
        assert_eq!(fchown_chmod_if_needed(f.as_raw_fd(), meta.uid(), meta.gid(), cur_mode).unwrap(), DIFF_NONE);
        let new_mode = if cur_mode == 0o600 { 0o640 } else { 0o600 };
        assert_eq!(fchown_chmod_if_needed(f.as_raw_fd(), meta.uid(), meta.gid(), new_mode).unwrap(), DIFF_CHMODDED);
        assert_eq!(fchown_chmod_if_needed(f.as_raw_fd(), meta.uid(), meta.gid(), new_mode).unwrap(), DIFF_NONE);
        assert!(!has_cache_tombstone(f.as_raw_fd()));
        let _ = fs::remove_file(&p);
    }
}
