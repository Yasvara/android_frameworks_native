// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// snapshot_copy.rs — Zero-copy `copy_file_range` app-data snapshot & restore engine.
// Preserves file permissions, symlinks, and optional xattrs with automatic fallback.

use core::slice;
use std::ffi::{c_char, c_int, c_void};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;

const EINVAL: i32 = 22;
const ENOENT: i32 = 2;
const EXDEV: i32 = 18;
const ENOSYS: i32 = 38;
const EOPNOTSUPP: i32 = 95;

#[cfg(target_arch = "aarch64")]
const SYS_COPY_FILE_RANGE: i64 = 285;
#[cfg(not(target_arch = "aarch64"))]
const SYS_COPY_FILE_RANGE: i64 = 326;

const FALLBACK_BUF_SIZE: usize = 128 * 1024;
const COPY_CHUNK_MAX: usize = 64 * 1024 * 1024;

extern "C" {
    fn syscall(num: i64, ...) -> i64;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn flistxattr(fd: c_int, list: *mut c_char, size: usize) -> isize;
    fn fgetxattr(fd: c_int, name: *const c_char, value: *mut c_void, size: usize) -> isize;
    fn fsetxattr(
        fd: c_int,
        name: *const c_char,
        value: *const c_void,
        size: usize,
        flags: c_int,
    ) -> c_int;
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotStatsC {
    pub files_copied: u64,
    pub dirs_created: u64,
    pub symlinks_copied: u64,
    pub bytes_copied: u64,
    pub error_count: u64,
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(EINVAL)
}

/// Fast zero-copy kernel-space file copy using `copy_file_range`, falling back to
/// 128 KiB buffered `read`/`write` if cross-device or unsupported.
pub fn copy_file_fast(src_fd: i32, dst_fd: i32) -> Result<u64, i32> {
    if src_fd < 0 || dst_fd < 0 {
        return Err(-EINVAL);
    }

    let mut total = 0u64;

    loop {
        let copied = unsafe {
            syscall(
                SYS_COPY_FILE_RANGE,
                src_fd,
                core::ptr::null_mut::<i64>(),
                dst_fd,
                core::ptr::null_mut::<i64>(),
                COPY_CHUNK_MAX,
                0u32,
            )
        };
        if copied > 0 {
            total += copied as u64;
            continue;
        }
        if copied == 0 {
            return Ok(total);
        }
        let err = last_errno();
        if matches!(err, EXDEV | ENOSYS | EINVAL | EOPNOTSUPP) {
            break;
        }
        return Err(-err);
    }

    let mut buf = vec![0u8; FALLBACK_BUF_SIZE];
    loop {
        let n = unsafe { read(src_fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n < 0 {
            return Err(-last_errno());
        }
        if n == 0 {
            break;
        }
        let mut written = 0usize;
        let n = n as usize;
        while written < n {
            let w = unsafe {
                write(
                    dst_fd,
                    buf.as_ptr().add(written) as *const c_void,
                    n - written,
                )
            };
            if w < 0 {
                return Err(-last_errno());
            }
            written += w as usize;
        }
        total += n as u64;
    }

    Ok(total)
}

fn copy_xattrs_fd(src_fd: i32, dst_fd: i32) {
    let list_len = unsafe { flistxattr(src_fd, core::ptr::null_mut(), 0) };
    if list_len <= 0 || list_len > 64 * 1024 {
        return;
    }
    let mut names = vec![0 as c_char; list_len as usize];
    let actual = unsafe { flistxattr(src_fd, names.as_mut_ptr(), names.len()) };
    if actual <= 0 {
        return;
    }

    let bytes = unsafe { slice::from_raw_parts(names.as_ptr() as *const u8, actual as usize) };
    let mut val_buf = vec![0u8; 4096];

    for name in bytes.split(|&b| b == 0) {
        if name.is_empty() {
            continue;
        }
        // Only preserve user.* and security.selinux xattrs.
        if !name.starts_with(b"user.") && name != b"security.selinux" {
            continue;
        }
        let mut c_name = Vec::with_capacity(name.len() + 1);
        c_name.extend_from_slice(name);
        c_name.push(0);

        let vlen = unsafe {
            fgetxattr(
                src_fd,
                c_name.as_ptr() as *const c_char,
                val_buf.as_mut_ptr() as *mut c_void,
                val_buf.len(),
            )
        };
        if vlen >= 0 {
            unsafe {
                fsetxattr(
                    dst_fd,
                    c_name.as_ptr() as *const c_char,
                    val_buf.as_ptr() as *const c_void,
                    vlen as usize,
                    0,
                );
            }
        }
    }
}

/// Recursively snapshot/copy a directory tree using zero-copy `copy_file_range`
/// (with 128 KiB read/write fallback), preserving permissions, symlinks, and optional xattrs.
pub fn snapshot_tree(src: &Path, dst: &Path, preserve_xattrs: bool) -> Result<SnapshotStatsC, i32> {
    copy_tree_inner(src, dst, preserve_xattrs)
}

fn copy_tree_inner(src: &Path, dst: &Path, preserve_xattrs: bool) -> Result<SnapshotStatsC, i32> {
    let src_meta = fs::symlink_metadata(src).map_err(|e| -e.raw_os_error().unwrap_or(ENOENT))?;
    if !src_meta.is_dir() {
        return Err(-EINVAL);
    }

    let mut stats = SnapshotStatsC::default();
    fs::create_dir_all(dst).map_err(|e| -e.raw_os_error().unwrap_or(EINVAL))?;
    let _ = fs::set_permissions(dst, fs::Permissions::from_mode(src_meta.mode() & 0o7777));
    stats.dirs_created += 1;

    let mut stack = vec![(src.to_path_buf(), dst.to_path_buf())];
    while let Some((cur_src, cur_dst)) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur_src) else {
            stats.error_count += 1;
            continue;
        };
        for entry in rd {
            let Ok(entry) = entry else {
                stats.error_count += 1;
                continue;
            };
            let s_path = entry.path();
            let d_path = cur_dst.join(entry.file_name());
            let Ok(meta) = fs::symlink_metadata(&s_path) else {
                stats.error_count += 1;
                continue;
            };

            if meta.file_type().is_symlink() {
                match fs::read_link(&s_path) {
                    Ok(target) => {
                        let _ = fs::remove_file(&d_path);
                        if symlink(&target, &d_path).is_ok() {
                            stats.symlinks_copied += 1;
                        } else {
                            stats.error_count += 1;
                        }
                    }
                    Err(_) => stats.error_count += 1,
                }
            } else if meta.is_dir() {
                if fs::create_dir_all(&d_path).is_ok() {
                    let _ = fs::set_permissions(
                        &d_path,
                        fs::Permissions::from_mode(meta.mode() & 0o7777),
                    );
                    stats.dirs_created += 1;
                    stack.push((s_path, d_path));
                } else {
                    stats.error_count += 1;
                }
            } else if meta.is_file() {
                let s_file = match File::open(&s_path) {
                    Ok(f) => f,
                    Err(_) => {
                        stats.error_count += 1;
                        continue;
                    }
                };
                let d_file = match OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&d_path)
                {
                    Ok(f) => f,
                    Err(_) => {
                        stats.error_count += 1;
                        continue;
                    }
                };
                match copy_file_fast(s_file.as_raw_fd(), d_file.as_raw_fd()) {
                    Ok(bytes) => {
                        let _ = d_file.set_permissions(fs::Permissions::from_mode(
                            meta.mode() & 0o7777,
                        ));
                        if preserve_xattrs {
                            copy_xattrs_fd(s_file.as_raw_fd(), d_file.as_raw_fd());
                        }
                        stats.files_copied += 1;
                        stats.bytes_copied += bytes;
                    }
                    Err(_) => stats.error_count += 1,
                }
            }
        }
    }

    Ok(stats)
}

#[inline]
fn bytes_to_path<'a>(ptr: *const u8, len: usize) -> Option<&'a Path> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    core::str::from_utf8(bytes).ok().map(Path::new)
}

// ============================================================================
// C FFI Exports (matches installd_rs.h)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn installd_rs_copy_file_fast(
    src_fd: i32,
    dst_fd: i32,
    out_bytes: *mut u64,
) -> i32 {
    match copy_file_fast(src_fd, dst_fd) {
        Ok(bytes) => {
            if !out_bytes.is_null() {
                *out_bytes = bytes;
            }
            0
        }
        Err(neg) => neg,
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_snapshot_tree(
    src_path_ptr: *const u8,
    src_path_len: usize,
    dst_path_ptr: *const u8,
    dst_path_len: usize,
    preserve_xattrs: bool,
    out_stats: *mut SnapshotStatsC,
) -> i32 {
    let (Some(src), Some(dst)) = (
        bytes_to_path(src_path_ptr, src_path_len),
        bytes_to_path(dst_path_ptr, dst_path_len),
    ) else {
        return -EINVAL;
    };
    match copy_tree_inner(src, dst, preserve_xattrs) {
        Ok(stats) => {
            if !out_stats.is_null() {
                *out_stats = stats;
            }
            0
        }
        Err(neg) => neg,
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_restore_tree(
    src_path_ptr: *const u8,
    src_path_len: usize,
    dst_path_ptr: *const u8,
    dst_path_len: usize,
    preserve_xattrs: bool,
    out_stats: *mut SnapshotStatsC,
) -> i32 {
    installd_rs_snapshot_tree(
        src_path_ptr,
        src_path_len,
        dst_path_ptr,
        dst_path_len,
        preserve_xattrs,
        out_stats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snapshot_and_restore_tree() {
        let base = std::env::temp_dir().join(format!("installd_snap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let snap = base.join("snap");
        let rest = base.join("rest");

        fs::create_dir_all(src.join("nested")).unwrap();
        let payload = vec![0x5Au8; 65536];
        fs::write(src.join("nested/db.sqlite"), &payload).unwrap();
        symlink("nested/db.sqlite", src.join("latest")).unwrap();

        let st = copy_tree_inner(&src, &snap, false).unwrap();
        assert_eq!(st.files_copied, 1);
        assert_eq!(st.dirs_created, 2);
        assert_eq!(st.symlinks_copied, 1);
        assert_eq!(st.bytes_copied, 65536);
        assert_eq!(st.error_count, 0);

        let rt = copy_tree_inner(&snap, &rest, false).unwrap();
        assert_eq!(rt.bytes_copied, 65536);
        assert_eq!(fs::read(rest.join("nested/db.sqlite")).unwrap(), payload);
        assert_eq!(
            fs::read_link(rest.join("latest")).unwrap().to_str().unwrap(),
            "nested/db.sqlite"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
