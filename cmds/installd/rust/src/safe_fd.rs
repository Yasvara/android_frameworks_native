// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// safe_fd.rs — TOCTOU-free, symlink-proof *at / O_NOFOLLOW / getdents64 directory operations.
// Eliminates symlink-escape & race vulnerabilities across installd directory management.

use core::slice;
use std::ffi::{c_char, c_int, CString};
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::FromRawFd;

use crate::simd_path::validate_subpath;

// Architecture-accurate Linux open(2) flags.
#[cfg(target_arch = "aarch64")]
const O_DIRECTORY: i32 = 0o40000;
#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW: i32 = 0o100000;

#[cfg(not(target_arch = "aarch64"))]
const O_DIRECTORY: i32 = 0o200000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0o400000;

const O_RDONLY: i32 = 0;
const O_CLOEXEC: i32 = 0o2000000;
const AT_REMOVEDIR: i32 = 0x200;

#[cfg(target_arch = "aarch64")]
const SYS_GETDENTS64: i64 = 61;
#[cfg(not(target_arch = "aarch64"))]
const SYS_GETDENTS64: i64 = 217;

const DT_DIR: u8 = 4;
const DT_UNKNOWN: u8 = 0;

const EINVAL: i32 = 22;
const EEXIST: i32 = 17;
const ENOENT: i32 = 2;
const ELOOP: i32 = 40;
const ENOTDIR: i32 = 20;

const MAX_RECURSION_DEPTH: usize = 64;
const GETDENTS_BUF_SIZE: usize = 16 * 1024;

extern "C" {
    fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn mkdirat(dirfd: c_int, pathname: *const c_char, mode: u32) -> c_int;
    fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    fn fchown(fd: c_int, owner: u32, group: u32) -> c_int;
    fn fchmod(fd: c_int, mode: u32) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn syscall(num: i64, ...) -> i64;
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(EINVAL)
}

/// Safely open a relative directory path component-by-component under `dir_fd`
/// using `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` at every step.
/// Returns the opened FD (>= 0) on success, or `-errno` on failure.
pub fn open_dir_nofollow(dir_fd: i32, rel: &[u8]) -> i32 {
    if dir_fd < 0 || !validate_subpath(rel) {
        return -EINVAL;
    }

    let mut cur_fd = dir_fd;
    let mut owns_cur = false;

    for comp in rel.split(|&b| b == b'/') {
        let Ok(c_comp) = CString::new(comp) else {
            if owns_cur {
                unsafe { close(cur_fd) };
            }
            return -EINVAL;
        };
        let next_fd = unsafe {
            openat(
                cur_fd,
                c_comp.as_ptr(),
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            )
        };
        if owns_cur {
            unsafe { close(cur_fd) };
        }
        if next_fd < 0 {
            return -last_errno();
        }
        cur_fd = next_fd;
        owns_cur = true;
    }
    cur_fd
}

/// Safely create a nested relative directory path under `root_fd`, verifying every
/// intermediate and final component with `O_NOFOLLOW | O_DIRECTORY`, and applying
/// `fchown`/`fchmod` on the opened leaf FD (zero TOCTOU).
pub fn mkdir_p_safe(root_fd: i32, rel: &[u8], mode: u32, uid: u32, gid: u32) -> i32 {
    if root_fd < 0 || !validate_subpath(rel) {
        return -EINVAL;
    }

    let mut cur_fd = root_fd;
    let mut owns_cur = false;

    let comps: Vec<&[u8]> = rel.split(|&b| b == b'/').collect();
    for (idx, comp) in comps.iter().enumerate() {
        let Ok(c_comp) = CString::new(*comp) else {
            if owns_cur {
                unsafe { close(cur_fd) };
            }
            return -EINVAL;
        };

        let rc = unsafe { mkdirat(cur_fd, c_comp.as_ptr(), mode) };
        let created = if rc == 0 {
            true
        } else {
            let err = last_errno();
            if err != EEXIST {
                if owns_cur {
                    unsafe { close(cur_fd) };
                }
                return -err;
            }
            false
        };

        let next_fd = unsafe {
            openat(
                cur_fd,
                c_comp.as_ptr(),
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
            )
        };
        if owns_cur {
            unsafe { close(cur_fd) };
        }
        if next_fd < 0 {
            return -last_errno();
        }

        // Apply ownership and permissions on newly created dirs or the final leaf dir.
        if created || idx + 1 == comps.len() {
            if uid != u32::MAX || gid != u32::MAX {
                if unsafe { fchown(next_fd, uid, gid) } != 0 {
                    let err = last_errno();
                    unsafe { close(next_fd) };
                    return -err;
                }
            }
            if unsafe { fchmod(next_fd, mode & 0o7777) } != 0 {
                let err = last_errno();
                unsafe { close(next_fd) };
                return -err;
            }
        }

        cur_fd = next_fd;
        owns_cur = true;
    }

    if owns_cur {
        unsafe { close(cur_fd) };
    }
    0
}

/// Drain all entries inside an already-opened directory FD using raw `getdents64`
/// without ever following symlinks.
pub fn drain_dir_fd(dir_fd: i32, depth: usize, removed: &mut u64) -> i32 {
    if depth > MAX_RECURSION_DEPTH {
        return -ELOOP;
    }

    let mut buf = vec![0u8; GETDENTS_BUF_SIZE];
    loop {
        let nread = unsafe { syscall(SYS_GETDENTS64, dir_fd, buf.as_mut_ptr(), buf.len()) };
        if nread < 0 {
            return -last_errno();
        }
        if nread == 0 {
            break;
        }
        let nread = nread as usize;
        let mut pos = 0usize;
        while pos + 19 <= nread {
            let d_reclen = u16::from_ne_bytes([buf[pos + 16], buf[pos + 17]]) as usize;
            if d_reclen == 0 || pos + d_reclen > nread {
                break;
            }
            let d_type = buf[pos + 18];
            let name_start = pos + 19;
            let name_end = buf[name_start..pos + d_reclen]
                .iter()
                .position(|&b| b == 0)
                .map(|p| name_start + p)
                .unwrap_or(pos + d_reclen);
            let name = &buf[name_start..name_end];
            pos += d_reclen;

            if name == b"." || name == b".." || name.is_empty() {
                continue;
            }

            let Ok(c_name) = CString::new(name) else {
                continue;
            };

            let mut is_dir = d_type == DT_DIR;
            if d_type == DT_UNKNOWN {
                let probe = unsafe {
                    openat(
                        dir_fd,
                        c_name.as_ptr(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                    )
                };
                if probe >= 0 {
                    let sub_rc = drain_dir_fd(probe, depth + 1, removed);
                    unsafe { close(probe) };
                    if sub_rc != 0 {
                        return sub_rc;
                    }
                    if unsafe { unlinkat(dir_fd, c_name.as_ptr(), AT_REMOVEDIR) } == 0 {
                        *removed += 1;
                    }
                    continue;
                }
                is_dir = false;
            }

            if is_dir {
                let sub_fd = unsafe {
                    openat(
                        dir_fd,
                        c_name.as_ptr(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                    )
                };
                if sub_fd >= 0 {
                    let sub_rc = drain_dir_fd(sub_fd, depth + 1, removed);
                    unsafe { close(sub_fd) };
                    if sub_rc != 0 {
                        return sub_rc;
                    }
                    if unsafe { unlinkat(dir_fd, c_name.as_ptr(), AT_REMOVEDIR) } == 0 {
                        *removed += 1;
                    }
                } else {
                    let err = last_errno();
                    if err != ENOENT {
                        return -err;
                    }
                }
            } else if unsafe { unlinkat(dir_fd, c_name.as_ptr(), 0) } == 0 {
                *removed += 1;
            } else {
                let err = last_errno();
                if err != ENOENT {
                    return -err;
                }
            }
        }
    }
    0
}

/// Remove a file or directory tree named `name` inside `dir_fd` without following symlinks.
pub fn rm_rf_at(dir_fd: i32, name: &[u8]) -> Result<u64, i32> {
    if dir_fd < 0 || name.is_empty() || name.contains(&b'/') || name == b"." || name == b".." {
        return Err(-EINVAL);
    }
    let c_name = CString::new(name).map_err(|_| -EINVAL)?;

    let mut removed = 0u64;
    // Try opening as a non-symlink directory first.
    let sub_fd = unsafe {
        openat(
            dir_fd,
            c_name.as_ptr(),
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        )
    };
    if sub_fd >= 0 {
        let rc = drain_dir_fd(sub_fd, 0, &mut removed);
        unsafe { close(sub_fd) };
        if rc != 0 {
            return Err(rc);
        }
        if unsafe { unlinkat(dir_fd, c_name.as_ptr(), AT_REMOVEDIR) } != 0 {
            let err = last_errno();
            if err != ENOENT {
                return Err(-err);
            }
        } else {
            removed += 1;
        }
        return Ok(removed);
    }

    let err = last_errno();
    if err == ENOTDIR || err == ELOOP {
        // Regular file or symlink — unlink directly without following.
        if unsafe { unlinkat(dir_fd, c_name.as_ptr(), 0) } != 0 {
            let uerr = last_errno();
            if uerr != ENOENT {
                return Err(-uerr);
            }
        } else {
            removed += 1;
        }
        return Ok(removed);
    }
    if err == ENOENT {
        return Ok(0);
    }
    Err(-err)
}

/// Verify via `fstat` that `fd` is a directory owned by `(expected_uid, expected_gid)`.
pub fn validate_dir_owner(fd: i32, expected_uid: u32, expected_gid: u32) -> bool {
    if fd < 0 {
        return false;
    }
    let file = ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
    match file.metadata() {
        Ok(meta) => {
            meta.is_dir() && meta.uid() == expected_uid && meta.gid() == expected_gid
        }
        Err(_) => false,
    }
}

// ============================================================================
// C FFI Exports (matches installd_rs.h)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn installd_rs_open_dir_nofollow(
    dir_fd: i32,
    rel_ptr: *const u8,
    rel_len: usize,
) -> i32 {
    if rel_ptr.is_null() || rel_len == 0 {
        return -EINVAL;
    }
    let rel = slice::from_raw_parts(rel_ptr, rel_len);
    open_dir_nofollow(dir_fd, rel)
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_mkdir_p_safe(
    root_fd: i32,
    rel_ptr: *const u8,
    rel_len: usize,
    mode: u32,
    uid: u32,
    gid: u32,
) -> i32 {
    if rel_ptr.is_null() || rel_len == 0 {
        return -EINVAL;
    }
    let rel = slice::from_raw_parts(rel_ptr, rel_len);
    mkdir_p_safe(root_fd, rel, mode, uid, gid)
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_rm_rf_at(
    dir_fd: i32,
    name_ptr: *const u8,
    name_len: usize,
    out_removed: *mut u64,
) -> i32 {
    if name_ptr.is_null() || name_len == 0 {
        return -EINVAL;
    }
    let name = slice::from_raw_parts(name_ptr, name_len);
    match rm_rf_at(dir_fd, name) {
        Ok(cnt) => {
            if !out_removed.is_null() {
                *out_removed = cnt;
            }
            0
        }
        Err(neg_errno) => neg_errno,
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_validate_dir_owner(
    fd: i32,
    expected_uid: u32,
    expected_gid: u32,
) -> bool {
    validate_dir_owner(fd, expected_uid, expected_gid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::os::unix::io::AsRawFd;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "installd_safe_fd_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_mkdir_p_open_nofollow_and_rm_rf() {
        let root = temp_dir("basic");
        let root_file = File::open(&root).unwrap();
        let rfd = root_file.as_raw_fd();

        // Create nested dir without changing uid/gid (u32::MAX = no chown)
        assert_eq!(mkdir_p_safe(rfd, b"a/b/c", 0o750, u32::MAX, u32::MAX), 0);

        // Open nofollow succeeds
        let leaf_fd = open_dir_nofollow(rfd, b"a/b/c");
        assert!(leaf_fd >= 0);
        let meta = root_file.metadata().unwrap();
        assert!(validate_dir_owner(leaf_fd, meta.uid(), meta.gid()));
        unsafe { close(leaf_fd) };

        // Write a file inside and remove tree via rm_rf_at
        fs::write(root.join("a/b/c/data.bin"), b"hello").unwrap();
        let removed = rm_rf_at(rfd, b"a").unwrap();
        assert_eq!(removed, 4); // data.bin + c + b + a
        assert!(!root.join("a").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_symlink_escape_blocked() {
        let root = temp_dir("symlink");
        let outside = temp_dir("outside");
        fs::write(outside.join("secret.txt"), b"do not delete").unwrap();
        symlink(&outside, root.join("link_out")).unwrap();

        let root_file = File::open(&root).unwrap();
        let rfd = root_file.as_raw_fd();

        // open_dir_nofollow MUST reject symlink traversal
        assert!(open_dir_nofollow(rfd, b"link_out") < 0);

        // rm_rf_at MUST only unlink the symlink itself, NOT the target directory!
        let removed = rm_rf_at(rfd, b"link_out").unwrap();
        assert_eq!(removed, 1);
        assert!(outside.join("secret.txt").exists());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }
}
