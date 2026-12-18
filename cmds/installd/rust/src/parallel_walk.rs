// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// parallel_walk.rs — Bounded parallel directory traversal for SM8735 (Cortex-A720 + X4).
// Uses std::thread::scope + LSE AtomicU64 counters + symlink-proof traversal.

use core::ffi::{c_char, c_int, c_void, CStr};
use core::slice;
use std::collections::VecDeque;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const EPERM: i32 = 1;
const ENOENT: i32 = 2;
const ENOTDIR: i32 = 20;
const EISDIR: i32 = 21;
const EINVAL: i32 = 22;
const ELOOP: i32 = 40;
const MAX_WORKERS: usize = 8;

const AT_FDCWD: c_int = -100;
const AT_REMOVEDIR: c_int = 0x200;
const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0o2000000;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: c_int = 0o40000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: c_int = 0o200000;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_NOFOLLOW: c_int = 0o100000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: c_int = 0o400000;

const DT_UNKNOWN: u8 = 0;
const DT_DIR: u8 = 4;

#[repr(C)]
struct Dirent64 {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [u8; 256],
}

extern "C" {
    fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn fdopendir(fd: c_int) -> *mut c_void;
    fn readdir(dirp: *mut c_void) -> *const Dirent64;
    fn closedir(dirp: *mut c_void) -> c_int;
    fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    fn rmdir(pathname: *const c_char) -> c_int;
    fn close(fd: c_int) -> c_int;
    #[cfg(target_os = "android")]
    fn __errno() -> *mut c_int;
    #[cfg(not(target_os = "android"))]
    fn __errno_location() -> *mut c_int;
}

#[inline]
fn last_errno() -> i32 {
    unsafe {
        #[cfg(target_os = "android")]
        {
            *__errno()
        }
        #[cfg(not(target_os = "android"))]
        {
            *__errno_location()
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TreeSizeStatsC {
    pub logical_bytes: u64,
    pub allocated_bytes: u64,
    pub file_count: u64,
    pub dir_count: u64,
    pub error_count: u64,
}

#[inline]
fn bytes_to_path<'a>(ptr: *const u8, len: usize) -> Option<&'a Path> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let s = core::str::from_utf8(bytes).ok()?;
    Some(Path::new(s))
}

/// Compute tree logical & 512B-block allocated sizes in parallel without following symlinks.
pub fn calc_tree_size(root: &Path, max_workers: u32) -> Result<TreeSizeStatsC, i32> {
    let root_meta = fs::symlink_metadata(root).map_err(|e| -e.raw_os_error().unwrap_or(ENOENT))?;

    let logical = AtomicU64::new(0);
    let allocated = AtomicU64::new(0);
    let files = AtomicU64::new(0);
    let dirs = AtomicU64::new(0);
    let errors = AtomicU64::new(0);

    if !root_meta.is_dir() {
        return Ok(TreeSizeStatsC {
            logical_bytes: root_meta.len(),
            allocated_bytes: root_meta.blocks().saturating_mul(512),
            file_count: 1,
            dir_count: 0,
            error_count: 0,
        });
    }

    dirs.fetch_add(1, Ordering::Relaxed);
    allocated.fetch_add(root_meta.blocks().saturating_mul(512), Ordering::Relaxed);

    // Seed top-level subdirectories into a shared work queue for parallel workers.
    let mut initial_dirs = VecDeque::new();
    match fs::read_dir(root) {
        Ok(rd) => {
            for entry in rd {
                match entry {
                    Ok(e) => match fs::symlink_metadata(e.path()) {
                        Ok(m) => {
                            if m.is_dir() {
                                dirs.fetch_add(1, Ordering::Relaxed);
                                allocated.fetch_add(m.blocks().saturating_mul(512), Ordering::Relaxed);
                                initial_dirs.push_back(e.path());
                            } else {
                                files.fetch_add(1, Ordering::Relaxed);
                                logical.fetch_add(m.len(), Ordering::Relaxed);
                                allocated.fetch_add(m.blocks().saturating_mul(512), Ordering::Relaxed);
                            }
                        }
                        Err(_) => {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                    Err(_) => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        Err(_) => {
            errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    let workers = (max_workers as usize).clamp(1, MAX_WORKERS).min(initial_dirs.len().max(1));
    let queue = Mutex::new(initial_dirs);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local_stack: Vec<PathBuf> = Vec::with_capacity(64);
                let mut l_logical = 0u64;
                let mut l_alloc = 0u64;
                let mut l_files = 0u64;
                let mut l_dirs = 0u64;
                let mut l_errors = 0u64;

                loop {
                    let next_dir = {
                        let mut q = queue.lock().unwrap();
                        q.pop_front()
                    };
                    let Some(start) = next_dir else { break };
                    local_stack.push(start);

                    while let Some(dir) = local_stack.pop() {
                        match fs::read_dir(&dir) {
                            Ok(rd) => {
                                for entry in rd {
                                    match entry {
                                        Ok(e) => {
                                            let p = e.path();
                                            match fs::symlink_metadata(&p) {
                                                Ok(m) => {
                                                    if m.is_dir() {
                                                        l_dirs += 1;
                                                        l_alloc += m.blocks().saturating_mul(512);
                                                        local_stack.push(p);
                                                    } else {
                                                        l_files += 1;
                                                        l_logical += m.len();
                                                        l_alloc += m.blocks().saturating_mul(512);
                                                    }
                                                }
                                                Err(_) => l_errors += 1,
                                            }
                                        }
                                        Err(_) => l_errors += 1,
                                    }
                                }
                            }
                            Err(_) => l_errors += 1,
                        }
                    }
                }

                // Single LSE atomic flush per worker thread (zero cache-line bouncing).
                logical.fetch_add(l_logical, Ordering::Relaxed);
                allocated.fetch_add(l_alloc, Ordering::Relaxed);
                files.fetch_add(l_files, Ordering::Relaxed);
                dirs.fetch_add(l_dirs, Ordering::Relaxed);
                errors.fetch_add(l_errors, Ordering::Relaxed);
            });
        }
    });

    Ok(TreeSizeStatsC {
        logical_bytes: logical.load(Ordering::Relaxed),
        allocated_bytes: allocated.load(Ordering::Relaxed),
        file_count: files.load(Ordering::Relaxed),
        dir_count: dirs.load(Ordering::Relaxed),
        error_count: errors.load(Ordering::Relaxed),
    })
}

#[inline]
fn record_err(first_err: &AtomicI32, err: i32) {
    if err != 0 && err != ENOENT {
        let _ = first_err.compare_exchange(0, -err, Ordering::Relaxed, Ordering::Relaxed);
    }
}

fn drain_and_rmdir(parent_fd: c_int, name: &CStr, first_err: &AtomicI32) -> u64 {
    let mut removed = 0u64;
    let fd = unsafe {
        openat(
            parent_fd,
            name.as_ptr(),
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = last_errno();
        if err == ENOENT {
            return 0;
        }
        if err == ENOTDIR || err == ELOOP {
            if unsafe { unlinkat(parent_fd, name.as_ptr(), 0) } == 0 {
                return 1;
            }
            record_err(first_err, last_errno());
            return 0;
        }
        record_err(first_err, err);
        return 0;
    }

    let dir = unsafe { fdopendir(fd) };
    if dir.is_null() {
        let err = last_errno();
        unsafe { close(fd) };
        record_err(first_err, err);
        return 0;
    }

    loop {
        let ent_ptr = unsafe { readdir(dir) };
        if ent_ptr.is_null() {
            break;
        }
        let d_type = unsafe { (*ent_ptr).d_type };
        let child_name = unsafe { CStr::from_ptr((*ent_ptr).d_name.as_ptr() as *const c_char) };
        let bytes = child_name.to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        removed += delete_entry_at(fd, child_name, d_type, first_err);
    }

    unsafe { closedir(dir) };

    if unsafe { unlinkat(parent_fd, name.as_ptr(), AT_REMOVEDIR) } == 0 {
        removed += 1;
    } else {
        record_err(first_err, last_errno());
    }
    removed
}

fn delete_entry_at(parent_fd: c_int, name: &CStr, d_type: u8, first_err: &AtomicI32) -> u64 {
    if d_type == DT_DIR {
        return drain_and_rmdir(parent_fd, name, first_err);
    }
    if unsafe { unlinkat(parent_fd, name.as_ptr(), 0) } == 0 {
        return 1;
    }
    let err = last_errno();
    if err == ENOENT {
        return 0;
    }
    if d_type == DT_UNKNOWN && (err == EISDIR || err == EPERM) {
        return drain_and_rmdir(parent_fd, name, first_err);
    }
    record_err(first_err, err);
    0
}

/// TOCTOU- and symlink-proof parallel deletion using fd-relative `openat`/`unlinkat`.
/// Accepts raw path bytes (supports non-UTF-8 filenames).
pub fn delete_dir_contents_bytes(
    root_bytes: &[u8],
    max_workers: u32,
    delete_root: bool,
) -> Result<u64, i32> {
    if root_bytes.is_empty() {
        return Err(-EINVAL);
    }
    let c_root = CString::new(root_bytes).map_err(|_| -EINVAL)?;

    let root_fd = unsafe {
        openat(
            AT_FDCWD,
            c_root.as_ptr(),
            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        return Err(-last_errno());
    }

    let root_dir = unsafe { fdopendir(root_fd) };
    if root_dir.is_null() {
        let err = last_errno();
        unsafe { close(root_fd) };
        return Err(-err);
    }

    let mut items: VecDeque<(CString, u8)> = VecDeque::new();
    loop {
        let ent_ptr = unsafe { readdir(root_dir) };
        if ent_ptr.is_null() {
            break;
        }
        let d_type = unsafe { (*ent_ptr).d_type };
        let name = unsafe { CStr::from_ptr((*ent_ptr).d_name.as_ptr() as *const c_char) };
        let bytes = name.to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        items.push_back((name.to_owned(), d_type));
    }

    let total_removed = AtomicU64::new(0);
    let first_err = AtomicI32::new(0);
    let workers = (max_workers as usize)
        .clamp(1, MAX_WORKERS)
        .min(items.len().max(1));
    let queue = Mutex::new(items);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local = 0u64;
                loop {
                    let next = {
                        let mut q = queue.lock().unwrap();
                        q.pop_front()
                    };
                    let Some((name, d_type)) = next else { break };
                    local += delete_entry_at(root_fd, &name, d_type, &first_err);
                }
                total_removed.fetch_add(local, Ordering::Relaxed);
            });
        }
    });

    unsafe { closedir(root_dir) };

    let err = first_err.load(Ordering::Relaxed);
    if err != 0 {
        return Err(err);
    }

    let mut total = total_removed.load(Ordering::Relaxed);
    if delete_root {
        if unsafe { rmdir(c_root.as_ptr()) } != 0 {
            let e = last_errno();
            if e != ENOENT {
                return Err(-e);
            }
        } else {
            total += 1;
        }
    }
    Ok(total)
}

/// Delete directory contents in parallel across top-level entries; optionally delete `root` itself.
pub fn delete_dir_contents(root: &Path, max_workers: u32, delete_root: bool) -> Result<u64, i32> {
    delete_dir_contents_bytes(root.as_os_str().as_bytes(), max_workers, delete_root)
}

/// Clear cache files older than `min_age_secs` in parallel, returning freed allocated bytes.
pub fn clear_cache_parallel(root: &Path, max_workers: u32, min_age_secs: i64) -> Result<u64, i32> {
    let meta = fs::symlink_metadata(root).map_err(|e| -e.raw_os_error().unwrap_or(ENOENT))?;
    if !meta.is_dir() {
        return Err(-EINVAL);
    }

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let cutoff = now_secs.saturating_sub(min_age_secs.max(0));

    let mut top_entries = VecDeque::new();
    let rd = fs::read_dir(root).map_err(|e| -e.raw_os_error().unwrap_or(EINVAL))?;
    for entry in rd.flatten() {
        top_entries.push_back(entry.path());
    }

    let freed = AtomicU64::new(0);
    let workers = (max_workers as usize).clamp(1, MAX_WORKERS).min(top_entries.len().max(1));
    let queue = Mutex::new(top_entries);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local_freed = 0u64;
                let mut stack = Vec::with_capacity(64);
                let mut post_dirs = Vec::with_capacity(32);

                loop {
                    let next = {
                        let mut q = queue.lock().unwrap();
                        q.pop_front()
                    };
                    let Some(p) = next else { break };
                    stack.push(p);

                    while let Some(cur) = stack.pop() {
                        let Ok(m) = fs::symlink_metadata(&cur) else {
                            continue;
                        };
                        if m.is_dir() {
                            if let Ok(rd) = fs::read_dir(&cur) {
                                for e in rd.flatten() {
                                    stack.push(e.path());
                                }
                            }
                            post_dirs.push(cur);
                        } else if m.mtime() <= cutoff {
                            let bytes = m.blocks().saturating_mul(512).max(m.len());
                            if fs::remove_file(&cur).is_ok() {
                                local_freed += bytes;
                            }
                        }
                    }

                    // Best-effort prune empty subdirs bottom-up.
                    while let Some(d) = post_dirs.pop() {
                        let _ = fs::remove_dir(&d);
                    }
                }
                freed.fetch_add(local_freed, Ordering::Relaxed);
            });
        }
    });

    Ok(freed.load(Ordering::Relaxed))
}

// ============================================================================
// C FFI Exports (matches installd_rs.h)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn installd_rs_calc_tree_size(
    path_ptr: *const u8,
    path_len: usize,
    max_workers: u32,
    out_stats: *mut TreeSizeStatsC,
) -> i32 {
    if out_stats.is_null() {
        return -EINVAL;
    }
    let Some(path) = bytes_to_path(path_ptr, path_len) else {
        return -EINVAL;
    };
    match calc_tree_size(path, max_workers) {
        Ok(stats) => {
            *out_stats = stats;
            0
        }
        Err(neg) => neg,
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_delete_dir_contents(
    path_ptr: *const u8,
    path_len: usize,
    max_workers: u32,
    delete_root: bool,
    out_removed: *mut u64,
) -> i32 {
    if path_ptr.is_null() || path_len == 0 {
        return -EINVAL;
    }
    let bytes = slice::from_raw_parts(path_ptr, path_len);
    match delete_dir_contents_bytes(bytes, max_workers, delete_root) {
        Ok(removed) => {
            if !out_removed.is_null() {
                *out_removed = removed;
            }
            0
        }
        Err(neg) => neg,
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_clear_cache_parallel(
    path_ptr: *const u8,
    path_len: usize,
    max_workers: u32,
    min_age_secs: i64,
    out_freed_bytes: *mut u64,
) -> i32 {
    let Some(path) = bytes_to_path(path_ptr, path_len) else {
        return -EINVAL;
    };
    match clear_cache_parallel(path, max_workers, min_age_secs) {
        Ok(freed) => {
            if !out_freed_bytes.is_null() {
                *out_freed_bytes = freed;
            }
            0
        }
        Err(neg) => neg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "installd_pwalk_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_parallel_size_and_delete() {
        let root = temp_dir("size_del");
        for i in 0..6 {
            let sub = root.join(format!("sub_{}", i));
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("a.bin"), vec![0xAAu8; 4096]).unwrap();
            fs::write(sub.join("b.bin"), vec![0xBBu8; 2048]).unwrap();
        }

        let stats = calc_tree_size(&root, 4).unwrap();
        assert_eq!(stats.file_count, 12);
        assert_eq!(stats.dir_count, 7); // root + 6 subdirs
        assert_eq!(stats.logical_bytes, 6 * (4096 + 2048));
        assert_eq!(stats.error_count, 0);

        let freed = clear_cache_parallel(&root, 4, 0).unwrap();
        assert!(freed >= 6 * (4096 + 2048));

        let removed = delete_dir_contents(&root, 4, true).unwrap();
        assert!(removed >= 1);
        assert!(!root.exists());
    }

    #[test]
    fn test_delete_dir_contents_rejects_symlink_file_missing_and_handles_non_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::fs::symlink;

        let base = temp_dir("edge_cases");
        let target = base.join("target_dir");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("keep.txt"), b"safe").unwrap();

        let link = base.join("sym_dir");
        symlink(&target, &link).unwrap();
        let sym_err = delete_dir_contents(&link, 2, false).unwrap_err();
        assert!(sym_err == -ELOOP || sym_err == -ENOTDIR);
        assert!(target.join("keep.txt").exists());

        let reg = base.join("regular.txt");
        fs::write(&reg, b"file").unwrap();
        assert_eq!(delete_dir_contents(&reg, 2, false).unwrap_err(), -ENOTDIR);
        assert!(reg.exists());

        let missing = base.join("does_not_exist");
        assert_eq!(delete_dir_contents(&missing, 2, false).unwrap_err(), -ENOENT);

        let non_utf8_dir = base.join(OsStr::from_bytes(b"dir_\xff\xfe"));
        fs::create_dir_all(&non_utf8_dir).unwrap();
        let non_utf8_file = non_utf8_dir.join(OsStr::from_bytes(b"f_\x80.bin"));
        fs::write(&non_utf8_file, b"ok").unwrap();
        let mut out = 0u64;
        let raw = non_utf8_dir.as_os_str().as_bytes();
        let rc = unsafe {
            installd_rs_delete_dir_contents(raw.as_ptr(), raw.len(), 2, true, &mut out)
        };
        assert_eq!(rc, 0);
        assert_eq!(out, 2);
        assert!(!non_utf8_dir.exists());

        let _ = delete_dir_contents(&base, 2, true);
    }
}
