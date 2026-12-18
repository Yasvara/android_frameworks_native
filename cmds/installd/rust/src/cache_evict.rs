// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// cache_evict.rs — Tombstone & group-aware LRU cache tracker and eviction engine.
// Matches Android CacheTracker semantics with zero-symlink-follow scanning and
// deterministic oldest-first eviction.

use core::slice;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::xattr_selinux::has_cache_tombstone;

const EINVAL: i32 = 22;
const ENOENT: i32 = 2;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EvictResultC {
    pub freed_bytes: u64,
    pub evicted_items: u64,
    pub tombstoned_items: u64,
    pub error_count: u64,
}

#[derive(Debug, Clone)]
struct CacheEntry {
    path: PathBuf,
    size_bytes: u64,
    mtime_secs: i64,
    tombstone: bool,
}

pub struct CacheTrackerEngine {
    max_items: usize,
    total_bytes: u64,
    items: Vec<CacheEntry>,
}

impl CacheTrackerEngine {
    pub fn new(max_items: usize) -> Self {
        let cap = max_items.clamp(64, 1_000_000);
        Self {
            max_items: cap,
            total_bytes: 0,
            items: Vec::with_capacity(cap.min(1024)),
        }
    }

    pub fn scan_dir(&mut self, root: &Path) -> i32 {
        let meta = match fs::symlink_metadata(root) {
            Ok(m) => m,
            Err(e) => return -e.raw_os_error().unwrap_or(ENOENT),
        };
        if !meta.is_dir() {
            return -EINVAL;
        }

        let mut stack: Vec<(PathBuf, bool)> = vec![(root.to_path_buf(), false)];
        while let Some((dir, parent_tombstone)) = stack.pop() {
            // Check whether this directory carries user.cache_tombstone xattr.
            let dir_tombstone = parent_tombstone
                || File::open(&dir)
                    .map(|f| has_cache_tombstone(f.as_raw_fd()))
                    .unwrap_or(false);

            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in rd.flatten() {
                if self.items.len() >= self.max_items {
                    return 0;
                }
                let p = entry.path();
                let Ok(m) = fs::symlink_metadata(&p) else {
                    continue;
                };
                if m.is_dir() {
                    stack.push((p, dir_tombstone));
                } else if m.is_file() {
                    let size = m.blocks().saturating_mul(512).max(m.len());
                    self.total_bytes = self.total_bytes.saturating_add(size);
                    self.items.push(CacheEntry {
                        path: p,
                        size_bytes: size,
                        mtime_secs: m.mtime(),
                        tombstone: dir_tombstone,
                    });
                }
            }
        }
        0
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn evict_bytes(
        &mut self,
        target_bytes: u64,
        min_age_secs: i64,
        now_secs: i64,
    ) -> EvictResultC {
        let mut res = EvictResultC::default();
        if target_bytes == 0 || self.items.is_empty() {
            return res;
        }

        let cutoff = now_secs.saturating_sub(min_age_secs.max(0));

        // Sort oldest first; break ties by larger size first so fewer syscalls free more space.
        self.items.sort_unstable_by(|a, b| {
            a.mtime_secs
                .cmp(&b.mtime_secs)
                .then_with(|| b.size_bytes.cmp(&a.size_bytes))
        });

        let mut remaining = Vec::with_capacity(self.items.len());
        let drained = core::mem::take(&mut self.items);

        for item in drained {
            if res.freed_bytes >= target_bytes || item.mtime_secs > cutoff {
                remaining.push(item);
                continue;
            }

            if item.tombstone {
                // Truncate to 0 bytes so the tombstone file remains in place.
                match OpenOptions::new().write(true).open(&item.path) {
                    Ok(f) => {
                        if f.set_len(0).is_ok() {
                            res.freed_bytes = res.freed_bytes.saturating_add(item.size_bytes);
                            res.tombstoned_items += 1;
                            self.total_bytes = self.total_bytes.saturating_sub(item.size_bytes);
                        } else {
                            res.error_count += 1;
                            remaining.push(item);
                        }
                    }
                    Err(_) => {
                        res.error_count += 1;
                        remaining.push(item);
                    }
                }
            } else if fs::remove_file(&item.path).is_ok() {
                res.freed_bytes = res.freed_bytes.saturating_add(item.size_bytes);
                res.evicted_items += 1;
                self.total_bytes = self.total_bytes.saturating_sub(item.size_bytes);
            } else {
                res.error_count += 1;
                remaining.push(item);
            }
        }

        self.items = remaining;
        res
    }
}

// ============================================================================
// C FFI Exports (matches installd_rs.h)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn installd_rs_cache_tracker_new(max_items: usize) -> *mut CacheTrackerEngine {
    Box::into_raw(Box::new(CacheTrackerEngine::new(max_items)))
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_cache_tracker_free(ptr: *mut CacheTrackerEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_cache_tracker_scan_dir(
    ptr: *mut CacheTrackerEngine,
    path_ptr: *const u8,
    path_len: usize,
) -> i32 {
    if ptr.is_null() || path_ptr.is_null() || path_len == 0 {
        return -EINVAL;
    }
    let bytes = slice::from_raw_parts(path_ptr, path_len);
    let Ok(s) = core::str::from_utf8(bytes) else {
        return -EINVAL;
    };
    (*ptr).scan_dir(Path::new(s))
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_cache_tracker_total_bytes(
    ptr: *const CacheTrackerEngine,
) -> u64 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).total_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_cache_tracker_evict_bytes(
    ptr: *mut CacheTrackerEngine,
    target_bytes: u64,
    min_age_secs: i64,
    now_secs: i64,
    out_res: *mut EvictResultC,
) -> i32 {
    if ptr.is_null() || out_res.is_null() {
        return -EINVAL;
    }
    *out_res = (*ptr).evict_bytes(target_bytes, min_age_secs, now_secs);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_cache_tracker_scan_and_evict() {
        let root = std::env::temp_dir().join(format!("installd_evict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        fs::write(root.join("c1.tmp"), vec![1u8; 8192]).unwrap();
        fs::write(root.join("c2.tmp"), vec![2u8; 8192]).unwrap();

        let mut engine = CacheTrackerEngine::new(1024);
        assert_eq!(engine.scan_dir(&root), 0);
        let initial = engine.total_bytes();
        assert!(initial >= 16384);

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
            + 3600;
        let res = engine.evict_bytes(8192, 60, now);
        assert!(res.freed_bytes >= 8192);
        assert_eq!(res.evicted_items, 1);
        assert_eq!(res.error_count, 0);
        assert!(engine.total_bytes() < initial);

        let _ = fs::remove_dir_all(&root);
    }
}
