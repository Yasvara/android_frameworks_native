// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// C/C++ FFI header for libinstalld_rs (frameworks/native/cmds/installd Rust core).

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Shared FFI Structs & Opaque Handles
// ============================================================================

typedef struct TreeSizeStatsC {
    uint64_t logical_bytes;
    uint64_t allocated_bytes;
    uint64_t file_count;
    uint64_t dir_count;
    uint64_t error_count;
} TreeSizeStatsC;

typedef struct QuotaDeviceCache QuotaDeviceCache;
typedef struct CacheTrackerEngine CacheTrackerEngine;

typedef struct EvictResultC {
    uint64_t freed_bytes;
    uint64_t evicted_items;
    uint64_t tombstoned_items;
    uint64_t error_count;
} EvictResultC;

typedef struct SnapshotStatsC {
    uint64_t files_copied;
    uint64_t dirs_created;
    uint64_t symlinks_copied;
    uint64_t bytes_copied;
    uint64_t error_count;
} SnapshotStatsC;

// ============================================================================
// 1. simd_path.rs — NEON path/package validation & dual-lane HW CRC32C
// ============================================================================
bool installd_rs_validate_package_name(const uint8_t* ptr, size_t len);
bool installd_rs_validate_apk_path(const uint8_t* ptr, size_t len);
bool installd_rs_validate_subpath(const uint8_t* ptr, size_t len);
uint64_t installd_rs_hash_path(const uint8_t* ptr, size_t len);

// ============================================================================
// 2. safe_fd.rs — TOCTOU-free, symlink-proof *at/O_NOFOLLOW/getdents64 ops
// ============================================================================
int32_t installd_rs_open_dir_nofollow(int32_t dir_fd, const uint8_t* rel_ptr, size_t rel_len);
int32_t installd_rs_mkdir_p_safe(int32_t root_fd, const uint8_t* rel_ptr, size_t rel_len,
                                 uint32_t mode, uint32_t uid, uint32_t gid);
int32_t installd_rs_rm_rf_at(int32_t dir_fd, const uint8_t* name_ptr, size_t name_len,
                             uint64_t* out_removed);
bool installd_rs_validate_dir_owner(int32_t fd, uint32_t expected_uid, uint32_t expected_gid);

// ============================================================================
// 3. parallel_walk.rs — Bounded parallel dir-walk (SM8735 A720/X4) + LSE
// ============================================================================
int32_t installd_rs_calc_tree_size(const uint8_t* path_ptr, size_t path_len, uint32_t max_workers,
                                   TreeSizeStatsC* out_stats);
int32_t installd_rs_delete_dir_contents(const uint8_t* path_ptr, size_t path_len,
                                        uint32_t max_workers, bool delete_root,
                                        uint64_t* out_removed);
int32_t installd_rs_clear_cache_parallel(const uint8_t* path_ptr, size_t path_len,
                                         uint32_t max_workers, int64_t min_age_secs,
                                         uint64_t* out_freed_bytes);

// ============================================================================
// 4. f2fs_ioctl.rs — Native F2FS compression & project quota ioctls (padat)
// ============================================================================
int32_t installd_rs_f2fs_set_compress(int32_t fd, bool enable);
int32_t installd_rs_f2fs_release_blocks(int32_t fd, uint64_t* out_released_blocks);
int32_t installd_rs_f2fs_get_compress_blocks(int32_t fd, uint64_t* out_blocks);
int32_t installd_rs_set_project_id(int32_t fd, uint32_t proj_id, bool inherit);
int32_t installd_rs_get_project_id(int32_t fd, uint32_t* out_proj_id);
bool installd_rs_is_compressible_ext(const uint8_t* name_ptr, size_t name_len);

// ============================================================================
// 5. quota_engine.rs — Direct quotactl & zero-alloc /proc/mounts cache
// ============================================================================
QuotaDeviceCache* installd_rs_quota_cache_new(void);
void installd_rs_quota_cache_free(QuotaDeviceCache* ptr);
size_t installd_rs_quota_refresh_mounts(QuotaDeviceCache* ptr, const uint8_t* mounts_path_ptr,
                                        size_t mounts_path_len);
int64_t installd_rs_quota_get_uid_space(const QuotaDeviceCache* ptr, uint64_t dev_id,
                                        uint32_t uid);
int64_t installd_rs_quota_get_gid_space(const QuotaDeviceCache* ptr, uint64_t dev_id,
                                        uint32_t gid);
int64_t installd_rs_quota_get_project_space(const QuotaDeviceCache* ptr, uint64_t dev_id,
                                            uint32_t proj_id);

// ============================================================================
// 6. cache_evict.rs — Tombstone/group-aware cache tracker & eviction engine
// ============================================================================
CacheTrackerEngine* installd_rs_cache_tracker_new(size_t max_items);
void installd_rs_cache_tracker_free(CacheTrackerEngine* ptr);
int32_t installd_rs_cache_tracker_scan_dir(CacheTrackerEngine* ptr, const uint8_t* path_ptr,
                                           size_t path_len);
uint64_t installd_rs_cache_tracker_total_bytes(const CacheTrackerEngine* ptr);
int32_t installd_rs_cache_tracker_evict_bytes(CacheTrackerEngine* ptr, uint64_t target_bytes,
                                              int64_t min_age_secs, int64_t now_secs,
                                              EvictResultC* out_res);

// ============================================================================
// 7. dexopt_guard.rs — ART/dexopt validation, magic check & atomic install
// ============================================================================
bool installd_rs_validate_isa(const uint8_t* ptr, size_t len);
bool installd_rs_validate_compiler_filter(const uint8_t* ptr, size_t len);
uint32_t installd_rs_verify_artifact_magic(int32_t fd);
int32_t installd_rs_atomic_install_file(int32_t dir_fd, int32_t src_fd, const uint8_t* dst_ptr,
                                        size_t dst_len, uint32_t mode, uint32_t uid, uint32_t gid,
                                        uint64_t* out_bytes);

// ============================================================================
// 8. xattr_selinux.rs — NEON diff-only fsetxattr & fchown/fchmod engine
// ============================================================================
int32_t installd_rs_fsetxattr_if_changed(int32_t fd, const uint8_t* name_ptr, size_t name_len,
                                         const uint8_t* val_ptr, size_t val_len,
                                         bool* out_changed);
ssize_t installd_rs_fgetxattr_buf(int32_t fd, const uint8_t* name_ptr, size_t name_len,
                                  uint8_t* out_buf, size_t out_cap);
int32_t installd_rs_fchown_chmod_if_needed(int32_t fd, uint32_t uid, uint32_t gid, uint32_t mode,
                                           uint32_t* out_mask);
bool installd_rs_has_cache_tombstone(int32_t fd);

// ============================================================================
// 9. snapshot_copy.rs — copy_file_range zero-copy snapshot & restore engine
// ============================================================================
int32_t installd_rs_copy_file_fast(int32_t src_fd, int32_t dst_fd, uint64_t* out_bytes);
int32_t installd_rs_snapshot_tree(const uint8_t* src_path_ptr, size_t src_path_len,
                                  const uint8_t* dst_path_ptr, size_t dst_path_len,
                                  bool preserve_xattrs, SnapshotStatsC* out_stats);
int32_t installd_rs_restore_tree(const uint8_t* src_path_ptr, size_t src_path_len,
                                 const uint8_t* dst_path_ptr, size_t dst_path_len,
                                 bool preserve_xattrs, SnapshotStatsC* out_stats);

#ifdef __cplusplus
}
#endif
