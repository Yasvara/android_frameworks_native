// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// service.rs — Full Rust `InstalldNativeService` implementing `android.os.IInstalld`
// (all 37 AIDL methods + `IFsveritySetupAuthToken` + `IAppDataOperationCallback` + `dump`),
// built on top of `libinstalld_rs` SM8735 NEON / HW CRC32C / parallel-walk / quota engines.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ffi::{c_char, c_int, c_ulong, c_void, CStr, CString};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use binder::{
    BinderFeatures, ExceptionCode, Interface, ParcelFileDescriptor, Result as BinderResult, Status,
    StatusCode, Strong, ThreadState, WpIBinder,
};
use installd_aidl_interface::aidl::android::os::CreateAppDataArgs::CreateAppDataArgs;
use installd_aidl_interface::aidl::android::os::CreateAppDataResult::CreateAppDataResult;
use installd_aidl_interface::aidl::android::os::IInstalld::IAppDataOperationCallback::{
    IAppDataOperationCallback, STATUS_FAILURE, STATUS_RUNNING, STATUS_SUCCESS,
};
use installd_aidl_interface::aidl::android::os::IInstalld::IFsveritySetupAuthToken::{
    BnFsveritySetupAuthToken, IFsveritySetupAuthToken,
};
use installd_aidl_interface::aidl::android::os::IInstalld::{
    IInstalld, FLAG_CLEAR_APP_DATA_KEEP_ART_PROFILES, FLAG_CLEAR_CACHE_ONLY,
    FLAG_CLEAR_CODE_CACHE_ONLY, FLAG_FORCE, FLAG_FREE_CACHE_DEFY_TARGET_FREE_BYTES,
    FLAG_FREE_CACHE_NOOP, FLAG_FREE_CACHE_V2, FLAG_FREE_CACHE_V2_DEFY_QUOTA, FLAG_STORAGE_CE,
    FLAG_STORAGE_DE, FLAG_STORAGE_EXTERNAL, FLAG_STORAGE_SDK, FLAG_USE_QUOTA,
};
use installd_aidl_interface::aidl::android::os::ReconcileSdkDataArgs::ReconcileSdkDataArgs;
use installd_aidl_interface::aidl::android::os::storage::CrateMetadata::CrateMetadata;

use crate::cache_evict::CacheTrackerEngine;
use crate::f2fs_ioctl::set_project_id;
use crate::paths::{
    calculate_tree_size_filtered, chown_recursive_fd, cleanup_invalid_package_dirs_under_path,
    create_data_app_path, create_data_dalvik_cache_path, create_data_media_package_path,
    create_data_media_path, create_data_misc_ce_rollback_base_path,
    create_data_misc_ce_rollback_package_path, create_data_misc_ce_rollback_path,
    create_data_misc_de_rollback_package_path, create_data_misc_de_rollback_path,
    create_data_misc_legacy_path, create_data_misc_sdk_sandbox_package_path,
    create_data_misc_sdk_sandbox_path, create_data_misc_sdk_sandbox_sdk_path, create_data_path,
    create_data_user_ce_package_path, create_data_user_ce_package_path_inode,
    create_data_user_ce_path, create_data_user_de_package_path, create_data_user_de_path,
    create_primary_cur_profile_dir_path, create_primary_current_profile_package_dir_path,
    create_primary_ref_profile_dir_path, create_primary_reference_profile_package_dir_path,
    data_disk_free, delete_dir_contents_compat, ensure_config_user_dirs, foreach_subdir,
    fs_prepare_dir, fs_prepare_dir_strict, get_known_users, get_path_inode,
    get_project_id, globals, is_tmpfs, is_valid_filename, is_valid_package_name, is_valid_path_arg,
    last_errno, match_media_extension, multiuser_convert_sdk_sandbox_to_app_uid,
    multiuser_get_app_id, multiuser_get_cache_gid, multiuser_get_ext_cache_gid,
    multiuser_get_ext_gid, multiuser_get_sdk_sandbox_uid, multiuser_get_shared_gid,
    multiuser_get_uid, multiuser_get_user_id, prepare_app_cache_dir, read_path_inode,
    remove_path_xattr, rename_delete_dir_contents_and_dir, split_app_data_path,
    traverse_path_recursive, validate_apk_path_internal, write_path_inode, OwnedDir, AID_APP_END,
    AID_APP_START, AID_EXT_GID_START, AID_INSTALL, AID_MEDIA_AUDIO, AID_MEDIA_IMAGE,
    AID_MEDIA_OBB, AID_MEDIA_RW, AID_MEDIA_VIDEO, AID_NOBODY, AID_PCC_COMPONENT_PROCESS_END,
    AID_PCC_COMPONENT_PROCESS_START, AID_ROOT, AID_SYSTEM, AID_USER_OFFSET, FIRST_APPLICATION_UID,
    K_PCC_DATA_SUFFIX, K_TEST_UUID, K_XATTR_DEFAULT, K_XATTR_INODE_CACHE, K_XATTR_INODE_CODE_CACHE,
    LAST_APPLICATION_UID, PROJECT_ID_EXT_CACHE_START, PROJECT_ID_EXT_DATA_START,
    PROJECT_ID_EXT_DEFAULT, PROJECT_ID_EXT_MEDIA_AUDIO, PROJECT_ID_EXT_MEDIA_IMAGE,
    PROJECT_ID_EXT_MEDIA_VIDEO, PROJECT_ID_EXT_OBB_START,
};
use crate::quota_engine::QuotaDeviceCache;
use crate::selinux_ffi::{
    get_bool_prop, get_lfilecon, log_error, log_info, log_warn, restorecon,
    restorecon_app_data_lazy, restorecon_pkgdir, set_lfilecon, SELINUX_ANDROID_RESTORECON_RECURSE,
};
use crate::simd_path::hash_path;
use crate::snapshot_copy::{copy_file_fast, snapshot_tree};

// ============================================================================
// Constants
// ============================================================================

const K_CP_PATH: &str = "/system/bin/cp";
const K_MIGRATE_OBB_PATH: &str = "/system/bin/migrate_legacy_obb_data";
const K_DATA_MIRROR_CE_PATH: &str = "/data_mirror/data_ce";
const K_DATA_MIRROR_DE_PATH: &str = "/data_mirror/data_de";
const K_MISC_MIRROR_CE_PATH: &str = "/data_mirror/misc_ce";
const K_MISC_MIRROR_DE_PATH: &str = "/data_mirror/misc_de";
const K_FUSE_PROP: &str = "persist.sys.fuse";
const K_APP_DATA_ISOLATION_PROP: &str = "persist.zygote.app_data_isolation";
const K_MNT_SDCARDFS: &str = "/mnt/runtime/default/";
const MIN_RESTRICTED_HOME_SDK_VERSION: i32 = 24;
const DEFAULT_CACHE_QUOTA_BYTES: i64 = 64 * 1024 * 1024;

// Linux fs-verity ioctl (include/uapi/linux/fsverity.h)
const FS_VERITY_HASH_ALG_SHA256: u32 = 1;
const FS_IOC_ENABLE_VERITY: c_ulong = 0x4080_6685; // _IOW('f', 133, struct fsverity_enable_arg)

#[repr(C)]
struct FsverityEnableArg {
    version: u32,
    hash_algorithm: u32,
    block_size: u32,
    salt_size: u32,
    salt_ptr: u64,
    sig_size: u32,
    reserved1: u32,
    sig_ptr: u64,
    reserved2: [u64; 11],
}

const _: () = assert!(std::mem::size_of::<FsverityEnableArg>() == 128);

// ============================================================================
// Binder Status & Argument Validation Helpers
// ============================================================================

#[inline]
fn err_sec(msg: &str) -> Status {
    log_error(msg);
    Status::new_exception_str(ExceptionCode::SECURITY, Some(msg))
}

#[inline]
fn err_arg(msg: &str) -> Status {
    log_error(msg);
    Status::new_exception_str(ExceptionCode::ILLEGAL_ARGUMENT, Some(msg))
}

#[inline]
fn err_state(msg: &str) -> Status {
    log_error(msg);
    Status::new_exception_str(ExceptionCode::ILLEGAL_STATE, Some(msg))
}

#[inline]
fn err_svc(code: i32, msg: &str) -> Status {
    log_error(&format!("{msg} (err={code})"));
    Status::new_service_specific_error_str(code, Some(msg))
}

#[inline]
fn err_errno(msg: &str) -> Status {
    err_svc(last_errno(), msg)
}

fn enforce_uid(expected: u32) -> BinderResult<()> {
    let uid = ThreadState::get_calling_uid();
    if uid == expected || uid == AID_ROOT {
        Ok(())
    } else {
        Err(err_sec(&format!(
            "UID {uid} is not expected UID {expected}"
        )))
    }
}

fn enforce_valid_user(user_id: i32) -> BinderResult<u32> {
    let u = user_id as u32;
    if u >= u32::MAX / AID_USER_OFFSET {
        return Err(err_svc(libc::EINVAL, &format!("userId invalid: {user_id}")));
    }
    Ok(u)
}

fn check_uuid(uuid: Option<&str>) -> BinderResult<()> {
    let Some(u) = uuid else {
        return Ok(());
    };
    if u.contains('\0') {
        return Err(err_arg("UUID cannot contain null bytes"));
    }
    if u == "null" {
        return Err(err_arg("UUID cannot be \"null\""));
    }
    if !is_valid_filename(u) {
        return Err(err_arg(&format!("UUID {u} is malformed")));
    }
    Ok(())
}

fn check_uuid_test_or_null(uuid: Option<&str>) -> BinderResult<()> {
    let Some(u) = uuid else {
        return Ok(());
    };
    if u.contains('\0') {
        return Err(err_arg("UUID cannot contain null bytes"));
    }
    if u == K_TEST_UUID {
        Ok(())
    } else {
        Err(err_arg(&format!(
            "UUID must be null or \"{K_TEST_UUID}\", got: {u}"
        )))
    }
}

fn check_pkg(pkg: &str) -> BinderResult<()> {
    if is_valid_package_name(pkg) {
        Ok(())
    } else {
        Err(err_arg(&format!("Package name {pkg} is malformed")))
    }
}

fn check_filename(name: &str) -> BinderResult<()> {
    if is_valid_filename(name) {
        Ok(())
    } else {
        Err(err_arg(&format!("File name {name} is malformed")))
    }
}

fn check_path(path: &str) -> BinderResult<()> {
    if is_valid_path_arg(path) {
        Ok(())
    } else {
        Err(err_arg(&format!("Path {path} is invalid")))
    }
}

fn check_app_id(app_id: i32) -> BinderResult<()> {
    if (FIRST_APPLICATION_UID..=LAST_APPLICATION_UID).contains(&app_id) {
        Ok(())
    } else {
        Err(err_arg(&format!("appId {app_id} is outside of the range")))
    }
}

// ============================================================================
// Granular Per-User / Per-Package Lock Pool (mirrors GRANULAR_LOCKS)
// ============================================================================

struct LockPool {
    user_locks: Mutex<HashMap<u32, Weak<RwLock<()>>>>,
    pkg_locks: Mutex<HashMap<u64, Weak<Mutex<()>>>>,
}

impl LockPool {
    fn new() -> Self {
        Self {
            user_locks: Mutex::new(HashMap::new()),
            pkg_locks: Mutex::new(HashMap::new()),
        }
    }

    fn user_lock(&self, user_id: u32) -> Arc<RwLock<()>> {
        let mut map = self.user_locks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(weak) = map.get(&user_id) {
            if let Some(strong) = weak.upgrade() {
                return strong;
            }
        }
        let strong = Arc::new(RwLock::new(()));
        map.insert(user_id, Arc::downgrade(&strong));
        if map.len() > 64 {
            map.retain(|_, v| v.strong_count() > 0);
        }
        strong
    }

    fn pkg_lock(&self, pkg: &str) -> Arc<Mutex<()>> {
        // Use dual-lane HW CRC32C path hash on SM8735 for O(1) lock sharding.
        let key = hash_path(pkg.as_bytes());
        let mut map = self.pkg_locks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(weak) = map.get(&key) {
            if let Some(strong) = weak.upgrade() {
                return strong;
            }
        }
        let strong = Arc::new(Mutex::new(()));
        map.insert(key, Arc::downgrade(&strong));
        if map.len() > 512 {
            map.retain(|_, v| v.strong_count() > 0);
        }
        strong
    }
}

// ============================================================================
// Fsverity Setup Auth Token (RAII-cleaned local binder token registry)
// ============================================================================

type FsverityRegistry = Arc<Mutex<HashMap<u64, (WpIBinder, libc::stat)>>>;

struct FsverityAuthTokenImpl {
    id: u64,
    registry: FsverityRegistry,
}

impl Drop for FsverityAuthTokenImpl {
    fn drop(&mut self) {
        if let Ok(mut map) = self.registry.lock() {
            map.remove(&self.id);
        }
    }
}

impl Interface for FsverityAuthTokenImpl {}
impl IFsveritySetupAuthToken for FsverityAuthTokenImpl {}

fn same_stat(a: &libc::stat, b: &libc::stat) -> bool {
    a.st_dev == b.st_dev
        && a.st_ino == b.st_ino
        && a.st_mode == b.st_mode
        && a.st_uid == b.st_uid
        && a.st_gid == b.st_gid
        && a.st_size == b.st_size
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[derive(Default, Clone, Copy)]
struct SizeStats {
    code_size: i64,
    data_size: i64,
    cache_size: i64,
}

#[derive(Default, Clone, Copy)]
struct ExternalSizes {
    audio_size: i64,
    video_size: i64,
    image_size: i64,
    total_size: i64,
    obb_size: i64,
}

fn supports_sdcardfs() -> bool {
    // Modern Android 14+/17 SM8735 devices use FUSE/project-ID quotas, not sdcardfs.
    Path::new("/config/sdcardfs").exists() && !get_bool_prop(K_FUSE_PROP, true)
}

fn copy_directory_recursive(from: &str, to: &str) -> Result<(), i32> {
    let status = Command::new(K_CP_PATH)
        .args([
            "-F",
            "--preserve=mode,ownership,timestamps,xattr",
            "-R",
            "-P",
            "-d",
            from,
            to,
        ])
        .status();
    match status {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => {
            log_warn(&format!(
                "cp {from} -> {to} exited with {:?}; falling back to zero-copy snapshot_tree",
                s.code()
            ));
            let base = Path::new(from)
                .file_name()
                .ok_or(libc::EINVAL)?;
            let dst = Path::new(to).join(base);
            snapshot_tree(Path::new(from), &dst, true).map(|_| ()).map_err(|e| -e)
        }
        Err(_) => {
            let base = Path::new(from)
                .file_name()
                .ok_or(libc::EINVAL)?;
            let dst = Path::new(to).join(base);
            snapshot_tree(Path::new(from), &dst, true).map(|_| ()).map_err(|e| -e)
        }
    }
}

fn prepare_app_dir(path: &str, target_mode: u32, uid: u32, gid: u32) -> Result<(), i32> {
    fs_prepare_dir_strict(path, target_mode, uid, gid)
}

fn chown_app_dir(path: &str, uid: u32, previous_uid: u32, cache_gid: u32) -> bool {
    let root = Path::new(path);
    if fs::symlink_metadata(root).is_err() {
        return false;
    }
    let mut stack: Vec<(PathBuf, usize, bool)> = vec![(root.to_path_buf(), 0, false)];
    while let Some((cur, depth, in_cache)) = stack.pop() {
        let Ok(meta) = fs::symlink_metadata(&cur) else {
            continue;
        };
        let is_cache = in_cache
            || (depth == 1
                && cur
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n == "cache" || n == "code_cache")
                    .unwrap_or(false));
        if meta.uid() == previous_uid {
            if let Ok(cpath) = CString::new(cur.to_string_lossy().as_bytes()) {
                let target_gid = if is_cache { cache_gid } else { uid };
                let _ = unsafe { libc::lchown(cpath.as_ptr(), uid, target_gid) };
            }
        }
        if meta.is_dir() {
            if let Ok(rd) = fs::read_dir(&cur) {
                for entry in rd.flatten() {
                    stack.push((entry.path(), depth + 1, is_cache));
                }
            }
        }
    }
    true
}

fn prepare_app_profile_dir(package_name: &str, app_id: u32, user_id: u32) -> Result<(), i32> {
    let uid = multiuser_get_uid(user_id, app_id);
    let Some(shared_app_gid) = multiuser_get_shared_gid(user_id, app_id) else {
        return Ok(());
    };
    let profile_dir = create_primary_current_profile_package_dir_path(user_id, package_name);
    fs_prepare_dir_strict(&profile_dir, 0o700, uid, uid)?;
    restorecon(&profile_dir, 0)?;

    let ref_profile_path = create_primary_reference_profile_package_dir_path(package_name);
    fs_prepare_dir(&ref_profile_path, 0o770, AID_SYSTEM, shared_app_gid)?;
    Ok(())
}

fn chown_app_profile_dir(package_name: &str, app_id: u32, user_id: u32) {
    let uid = multiuser_get_uid(user_id, app_id);
    let Some(shared_gid) = multiuser_get_shared_gid(user_id, app_id) else {
        return;
    };
    let profile_dir = create_primary_current_profile_package_dir_path(user_id, package_name);
    let mut stack = vec![PathBuf::from(profile_dir)];
    while let Some(cur) = stack.pop() {
        if let Ok(cpath) = CString::new(cur.to_string_lossy().as_bytes()) {
            let _ = unsafe { libc::lchown(cpath.as_ptr(), uid, uid) };
        }
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.is_dir() {
                if let Ok(rd) = fs::read_dir(&cur) {
                    for e in rd.flatten() {
                        stack.push(e.path());
                    }
                }
            }
        }
    }

    let ref_profile = create_primary_reference_profile_package_dir_path(package_name);
    let ref_root = PathBuf::from(&ref_profile);
    let mut stack = vec![(ref_root, 0usize)];
    while let Some((cur, depth)) = stack.pop() {
        if let Ok(cpath) = CString::new(cur.to_string_lossy().as_bytes()) {
            if depth == 0 {
                let _ = unsafe { libc::chown(cpath.as_ptr(), AID_SYSTEM, shared_gid) };
            } else {
                let _ = unsafe { libc::lchown(cpath.as_ptr(), shared_gid, shared_gid) };
            }
        }
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.is_dir() {
                if let Ok(rd) = fs::read_dir(&cur) {
                    for e in rd.flatten() {
                        stack.push((e.path(), depth + 1));
                    }
                }
            }
        }
    }
}

fn create_app_data_dirs(
    path: &str,
    uid: u32,
    gid: u32,
    previous_uid: Option<u32>,
    cache_gid: u32,
    se_info: &str,
    target_mode: u32,
) -> BinderResult<()> {
    let parent_exists = Path::new(path).exists();
    let cache_path = format!("{path}/cache");
    let code_cache_path = format!("{path}/code_cache");
    let cache_exists = Path::new(&cache_path).exists();
    let code_cache_exists = Path::new(&code_cache_path).exists();

    if parent_exists {
        if let Some(prev) = previous_uid {
            if prev > 0 && prev != uid && !chown_app_dir(path, uid, prev, cache_gid) {
                return Err(err_errno(&format!("Failed to chown {path}")));
            }
        }
    }

    prepare_app_dir(path, target_mode, uid, gid)
        .map_err(|e| err_svc(e, &format!("Failed to prepare {path}")))?;
    prepare_app_cache_dir(path, "cache", 0o2771, uid, cache_gid)
        .map_err(|e| err_svc(e, &format!("Failed to prepare {cache_path}")))?;
    prepare_app_cache_dir(path, "code_cache", 0o2771, uid, cache_gid)
        .map_err(|e| err_svc(e, &format!("Failed to prepare {code_cache_path}")))?;

    restorecon_app_data_lazy(path, se_info, uid, parent_exists)
        .map_err(|e| err_svc(e, &format!("Failed to restorecon {path}")))?;

    if parent_exists && !cache_exists {
        restorecon_app_data_lazy(&cache_path, se_info, uid, false)
            .map_err(|e| err_svc(e, &format!("Failed to restorecon {cache_path}")))?;
    }
    if parent_exists && !code_cache_exists {
        restorecon_app_data_lazy(&code_cache_path, se_info, uid, false)
            .map_err(|e| err_svc(e, &format!("Failed to restorecon {code_cache_path}")))?;
    }
    Ok(())
}

fn clear_directory_secure(path: &str) -> BinderResult<()> {
    match fs::symlink_metadata(path) {
        Err(_) => Ok(()),
        Ok(meta) => {
            if !meta.is_dir() {
                log_warn(&format!(
                    "Refusing to clear {path}: not a directory (possible symlink attack)"
                ));
                return Ok(());
            }
            delete_dir_contents_compat(path, false, true)
                .map_err(|e| err_svc(e, &format!("Failed to delete contents of {path}")))
        }
    }
}

fn clear_ce_directory(path: &str, flags: i32) -> BinderResult<()> {
    let target = if (flags & FLAG_CLEAR_CACHE_ONLY) != 0 {
        read_path_inode(path, "cache", K_XATTR_INODE_CACHE)
    } else if (flags & FLAG_CLEAR_CODE_CACHE_ONLY) != 0 {
        read_path_inode(path, "code_cache", K_XATTR_INODE_CODE_CACHE)
    } else {
        path.to_string()
    };
    clear_directory_secure(&target)?;
    if (flags & (FLAG_CLEAR_CACHE_ONLY | FLAG_CLEAR_CODE_CACHE_ONLY)) == 0 {
        remove_path_xattr(path, K_XATTR_INODE_CACHE);
        remove_path_xattr(path, K_XATTR_INODE_CODE_CACHE);
    }
    Ok(())
}

fn collect_manual_stats(path: &str, stats: &mut SizeStats) {
    let Ok(rd) = fs::read_dir(path) else {
        return;
    };
    if let Ok(m) = fs::symlink_metadata(path) {
        stats.data_size += (m.blocks() as i64).saturating_mul(512);
    }
    for entry in rd.flatten() {
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        let p = entry.path();
        let Ok(m) = fs::symlink_metadata(&p) else {
            continue;
        };
        if m.file_type().is_symlink() && name == "lib" {
            continue;
        }
        let size = if m.is_dir() {
            let sz = calculate_tree_size_filtered(&p.to_string_lossy(), -1, -1, false);
            if name == "cache" || name == "code_cache" {
                stats.cache_size += sz;
            }
            sz
        } else {
            (m.blocks() as i64).saturating_mul(512)
        };
        stats.data_size += size;
    }
}

fn collect_manual_stats_subdirs(path: &str, stats: &mut SizeStats) {
    let _ = foreach_subdir(path, |sub| {
        collect_manual_stats(&format!("{path}/{sub}"), stats);
    });
}

fn collect_manual_stats_for_user(
    path: &str,
    stats: &mut SizeStats,
    exclude_apps: bool,
    is_sdk_sandbox: bool,
) {
    let Ok(rd) = fs::read_dir(path) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(m) = fs::symlink_metadata(&p) else {
            continue;
        };
        if !m.is_dir() {
            continue;
        }
        let app_id = multiuser_get_app_id(m.uid());
        if exclude_apps
            && ((app_id >= AID_APP_START && app_id <= AID_APP_END)
                || (app_id >= AID_PCC_COMPONENT_PROCESS_START
                    && app_id <= AID_PCC_COMPONENT_PROCESS_END))
        {
            continue;
        }
        let p_str = p.to_string_lossy();
        if is_sdk_sandbox {
            collect_manual_stats_subdirs(&p_str, stats);
        } else {
            collect_manual_stats(&p_str, stats);
        }
    }
}

fn collect_manual_external_stats_for_user(path: &str, stats: &mut SizeStats) {
    let root = Path::new(path);
    if !root.exists() {
        return;
    }
    // tag: 0 = normal, 1 = obb (codeSize), 2 = Android/data/<pkg>/cache (cacheSize + dataSize)
    let mut stack: Vec<(PathBuf, usize, u8)> = vec![(root.to_path_buf(), 0, 0)];
    while let Some((cur, depth, tag)) = stack.pop() {
        let Ok(m) = fs::symlink_metadata(&cur) else {
            continue;
        };
        let sz = (m.blocks() as i64).saturating_mul(512);
        if tag == 1 {
            stats.code_size += sz;
        } else {
            if tag == 2 {
                stats.cache_size += sz;
            }
            stats.data_size += sz;
        }
        if m.is_dir() {
            let Ok(rd) = fs::read_dir(&cur) else {
                continue;
            };
            for entry in rd.flatten() {
                let ep = entry.path();
                let next_depth = depth + 1;
                let mut next_tag = tag;
                if next_tag == 0 {
                    let name = entry.file_name();
                    let n = name.to_string_lossy();
                    if next_depth == 2 && n == "obb" {
                        if cur.file_name().map(|x| x == "Android").unwrap_or(false) {
                            next_tag = 1;
                        }
                    } else if next_depth == 4 && n == "cache" {
                        if cur
                            .parent()
                            .and_then(|p| p.file_name())
                            .map(|x| x == "data")
                            .unwrap_or(false)
                        {
                            next_tag = 2;
                        }
                    }
                }
                stack.push((ep, next_depth, next_tag));
            }
        }
    }
}

fn owns_external_storage(app_id: u32) -> bool {
    let pic_dir = format!("{}/Pictures", create_data_media_path(None, 0));
    if let Ok(m) = fs::metadata(&pic_dir) {
        return multiuser_get_app_id(m.uid()) == app_id;
    }
    false
}

fn is_fuse_pass_through_target(target: &str) -> bool {
    let Some(rest) = target.strip_prefix("/mnt/pass_through/") else {
        return false;
    };
    if rest.starts_with("0") {
        return true;
    }
    if let Some((user_part, vol_part)) = rest.split_once('/') {
        if !user_part.is_empty() && user_part.bytes().all(|b| b.is_ascii_digit()) {
            let vol = vol_part.split('/').next().unwrap_or("");
            if vol.len() == 9 && vol.as_bytes()[4] == b'-' {
                return vol[..4].bytes().all(|b| b.is_ascii_alphanumeric())
                    && vol[5..].bytes().all(|b| b.is_ascii_alphanumeric());
            }
        }
    }
    false
}

fn is_fuse_emulated_mount(target: &str) -> bool {
    let Some(rest) = target.strip_prefix("/mnt/pass_through/") else {
        return false;
    };
    let Some((user_part, tail)) = rest.split_once('/') else {
        return false;
    };
    !user_part.is_empty() && user_part.bytes().all(|b| b.is_ascii_digit()) && tail == "emulated"
}

// ============================================================================
// InstalldNativeService
// ============================================================================

pub struct InstalldNativeService {
    locks: LockPool,
    mounts_lock: Mutex<()>,
    storage_mounts: Mutex<HashMap<String, String>>,
    quotas_lock: Mutex<()>,
    cache_quotas: Mutex<HashMap<u32, i64>>,
    quota_cache: QuotaDeviceCache,
    app_data_isolation: AtomicBool,
    fsverity_tokens: FsverityRegistry,
    fsverity_seq: AtomicU64,
}

impl InstalldNativeService {
    pub fn new() -> Self {
        let quota_cache = QuotaDeviceCache::new();
        quota_cache.refresh_mounts(None);
        let isolation = get_bool_prop(K_APP_DATA_ISOLATION_PROP, true);
        Self {
            locks: LockPool::new(),
            mounts_lock: Mutex::new(()),
            storage_mounts: Mutex::new(HashMap::new()),
            quotas_lock: Mutex::new(()),
            cache_quotas: Mutex::new(HashMap::new()),
            quota_cache,
            app_data_isolation: AtomicBool::new(isolation),
            fsverity_tokens: Arc::new(Mutex::new(HashMap::new())),
            fsverity_seq: AtomicU64::new(1),
        }
    }

    fn is_quota_supported_uuid(&self, uuid: Option<&str>) -> bool {
        let data_path = create_data_path(uuid);
        let Ok(meta) = fs::metadata(&data_path) else {
            return false;
        };
        self.quota_cache.get_device(meta.dev()).is_some()
    }

    fn quota_uid_space(&self, uuid: Option<&str>, uid: u32) -> i64 {
        let data_path = create_data_path(uuid);
        let Ok(meta) = fs::metadata(&data_path) else {
            return -1;
        };
        self.quota_cache.get_uid_space(meta.dev(), uid)
    }

    fn quota_gid_space(&self, uuid: Option<&str>, gid: u32) -> i64 {
        let data_path = create_data_path(uuid);
        let Ok(meta) = fs::metadata(&data_path) else {
            return -1;
        };
        self.quota_cache.get_gid_space(meta.dev(), gid)
    }

    fn quota_project_space(&self, uuid: Option<&str>, proj_id: i64) -> i64 {
        if proj_id < 0 {
            return -1;
        }
        let data_path = create_data_path(uuid);
        let Ok(meta) = fs::metadata(&data_path) else {
            return -1;
        };
        self.quota_cache.get_project_space(meta.dev(), proj_id as u32)
    }

    fn find_data_media_path(&self, uuid: Option<&str>, user_id: u32) -> String {
        let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
        let path = format!("{}/media", create_data_path(uuid));
        let mounts = self.storage_mounts.lock().unwrap_or_else(|e| e.into_inner());
        let resolved = mounts.get(&path).cloned().unwrap_or(path);
        format!("{resolved}/{user_id}")
    }

    fn get_occupied_app_space_external(&self, uuid: Option<&str>, user_id: u32, app_id: u32) -> i64 {
        if supports_sdcardfs() {
            if let Some(ext_gid) = multiuser_get_ext_gid(user_id, app_id) {
                return self.quota_gid_space(uuid, ext_gid);
            }
            return -1;
        }
        let uid = multiuser_get_uid(user_id, app_id);
        let proj = get_project_id(uid, PROJECT_ID_EXT_DATA_START);
        self.quota_project_space(uuid, proj)
    }

    fn get_occupied_app_cache_space_external(
        &self,
        uuid: Option<&str>,
        user_id: u32,
        app_id: u32,
    ) -> i64 {
        if supports_sdcardfs() {
            if let Some(ext_cache_gid) = multiuser_get_ext_cache_gid(user_id, app_id) {
                return self.quota_gid_space(uuid, ext_cache_gid);
            }
            return -1;
        }
        let uid = multiuser_get_uid(user_id, app_id);
        let proj = get_project_id(uid, PROJECT_ID_EXT_CACHE_START);
        self.quota_project_space(uuid, proj)
    }

    fn collect_quota_stats(
        &self,
        uuid: Option<&str>,
        user_id: u32,
        app_id: i32,
        pcc_id: i32,
        stats: Option<&mut SizeStats>,
        ext_stats: Option<&mut SizeStats>,
    ) {
        let mut double_space: i64 = 0;
        if app_id > 0 {
            let aid = app_id as u32;
            let uid = multiuser_get_uid(user_id, aid);
            if let Some(ext) = ext_stats {
                let s1 = self.get_occupied_app_space_external(uuid, user_id, aid);
                if s1 != -1 {
                    ext.data_size += s1;
                    double_space += s1;
                }
                let s2 = self.get_occupied_app_cache_space_external(uuid, user_id, aid);
                if s2 != -1 {
                    ext.data_size += s2;
                    ext.cache_size += s2;
                    double_space += s2;
                }
            }
            if let Some(st) = stats {
                let sp = self.quota_uid_space(uuid, uid);
                if sp != -1 {
                    st.data_size += sp;
                }
                if !supports_sdcardfs() {
                    st.data_size -= double_space;
                    let obb_proj = get_project_id(uid, PROJECT_ID_EXT_OBB_START);
                    let obb_sp = self.quota_project_space(uuid, obb_proj);
                    if obb_sp != -1 {
                        st.data_size -= obb_sp;
                    }
                }
                if let Some(sdk_uid) = multiuser_get_sdk_sandbox_uid(user_id, aid) {
                    let s = self.quota_uid_space(uuid, sdk_uid);
                    if s != -1 {
                        st.data_size += s;
                    }
                }
                if let Some(cache_gid) = multiuser_get_cache_gid(user_id, aid) {
                    let s = self.quota_gid_space(uuid, cache_gid);
                    if s != -1 {
                        st.cache_size += s;
                    }
                }
                if let Some(shared_gid) = multiuser_get_shared_gid(0, aid) {
                    let s = self.quota_gid_space(uuid, shared_gid);
                    if s != -1 {
                        st.code_size += s;
                    }
                }
                if pcc_id > 0 {
                    let pid = pcc_id as u32;
                    let pcc_uid = multiuser_get_uid(user_id, pid);
                    let s = self.quota_uid_space(uuid, pcc_uid);
                    if s != -1 {
                        st.data_size += s;
                    }
                    if let Some(pcc_cache_gid) = multiuser_get_cache_gid(user_id, pid) {
                        let s = self.quota_gid_space(uuid, pcc_cache_gid);
                        if s != -1 {
                            st.cache_size += s;
                        }
                    }
                }
            }
        }
    }

    fn get_external_sizes_with_quota(
        &self,
        uuid: Option<&str>,
        user_id: u32,
        app_ids: &[i32],
    ) -> ExternalSizes {
        let mut sizes = ExternalSizes::default();
        if supports_sdcardfs() {
            let uid = multiuser_get_uid(user_id, AID_MEDIA_RW);
            let s = self.quota_uid_space(uuid, uid);
            if s != -1 {
                sizes.total_size = s;
            }
            for (aid, dst) in [
                (AID_MEDIA_AUDIO, &mut sizes.audio_size),
                (AID_MEDIA_VIDEO, &mut sizes.video_size),
                (AID_MEDIA_IMAGE, &mut sizes.image_size),
            ] {
                let gid = multiuser_get_uid(user_id, aid);
                let sp = self.quota_gid_space(uuid, gid);
                if sp != -1 {
                    *dst = sp;
                }
            }
            let obb = self.quota_gid_space(uuid, AID_MEDIA_OBB);
            if obb != -1 {
                sizes.obb_size = obb;
            }
        } else {
            let base = (user_id as i64) * (AID_USER_OFFSET as i64);
            let mut total = 0i64;
            let def = self.quota_project_space(uuid, base + PROJECT_ID_EXT_DEFAULT);
            if def != -1 {
                total += def;
            }
            let audio = self.quota_project_space(uuid, base + PROJECT_ID_EXT_MEDIA_AUDIO);
            if audio != -1 {
                sizes.audio_size = audio;
                total += audio;
            }
            let video = self.quota_project_space(uuid, base + PROJECT_ID_EXT_MEDIA_VIDEO);
            if video != -1 {
                sizes.video_size = video;
                total += video;
            }
            let image = self.quota_project_space(uuid, base + PROJECT_ID_EXT_MEDIA_IMAGE);
            if image != -1 {
                sizes.image_size = image;
                total += image;
            }
            let mut app_data = 0i64;
            let mut app_cache = 0i64;
            let mut app_obb = 0i64;
            for &app_id in app_ids {
                if app_id >= AID_APP_START as i32 {
                    let uid = multiuser_get_uid(user_id, app_id as u32);
                    let d = self.quota_project_space(uuid, get_project_id(uid, PROJECT_ID_EXT_DATA_START));
                    if d != -1 {
                        app_data += d;
                    }
                    let c = self.quota_project_space(uuid, get_project_id(uid, PROJECT_ID_EXT_CACHE_START));
                    if c != -1 {
                        app_cache += c;
                    }
                    let o = self.quota_project_space(uuid, get_project_id(uid, PROJECT_ID_EXT_OBB_START));
                    if o != -1 {
                        app_obb += o;
                    }
                }
            }
            sizes.total_size = total + app_data + app_cache;
            sizes.obb_size = app_obb;
        }
        sizes
    }

    fn create_or_delete_pcc_dir_locked(
        &self,
        uuid: Option<&str>,
        user_id: u32,
        package_name: &str,
        pcc_id: i32,
        previous_pcc_id: i32,
        se_info: &str,
        target_mode: u32,
        is_ce: bool,
    ) -> BinderResult<i64> {
        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
        let pcc_path = if is_ce {
            create_data_user_ce_package_path(uuid, user_id, &pcc_pkg)
        } else {
            create_data_user_de_package_path(uuid, user_id, &pcc_pkg)
        };
        if pcc_id > 0 {
            let pcc_uid = multiuser_get_uid(user_id, pcc_id as u32);
            let prev_uid = if previous_pcc_id > 0 {
                Some(multiuser_get_uid(user_id, previous_pcc_id as u32))
            } else {
                None
            };
            let Some(pcc_cache_gid) = multiuser_get_cache_gid(user_id, pcc_id as u32) else {
                return Err(err_state("cacheGid cannot be -1 for pcc data"));
            };
            create_app_data_dirs(
                &pcc_path,
                pcc_uid,
                pcc_uid,
                prev_uid,
                pcc_cache_gid,
                se_info,
                target_mode,
            )?;
            if is_ce {
                write_path_inode(&pcc_path, "cache", K_XATTR_INODE_CACHE)
                    .map_err(|e| err_svc(e, &format!("Failed to write_path_inode for {pcc_path}")))?;
                write_path_inode(&pcc_path, "code_cache", K_XATTR_INODE_CODE_CACHE)
                    .map_err(|e| err_svc(e, &format!("Failed to write_path_inode for {pcc_path}")))?;
            }
            let ino = get_path_inode(&pcc_path)
                .map_err(|e| err_svc(e, &format!("Failed to get_path_inode for {pcc_path}")))?;
            Ok(ino as i64)
        } else {
            rename_delete_dir_contents_and_dir(&pcc_path, true)
                .map_err(|e| err_svc(e, &format!("Failed to delete {pcc_path}")))?;
            Ok(-1)
        }
    }

    fn create_sdk_sandbox_pkg_dir(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        app_id: u32,
        flags: i32,
    ) -> BinderResult<()> {
        if multiuser_get_sdk_sandbox_uid(user_id, app_id).is_none() {
            return Ok(());
        }
        for (flag, is_ce) in [(FLAG_STORAGE_CE, true), (FLAG_STORAGE_DE, false)] {
            if (flags & flag) == 0 {
                continue;
            }
            let pkg_path =
                create_data_misc_sdk_sandbox_package_path(uuid, is_ce, user_id, package_name);
            prepare_app_dir(&pkg_path, 0o751, AID_SYSTEM, AID_SYSTEM)
                .map_err(|e| err_svc(e, &format!("Failed to prepare {pkg_path}")))?;
        }
        Ok(())
    }

    fn clear_sdk_sandbox_pkg_dir(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
    ) -> BinderResult<()> {
        let suffix = if (flags & FLAG_CLEAR_CACHE_ONLY) != 0 {
            "/cache"
        } else if (flags & FLAG_CLEAR_CODE_CACHE_ONLY) != 0 {
            "/code_cache"
        } else {
            ""
        };
        let mut last_err: BinderResult<()> = Ok(());
        for (flag, is_ce) in [(FLAG_STORAGE_CE, true), (FLAG_STORAGE_DE, false)] {
            if (flags & flag) == 0 {
                continue;
            }
            let app_path =
                create_data_misc_sdk_sandbox_package_path(uuid, is_ce, user_id, package_name);
            if !Path::new(&app_path).exists() {
                continue;
            }
            let _ = foreach_subdir(&app_path, |sub| {
                let target = format!("{app_path}/{sub}{suffix}");
                if let Err(e) = delete_dir_contents_compat(&target, false, true) {
                    last_err = Err(err_svc(e, &format!("Failed to clear {target}")));
                }
            });
        }
        last_err
    }

    fn destroy_sdk_sandbox_pkg_dir(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
    ) -> BinderResult<()> {
        let mut last_err: BinderResult<()> = Ok(());
        for (flag, is_ce) in [(FLAG_STORAGE_CE, true), (FLAG_STORAGE_DE, false)] {
            if (flags & flag) == 0 {
                continue;
            }
            let app_path =
                create_data_misc_sdk_sandbox_package_path(uuid, is_ce, user_id, package_name);
            if let Err(e) = rename_delete_dir_contents_and_dir(&app_path, true) {
                last_err = Err(err_svc(e, &format!("Failed to delete {app_path}")));
            }
        }
        last_err
    }

    fn restorecon_app_data_locked(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
        app_id: i32,
        se_info: &str,
    ) -> BinderResult<()> {
        let uid = multiuser_get_uid(user_id, app_id as u32);
        let mut res = Ok(());
        if (flags & FLAG_STORAGE_CE) != 0 {
            let path = create_data_user_ce_package_path(uuid, user_id, package_name);
            if let Err(e) = restorecon_pkgdir(&path, se_info, uid, SELINUX_ANDROID_RESTORECON_RECURSE) {
                res = Err(err_svc(e, &format!("restorecon failed for {path}")));
            }
        }
        if (flags & FLAG_STORAGE_DE) != 0 {
            let path = create_data_user_de_package_path(uuid, user_id, package_name);
            if let Err(e) = restorecon_pkgdir(&path, se_info, uid, SELINUX_ANDROID_RESTORECON_RECURSE) {
                res = Err(err_svc(e, &format!("restorecon failed for {path}")));
            }
        }
        res
    }

    fn restorecon_sdk_data_locked(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
        app_id: i32,
        se_info: &str,
    ) -> BinderResult<()> {
        let Some(uid) = multiuser_get_sdk_sandbox_uid(user_id, app_id as u32) else {
            return Ok(());
        };
        let mut res = Ok(());
        for (flag, is_ce) in [(FLAG_STORAGE_CE, true), (FLAG_STORAGE_DE, false)] {
            if (flags & flag) == 0 {
                continue;
            }
            let pkg_path =
                create_data_misc_sdk_sandbox_package_path(uuid, is_ce, user_id, package_name);
            if !Path::new(&pkg_path).exists() {
                continue;
            }
            let _ = foreach_subdir(&pkg_path, |sub| {
                let full = format!("{pkg_path}/{sub}");
                if let Err(e) =
                    restorecon_pkgdir(&full, se_info, uid, SELINUX_ANDROID_RESTORECON_RECURSE)
                {
                    res = Err(err_svc(e, &format!("restorecon failed for {full}")));
                }
            });
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn create_app_data_locked(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
        app_id: i32,
        previous_app_id: i32,
        se_info: &str,
        target_sdk_version: i32,
        pcc_id: i32,
        previous_pcc_id: i32,
    ) -> BinderResult<(i64, i64, i64, i64)> {
        let mut ce_inode = -1i64;
        let mut de_inode = -1i64;
        let mut pcc_ce_inode = -1i64;
        let mut pcc_de_inode = -1i64;

        let uid = multiuser_get_uid(user_id, app_id as u32);
        let prev_uid = if previous_app_id > 0 {
            Some(multiuser_get_uid(user_id, previous_app_id as u32))
        } else {
            None
        };
        let cache_gid = multiuser_get_cache_gid(user_id, app_id as u32).unwrap_or(uid);
        let target_mode = if target_sdk_version >= MIN_RESTRICTED_HOME_SDK_VERSION {
            0o700
        } else {
            0o751
        };

        if (flags & FLAG_STORAGE_CE) != 0 {
            let path = create_data_user_ce_package_path(uuid, user_id, package_name);
            create_app_data_dirs(&path, uid, uid, prev_uid, cache_gid, se_info, target_mode)?;
            write_path_inode(&path, "cache", K_XATTR_INODE_CACHE)
                .map_err(|e| err_svc(e, &format!("Failed to write_path_inode for {path}")))?;
            write_path_inode(&path, "code_cache", K_XATTR_INODE_CODE_CACHE)
                .map_err(|e| err_svc(e, &format!("Failed to write_path_inode for {path}")))?;
            ce_inode = get_path_inode(&path)
                .map_err(|e| err_svc(e, &format!("Failed to get_path_inode for {path}")))?
                as i64;
            pcc_ce_inode = self.create_or_delete_pcc_dir_locked(
                uuid,
                user_id,
                package_name,
                pcc_id,
                previous_pcc_id,
                se_info,
                target_mode,
                true,
            )?;
        }

        if (flags & FLAG_STORAGE_DE) != 0 {
            let path = create_data_user_de_package_path(uuid, user_id, package_name);
            create_app_data_dirs(&path, uid, uid, prev_uid, cache_gid, se_info, target_mode)?;
            if let Some(prev) = prev_uid {
                if prev > 0 && prev != uid {
                    chown_app_profile_dir(package_name, app_id as u32, user_id);
                }
            }
            prepare_app_profile_dir(package_name, app_id as u32, user_id)
                .map_err(|e| err_svc(e, &format!("Failed to prepare profiles for {package_name}")))?;
            pcc_de_inode = self.create_or_delete_pcc_dir_locked(
                uuid,
                user_id,
                package_name,
                pcc_id,
                previous_pcc_id,
                se_info,
                target_mode,
                false,
            )?;
            de_inode = get_path_inode(&path)
                .map_err(|e| err_svc(e, &format!("Failed to get_path_inode for {path}")))?
                as i64;
        }

        if (flags & FLAG_STORAGE_SDK) != 0 {
            let _ = self.create_sdk_sandbox_pkg_dir(uuid, package_name, user_id, app_id as u32, flags);
        } else {
            let _ = self.destroy_sdk_sandbox_pkg_dir(uuid, package_name, user_id, flags);
        }

        Ok((ce_inode, de_inode, pcc_ce_inode, pcc_de_inode))
    }

    fn clear_app_data_locked(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: u32,
        flags: i32,
        ce_data_inode: i64,
        pcc_ce_data_inode: i64,
    ) -> BinderResult<()> {
        let mut res = Ok(());
        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");

        if (flags & FLAG_STORAGE_CE) != 0 {
            let path = create_data_user_ce_package_path_inode(uuid, user_id, package_name, ce_data_inode);
            res = clear_ce_directory(&path, flags);
            if res.is_ok() {
                let pcc_path =
                    create_data_user_ce_package_path_inode(uuid, user_id, &pcc_pkg, pcc_ce_data_inode);
                res = clear_ce_directory(&pcc_path, flags);
            }
        }

        if (flags & FLAG_STORAGE_DE) != 0 {
            let suffix = if (flags & FLAG_CLEAR_CACHE_ONLY) != 0 {
                "/cache"
            } else if (flags & FLAG_CLEAR_CODE_CACHE_ONLY) != 0 {
                "/code_cache"
            } else {
                ""
            };
            let path = create_data_user_de_package_path(uuid, user_id, package_name);
            res = clear_directory_secure(&format!("{path}{suffix}"));
            if res.is_ok() {
                let pcc_path = create_data_user_de_package_path(uuid, user_id, &pcc_pkg);
                res = clear_directory_secure(&format!("{pcc_path}{suffix}"));
            }
        }

        if (flags & FLAG_STORAGE_EXTERNAL) != 0 {
            let fuse = get_bool_prop(K_FUSE_PROP, false);
            let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mounts = self.storage_mounts.lock().unwrap_or_else(|e| e.into_inner());
            for (src, dst) in mounts.iter() {
                let mut ext_path = dst.clone();
                if fuse {
                    if is_fuse_emulated_mount(&ext_path) {
                        ext_path = format!("{ext_path}/{user_id}");
                    }
                } else if !src.starts_with("/mnt/media_rw/") {
                    ext_path = format!("{ext_path}/{user_id}");
                } else if user_id != 0 {
                    continue;
                }

                if (flags & FLAG_CLEAR_CACHE_ONLY) != 0 {
                    let p = format!("{ext_path}/Android/data/{package_name}/cache");
                    if let Err(e) = delete_dir_contents_compat(&p, false, true) {
                        res = Err(err_svc(e, &format!("Failed to delete contents of {p}")));
                    }
                } else if (flags & FLAG_CLEAR_CODE_CACHE_ONLY) == 0 {
                    for sub in ["data", "media"] {
                        let p = format!("{ext_path}/Android/{sub}/{package_name}");
                        if let Err(e) = delete_dir_contents_compat(&p, false, true) {
                            res = Err(err_svc(e, &format!("Failed to delete contents of {p}")));
                        }
                    }
                }
            }
        }

        if let Err(e) = self.clear_sdk_sandbox_pkg_dir(uuid, package_name, user_id, flags) {
            res = Err(e);
        }
        res
    }

    fn create_app_data_inner(&self, args: &CreateAppDataArgs) -> BinderResult<CreateAppDataResult> {
        let u = enforce_valid_user(args.userId)?;
        let uuid = args.uuid.as_deref();
        if let Err(st) = check_uuid(uuid).and_then(|_| check_pkg(&args.packageName)) {
            return Ok(CreateAppDataResult {
                ceDataInode: -1,
                deDataInode: -1,
                pccCeDataInode: -1,
                pccDeDataInode: -1,
                exceptionCode: st.exception_code() as i32,
                exceptionMessage: st.get_description(),
            });
        }
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(&args.packageName);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        match self.create_app_data_locked(
            uuid,
            &args.packageName,
            u,
            args.flags,
            args.appId,
            args.previousAppId,
            &args.seInfo,
            args.targetSdkVersion,
            args.pccId,
            args.previousPccId,
        ) {
            Ok((ce, de, pcc_ce, pcc_de)) => Ok(CreateAppDataResult {
                ceDataInode: ce,
                deDataInode: de,
                pccCeDataInode: pcc_ce,
                pccDeDataInode: pcc_de,
                exceptionCode: 0,
                exceptionMessage: String::new(),
            }),
            Err(st) => Ok(CreateAppDataResult {
                ceDataInode: -1,
                deDataInode: -1,
                pccCeDataInode: -1,
                pccDeDataInode: -1,
                exceptionCode: st.exception_code() as i32,
                exceptionMessage: st.get_description(),
            }),
        }
    }
}

fn fixup_single_pkg_dir(pkg_path: &Path, force: bool) {
    let Ok(pkg_meta) = fs::symlink_metadata(pkg_path) else {
        return;
    };
    if !pkg_meta.is_dir() {
        return;
    }
    let pkg_uid = pkg_meta.uid();
    let cache_gid = multiuser_get_cache_gid(
        multiuser_get_user_id(pkg_uid),
        multiuser_get_app_id(pkg_uid),
    )
    .unwrap_or(pkg_uid);

    let mut inode_cache = 0u64;
    let mut inode_code_cache = 0u64;
    if let Ok(cpath) = CString::new(pkg_path.to_string_lossy().as_bytes()) {
        let mut raw = 0u64;
        if unsafe {
            libc::getxattr(
                cpath.as_ptr(),
                K_XATTR_INODE_CACHE.as_ptr().cast::<c_char>(),
                (&mut raw as *mut u64).cast::<c_void>(),
                8,
            )
        } == 8
        {
            inode_cache = raw;
        }
        if unsafe {
            libc::getxattr(
                cpath.as_ptr(),
                K_XATTR_INODE_CODE_CACHE.as_ptr().cast::<c_char>(),
                (&mut raw as *mut u64).cast::<c_void>(),
                8,
            )
        } == 8
        {
            inode_code_cache = raw;
        }
    }

    let Ok(children) = fs::read_dir(pkg_path) else {
        return;
    };
    let mut stack: Vec<(PathBuf, u32)> = Vec::new();
    for ch in children.flatten() {
        let cp = ch.path();
        let Ok(cm) = fs::symlink_metadata(&cp) else {
            continue;
        };
        let name = ch.file_name();
        let n = name.to_string_lossy();
        let expected_gid = if cm.ino() == inode_cache
            || cm.ino() == inode_code_cache
            || n == "cache"
            || n == "code_cache"
        {
            cache_gid
        } else {
            pkg_uid
        };
        stack.push((cp, expected_gid));
    }

    while let Some((cur, expected_gid)) = stack.pop() {
        let Ok(m) = fs::symlink_metadata(&cur) else {
            continue;
        };
        let actual_gid = m.gid();
        if actual_gid == expected_gid {
            if !force {
                continue;
            }
        } else if actual_gid == pkg_uid || actual_gid == cache_gid {
            if let Ok(cpath) = CString::new(cur.to_string_lossy().as_bytes()) {
                if m.is_dir() && expected_gid == cache_gid {
                    let _ = unsafe { libc::chmod(cpath.as_ptr(), 0o2771) };
                }
                let _ = unsafe { libc::lchown(cpath.as_ptr(), u32::MAX, expected_gid) };
            }
        } else if !force {
            continue;
        }
        if m.is_dir() {
            if let Ok(rd) = fs::read_dir(&cur) {
                for e in rd.flatten() {
                    stack.push((e.path(), expected_gid));
                }
            }
        }
    }
}

// ============================================================================
// Binder Interface::dump
// ============================================================================

impl Interface for InstalldNativeService {
    fn dump(&self, writer: &mut dyn Write, _args: &[&CStr]) -> Result<(), StatusCode> {
        {
            let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mounts = self.storage_mounts.lock().unwrap_or_else(|e| e.into_inner());
            let _ = writeln!(writer, "Storage mounts:");
            for (k, v) in mounts.iter() {
                let _ = writeln!(writer, "    {k} = {v}");
            }
        }
        {
            let _g = self.quotas_lock.lock().unwrap_or_else(|e| e.into_inner());
            let quotas = self.cache_quotas.lock().unwrap_or_else(|e| e.into_inner());
            let _ = writeln!(writer, "Per-UID cache quotas:");
            for (uid, q) in quotas.iter() {
                let _ = writeln!(writer, "    {uid} = {q}");
            }
        }
        Ok(())
    }
}

// ============================================================================
// Async copyAppDataPath / moveAppDataPath Helpers (TOCTOU-safe FD pinning)
// ============================================================================

struct PinnedPath {
    parent_fd: OwnedFd,
    name: String,
    app_data_path: String,
}

fn notify_cb(
    cb: &Strong<dyn IAppDataOperationCallback>,
    status: i32,
    msg: &str,
    failed: &[String],
) {
    let list: Vec<Option<String>> = failed.iter().cloned().map(Some).collect();
    let _ = cb.onStatusChanged(status, Some(msg), Some(&list));
}

fn verify_app_data_recursive(
    dfd: RawFd,
    name: &str,
    caller_uid: u32,
    abs_path: &str,
    cb: &Strong<dyn IAppDataOperationCallback>,
    from_root: &str,
) -> bool {
    let Ok(cname) = CString::new(name) else {
        notify_cb(cb, STATUS_FAILURE, "Invalid filename", &[from_root.to_string()]);
        return false;
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatat(dfd, cname.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) } != 0 {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("Failed to stat {abs_path}"),
            &[from_root.to_string()],
        );
        return false;
    }
    if st.st_uid != caller_uid {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("PERMISSION_DENIED: Source {abs_path} does not belong to caller"),
            &[from_root.to_string()],
        );
        return false;
    }
    let ftype = st.st_mode & libc::S_IFMT;
    if ftype == libc::S_IFLNK {
        return true;
    }
    if ftype == libc::S_IFDIR {
        let sub_raw = unsafe {
            libc::openat(
                dfd,
                cname.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if sub_raw < 0 {
            notify_cb(
                cb,
                STATUS_FAILURE,
                &format!("Failed to open {abs_path}"),
                &[from_root.to_string()],
            );
            return false;
        }
        let sub_fd = unsafe { OwnedFd::from_raw_fd(sub_raw) };
        let Ok(dir) = OwnedDir::from_fd(sub_fd) else {
            notify_cb(
                cb,
                STATUS_FAILURE,
                &format!("Failed to open {abs_path}"),
                &[from_root.to_string()],
            );
            return false;
        };
        let sub_dfd = dir.dirfd();
        loop {
            let ent = unsafe { libc::readdir(dir.as_ptr()) };
            if ent.is_null() {
                break;
            }
            let child_c = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
            let child_bytes = child_c.to_bytes();
            if child_bytes == b"." || child_bytes == b".." {
                continue;
            }
            let child_name = String::from_utf8_lossy(child_bytes);
            let child_abs = format!("{abs_path}/{child_name}");
            if !verify_app_data_recursive(sub_dfd, &child_name, caller_uid, &child_abs, cb, from_root)
            {
                return false;
            }
        }
        return true;
    }
    true
}

fn verify_app_data_source(
    uuid: Option<&str>,
    from: &str,
    user_id: u32,
    caller_uid: u32,
    cb: &Strong<dyn IAppDataOperationCallback>,
) -> Option<PinnedPath> {
    let Some((root, suffix)) = split_app_data_path(uuid, user_id, from) else {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("Failed to split app data path: {from}"),
            &[from.to_string()],
        );
        return None;
    };
    let app_data_path = match suffix[1..].find('/') {
        Some(pos) => format!("{root}{}", &suffix[..pos + 1]),
        None => format!("{root}{suffix}"),
    };
    if !Path::new(&app_data_path).exists() {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("App data root does not exist: {app_data_path}"),
            &[from.to_string()],
        );
        return None;
    }
    let Ok((parent_fd, Some(base_name))) =
        traverse_path_recursive(from, &root, false, 0, 0, 0, true)
    else {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("Failed to open source parent dir: {from}"),
            &[from.to_string()],
        );
        return None;
    };
    if !verify_app_data_recursive(parent_fd.as_raw_fd(), &base_name, caller_uid, from, cb, from) {
        return None;
    }
    Some(PinnedPath {
        parent_fd,
        name: base_name,
        app_data_path,
    })
}

fn setup_app_data_target(
    uuid: Option<&str>,
    from: &str,
    to: &str,
    user_id: u32,
    uid: u32,
    cb: &Strong<dyn IAppDataOperationCallback>,
) -> Option<PinnedPath> {
    let Some((root, suffix)) = split_app_data_path(uuid, user_id, to) else {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("Failed to split app data path: {to}"),
            &[from.to_string()],
        );
        return None;
    };
    let app_data_path = match suffix[1..].find('/') {
        Some(pos) => format!("{root}{}", &suffix[..pos + 1]),
        None => format!("{root}{suffix}"),
    };
    if !Path::new(&app_data_path).exists() {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("App data root does not exist: {app_data_path}"),
            &[from.to_string()],
        );
        return None;
    }
    let Ok((parent_fd, _)) = traverse_path_recursive(to, &root, true, 0o771, uid, uid, false) else {
        notify_cb(
            cb,
            STATUS_FAILURE,
            &format!("Failed to create dest dir: {to}"),
            &[from.to_string()],
        );
        return None;
    };
    let base_name = Path::new(from)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    Some(PinnedPath {
        parent_fd,
        name: base_name,
        app_data_path,
    })
}

fn copy_app_data_recursive_fd(
    src_dfd: RawFd,
    dst_dfd: RawFd,
    name: &str,
    abs_path: &str,
    uid: u32,
    failed: &mut Vec<String>,
) {
    let Ok(cname) = CString::new(name) else {
        failed.push(abs_path.to_string());
        return;
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatat(src_dfd, cname.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) } != 0 {
        failed.push(abs_path.to_string());
        return;
    }
    let ftype = st.st_mode & libc::S_IFMT;
    if ftype == libc::S_IFLNK {
        return;
    }
    if ftype == libc::S_IFDIR {
        let mode = (st.st_mode & 0o7777) as libc::mode_t;
        if unsafe { libc::mkdirat(dst_dfd, cname.as_ptr(), mode) } != 0 && last_errno() != libc::EEXIST {
            failed.push(abs_path.to_string());
            return;
        }
        let sub_src_raw = unsafe {
            libc::openat(
                src_dfd,
                cname.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if sub_src_raw < 0 {
            failed.push(abs_path.to_string());
            return;
        }
        let sub_src_fd = unsafe { OwnedFd::from_raw_fd(sub_src_raw) };
        let sub_dst_raw = unsafe {
            libc::openat(
                dst_dfd,
                cname.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if sub_dst_raw < 0 {
            failed.push(abs_path.to_string());
            return;
        }
        let sub_dst = unsafe { OwnedFd::from_raw_fd(sub_dst_raw) };
        if unsafe { libc::fchown(sub_dst.as_raw_fd(), uid, uid) } != 0
            || unsafe { libc::fchmod(sub_dst.as_raw_fd(), mode) } != 0
        {
            failed.push(abs_path.to_string());
        }
        let Ok(dir) = OwnedDir::from_fd(sub_src_fd) else {
            failed.push(abs_path.to_string());
            return;
        };
        let cur_src_dfd = dir.dirfd();
        loop {
            let ent = unsafe { libc::readdir(dir.as_ptr()) };
            if ent.is_null() {
                break;
            }
            let child_c = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
            let child_bytes = child_c.to_bytes();
            if child_bytes == b"." || child_bytes == b".." {
                continue;
            }
            let child_name = String::from_utf8_lossy(child_bytes);
            let child_abs = format!("{abs_path}/{child_name}");
            copy_app_data_recursive_fd(
                cur_src_dfd,
                sub_dst.as_raw_fd(),
                &child_name,
                &child_abs,
                uid,
                failed,
            );
        }
    } else if ftype == libc::S_IFREG {
        let src_raw = unsafe {
            libc::openat(
                src_dfd,
                cname.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if src_raw < 0 {
            failed.push(abs_path.to_string());
            return;
        }
        let src_fd = unsafe { OwnedFd::from_raw_fd(src_raw) };
        let dst_raw = unsafe {
            libc::openat(
                dst_dfd,
                cname.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::mode_t,
            )
        };
        if dst_raw < 0 {
            failed.push(abs_path.to_string());
            return;
        }
        let dst_fd = unsafe { OwnedFd::from_raw_fd(dst_raw) };
        if copy_file_fast(src_fd.as_raw_fd(), dst_fd.as_raw_fd()).is_err()
            || unsafe { libc::fchown(dst_fd.as_raw_fd(), uid, uid) } != 0
            || unsafe { libc::fchmod(dst_fd.as_raw_fd(), (st.st_mode & 0o7777) as libc::mode_t) }
                != 0
        {
            failed.push(abs_path.to_string());
        }
    }
}

// ============================================================================
// IInstalld AIDL Implementation (All 37 Methods)
// ============================================================================

impl IInstalld for InstalldNativeService {
    fn createUserData(
        &self,
        uuid: Option<&str>,
        user_id: i32,
        _user_serial: i32,
        flags: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let uid_user = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        let ul = self.locks.user_lock(uid_user);
        let _w = ul.write().unwrap_or_else(|e| e.into_inner());

        if (flags & FLAG_STORAGE_DE) != 0 && uuid.is_none() {
            ensure_config_user_dirs(uid_user)
                .map_err(|e| err_svc(e, &format!("Failed to ensure dirs for {user_id}")))?;
        }
        Ok(())
    }

    fn destroyUserData(&self, uuid: Option<&str>, user_id: i32, flags: i32) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        let ul = self.locks.user_lock(u);
        let _w = ul.write().unwrap_or_else(|e| e.into_inner());

        let mut res = Ok(());
        if (flags & FLAG_STORAGE_DE) != 0 {
            let de = create_data_user_de_path(uuid, u);
            if let Err(e) = delete_dir_contents_compat(&de, false, true) {
                res = Err(err_svc(e, &format!("Failed to delete contents of {de}")));
            }
            let sdk = create_data_misc_sdk_sandbox_path(uuid, false, u);
            if let Err(e) = delete_dir_contents_compat(&sdk, true, true) {
                res = Err(err_svc(e, &format!("Failed to delete {sdk}")));
            }
            if uuid.is_none() {
                let legacy = create_data_misc_legacy_path(u);
                if let Err(e) = delete_dir_contents_compat(&legacy, true, true) {
                    res = Err(err_svc(e, &format!("Failed to delete {legacy}")));
                }
                let prof = create_primary_cur_profile_dir_path(u);
                if let Err(e) = delete_dir_contents_compat(&prof, true, true) {
                    res = Err(err_svc(e, &format!("Failed to delete {prof}")));
                }
            }
        }
        if (flags & FLAG_STORAGE_CE) != 0 {
            let ce = create_data_user_ce_path(uuid, u);
            if let Err(e) = delete_dir_contents_compat(&ce, false, true) {
                res = Err(err_svc(e, &format!("Failed to delete contents of {ce}")));
            }
            let sdk = create_data_misc_sdk_sandbox_path(uuid, true, u);
            if let Err(e) = delete_dir_contents_compat(&sdk, true, true) {
                res = Err(err_svc(e, &format!("Failed to delete {sdk}")));
            }
            let media = self.find_data_media_path(uuid, u);
            if let Err(e) = delete_dir_contents_compat(&media, false, true) {
                res = Err(err_svc(e, &format!("Failed to delete contents of {media}")));
            }
        }
        res
    }

    fn setFirstBoot(&self) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.quota_project_space(None, 0) != -1 {
            let tmp = format!("{}misc/installd/ioctl_check", globals().android_data_dir);
            let mut supported = false;
            if let Ok(f) = File::create(&tmp) {
                supported = set_project_id(f.as_raw_fd(), 0, false) == 0;
                drop(f);
                let _ = fs::remove_file(&tmp);
            }
            if supported {
                let marker = format!("{}misc/installd/using_project_ids", globals().android_data_dir);
                if !Path::new(&marker).exists() {
                    let _ = File::create(&marker);
                }
            }
        }
        Ok(())
    }

    fn createAppData(&self, args: &CreateAppDataArgs) -> BinderResult<CreateAppDataResult> {
        enforce_uid(AID_SYSTEM)?;
        self.create_app_data_inner(args)
    }

    fn createAppDataBatched(
        &self,
        args: &[CreateAppDataArgs],
    ) -> BinderResult<Vec<CreateAppDataResult>> {
        enforce_uid(AID_SYSTEM)?;
        for a in args {
            enforce_valid_user(a.userId)?;
        }
        if args.len() < 8 {
            let mut results = Vec::with_capacity(args.len());
            for a in args {
                results.push(self.create_app_data_inner(a)?);
            }
            return Ok(results);
        }

        const MAX_WORKERS: usize = 6;
        let num_workers = args.len().min(MAX_WORKERS);
        let chunk_size = (args.len() + num_workers - 1) / num_workers;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_workers);
            for chunk in args.chunks(chunk_size) {
                handles.push(s.spawn(move || -> BinderResult<Vec<CreateAppDataResult>> {
                    let mut out = Vec::with_capacity(chunk.len());
                    for a in chunk {
                        out.push(self.create_app_data_inner(a)?);
                    }
                    Ok(out)
                }));
            }
            let mut results = Vec::with_capacity(args.len());
            for h in handles {
                let chunk_res = h
                    .join()
                    .map_err(|_| err_state("createAppDataBatched worker panicked"))??;
                results.extend(chunk_res);
            }
            Ok(results)
        })
    }

    fn reconcileSdkData(&self, args: &ReconcileSdkDataArgs) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(args.userId)?;
        let uuid = args.uuid.as_deref();
        check_uuid(uuid)?;
        check_pkg(&args.packageName)?;
        for sub in &args.subDirNames {
            check_filename(sub)?;
        }
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(&args.packageName);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        self.create_sdk_sandbox_pkg_dir(uuid, &args.packageName, u, args.appId as u32, args.flags)?;

        let expected: HashSet<&str> = args.subDirNames.iter().map(|s| s.as_str()).collect();
        let mut res = Ok(());

        for (flag, is_ce) in [(FLAG_STORAGE_CE, true), (FLAG_STORAGE_DE, false)] {
            if (args.flags & flag) == 0 {
                continue;
            }
            let pkg_path =
                create_data_misc_sdk_sandbox_package_path(uuid, is_ce, u, &args.packageName);
            let _ = foreach_subdir(&pkg_path, |sub| {
                if !expected.contains(sub) {
                    let p = format!("{pkg_path}/{sub}");
                    if let Err(e) = delete_dir_contents_compat(&p, true, true) {
                        res = Err(err_svc(e, &format!("Failed to delete {p}")));
                    }
                }
            });

            let Some(cache_gid) = multiuser_get_cache_gid(u, args.appId as u32) else {
                return Err(err_state("cacheGid cannot be -1 for sdk data"));
            };
            let Some(sandbox_uid) = multiuser_get_sdk_sandbox_uid(u, args.appId as u32) else {
                continue;
            };
            let prev_sandbox_uid = if args.previousAppId > 0 {
                multiuser_get_sdk_sandbox_uid(u, args.previousAppId as u32)
            } else {
                None
            };

            for sub in &args.subDirNames {
                let p =
                    create_data_misc_sdk_sandbox_sdk_path(uuid, is_ce, u, &args.packageName, sub);
                if let Err(e) = create_app_data_dirs(
                    &p,
                    sandbox_uid,
                    AID_NOBODY,
                    prev_sandbox_uid,
                    cache_gid,
                    &args.seInfo,
                    0o2700,
                ) {
                    res = Err(e);
                }
            }
        }
        res
    }

    fn migrateAppData(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        flags: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let ce_path = create_data_user_ce_package_path(uuid, u, package_name);
        let de_path = create_data_user_de_package_path(uuid, u, package_name);

        let has_default = |p: &str| -> bool {
            CString::new(p)
                .map(|c| unsafe {
                    libc::getxattr(
                        c.as_ptr(),
                        K_XATTR_DEFAULT.as_ptr().cast::<c_char>(),
                        ptr::null_mut(),
                        0,
                    ) >= 0
                })
                .unwrap_or(false)
        };

        if !has_default(&ce_path) && !has_default(&de_path) {
            if let Ok(c) = CString::new(ce_path.as_str()) {
                let rc = unsafe {
                    libc::setxattr(
                        c.as_ptr(),
                        K_XATTR_DEFAULT.as_ptr().cast::<c_char>(),
                        ptr::null(),
                        0,
                        0,
                    )
                };
                if rc != 0 {
                    return Err(err_errno(&format!(
                        "Failed to mark default storage {ce_path}"
                    )));
                }
            }
        }

        let (target, source) = if (flags & FLAG_STORAGE_DE) != 0 {
            (&de_path, &ce_path)
        } else {
            (&ce_path, &de_path)
        };
        if !has_default(target) {
            delete_dir_contents_compat(target, true, true)
                .map_err(|e| err_svc(e, &format!("Failed to delete {target}")))?;
            fs::rename(source, target)
                .map_err(|e| err_svc(e.raw_os_error().unwrap_or(libc::EIO), &format!("Failed to rename {source} to {target}")))?;
        }
        Ok(())
    }

    fn clearAppData(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        flags: i32,
        ce_data_inode: i64,
        pcc_ce_data_inode: i64,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        self.clear_app_data_locked(uuid, package_name, u, flags, ce_data_inode, pcc_ce_data_inode)
    }

    fn destroyAppData(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        flags: i32,
        ce_data_inode: i64,
        pcc_ce_data_inode: i64,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let mut res = Ok(());
        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");

        if (flags & FLAG_STORAGE_CE) != 0 {
            let path =
                create_data_user_ce_package_path_inode(uuid, u, package_name, ce_data_inode);
            if let Err(e) = rename_delete_dir_contents_and_dir(&path, true) {
                res = Err(err_svc(e, &format!("Failed to delete {path}")));
            }
            if res.is_ok() {
                let pcc_path =
                    create_data_user_ce_package_path_inode(uuid, u, &pcc_pkg, pcc_ce_data_inode);
                if let Err(e) = rename_delete_dir_contents_and_dir(&pcc_path, true) {
                    res = Err(err_svc(e, &format!("Failed to delete {pcc_path}")));
                }
            }
        }

        if (flags & FLAG_STORAGE_DE) != 0 {
            let path = create_data_user_de_package_path(uuid, u, package_name);
            if let Err(e) = rename_delete_dir_contents_and_dir(&path, true) {
                res = Err(err_svc(e, &format!("Failed to delete {path}")));
            }
            if res.is_ok() {
                let pcc_path = create_data_user_de_package_path(uuid, u, &pcc_pkg);
                if let Err(e) = rename_delete_dir_contents_and_dir(&pcc_path, true) {
                    res = Err(err_svc(e, &format!("Failed to delete {pcc_path}")));
                }
            }
            if (flags & FLAG_CLEAR_APP_DATA_KEEP_ART_PROFILES) == 0 {
                let cur_prof = create_primary_current_profile_package_dir_path(u, package_name);
                let _ = delete_dir_contents_compat(&cur_prof, true, true);
                let ref_prof = create_primary_reference_profile_package_dir_path(package_name);
                let _ = delete_dir_contents_compat(&ref_prof, true, true);
            }
        }

        if (flags & FLAG_STORAGE_EXTERNAL) != 0 {
            let fuse = get_bool_prop(K_FUSE_PROP, false);
            let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mounts = self.storage_mounts.lock().unwrap_or_else(|e| e.into_inner());
            for (src, dst) in mounts.iter() {
                let mut ext_path = dst.clone();
                if fuse {
                    if is_fuse_emulated_mount(&ext_path) {
                        ext_path = format!("{ext_path}/{u}");
                    }
                } else if !src.starts_with("/mnt/media_rw/") {
                    ext_path = format!("{ext_path}/{u}");
                } else if u != 0 {
                    continue;
                }
                for sub in ["data", "media", "obb"] {
                    let p = format!("{ext_path}/Android/{sub}/{package_name}");
                    if let Err(e) = delete_dir_contents_compat(&p, true, true) {
                        res = Err(err_svc(e, &format!("Failed to delete {p}")));
                    }
                }
            }
        }

        if let Err(e) = self.destroy_sdk_sandbox_pkg_dir(uuid, package_name, u, flags) {
            res = Err(e);
        }
        res
    }

    fn destroyPccData(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        flags: i32,
        ce_data_inode: i64,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
        let mut res = Ok(());
        if (flags & FLAG_STORAGE_CE) != 0 {
            let p = create_data_user_ce_package_path_inode(uuid, u, &pcc_pkg, ce_data_inode);
            if let Err(e) = rename_delete_dir_contents_and_dir(&p, true) {
                res = Err(err_svc(e, &format!("Failed to delete PCC CE dir {p}")));
            }
        }
        if (flags & FLAG_STORAGE_DE) != 0 {
            let p = create_data_user_de_package_path(uuid, u, &pcc_pkg);
            if let Err(e) = rename_delete_dir_contents_and_dir(&p, true) {
                res = Err(err_svc(e, &format!("Failed to delete PCC DE dir {p}")));
            }
        }
        res
    }

    fn fixupAppData(&self, uuid: Option<&str>, flags: i32) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(uuid)?;
        let force = (flags & FLAG_FORCE) != 0;

        for user_id in get_known_users(uuid) {
            let ul = self.locks.user_lock(user_id);
            let _uw = ul.write().unwrap_or_else(|e| e.into_inner());
            let mut pkg_paths: Vec<PathBuf> = Vec::new();
            for root_str in [
                create_data_user_ce_path(uuid, user_id),
                create_data_user_de_path(uuid, user_id),
            ] {
                let Ok(pkg_rd) = fs::read_dir(&root_str) else {
                    continue;
                };
                for pkg_ent in pkg_rd.flatten() {
                    pkg_paths.push(pkg_ent.path());
                }
            }

            if pkg_paths.len() < 8 {
                for pkg_path in &pkg_paths {
                    fixup_single_pkg_dir(pkg_path, force);
                }
            } else {
                const MAX_WORKERS: usize = 6;
                let num_workers = pkg_paths.len().min(MAX_WORKERS);
                let chunk_size = (pkg_paths.len() + num_workers - 1) / num_workers;
                std::thread::scope(|s| {
                    for chunk in pkg_paths.chunks(chunk_size) {
                        s.spawn(move || {
                            for pkg_path in chunk {
                                fixup_single_pkg_dir(pkg_path, force);
                            }
                        });
                    }
                });
            }
        }
        Ok(())
    }

    fn getAppSize(
        &self,
        uuid: Option<&str>,
        package_names: &[String],
        user_id: i32,
        mut flags: i32,
        app_id: i32,
        pcc_id: i32,
        ce_data_inodes: &[i64],
        code_paths: &[String],
    ) -> BinderResult<Vec<i64>> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        if package_names.len() != ce_data_inodes.len() {
            return Err(err_arg("packageNames/ceDataInodes size mismatch."));
        }
        for pkg in package_names {
            check_pkg(pkg)?;
        }
        for cp in code_paths {
            check_path(cp)?;
        }

        let mut stats = SizeStats::default();
        let mut ext_stats = SizeStats::default();

        if !self.is_quota_supported_uuid(uuid) {
            flags &= !FLAG_USE_QUOTA;
        }

        for pkg in package_names {
            let obb = create_data_media_package_path(uuid, u, "obb", pkg);
            ext_stats.code_size += calculate_tree_size_filtered(&obb, -1, -1, false);
        }

        let use_quota = (flags & FLAG_USE_QUOTA) != 0
            && (app_id <= 0 || app_id >= AID_APP_START as i32)
            && (app_id <= 0 || !owns_external_storage(app_id as u32));

        if use_quota {
            if app_id > 0 {
                let excl = multiuser_get_shared_gid(0, app_id as u32)
                    .map(|g| g as i32)
                    .unwrap_or(-1);
                for cp in code_paths {
                    stats.code_size += calculate_tree_size_filtered(cp, -1, excl, false);
                }
            }
            self.collect_quota_stats(
                uuid,
                u,
                app_id,
                pcc_id,
                Some(&mut stats),
                Some(&mut ext_stats),
            );
        } else {
            if app_id > 0 {
                for cp in code_paths {
                    stats.code_size += calculate_tree_size_filtered(cp, -1, -1, false);
                }
            }
            for (i, pkg) in package_names.iter().enumerate() {
                if app_id > 0 {
                    let ce = create_data_user_ce_package_path_inode(uuid, u, pkg, ce_data_inodes[i]);
                    collect_manual_stats(&ce, &mut stats);
                    let de = create_data_user_de_package_path(uuid, u, pkg);
                    collect_manual_stats(&de, &mut stats);
                }
                if pcc_id > 0 {
                    let pcc_pkg = format!("{pkg}{K_PCC_DATA_SUFFIX}");
                    collect_manual_stats(
                        &create_data_user_ce_package_path(uuid, u, &pcc_pkg),
                        &mut stats,
                    );
                    collect_manual_stats(
                        &create_data_user_de_package_path(uuid, u, &pcc_pkg),
                        &mut stats,
                    );
                }
                if app_id >= AID_APP_START as i32 && app_id <= AID_APP_END as i32 {
                    collect_manual_stats_subdirs(
                        &create_data_misc_sdk_sandbox_package_path(uuid, true, u, pkg),
                        &mut stats,
                    );
                    collect_manual_stats_subdirs(
                        &create_data_misc_sdk_sandbox_package_path(uuid, false, u, pkg),
                        &mut stats,
                    );
                }
                if app_id > 0 && uuid.is_none() {
                    stats.data_size += calculate_tree_size_filtered(
                        &create_primary_current_profile_package_dir_path(u, pkg),
                        -1,
                        -1,
                        false,
                    );
                    stats.code_size += calculate_tree_size_filtered(
                        &create_primary_reference_profile_package_dir_path(pkg),
                        -1,
                        -1,
                        false,
                    );
                }
                if app_id > 0 {
                    collect_manual_stats(
                        &create_data_media_package_path(uuid, u, "data", pkg),
                        &mut ext_stats,
                    );
                    ext_stats.data_size += calculate_tree_size_filtered(
                        &create_data_media_package_path(uuid, u, "media", pkg),
                        -1,
                        -1,
                        false,
                    );
                }
            }
            if app_id > 0 && uuid.is_none() {
                if let Some(sgid) = multiuser_get_shared_gid(0, app_id as u32) {
                    stats.code_size += calculate_tree_size_filtered(
                        &create_data_dalvik_cache_path(),
                        sgid as i32,
                        -1,
                        false,
                    );
                }
            }
        }

        Ok(vec![
            stats.code_size,
            stats.data_size,
            stats.cache_size,
            ext_stats.code_size,
            ext_stats.data_size,
            ext_stats.cache_size,
        ])
    }

    fn getUserSize(
        &self,
        uuid: Option<&str>,
        user_id: i32,
        mut flags: i32,
        app_ids: &[i32],
        pcc_ids: &[i32],
    ) -> BinderResult<Vec<i64>> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        if app_ids.len() != pcc_ids.len() {
            return Err(err_arg("appIds and pccIds are not of the same length"));
        }

        let mut stats = SizeStats::default();
        let mut ext_stats = SizeStats::default();

        if !self.is_quota_supported_uuid(uuid) {
            flags &= !FLAG_USE_QUOTA;
        }

        if (flags & FLAG_USE_QUOTA) != 0 {
            stats.code_size += calculate_tree_size_filtered(&create_data_app_path(uuid), -1, -1, true);
            collect_manual_stats_for_user(&create_data_user_ce_path(uuid, u), &mut stats, true, false);
            collect_manual_stats_for_user(&create_data_user_de_path(uuid, u), &mut stats, true, false);
            if uuid.is_none() {
                stats.data_size += calculate_tree_size_filtered(
                    &create_primary_cur_profile_dir_path(u),
                    -1,
                    -1,
                    true,
                );
                stats.code_size += calculate_tree_size_filtered(
                    &create_primary_ref_profile_dir_path(),
                    -1,
                    -1,
                    true,
                );
            }
            let ext_sizes = self.get_external_sizes_with_quota(uuid, u, app_ids);
            ext_stats.data_size += ext_sizes.total_size;
            ext_stats.code_size += ext_sizes.obb_size;
            if uuid.is_none() {
                stats.code_size +=
                    calculate_tree_size_filtered(&create_data_dalvik_cache_path(), -1, -1, true);
                stats.data_size += calculate_tree_size_filtered(
                    &create_primary_cur_profile_dir_path(u),
                    -1,
                    -1,
                    true,
                );
            }
            let saved_ext_data = ext_stats.data_size;
            for i in 0..app_ids.len() {
                if app_ids[i] >= AID_APP_START as i32 {
                    self.collect_quota_stats(
                        uuid,
                        u,
                        app_ids[i],
                        pcc_ids[i],
                        Some(&mut stats),
                        Some(&mut ext_stats),
                    );
                }
            }
            ext_stats.data_size = saved_ext_data;
        } else {
            stats.code_size += calculate_tree_size_filtered(&create_data_app_path(uuid), -1, -1, false);
            collect_manual_stats_for_user(&create_data_user_ce_path(uuid, u), &mut stats, false, false);
            collect_manual_stats_for_user(&create_data_user_de_path(uuid, u), &mut stats, false, false);
            collect_manual_stats_for_user(
                &create_data_misc_sdk_sandbox_path(uuid, true, u),
                &mut stats,
                false,
                true,
            );
            collect_manual_stats_for_user(
                &create_data_misc_sdk_sandbox_path(uuid, false, u),
                &mut stats,
                false,
                true,
            );
            if uuid.is_none() {
                stats.data_size += calculate_tree_size_filtered(
                    &create_primary_cur_profile_dir_path(u),
                    -1,
                    -1,
                    false,
                );
                stats.code_size += calculate_tree_size_filtered(
                    &create_primary_ref_profile_dir_path(),
                    -1,
                    -1,
                    false,
                );
            }
            collect_manual_external_stats_for_user(&create_data_media_path(uuid, u), &mut ext_stats);
            if uuid.is_none() {
                stats.code_size +=
                    calculate_tree_size_filtered(&create_data_dalvik_cache_path(), -1, -1, false);
                stats.data_size += calculate_tree_size_filtered(
                    &create_primary_cur_profile_dir_path(u),
                    -1,
                    -1,
                    false,
                );
            }
        }

        Ok(vec![
            stats.code_size,
            stats.data_size,
            stats.cache_size,
            ext_stats.code_size,
            ext_stats.data_size,
            ext_stats.cache_size,
        ])
    }

    fn getExternalSize(
        &self,
        uuid: Option<&str>,
        user_id: i32,
        mut flags: i32,
        app_ids: &[i32],
    ) -> BinderResult<Vec<i64>> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;

        if !self.is_quota_supported_uuid(uuid) {
            flags &= !FLAG_USE_QUOTA;
        }

        let (total_size, audio_size, video_size, image_size, app_size, obb_size) =
            if (flags & FLAG_USE_QUOTA) != 0 {
                let sizes = self.get_external_sizes_with_quota(uuid, u, app_ids);
                let mut ext_stats = SizeStats::default();
                for &aid in app_ids {
                    if aid >= AID_APP_START as i32 {
                        self.collect_quota_stats(uuid, u, aid, 0, None, Some(&mut ext_stats));
                    }
                }
                (
                    sizes.total_size,
                    sizes.audio_size,
                    sizes.video_size,
                    sizes.image_size,
                    ext_stats.data_size,
                    sizes.obb_size,
                )
            } else {
                let mut total_size = 0i64;
                let mut audio_size = 0i64;
                let mut video_size = 0i64;
                let mut image_size = 0i64;
                let mut app_size = 0i64;

                let media_root = create_data_media_path(uuid, u);
                let mut stack: Vec<(PathBuf, usize, bool)> =
                    vec![(PathBuf::from(&media_root), 0, false)];
                while let Some((cur, depth, in_android)) = stack.pop() {
                    let Ok(m) = fs::symlink_metadata(&cur) else {
                        continue;
                    };
                    let sz = (m.blocks() as i64).saturating_mul(512);
                    let is_android = in_android
                        || (depth == 1
                            && cur.file_name().map(|n| n == "Android").unwrap_or(false));
                    if m.is_file() && !in_android {
                        if let Some(ext) = cur.extension().and_then(|e| e.to_str()) {
                            match match_media_extension(ext) {
                                AID_MEDIA_AUDIO => audio_size += sz,
                                AID_MEDIA_VIDEO => video_size += sz,
                                AID_MEDIA_IMAGE => image_size += sz,
                                _ => {}
                            }
                        }
                    }
                    if in_android {
                        app_size += sz;
                    }
                    total_size += sz;
                    if m.is_dir() {
                        if let Ok(rd) = fs::read_dir(&cur) {
                            for e in rd.flatten() {
                                stack.push((e.path(), depth + 1, is_android));
                            }
                        }
                    }
                }
                let obb_path = format!("{media_root}/Android/obb");
                let obb_size = calculate_tree_size_filtered(&obb_path, -1, -1, false);
                total_size -= obb_size;
                (
                    total_size, audio_size, video_size, image_size, app_size, obb_size,
                )
            };

        Ok(vec![
            total_size, audio_size, video_size, image_size, app_size, obb_size,
        ])
    }

    fn getAppCrates(
        &self,
        uuid: Option<&str>,
        package_names: &[String],
        user_id: i32,
    ) -> BinderResult<Option<Vec<Option<CrateMetadata>>>> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        for pkg in package_names {
            check_pkg(pkg)?;
        }
        // Matches AOSP default (ENABLE_STORAGE_CRATES is disabled in Android.bp).
        let _ = u;
        Ok(None)
    }

    fn getUserCrates(
        &self,
        uuid: Option<&str>,
        user_id: i32,
    ) -> BinderResult<Option<Vec<Option<CrateMetadata>>>> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        let _ = u;
        Ok(None)
    }

    fn setAppQuota(
        &self,
        uuid: Option<&str>,
        user_id: i32,
        app_id: i32,
        cache_quota: i64,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        let _g = self.quotas_lock.lock().unwrap_or_else(|e| e.into_inner());
        let uid = multiuser_get_uid(u, app_id as u32);
        const MAX_CACHE_QUOTA_ENTRIES: usize = 16_384;
        let mut quotas = self.cache_quotas.lock().unwrap_or_else(|e| e.into_inner());
        if quotas.len() < MAX_CACHE_QUOTA_ENTRIES || quotas.contains_key(&uid) {
            quotas.insert(uid, cache_quota);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moveCompleteApp(
        &self,
        from_uuid: Option<&str>,
        to_uuid: Option<&str>,
        package_name: &str,
        app_id: i32,
        pcc_id: i32,
        se_info: &str,
        target_sdk_version: i32,
        from_code_path: &str,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(from_uuid)?;
        check_uuid(to_uuid)?;
        check_pkg(package_name)?;
        check_path(from_code_path)?;
        check_filename(se_info)?;
        if !validate_apk_path_internal(from_code_path, 2) {
            return Err(err_arg(&format!("Invalid fromCodePath {from_code_path}")));
        }
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let users = get_known_users(from_uuid);
        let to_app_parent = create_data_app_path(to_uuid);
        let from_base = Path::new(from_code_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if from_base.is_empty() || from_base == "." || from_base == ".." {
            return Err(err_arg(&format!("Invalid fromCodePath basename {from_base}")));
        }
        let to_app_pkg_path = format!("{to_app_parent}/{from_base}");
        if !validate_apk_path_internal(&to_app_pkg_path, 2) {
            return Err(err_arg(&format!("Invalid to_app_package_path {to_app_pkg_path}")));
        }

        let rollback = || {
            let _ = delete_dir_contents_compat(&to_app_pkg_path, true, true);
            for &uid_user in &users {
                let ul = self.locks.user_lock(uid_user);
                let _uw = ul.write().unwrap_or_else(|e| e.into_inner());
                let _ = delete_dir_contents_compat(
                    &create_data_user_ce_package_path(to_uuid, uid_user, package_name),
                    true,
                    true,
                );
                let _ = delete_dir_contents_compat(
                    &create_data_user_de_package_path(to_uuid, uid_user, package_name),
                    true,
                    true,
                );
                if pcc_id > 0 {
                    let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
                    let _ = delete_dir_contents_compat(
                        &create_data_user_ce_package_path(to_uuid, uid_user, &pcc_pkg),
                        true,
                        true,
                    );
                    let _ = delete_dir_contents_compat(
                        &create_data_user_de_package_path(to_uuid, uid_user, &pcc_pkg),
                        true,
                        true,
                    );
                }
                for is_ce in [true, false] {
                    let _ = delete_dir_contents_compat(
                        &create_data_misc_sdk_sandbox_package_path(
                            to_uuid,
                            is_ce,
                            uid_user,
                            package_name,
                        ),
                        true,
                        true,
                    );
                }
            }
        };

        if let Err(e) = copy_directory_recursive(from_code_path, &to_app_parent) {
            rollback();
            return Err(err_svc(
                e,
                &format!("Failed copying {from_code_path} to {to_app_pkg_path}"),
            ));
        }
        if let Err(e) = restorecon(&to_app_pkg_path, SELINUX_ANDROID_RESTORECON_RECURSE) {
            rollback();
            return Err(err_svc(e, &format!("Failed to restorecon {to_app_pkg_path}")));
        }

        for &user_id in &users {
            let ul = self.locks.user_lock(user_id);
            let _uw = ul.write().unwrap_or_else(|e| e.into_inner());
            let from_ce = create_data_user_ce_package_path(from_uuid, user_id, package_name);
            if !Path::new(&from_ce).exists() {
                continue;
            }
            if let Err(e) = self.create_app_data_locked(
                to_uuid,
                package_name,
                user_id,
                FLAG_STORAGE_CE | FLAG_STORAGE_DE,
                app_id,
                -1,
                se_info,
                target_sdk_version,
                pcc_id,
                0,
            ) {
                rollback();
                return Err(e);
            }
            let copy_pkg = |pkg: &str| -> Result<(), i32> {
                copy_directory_recursive(
                    &create_data_user_de_package_path(from_uuid, user_id, pkg),
                    &create_data_user_de_path(to_uuid, user_id),
                )?;
                copy_directory_recursive(
                    &create_data_user_ce_package_path(from_uuid, user_id, pkg),
                    &create_data_user_ce_path(to_uuid, user_id),
                )
            };
            if let Err(e) = copy_pkg(package_name) {
                rollback();
                return Err(err_svc(e, &format!("Failed copying app data for {package_name}")));
            }
            if pcc_id > 0 {
                let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
                if let Err(e) = copy_pkg(&pcc_pkg) {
                    rollback();
                    return Err(err_svc(e, &format!("Failed copying PCC data for {pcc_pkg}")));
                }
            }
            if let Err(e) = self.restorecon_app_data_locked(
                to_uuid,
                package_name,
                user_id,
                FLAG_STORAGE_CE | FLAG_STORAGE_DE,
                app_id,
                se_info,
            ) {
                rollback();
                return Err(e);
            }
        }

        for &user_id in &users {
            let ul = self.locks.user_lock(user_id);
            let _uw = ul.write().unwrap_or_else(|e| e.into_inner());
            for is_ce in [true, false] {
                let from_sdk =
                    create_data_misc_sdk_sandbox_package_path(from_uuid, is_ce, user_id, package_name);
                if !Path::new(&from_sdk).exists() {
                    continue;
                }
                let to_sdk_parent = create_data_misc_sdk_sandbox_path(to_uuid, is_ce, user_id);
                if let Err(e) = copy_directory_recursive(&from_sdk, &to_sdk_parent) {
                    rollback();
                    return Err(err_svc(
                        e,
                        &format!("Failed copying {from_sdk} to {to_sdk_parent}"),
                    ));
                }
            }
            if let Err(e) = self.restorecon_sdk_data_locked(
                to_uuid,
                package_name,
                user_id,
                FLAG_STORAGE_CE | FLAG_STORAGE_DE,
                app_id,
                se_info,
            ) {
                rollback();
                return Err(e);
            }
        }

        Ok(())
    }

    fn rmPackageDir(&self, package_name: &str, package_dir: &str) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_path(package_dir)?;
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        if !validate_apk_path_internal(package_dir, 2) {
            return Err(err_svc(libc::EINVAL, &format!("Invalid path {package_dir}")));
        }
        delete_dir_contents_compat(package_dir, true, true)
            .map_err(|e| err_svc(e, &format!("Failed to delete {package_dir}")))
    }

    fn freeCache(
        &self,
        uuid: Option<&str>,
        target_free_bytes: i64,
        flags: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(uuid)?;

        let data_path = create_data_path(uuid);
        let noop = (flags & FLAG_FREE_CACHE_NOOP) != 0;
        let defy_target = (flags & FLAG_FREE_CACHE_DEFY_TARGET_FREE_BYTES) != 0;
        let defy_quota = (flags & FLAG_FREE_CACHE_V2_DEFY_QUOTA) != 0;

        let mut free = data_disk_free(&data_path)
            .map_err(|e| err_svc(e, &format!("Failed to determine free space for {data_path}")))?;
        let mut needed = target_free_bytes - free;
        if !defy_target && free >= target_free_bytes {
            return Ok(());
        }

        if (flags & FLAG_FREE_CACHE_V2) == 0 {
            return Err(err_svc(libc::ENOTSUP, "Legacy cache logic no longer supported"));
        }

        // Gather per-UID cache paths across all users using CacheTrackerEngine
        struct UidCacheTracker {
            uid: u32,
            quota: i64,
            engine: CacheTrackerEngine,
        }
        impl UidCacheTracker {
            fn ratio(&self) -> i64 {
                let used = self.engine.total_bytes() as i64;
                if self.quota <= 0 {
                    return used.saturating_mul(10_000);
                }
                used.saturating_mul(10_000) / self.quota
            }
        }
        impl Eq for UidCacheTracker {}
        impl PartialEq for UidCacheTracker {
            fn eq(&self, other: &Self) -> bool {
                self.uid == other.uid
            }
        }
        impl Ord for UidCacheTracker {
            fn cmp(&self, other: &Self) -> CmpOrdering {
                self.ratio().cmp(&other.ratio())
            }
        }
        impl PartialOrd for UidCacheTracker {
            fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
                Some(self.cmp(other))
            }
        }

        let mut uid_paths: HashMap<u32, Vec<PathBuf>> = HashMap::new();
        for user_id in get_known_users(uuid) {
            let mut roots = vec![
                create_data_user_ce_path(uuid, user_id),
                create_data_user_de_path(uuid, user_id),
                format!("{}/Android/data", self.find_data_media_path(uuid, user_id)),
            ];
            for is_ce in [true, false] {
                let sdk_root = create_data_misc_sdk_sandbox_path(uuid, is_ce, user_id);
                let _ = foreach_subdir(&sdk_root, |sub| {
                    roots.push(format!("{sdk_root}/{sub}"));
                });
            }
            for root in roots {
                let Ok(rd) = fs::read_dir(&root) else {
                    continue;
                };
                for ent in rd.flatten() {
                    let p = ent.path();
                    let Ok(m) = fs::symlink_metadata(&p) else {
                        continue;
                    };
                    if !m.is_dir() {
                        continue;
                    }
                    let mut uid = m.uid();
                    if let Some(client_uid) = multiuser_convert_sdk_sandbox_to_app_uid(uid) {
                        uid = client_uid;
                    }
                    if multiuser_get_app_id(uid) == AID_MEDIA_RW {
                        let gid_app = multiuser_get_app_id(m.gid());
                        if gid_app >= AID_EXT_GID_START {
                            uid = (gid_app - AID_EXT_GID_START) + AID_APP_START;
                        }
                    }
                    for sub in ["cache", "code_cache"] {
                        let cp = p.join(sub);
                        if cp.is_dir() {
                            uid_paths.entry(uid).or_default().push(cp);
                        }
                    }
                }
            }
        }

        let mut heap: BinaryHeap<UidCacheTracker> = BinaryHeap::new();
        {
            let _g = self.quotas_lock.lock().unwrap_or_else(|e| e.into_inner());
            let quotas = self.cache_quotas.lock().unwrap_or_else(|e| e.into_inner());
            for (uid, paths) in uid_paths {
                let mut engine = CacheTrackerEngine::new(65_536);
                for p in &paths {
                    let _ = engine.scan_dir(p);
                }
                if engine.total_bytes() == 0 {
                    continue;
                }
                let quota = quotas
                    .get(&uid)
                    .copied()
                    .filter(|&q| q > 0)
                    .unwrap_or(DEFAULT_CACHE_QUOTA_BYTES);
                heap.push(UidCacheTracker { uid, quota, engine });
            }
        }

        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        while let Some(mut tracker) = heap.pop() {
            let ratio = tracker.ratio();
            if ratio < 10_000 && !defy_quota {
                break;
            }
            let target_chunk = if defy_target {
                u64::MAX
            } else {
                let over = (tracker.engine.total_bytes() as i64 - tracker.quota).max(4 * 1024 * 1024);
                (needed.max(0) as u64).min(over as u64)
            };
            if !noop {
                let res = tracker.engine.evict_bytes(target_chunk, 0, now_secs);
                needed -= res.freed_bytes as i64;
                if res.freed_bytes > 0 && tracker.engine.total_bytes() > 0 {
                    heap.push(tracker);
                }
            } else {
                needed -= target_chunk as i64;
            }
            if !defy_target && needed <= 0 {
                free = data_disk_free(&data_path).unwrap_or(free);
                needed = target_free_bytes - free;
                if needed <= 0 {
                    break;
                }
            }
        }

        if !defy_target {
            free = data_disk_free(&data_path).unwrap_or(free);
            if free < target_free_bytes {
                return Err(err_svc(
                    libc::ENOSPC,
                    &format!("Failed to free up {target_free_bytes} on {data_path}; final free space {free}"),
                ));
            }
        }
        Ok(())
    }

    fn linkNativeLibraryDirectory(
        &self,
        uuid: Option<&str>,
        package_name: &str,
        native_lib_path32: &str,
        user_id: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid(uuid)?;
        check_pkg(package_name)?;
        check_path(native_lib_path32)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let pkgdir = create_data_user_ce_package_path(uuid, u, package_name);
        let libsymlink = format!("{pkgdir}/lib");
        let meta = fs::metadata(&pkgdir)
            .map_err(|e| err_svc(e.raw_os_error().unwrap_or(libc::ENOENT), &format!("Failed to stat {pkgdir}")))?;
        let con = get_lfilecon(&pkgdir)
            .ok_or_else(|| err_errno(&format!("Failed to lgetfilecon {pkgdir}")))?;

        let c_pkgdir = CString::new(pkgdir.as_str()).map_err(|_| err_arg("Invalid pkgdir"))?;
        let orig_uid = meta.uid();
        let orig_gid = meta.gid();
        let orig_mode = (meta.mode() & 0o7777) as libc::mode_t;

        let mut res: BinderResult<()> = (|| {
            if unsafe { libc::chown(c_pkgdir.as_ptr(), AID_INSTALL, AID_INSTALL) } < 0 {
                return Err(err_errno(&format!("Failed to chown {pkgdir}")));
            }
            if unsafe { libc::chmod(c_pkgdir.as_ptr(), 0o700) } < 0 {
                return Err(err_errno(&format!("Failed to chmod {pkgdir}")));
            }
            if let Ok(lm) = fs::symlink_metadata(&libsymlink) {
                if lm.is_dir() {
                    delete_dir_contents_compat(&libsymlink, true, false)
                        .map_err(|e| err_svc(e, &format!("Failed to delete {libsymlink}")))?;
                } else if lm.file_type().is_symlink() {
                    fs::remove_file(&libsymlink).map_err(|e| {
                        err_svc(
                            e.raw_os_error().unwrap_or(libc::EIO),
                            &format!("Failed to unlink {libsymlink}"),
                        )
                    })?;
                }
            }
            std::os::unix::fs::symlink(native_lib_path32, &libsymlink).map_err(|e| {
                err_svc(
                    e.raw_os_error().unwrap_or(libc::EIO),
                    &format!("Failed to symlink {libsymlink} to {native_lib_path32}"),
                )
            })?;
            set_lfilecon(&libsymlink, &con)
                .map_err(|e| err_svc(e, &format!("Failed to lsetfilecon {libsymlink}")))?;
            Ok(())
        })();

        if unsafe { libc::chmod(c_pkgdir.as_ptr(), orig_mode) } < 0 && res.is_ok() {
            res = Err(err_errno(&format!("Failed to cleanup chmod {pkgdir}")));
        }
        if unsafe { libc::chown(c_pkgdir.as_ptr(), orig_uid, orig_gid) } < 0 && res.is_ok() {
            res = Err(err_errno(&format!("Failed to cleanup chown {pkgdir}")));
        }
        res
    }

    fn createOatDirs(
        &self,
        package_name: &str,
        oat_dir: &str,
        oat_sub_dirs: &[String],
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_pkg(package_name)?;
        check_path(oat_dir)?;
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        if !validate_apk_path_internal(oat_dir, 2) {
            return Err(err_svc(libc::EINVAL, &format!("Invalid path {oat_dir}")));
        }
        fs_prepare_dir(oat_dir, 0o771, AID_SYSTEM, AID_INSTALL)
            .map_err(|e| err_svc(e, &format!("Failed to prepare {oat_dir}")))?;
        restorecon(oat_dir, 0).map_err(|e| err_svc(e, &format!("Failed to restorecon {oat_dir}")))?;

        for sub in oat_sub_dirs {
            let sub_path = Path::new(sub);
            if sub_path.is_absolute() {
                return Err(err_svc(libc::EINVAL, &format!("Invalid oat sub directory {sub}")));
            }
            let mut cur = PathBuf::from(oat_dir);
            for comp in sub_path.components() {
                cur.push(comp);
                let s = cur.to_string_lossy().to_string();
                check_path(&s)?;
                fs_prepare_dir(&s, 0o771, AID_SYSTEM, AID_INSTALL)
                    .map_err(|e| err_svc(e, &format!("Failed to prepare {s}")))?;
            }
        }
        Ok(())
    }

    fn linkFile(
        &self,
        package_name: &str,
        relative_path: &str,
        from_base: &str,
        to_base: &str,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_pkg(package_name)?;
        check_path(from_base)?;
        check_path(to_base)?;
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let from_path = format!("{from_base}/{relative_path}");
        let to_path = format!("{to_base}/{relative_path}");
        if !validate_apk_path_internal(&from_path, 4) {
            return Err(err_svc(libc::EINVAL, &format!("Invalid from path {from_path}")));
        }
        if !validate_apk_path_internal(&to_path, 4) {
            return Err(err_svc(libc::EINVAL, &format!("Invalid to path {to_path}")));
        }
        fs::hard_link(&from_path, &to_path).map_err(|e| {
            err_svc(
                e.raw_os_error().unwrap_or(libc::EIO),
                &format!("Failed to link from {from_path} to {to_path}"),
            )
        })
    }

    fn invalidateMounts(&self) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut mounts = self.storage_mounts.lock().unwrap_or_else(|e| e.into_inner());
        mounts.clear();

        self.quota_cache.refresh_mounts(None);

        let f = File::open("/proc/mounts")
            .map_err(|e| err_svc(e.raw_os_error().unwrap_or(libc::EIO), "Failed to read mounts"))?;
        let fuse = get_bool_prop(K_FUSE_PROP, false);
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let mut parts = line.split_whitespace();
            let (Some(src), Some(dst)) = (parts.next(), parts.next()) else {
                continue;
            };
            if fuse {
                if is_fuse_pass_through_target(dst) {
                    mounts.insert(src.to_string(), dst.to_string());
                }
            } else if dst.starts_with(K_MNT_SDCARDFS) {
                mounts.insert(src.to_string(), dst.to_string());
            }
        }
        Ok(())
    }

    fn isQuotaSupported(&self, uuid: Option<&str>) -> BinderResult<bool> {
        Ok(self.is_quota_supported_uuid(uuid))
    }

    fn snapshotAppData(
        &self,
        volume_uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        snapshot_id: i32,
        storage_flags: i32,
    ) -> BinderResult<i64> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid_test_or_null(volume_uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");

        let create_snap = |from: &str, to_dir: &str, rollback_pkg: &str| -> BinderResult<()> {
            fs_prepare_dir(to_dir, 0o700, AID_ROOT, AID_ROOT)
                .map_err(|e| err_svc(e, &format!("Failed to create folder {to_dir}")))?;
            delete_dir_contents_compat(rollback_pkg, false, true)
                .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {rollback_pkg}")))?;
            if Path::new(from).exists() {
                copy_directory_recursive(from, to_dir)
                    .map_err(|e| err_svc(e, &format!("Failed copying {from} to {to_dir}")))?;
            }
            Ok(())
        };

        if (storage_flags & FLAG_STORAGE_DE) != 0 {
            let to_de = create_data_misc_de_rollback_path(volume_uuid, u, snapshot_id);
            let rb_de =
                create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, package_name);
            create_snap(
                &create_data_user_de_package_path(volume_uuid, u, package_name),
                &to_de,
                &rb_de,
            )?;
            let rb_pcc =
                create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, &pcc_pkg);
            create_snap(
                &create_data_user_de_package_path(volume_uuid, u, &pcc_pkg),
                &to_de,
                &rb_pcc,
            )?;
        }

        let from_ce = create_data_user_ce_package_path(volume_uuid, u, package_name);
        let from_pcc_ce = create_data_user_ce_package_path(volume_uuid, u, &pcc_pkg);
        if !Path::new(&from_ce).exists() && !Path::new(&from_pcc_ce).exists() {
            return Ok(0);
        }

        let _ = self.clear_app_data_locked(
            volume_uuid,
            package_name,
            u,
            storage_flags | FLAG_CLEAR_CACHE_ONLY,
            0,
            0,
        );
        let _ = self.clear_app_data_locked(
            volume_uuid,
            package_name,
            u,
            storage_flags | FLAG_CLEAR_CODE_CACHE_ONLY,
            0,
            0,
        );

        let mut ce_snapshot_inode = 0i64;
        if (storage_flags & FLAG_STORAGE_CE) != 0 {
            let to_ce = create_data_misc_ce_rollback_path(volume_uuid, u, snapshot_id);
            let rb_ce = create_data_misc_ce_rollback_package_path(
                volume_uuid,
                u,
                snapshot_id,
                package_name,
                0,
            );
            create_snap(&from_ce, &to_ce, &rb_ce)?;
            let rb_pcc = create_data_misc_ce_rollback_package_path(
                volume_uuid,
                u,
                snapshot_id,
                &pcc_pkg,
                0,
            );
            create_snap(&from_pcc_ce, &to_ce, &rb_pcc)?;
            ce_snapshot_inode = get_path_inode(&rb_ce)
                .map_err(|e| err_svc(e, &format!("Failed to get_path_inode for {rb_ce}")))?
                as i64;
        }
        Ok(ce_snapshot_inode)
    }

    #[allow(clippy::too_many_arguments)]
    fn restoreAppDataSnapshot(
        &self,
        volume_uuid: Option<&str>,
        package_name: &str,
        app_id: i32,
        pcc_id: i32,
        se_info: &str,
        user_id: i32,
        snapshot_id: i32,
        storage_flags: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid_test_or_null(volume_uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
        let from_ce =
            create_data_misc_ce_rollback_package_path(volume_uuid, u, snapshot_id, package_name, 0);
        let from_de =
            create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, package_name);
        let from_pcc_ce =
            create_data_misc_ce_rollback_package_path(volume_uuid, u, snapshot_id, &pcc_pkg, 0);
        let from_pcc_de =
            create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, &pcc_pkg);

        let needs_ce = (storage_flags & FLAG_STORAGE_CE) != 0 && Path::new(&from_ce).exists();
        let needs_de = (storage_flags & FLAG_STORAGE_DE) != 0 && Path::new(&from_de).exists();
        let needs_pcc_ce =
            pcc_id > 0 && (storage_flags & FLAG_STORAGE_CE) != 0 && Path::new(&from_pcc_ce).exists();
        let needs_pcc_de =
            pcc_id > 0 && (storage_flags & FLAG_STORAGE_DE) != 0 && Path::new(&from_pcc_de).exists();

        if !needs_ce && !needs_de && !needs_pcc_ce && !needs_pcc_de {
            return Ok(());
        }

        self.clear_app_data_locked(volume_uuid, package_name, u, storage_flags, 0, 0)?;

        if needs_ce {
            let to = create_data_user_ce_path(volume_uuid, u);
            copy_directory_recursive(&from_ce, &to)
                .map_err(|e| err_svc(e, &format!("Failed copying {from_ce} to {to}")))?;
            let _ = delete_dir_contents_compat(&from_ce, true, true);
        }
        if needs_de {
            let to = create_data_user_de_path(volume_uuid, u);
            copy_directory_recursive(&from_de, &to)
                .map_err(|e| err_svc(e, &format!("Failed copying {from_de} to {to}")))?;
            let _ = delete_dir_contents_compat(&from_de, true, true);
        }
        if needs_pcc_ce {
            let to = create_data_user_ce_path(volume_uuid, u);
            copy_directory_recursive(&from_pcc_ce, &to)
                .map_err(|e| err_svc(e, &format!("Failed copying {from_pcc_ce} to {to}")))?;
            let _ = delete_dir_contents_compat(&from_pcc_ce, true, true);
        }
        if needs_pcc_de {
            let to = create_data_user_de_path(volume_uuid, u);
            copy_directory_recursive(&from_pcc_de, &to)
                .map_err(|e| err_svc(e, &format!("Failed copying {from_pcc_de} to {to}")))?;
            let _ = delete_dir_contents_compat(&from_pcc_de, true, true);
        }

        self.restorecon_app_data_locked(volume_uuid, package_name, u, storage_flags, app_id, se_info)?;
        if pcc_id > 0 {
            self.restorecon_app_data_locked(volume_uuid, &pcc_pkg, u, storage_flags, pcc_id, se_info)?;
        }
        Ok(())
    }

    fn destroyAppDataSnapshot(
        &self,
        volume_uuid: Option<&str>,
        package_name: &str,
        user_id: i32,
        ce_snapshot_inode: i64,
        snapshot_id: i32,
        storage_flags: i32,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid_test_or_null(volume_uuid)?;
        check_pkg(package_name)?;
        let ul = self.locks.user_lock(u);
        let _ur = ul.read().unwrap_or_else(|e| e.into_inner());
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let pcc_pkg = format!("{package_name}{K_PCC_DATA_SUFFIX}");
        if (storage_flags & FLAG_STORAGE_DE) != 0 {
            let de =
                create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, package_name);
            delete_dir_contents_compat(&de, true, true)
                .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {de}")))?;
            let pcc_de =
                create_data_misc_de_rollback_package_path(volume_uuid, u, snapshot_id, &pcc_pkg);
            delete_dir_contents_compat(&pcc_de, true, true)
                .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {pcc_de}")))?;
        }
        if (storage_flags & FLAG_STORAGE_CE) != 0 {
            let ce = create_data_misc_ce_rollback_package_path(
                volume_uuid,
                u,
                snapshot_id,
                package_name,
                ce_snapshot_inode,
            );
            delete_dir_contents_compat(&ce, true, true)
                .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {ce}")))?;
            let pcc_ce =
                create_data_misc_ce_rollback_package_path(volume_uuid, u, snapshot_id, &pcc_pkg, 0);
            delete_dir_contents_compat(&pcc_ce, true, true)
                .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {pcc_ce}")))?;
        }
        Ok(())
    }

    fn destroyCeSnapshotsNotSpecified(
        &self,
        volume_uuid: Option<&str>,
        user_id: i32,
        retain_snapshot_ids: &[i32],
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        let u = enforce_valid_user(user_id)?;
        check_uuid_test_or_null(volume_uuid)?;
        let ul = self.locks.user_lock(u);
        let _uw = ul.write().unwrap_or_else(|e| e.into_inner());

        let base = create_data_misc_ce_rollback_base_path(volume_uuid, u);
        let rd = fs::read_dir(&base)
            .map_err(|e| err_svc(e.raw_os_error().unwrap_or(libc::ENOENT), &format!("Failed to open rollback base dir {base}")))?;
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            if let Some(sid) = ent.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) {
                if !retain_snapshot_ids.contains(&sid) {
                    let rb = create_data_misc_ce_rollback_path(volume_uuid, u, sid);
                    delete_dir_contents_compat(&rb, true, true)
                        .map_err(|e| err_svc(e, &format!("Failed clearing snapshot {rb}")))?;
                }
            }
        }
        Ok(())
    }

    fn tryMountDataMirror(&self, volume_uuid: Option<&str>) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(volume_uuid)?;
        if !self.app_data_isolation.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(u) = volume_uuid else {
            return Err(err_svc(libc::EINVAL, "Should not happen, mounting uuid == null"));
        };
        let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());

        let pairs = [
            (
                format!("{}/user", create_data_path(Some(u))),
                format!("{K_DATA_MIRROR_CE_PATH}/{u}"),
            ),
            (
                format!("{}/user_de", create_data_path(Some(u))),
                format!("{K_DATA_MIRROR_DE_PATH}/{u}"),
            ),
            (
                format!("{}/misc_ce", create_data_path(Some(u))),
                format!("{K_MISC_MIRROR_CE_PATH}/{u}"),
            ),
            (
                format!("{}/misc_de", create_data_path(Some(u))),
                format!("{K_MISC_MIRROR_DE_PATH}/{u}"),
            ),
        ];

        for (src, dst) in &pairs {
            fs_prepare_dir(dst, 0o511, AID_SYSTEM, AID_SYSTEM)
                .map_err(|e| err_svc(e, &format!("Failed to create mirror {dst}")))?;
            if !Path::new(src).exists() {
                return Err(err_svc(libc::ENOENT, &format!("Cannot access {src}")));
            }
        }

        // Skip if CE mirror is already mounted
        if let (Ok(s_ce), Ok(s_mir)) = (fs::metadata(&pairs[0].0), fs::metadata(&pairs[0].1)) {
            if s_ce.ino() == s_mir.ino() && s_ce.dev() == s_mir.dev() {
                log_info(&format!("CE dir is mounted already: {}", pairs[0].0));
                return Ok(());
            }
        }

        let mnt_flags = libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOATIME | libc::MS_BIND | libc::MS_NOEXEC;
        for (src, dst) in &pairs {
            let csrc = CString::new(src.as_str()).map_err(|_| err_arg("Invalid src"))?;
            let cdst = CString::new(dst.as_str()).map_err(|_| err_arg("Invalid dst"))?;
            let rc = unsafe {
                libc::mount(
                    csrc.as_ptr(),
                    cdst.as_ptr(),
                    ptr::null(),
                    mnt_flags,
                    ptr::null(),
                )
            };
            if rc != 0 {
                return Err(err_errno(&format!("Failed to mount {dst}")));
            }
        }
        Ok(())
    }

    fn onPrivateVolumeRemoved(&self, volume_uuid: Option<&str>) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(volume_uuid)?;
        if !self.app_data_isolation.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(u) = volume_uuid else {
            return Ok(());
        };
        let _g = self.mounts_lock.lock().unwrap_or_else(|e| e.into_inner());

        let mirrors = [
            format!("{K_DATA_MIRROR_CE_PATH}/{u}"),
            format!("{K_DATA_MIRROR_DE_PATH}/{u}"),
            format!("{K_MISC_MIRROR_CE_PATH}/{u}"),
            format!("{K_MISC_MIRROR_DE_PATH}/{u}"),
        ];

        let mut res = Ok(());
        for m in &mirrors {
            let Ok(cm) = CString::new(m.as_str()) else {
                continue;
            };
            let rc = unsafe { libc::umount2(cm.as_ptr(), libc::MNT_DETACH) };
            let err = if rc != 0 { last_errno() } else { 0 };
            if rc != 0 && err != libc::ENOENT && err != libc::EINVAL {
                res = Err(err_svc(err, &format!("Failed to umount {m}")));
            } else if rc == 0 || err == libc::EINVAL {
                if is_tmpfs(m) {
                    if let Err(e) = delete_dir_contents_compat(m, true, true) {
                        res = Err(err_svc(e, &format!("Failed to delete {m}")));
                    }
                } else {
                    log_error(&format!(
                        "Safety check failed: {m} is not on tmpfs after umount; skipping deletion"
                    ));
                    res = Err(err_svc(
                        libc::EPERM,
                        &format!("Safety check failed: {m} is not on tmpfs after umount"),
                    ));
                }
            }
        }
        res
    }

    fn migrateLegacyObbData(&self) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        match Command::new(K_MIGRATE_OBB_PATH).status() {
            Ok(s) if s.success() => {}
            _ => log_error("Unable to migrate legacy obb data"),
        }
        Ok(())
    }

    fn cleanupInvalidPackageDirs(
        &self,
        uuid: Option<&str>,
        user_id: i32,
        flags: i32,
    ) -> BinderResult<()> {
        let u = enforce_valid_user(user_id)?;
        if (flags & FLAG_STORAGE_CE) != 0 {
            cleanup_invalid_package_dirs_under_path(&create_data_user_ce_path(uuid, u));
            cleanup_invalid_package_dirs_under_path(&create_data_misc_sdk_sandbox_path(
                uuid, true, u,
            ));
        }
        if (flags & FLAG_STORAGE_DE) != 0 {
            cleanup_invalid_package_dirs_under_path(&create_data_user_de_path(uuid, u));
            cleanup_invalid_package_dirs_under_path(&create_data_misc_sdk_sandbox_path(
                uuid, false, u,
            ));
        }
        Ok(())
    }

    fn createFsveritySetupAuthToken(
        &self,
        auth_fd: &ParcelFileDescriptor,
        uid: i32,
    ) -> BinderResult<Strong<dyn IFsveritySetupAuthToken>> {
        let uid_u = uid as u32;
        check_app_id(multiuser_get_app_id(uid_u) as i32)?;
        enforce_valid_user(multiuser_get_user_id(uid_u) as i32)?;

        let fd = auth_fd.as_raw_fd();
        let open_flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if open_flags < 0 {
            return Err(err_svc(libc::EBADF, "fcntl failed"));
        }
        let acc = open_flags & libc::O_ACCMODE;
        if acc != libc::O_WRONLY && acc != libc::O_RDWR {
            return Err(err_sec("Received FD with unexpected open flag"));
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } < 0 {
            return Err(err_errno("fstat failed"));
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(err_sec("Not a regular file"));
        }
        if st.st_uid != uid_u {
            return Err(err_svc(libc::EPERM, "File not owned by uid"));
        }

        let id = self.fsverity_seq.fetch_add(1, Ordering::Relaxed);
        let token_impl = FsverityAuthTokenImpl {
            id,
            registry: Arc::clone(&self.fsverity_tokens),
        };
        let token = BnFsveritySetupAuthToken::new_binder(token_impl, BinderFeatures::default());
        let mut sp = token.as_binder();
        let wp = sp.downgrade();
        {
            const MAX_FSVERITY_TOKENS: usize = 4096;
            let mut map = self
                .fsverity_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if map.len() >= 256 {
                map.retain(|_, (w, _)| w.promote().is_some());
            }
            if map.len() >= MAX_FSVERITY_TOKENS {
                return Err(err_svc(libc::ENOMEM, "Fsverity auth token limit exceeded"));
            }
            map.insert(id, (wp, st));
        }
        Ok(token)
    }

    fn enableFsverity(
        &self,
        auth_token: &Strong<dyn IFsveritySetupAuthToken>,
        file_path: &str,
        package_name: &str,
    ) -> BinderResult<i32> {
        enforce_uid(AID_SYSTEM)?;
        check_path(file_path)?;
        check_pkg(package_name)?;
        let pl = self.locks.pkg_lock(package_name);
        let _pg = pl.lock().unwrap_or_else(|e| e.into_inner());

        let token_binder = auth_token.as_binder();
        let expected_stat = {
            let map = self.fsverity_tokens.lock().unwrap_or_else(|e| e.into_inner());
            map.values()
                .find(|(wp, _)| wp.promote().as_ref() == Some(&token_binder))
                .map(|(_, st)| *st)
        };
        let Some(expected_st) = expected_stat else {
            return Err(err_sec("Received a non-local auth token"));
        };

        let cpath = CString::new(file_path).map_err(|_| err_arg("Invalid filePath"))?;
        let path_raw = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_PATH,
            )
        };
        if path_raw < 0 {
            return Ok(libc::EPERM);
        }
        let path_fd = unsafe { OwnedFd::from_raw_fd(path_raw) };
        let proc_fd_path = format!("/proc/self/fd/{}", path_fd.as_raw_fd());
        let cproc = CString::new(proc_fd_path.as_str()).map_err(|_| err_arg("proc fd"))?;

        let mut st_from_path: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::stat(cproc.as_ptr(), &mut st_from_path) } < 0 {
            return Ok(libc::EPERM);
        }
        if !same_stat(&st_from_path, &expected_st) {
            return Ok(libc::EPERM);
        }

        let rfd_raw = unsafe { libc::open(cproc.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if rfd_raw < 0 {
            return Ok(last_errno());
        }
        let rfd = unsafe { OwnedFd::from_raw_fd(rfd_raw) };
        let arg = FsverityEnableArg {
            version: 1,
            hash_algorithm: FS_VERITY_HASH_ALG_SHA256,
            block_size: 4096,
            salt_size: 0,
            salt_ptr: 0,
            sig_size: 0,
            reserved1: 0,
            sig_ptr: 0,
            reserved2: [0; 11],
        };
        let rc = unsafe {
            libc::ioctl(
                rfd.as_raw_fd() as c_int,
                FS_IOC_ENABLE_VERITY as libc::Ioctl,
                &arg as *const FsverityEnableArg,
            )
        };
        if rc < 0 {
            Ok(last_errno())
        } else {
            Ok(0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copyAppDataPath(
        &self,
        uuid: Option<&str>,
        from_path: &str,
        to_path: &str,
        user_id: i32,
        app_id: i32,
        se_info: &str,
        _flags: i32,
        caller_uid: i32,
        callback: &Strong<dyn IAppDataOperationCallback>,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(uuid)?;
        check_path(from_path)?;
        check_path(to_path)?;

        let uuid_owned = uuid.map(str::to_string);
        let from = from_path.to_string();
        let to = to_path.to_string();
        let se = se_info.to_string();
        let cb = callback.clone();

        std::thread::spawn(move || {
            let uid = multiuser_get_uid(user_id as u32, app_id as u32);
            notify_cb(&cb, STATUS_RUNNING, "", &[]);

            let Some(src) =
                verify_app_data_source(uuid_owned.as_deref(), &from, user_id as u32, caller_uid as u32, &cb)
            else {
                return;
            };
            let Some(dst) =
                setup_app_data_target(uuid_owned.as_deref(), &from, &to, user_id as u32, uid, &cb)
            else {
                return;
            };
            let mut failed = Vec::new();
            copy_app_data_recursive_fd(
                src.parent_fd.as_raw_fd(),
                dst.parent_fd.as_raw_fd(),
                &src.name,
                &from,
                uid,
                &mut failed,
            );
            if restorecon_pkgdir(&dst.app_data_path, &se, uid, SELINUX_ANDROID_RESTORECON_RECURSE)
                .is_err()
            {
                notify_cb(&cb, STATUS_FAILURE, "Restorecon failed", &failed);
            } else if !failed.is_empty() {
                notify_cb(&cb, STATUS_FAILURE, "Some files failed to copy", &failed);
            } else {
                notify_cb(&cb, STATUS_SUCCESS, "", &failed);
            }
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moveAppDataPath(
        &self,
        uuid: Option<&str>,
        from_path: &str,
        to_path: &str,
        user_id: i32,
        app_id: i32,
        se_info: &str,
        _flags: i32,
        caller_uid: i32,
        callback: &Strong<dyn IAppDataOperationCallback>,
    ) -> BinderResult<()> {
        enforce_uid(AID_SYSTEM)?;
        check_uuid(uuid)?;
        check_path(from_path)?;
        check_path(to_path)?;

        let uuid_owned = uuid.map(str::to_string);
        let from = from_path.to_string();
        let to = to_path.to_string();
        let se = se_info.to_string();
        let cb = callback.clone();

        std::thread::spawn(move || {
            let uid = multiuser_get_uid(user_id as u32, app_id as u32);
            notify_cb(&cb, STATUS_RUNNING, "", &[]);

            let Some(src) =
                verify_app_data_source(uuid_owned.as_deref(), &from, user_id as u32, caller_uid as u32, &cb)
            else {
                return;
            };
            let Some(dst) =
                setup_app_data_target(uuid_owned.as_deref(), &from, &to, user_id as u32, uid, &cb)
            else {
                return;
            };
            let Ok(cname) = CString::new(src.name.as_str()) else {
                notify_cb(&cb, STATUS_FAILURE, "Invalid filename", &[from]);
                return;
            };
            if unsafe {
                libc::renameat(
                    src.parent_fd.as_raw_fd(),
                    cname.as_ptr(),
                    dst.parent_fd.as_raw_fd(),
                    cname.as_ptr(),
                )
            } != 0
            {
                notify_cb(
                    &cb,
                    STATUS_FAILURE,
                    &format!("Rename failed: errno={}", last_errno()),
                    &[from],
                );
                return;
            }
            let moved_path = format!("{to}/{}", src.name);
            let mut failed = Vec::new();
            let fd_raw = unsafe {
                libc::openat(
                    dst.parent_fd.as_raw_fd(),
                    cname.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if fd_raw >= 0 {
                let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };
                chown_recursive_fd(fd.as_raw_fd(), uid, uid, &moved_path, &mut failed);
            } else {
                failed.push(moved_path);
            }

            if restorecon_pkgdir(&dst.app_data_path, &se, uid, SELINUX_ANDROID_RESTORECON_RECURSE)
                .is_err()
            {
                notify_cb(&cb, STATUS_FAILURE, "Restorecon failed", &failed);
            } else if !failed.is_empty() {
                notify_cb(&cb, STATUS_FAILURE, "Some files failed to chown", &failed);
            } else {
                notify_cb(&cb, STATUS_SUCCESS, "", &failed);
            }
        });
        Ok(())
    }
}
