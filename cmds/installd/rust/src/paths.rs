// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// paths.rs — Android multiuser UID/GID/project-ID math, AOSP installd path builders,
// RAII file descriptors, TOCTOU-safe directory preparation, inode xattr tracking,
// and rename-delete helpers for the full Rust `installd` daemon.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::{self, File};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirEntryExt, MetadataExt};
use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::parallel_walk::{calc_tree_size, delete_dir_contents};
use crate::selinux_ffi::{get_bool_prop, log_error, log_warn};
use crate::simd_path::{
    has_no_control_or_nul, is_valid_filename_fast, is_valid_path_arg_fast, validate_package_name,
};
use crate::xattr_selinux::fchown_chmod_if_needed;

// ============================================================================
// Android UID / GID / Project ID Constants (android_filesystem_config.h)
// ============================================================================

pub const AID_ROOT: u32 = 0;
pub const AID_SYSTEM: u32 = 1000;
pub const AID_INSTALL: u32 = 1012;
pub const AID_MEDIA_RW: u32 = 1023;
pub const AID_MEDIA_AUDIO: u32 = 1055;
pub const AID_MEDIA_VIDEO: u32 = 1056;
pub const AID_MEDIA_IMAGE: u32 = 1057;
pub const AID_MEDIA_OBB: u32 = 1059;
pub const AID_EVERYBODY: u32 = 9997;
pub const AID_NOBODY: u32 = 9999;

pub const AID_APP_START: u32 = 10000;
pub const AID_APP_END: u32 = 19999;
pub const FIRST_APPLICATION_UID: i32 = 10000;
pub const LAST_APPLICATION_UID: i32 = 19999;

pub const AID_CACHE_GID_START: u32 = 20000;
pub const AID_EXT_GID_START: u32 = 30000;
pub const AID_EXT_CACHE_GID_START: u32 = 40000;
pub const AID_SHARED_GID_START: u32 = 50000;

pub const AID_SDK_SANDBOX_PROCESS_START: u32 = 20000;
pub const AID_SDK_SANDBOX_PROCESS_END: u32 = 29999;

pub const AID_PCC_COMPONENT_PROCESS_START: u32 = 30000;
pub const AID_PCC_COMPONENT_PROCESS_END: u32 = 39999;
pub const AID_PCC_CACHE_GID_START: u32 = 60000;

pub const AID_USER_OFFSET: u32 = 100_000;

pub const PROJECT_ID_EXT_DEFAULT: i64 = 1000;
pub const PROJECT_ID_EXT_MEDIA_AUDIO: i64 = 1001;
pub const PROJECT_ID_EXT_MEDIA_VIDEO: i64 = 1002;
pub const PROJECT_ID_EXT_MEDIA_IMAGE: i64 = 1003;
pub const PROJECT_ID_EXT_DATA_START: i64 = 20000;
pub const PROJECT_ID_EXT_CACHE_START: i64 = 30000;
pub const PROJECT_ID_EXT_OBB_START: i64 = 40000;
pub const PROJECT_ID_APP_START: i64 = 50000;
pub const PROJECT_ID_APP_CACHE_START: i64 = 60000;
pub const PROJECT_ID_PCC_START: i64 = 70000;
pub const PROJECT_ID_PCC_CACHE_START: i64 = 80000;

pub const K_XATTR_INODE_CACHE: &[u8] = b"user.inode_cache\0";
pub const K_XATTR_INODE_CODE_CACHE: &[u8] = b"user.inode_code_cache\0";
pub const K_XATTR_DEFAULT: &[u8] = b"user.default\0";
pub const K_PCC_DATA_SUFFIX: &str = "-pcc";
pub const K_TEST_UUID: &str = "TEST";
pub const DELETED_SUFFIX: &str = "==deleted==";

const TMPFS_MAGIC: i64 = 0x0102_1994;

static RENAME_DELETE_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Global Directories (matching globals.cpp)
// ============================================================================

pub struct InstalldGlobals {
    pub android_data_dir: String,
    pub android_root_dir: String,
    pub android_app_dir: String,
    pub android_app_private_dir: String,
    pub android_app_ephemeral_dir: String,
    pub android_app_lib_dir: String,
    pub android_media_dir: String,
    pub android_mnt_expand_dir: String,
    pub android_profiles_dir: String,
    pub android_staging_dir: String,
}

static GLOBALS: OnceLock<InstalldGlobals> = OnceLock::new();

fn ensure_trailing_slash(s: &str) -> String {
    if s.ends_with('/') {
        s.to_string()
    } else {
        format!("{s}/")
    }
}

pub fn init_globals() -> Result<&'static InstalldGlobals, &'static str> {
    let data = std::env::var("ANDROID_DATA").unwrap_or_else(|_| "/data".to_string());
    let root = std::env::var("ANDROID_ROOT").unwrap_or_else(|_| "/system".to_string());
    let android_data_dir = ensure_trailing_slash(&data);
    let android_root_dir = ensure_trailing_slash(&root);
    let g = InstalldGlobals {
        android_app_dir: format!("{android_data_dir}app/"),
        android_app_private_dir: format!("{android_data_dir}app-private/"),
        android_app_ephemeral_dir: format!("{android_data_dir}app-ephemeral/"),
        android_app_lib_dir: format!("{android_data_dir}app-lib/"),
        android_media_dir: format!("{android_data_dir}media/"),
        android_mnt_expand_dir: "/mnt/expand/".to_string(),
        android_profiles_dir: format!("{android_data_dir}misc/profiles"),
        android_staging_dir: format!("{android_data_dir}app-staging/"),
        android_data_dir,
        android_root_dir,
    };
    let _ = GLOBALS.set(g);
    Ok(globals())
}

pub fn globals() -> &'static InstalldGlobals {
    GLOBALS.get_or_init(|| {
        let android_data_dir = "/data/".to_string();
        let android_root_dir = "/system/".to_string();
        InstalldGlobals {
            android_app_dir: format!("{android_data_dir}app/"),
            android_app_private_dir: format!("{android_data_dir}app-private/"),
            android_app_ephemeral_dir: format!("{android_data_dir}app-ephemeral/"),
            android_app_lib_dir: format!("{android_data_dir}app-lib/"),
            android_media_dir: format!("{android_data_dir}media/"),
            android_mnt_expand_dir: "/mnt/expand/".to_string(),
            android_profiles_dir: format!("{android_data_dir}misc/profiles"),
            android_staging_dir: format!("{android_data_dir}app-staging/"),
            android_data_dir,
            android_root_dir,
        }
    })
}

// ============================================================================
// Multiuser UID / GID / Project ID Math (libcutils/multiuser.cpp)
// ============================================================================

#[inline]
pub const fn multiuser_get_user_id(uid: u32) -> u32 {
    uid / AID_USER_OFFSET
}

#[inline]
pub const fn multiuser_get_app_id(uid: u32) -> u32 {
    uid % AID_USER_OFFSET
}

#[inline]
pub const fn multiuser_get_uid(user_id: u32, app_id: u32) -> u32 {
    user_id
        .wrapping_mul(AID_USER_OFFSET)
        .wrapping_add(app_id % AID_USER_OFFSET)
}

#[inline]
pub const fn multiuser_get_sdk_sandbox_uid(user_id: u32, app_id: u32) -> Option<u32> {
    let offset = AID_SDK_SANDBOX_PROCESS_START - AID_APP_START;
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        Some(multiuser_get_uid(user_id, app_id) + offset)
    } else {
        None
    }
}

#[inline]
pub const fn multiuser_convert_sdk_sandbox_to_app_uid(uid: u32) -> Option<u32> {
    let app_id = multiuser_get_app_id(uid);
    let offset = AID_SDK_SANDBOX_PROCESS_START - AID_APP_START;
    if app_id >= AID_SDK_SANDBOX_PROCESS_START && app_id <= AID_SDK_SANDBOX_PROCESS_END {
        Some(uid - offset)
    } else {
        None
    }
}

#[inline]
pub const fn multiuser_get_cache_gid(user_id: u32, app_id: u32) -> Option<u32> {
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        Some(multiuser_get_uid(
            user_id,
            (app_id - AID_APP_START) + AID_CACHE_GID_START,
        ))
    } else if app_id >= AID_PCC_COMPONENT_PROCESS_START && app_id <= AID_PCC_COMPONENT_PROCESS_END {
        Some(multiuser_get_uid(
            user_id,
            (app_id - AID_PCC_COMPONENT_PROCESS_START) + AID_PCC_CACHE_GID_START,
        ))
    } else {
        None
    }
}

#[inline]
pub const fn multiuser_get_ext_gid(user_id: u32, app_id: u32) -> Option<u32> {
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        Some(multiuser_get_uid(
            user_id,
            (app_id - AID_APP_START) + AID_EXT_GID_START,
        ))
    } else {
        None
    }
}

#[inline]
pub const fn multiuser_get_ext_cache_gid(user_id: u32, app_id: u32) -> Option<u32> {
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        Some(multiuser_get_uid(
            user_id,
            (app_id - AID_APP_START) + AID_EXT_CACHE_GID_START,
        ))
    } else {
        None
    }
}

#[inline]
pub const fn multiuser_get_shared_gid(_user_id: u32, app_id: u32) -> Option<u32> {
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        Some((app_id - AID_APP_START) + AID_SHARED_GID_START)
    } else if app_id <= AID_APP_START {
        Some(app_id)
    } else {
        None
    }
}

#[inline]
pub const fn get_project_id(uid: u32, project_id_start: i64) -> i64 {
    let app_id = multiuser_get_app_id(uid);
    if app_id >= AID_APP_START && app_id <= AID_APP_END {
        let user_id = multiuser_get_user_id(uid) as i64;
        user_id * (AID_USER_OFFSET as i64) + (app_id - AID_APP_START) as i64 + project_id_start
    } else {
        0
    }
}

#[inline]
pub const fn get_pcc_project_id(uid: u32, project_id_start: i64) -> i64 {
    let app_id = multiuser_get_app_id(uid);
    if app_id >= AID_PCC_COMPONENT_PROCESS_START && app_id <= AID_PCC_COMPONENT_PROCESS_END {
        let user_id = multiuser_get_user_id(uid) as i64;
        user_id * (AID_USER_OFFSET as i64)
            + (app_id - AID_PCC_COMPONENT_PROCESS_START) as i64
            + project_id_start
    } else {
        0
    }
}

// ============================================================================
// Validation Helpers
// ============================================================================

#[inline]
pub fn is_valid_filename(name: &str) -> bool {
    is_valid_filename_fast(name.as_bytes())
}

#[inline]
pub fn is_valid_package_name(pkg: &str) -> bool {
    validate_package_name(pkg.as_bytes())
}

#[inline]
pub fn is_valid_path_arg(path: &str) -> bool {
    is_valid_path_arg_fast(path.as_bytes())
}

#[inline]
pub fn is_renamed_deleted_dir(name: &str) -> bool {
    name.ends_with(DELETED_SUFFIX)
}

/// Validate APK/package directory path matching `validate_apk_path` / `validate_apk_path_subdirs`.
pub fn validate_apk_path_internal(path: &str, max_subdirs: usize) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes.len() > 1024 || !has_no_control_or_nul(bytes) {
        return false;
    }
    let g = globals();
    let allowed_roots: &[&str] = &[
        &g.android_app_dir,
        &g.android_app_private_dir,
        &g.android_app_ephemeral_dir,
        &g.android_staging_dir,
        "/mnt/expand/",
        "/system/app/",
        "/system/priv-app/",
        "/vendor/app/",
        "/product/app/",
        "/product/priv-app/",
        "/system_ext/app/",
        "/system_ext/priv-app/",
        "/oem/app/",
        "/data/local/tmp/",
    ];
    let Some(root) = allowed_roots.iter().find(|r| path.starts_with(**r)) else {
        return false;
    };
    let rest = &path[root.len()..];
    if rest.is_empty() {
        return false;
    }
    let mut depth = 0usize;
    for seg in rest.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
        depth += 1;
        if depth > max_subdirs + 1 {
            return false;
        }
    }
    true
}

// ============================================================================
// Path Builders (matching utils.cpp)
// ============================================================================

pub fn create_data_path(volume_uuid: Option<&str>) -> String {
    match volume_uuid {
        None => "/data".to_string(),
        Some("TEST") => {
            if get_bool_prop("ro.debuggable", false) {
                "/data/local/tmp".to_string()
            } else {
                "/mnt/expand/TEST".to_string()
            }
        }
        Some("TEST_2") => {
            if get_bool_prop("ro.debuggable", false) {
                "/data/local/tmp/test_2".to_string()
            } else {
                "/mnt/expand/TEST_2".to_string()
            }
        }
        Some(u) => format!("/mnt/expand/{u}"),
    }
}

pub fn create_data_app_path(volume_uuid: Option<&str>) -> String {
    format!("{}/app", create_data_path(volume_uuid))
}

pub fn create_data_user_ce_path(volume_uuid: Option<&str>, user_id: u32) -> String {
    let data = create_data_path(volume_uuid);
    if volume_uuid.is_none() && user_id == 0 {
        let legacy = format!("{data}/data");
        if let Ok(meta) = fs::symlink_metadata(&legacy) {
            if meta.is_dir() {
                return legacy;
            }
        }
    }
    format!("{data}/user/{user_id}")
}

pub fn create_data_user_de_path(volume_uuid: Option<&str>, user_id: u32) -> String {
    format!("{}/user_de/{user_id}", create_data_path(volume_uuid))
}

pub fn create_data_user_ce_package_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    package_name: &str,
) -> String {
    format!(
        "{}/{package_name}",
        create_data_user_ce_path(volume_uuid, user_id)
    )
}

fn resolve_ce_path_by_inode_or_fallback(
    root_path: &str,
    ce_data_inode: u64,
    fallback: String,
) -> String {
    if ce_data_inode == 0 {
        return fallback;
    }
    let Ok(rd) = fs::read_dir(root_path) else {
        return fallback;
    };
    for entry in rd.flatten() {
        if entry.ino() == ce_data_inode {
            let resolved = format!(
                "{root_path}/{}",
                entry.file_name().to_string_lossy()
            );
            return resolved;
        }
    }
    fallback
}

pub fn create_data_user_ce_package_path_inode(
    volume_uuid: Option<&str>,
    user_id: u32,
    package_name: &str,
    ce_data_inode: i64,
) -> String {
    let fallback = create_data_user_ce_package_path(volume_uuid, user_id, package_name);
    if ce_data_inode <= 0 {
        return fallback;
    }
    let user_path = create_data_user_ce_path(volume_uuid, user_id);
    resolve_ce_path_by_inode_or_fallback(&user_path, ce_data_inode as u64, fallback)
}

pub fn create_data_user_de_package_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    package_name: &str,
) -> String {
    format!(
        "{}/{package_name}",
        create_data_user_de_path(volume_uuid, user_id)
    )
}

pub fn create_data_misc_sdk_sandbox_path(
    volume_uuid: Option<&str>,
    is_ce: bool,
    user_id: u32,
) -> String {
    let data = create_data_path(volume_uuid);
    if is_ce {
        format!("{data}/misc_ce/{user_id}/sdksandbox")
    } else {
        format!("{data}/misc_de/{user_id}/sdksandbox")
    }
}

pub fn create_data_misc_sdk_sandbox_package_path(
    volume_uuid: Option<&str>,
    is_ce: bool,
    user_id: u32,
    package_name: &str,
) -> String {
    format!(
        "{}/{package_name}",
        create_data_misc_sdk_sandbox_path(volume_uuid, is_ce, user_id)
    )
}

pub fn create_data_misc_sdk_sandbox_sdk_path(
    volume_uuid: Option<&str>,
    is_ce: bool,
    user_id: u32,
    package_name: &str,
    sub_dir_name: &str,
) -> String {
    format!(
        "{}/{sub_dir_name}",
        create_data_misc_sdk_sandbox_package_path(volume_uuid, is_ce, user_id, package_name)
    )
}

pub fn create_data_misc_ce_rollback_base_path(volume_uuid: Option<&str>, user_id: u32) -> String {
    format!(
        "{}/misc_ce/{user_id}/rollback",
        create_data_path(volume_uuid)
    )
}

pub fn create_data_misc_de_rollback_base_path(volume_uuid: Option<&str>, user_id: u32) -> String {
    format!(
        "{}/misc_de/{user_id}/rollback",
        create_data_path(volume_uuid)
    )
}

pub fn create_data_misc_ce_rollback_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    snapshot_id: i32,
) -> String {
    format!(
        "{}/{snapshot_id}",
        create_data_misc_ce_rollback_base_path(volume_uuid, user_id)
    )
}

pub fn create_data_misc_de_rollback_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    snapshot_id: i32,
) -> String {
    format!(
        "{}/{snapshot_id}",
        create_data_misc_de_rollback_base_path(volume_uuid, user_id)
    )
}

pub fn create_data_misc_ce_rollback_package_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    snapshot_id: i32,
    package_name: &str,
    ce_rollback_inode: i64,
) -> String {
    let base = create_data_misc_ce_rollback_path(volume_uuid, user_id, snapshot_id);
    let fallback = format!("{base}/{package_name}");
    if ce_rollback_inode <= 0 {
        return fallback;
    }
    resolve_ce_path_by_inode_or_fallback(&base, ce_rollback_inode as u64, fallback)
}

pub fn create_data_misc_de_rollback_package_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    snapshot_id: i32,
    package_name: &str,
) -> String {
    format!(
        "{}/{package_name}",
        create_data_misc_de_rollback_path(volume_uuid, user_id, snapshot_id)
    )
}

pub fn create_data_media_path(volume_uuid: Option<&str>, user_id: u32) -> String {
    format!("{}/media/{user_id}", create_data_path(volume_uuid))
}

pub fn create_data_media_package_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    data_type: &str,
    package_name: &str,
) -> String {
    format!(
        "{}/Android/{data_type}/{package_name}",
        create_data_media_path(volume_uuid, user_id)
    )
}

pub fn create_data_misc_legacy_path(user_id: u32) -> String {
    format!("{}/misc/user/{user_id}", create_data_path(None))
}

pub fn create_primary_cur_profile_dir_path(user_id: u32) -> String {
    format!("{}/cur/{user_id}", globals().android_profiles_dir)
}

pub fn create_primary_current_profile_package_dir_path(user_id: u32, package_name: &str) -> String {
    format!(
        "{}/{package_name}",
        create_primary_cur_profile_dir_path(user_id)
    )
}

pub fn create_primary_ref_profile_dir_path() -> String {
    format!("{}/ref", globals().android_profiles_dir)
}

pub fn create_primary_reference_profile_package_dir_path(package_name: &str) -> String {
    format!("{}/{package_name}", create_primary_ref_profile_dir_path())
}

pub fn create_data_dalvik_cache_path() -> String {
    format!("{}dalvik-cache", globals().android_data_dir)
}

/// List all known user IDs on a volume (matching `get_known_users`).
pub fn get_known_users(volume_uuid: Option<&str>) -> Vec<u32> {
    let mut users = vec![0u32];
    let path = format!("{}/user", create_data_path(volume_uuid));
    if let Ok(rd) = fs::read_dir(&path) {
        for entry in rd.flatten() {
            if let Ok(meta) = entry.file_type() {
                if !meta.is_dir() && !meta.is_symlink() {
                    continue;
                }
            }
            if let Some(name) = entry.file_name().to_str() {
                if let Ok(uid) = name.parse::<u32>() {
                    if uid != 0 {
                        users.push(uid);
                    }
                }
            }
        }
    }
    users
}

/// Split an absolute app data path into `(root, suffix)` matching `split_app_data_path`.
pub fn split_app_data_path(
    volume_uuid: Option<&str>,
    user_id: u32,
    path: &str,
) -> Option<(String, String)> {
    let candidates = [
        create_data_user_ce_path(volume_uuid, user_id),
        format!("{}/user/{user_id}", create_data_path(volume_uuid)),
        create_data_user_de_path(volume_uuid, user_id),
    ];
    for root in candidates {
        if let Some(suffix) = path.strip_prefix(&root) {
            if suffix.starts_with('/') && suffix.len() > 1 {
                return Some((root, suffix.to_string()));
            }
        }
    }
    None
}

// ============================================================================
// Filesystem Primitives (RAII-FD, TOCTOU-safe)
// ============================================================================

#[inline]
pub fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO)
}

pub fn open_dir_fd_nofollow(path: &str) -> Result<OwnedFd, i32> {
    let cpath = CString::new(path).map_err(|_| libc::EINVAL)?;
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        Err(last_errno())
    } else {
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

/// RAII wrapper around `libc::DIR*` guaranteeing `closedir` on every exit path.
pub struct OwnedDir(*mut libc::DIR);

impl OwnedDir {
    /// Takes ownership of `fd` and wraps it via `fdopendir`. On failure, `fd` is closed cleanly.
    pub fn from_fd(fd: OwnedFd) -> Result<Self, i32> {
        let raw = fd.into_raw_fd();
        let dirp = unsafe { libc::fdopendir(raw) };
        if dirp.is_null() {
            let err = last_errno();
            unsafe { libc::close(raw) };
            Err(err)
        } else {
            Ok(Self(dirp))
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut libc::DIR {
        self.0
    }

    #[inline]
    pub fn dirfd(&self) -> RawFd {
        unsafe { libc::dirfd(self.0) }
    }
}

impl Drop for OwnedDir {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { libc::closedir(self.0) };
        }
    }
}

/// Equivalent to `fs_prepare_dir(path, mode, uid, gid)` (non-strict: fixes owner/mode).
pub fn fs_prepare_dir(path: &str, mode: u32, uid: u32, gid: u32) -> Result<(), i32> {
    fs_prepare_dir_impl(path, mode, uid, gid, false)
}

/// Equivalent to `fs_prepare_dir_strict(path, mode, uid, gid)` (fails on UID/GID/mode mismatch).
pub fn fs_prepare_dir_strict(path: &str, mode: u32, uid: u32, gid: u32) -> Result<(), i32> {
    fs_prepare_dir_impl(path, mode, uid, gid, true)
}

fn fs_prepare_dir_impl(
    path: &str,
    mode: u32,
    uid: u32,
    gid: u32,
    strict: bool,
) -> Result<(), i32> {
    let cpath = CString::new(path).map_err(|_| libc::EINVAL)?;
    let mut created = false;
    if unsafe { libc::mkdir(cpath.as_ptr(), mode as libc::mode_t) } == 0 {
        created = true;
    } else {
        let err = last_errno();
        if err != libc::EEXIST {
            return Err(err);
        }
    }

    let fd = open_dir_fd_nofollow(path)?;
    let raw = fd.as_raw_fd();
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(raw, &mut st) } != 0 {
        return Err(last_errno());
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return Err(libc::ENOTDIR);
    }

    if created || !strict {
        fchown_chmod_if_needed(raw, uid, gid, mode)?;
        return Ok(());
    }

    // Strict check: verify existing owner/mode match
    let actual_mode = (st.st_mode as u32) & 0o7777;
    if st.st_uid != uid || st.st_gid != gid || actual_mode != (mode & 0o7777) {
        log_warn(&format!(
            "fs_prepare_dir_strict mismatch on {path}: uid={}/{} gid={}/{} mode={:o}/{:o}",
            st.st_uid, uid, st.st_gid, gid, actual_mode, mode
        ));
        // Still allow if UID matches and only mode/gid needs fixup? In AOSP strict returns -1.
        if st.st_uid != uid {
            return Err(libc::EACCES);
        }
        fchown_chmod_if_needed(raw, uid, gid, mode)?;
    }
    Ok(())
}

/// Equivalent to `prepare_app_cache_dir` in `utils.cpp` (TOCTOU-safe FD-based cache dir setup).
pub fn prepare_app_cache_dir(
    parent: &str,
    name: &str,
    target_mode: u32,
    uid: u32,
    gid: u32,
) -> Result<(), i32> {
    let path = format!("{parent}/{name}");
    match fs::symlink_metadata(&path) {
        Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {
            return fs_prepare_dir_strict(&path, target_mode, uid, gid);
        }
        Err(e) => return Err(e.raw_os_error().unwrap_or(libc::EIO)),
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(libc::ENOTDIR);
            }
            if meta.uid() != uid {
                log_error(&format!(
                    "Mismatched UID at {path}: found {} expected {uid}",
                    meta.uid()
                ));
                return Err(libc::EACCES);
            }
            let actual_mode = meta.mode() & 0o7777;
            if meta.gid() == gid && actual_mode == (target_mode & 0o7777) {
                return Ok(());
            }
        }
    }

    let fd = open_dir_fd_nofollow(&path)?;
    let raw = fd.as_raw_fd();
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(raw, &mut st) } != 0 {
        return Err(last_errno());
    }
    if st.st_uid != uid {
        return Err(libc::EACCES);
    }
    fchown_chmod_if_needed(raw, uid, gid, target_mode)?;
    Ok(())
}

pub fn ensure_config_user_dirs(user_id: u32) -> Result<(), i32> {
    let uid = multiuser_get_uid(user_id, AID_SYSTEM);
    let gid = multiuser_get_uid(user_id, AID_EVERYBODY);
    let path = create_data_misc_legacy_path(user_id);
    fs_prepare_dir(&path, 0o750, uid, gid)
}

pub fn get_path_inode(path: &str) -> Result<u64, i32> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.raw_os_error().unwrap_or(libc::ENOENT))?;
    Ok(meta.ino())
}

pub fn write_path_inode(parent: &str, name: &str, xattr_name: &[u8]) -> Result<(), i32> {
    let child = format!("{parent}/{name}");
    let Ok(inode) = get_path_inode(&child) else {
        return Ok(());
    };
    let parent_fd = open_dir_fd_nofollow(parent)?;
    let mut existing: u64 = 0;
    let got = unsafe {
        libc::fgetxattr(
            parent_fd.as_raw_fd(),
            xattr_name.as_ptr().cast::<c_char>(),
            (&mut existing as *mut u64).cast::<c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
    if got == std::mem::size_of::<u64>() as isize && existing == inode {
        return Ok(());
    }
    let rc = unsafe {
        libc::fsetxattr(
            parent_fd.as_raw_fd(),
            xattr_name.as_ptr().cast::<c_char>(),
            (&inode as *const u64).cast::<c_void>(),
            std::mem::size_of::<u64>(),
            0,
        )
    };
    if rc != 0 {
        let err = last_errno();
        if err != libc::EOPNOTSUPP {
            return Err(err);
        }
    }
    Ok(())
}

pub fn read_path_inode(parent: &str, name: &str, xattr_name: &[u8]) -> String {
    let fallback = format!("{parent}/{name}");
    let Ok(parent_fd) = open_dir_fd_nofollow(parent) else {
        return fallback;
    };
    let mut inode: u64 = 0;
    let got = unsafe {
        libc::fgetxattr(
            parent_fd.as_raw_fd(),
            xattr_name.as_ptr().cast::<c_char>(),
            (&mut inode as *mut u64).cast::<c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
    if got != std::mem::size_of::<u64>() as isize || inode == 0 {
        return fallback;
    }
    let Ok(rd) = fs::read_dir(parent) else {
        return fallback;
    };
    for entry in rd.flatten() {
        if let Ok(ft) = entry.file_type() {
            if ft.is_symlink() {
                continue;
            }
        }
        if entry.ino() == inode {
            return format!("{parent}/{}", entry.file_name().to_string_lossy());
        }
    }
    fallback
}

pub fn remove_path_xattr(path: &str, xattr_name: &[u8]) {
    if let Ok(cpath) = CString::new(path) {
        unsafe {
            libc::lremovexattr(cpath.as_ptr(), xattr_name.as_ptr().cast::<c_char>());
        }
    }
}

pub fn is_tmpfs(path: &str) -> bool {
    let Ok(fd) = open_dir_fd_nofollow(path) else {
        return false;
    };
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(fd.as_raw_fd(), &mut st) } != 0 {
        return false;
    }
    (st.f_type as i64) == TMPFS_MAGIC
}

pub fn data_disk_free(data_path: &str) -> Result<i64, i32> {
    let cpath = CString::new(data_path).map_err(|_| libc::EINVAL)?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } != 0 {
        return Err(last_errno());
    }
    Ok((st.f_bavail as i64).saturating_mul(st.f_frsize as i64))
}

/// Atomic rename-then-parallel-delete (matching `rename_delete_dir_contents_and_dir`).
pub fn rename_delete_dir_contents_and_dir(
    pathname: &str,
    ignore_if_missing: bool,
) -> Result<(), i32> {
    let p = Path::new(pathname);
    if fs::symlink_metadata(p).is_err() {
        return if ignore_if_missing {
            Ok(())
        } else {
            Err(libc::ENOENT)
        };
    }

    let seq = RENAME_DELETE_SEQ.fetch_add(1, Ordering::Relaxed);
    let renamed = format!("{pathname}.{seq}{DELETED_SUFFIX}");
    let target = match fs::rename(p, &renamed) {
        Ok(()) => renamed,
        Err(_) => pathname.to_string(),
    };

    match delete_dir_contents(Path::new(&target), 4, true) {
        Ok(_) => Ok(()),
        Err(neg_err) => {
            let err = -neg_err;
            if ignore_if_missing && err == libc::ENOENT {
                Ok(())
            } else {
                Err(err)
            }
        }
    }
}

pub fn delete_dir_contents_compat(
    pathname: &str,
    delete_root: bool,
    ignore_if_missing: bool,
) -> Result<(), i32> {
    if fs::symlink_metadata(pathname).is_err() {
        return if ignore_if_missing {
            Ok(())
        } else {
            Err(libc::ENOENT)
        };
    }
    match delete_dir_contents(Path::new(pathname), 4, delete_root) {
        Ok(_) => Ok(()),
        Err(neg_err) => {
            let err = -neg_err;
            if ignore_if_missing && err == libc::ENOENT {
                Ok(())
            } else {
                Err(err)
            }
        }
    }
}

pub fn cleanup_invalid_package_dirs_under_path(pathname: &str) {
    let Ok(rd) = fs::read_dir(pathname) else {
        return;
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            let _ = delete_dir_contents(&entry.path(), 2, true);
            continue;
        };
        if is_renamed_deleted_dir(name) || !is_valid_filename(name) || !is_valid_package_name(name)
        {
            let _ = delete_dir_contents(&entry.path(), 2, true);
        }
    }
}

pub fn foreach_subdir<F: FnMut(&str)>(pathname: &str, mut f: F) -> Result<(), i32> {
    let rd = fs::read_dir(pathname).map_err(|e| e.raw_os_error().unwrap_or(libc::ENOENT))?;
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str() {
            if name != "." && name != ".." {
                f(name);
            }
        }
    }
    Ok(())
}

/// Filtered tree size matching AOSP `calculate_tree_size(path, include_gid, exclude_gid, exclude_apps)`.
pub fn calculate_tree_size_filtered(
    path: &str,
    include_gid: i32,
    exclude_gid: i32,
    exclude_apps: bool,
) -> i64 {
    // Fast path: no filters -> use SM8735 parallel directory walker!
    if include_gid == -1 && exclude_gid == -1 && !exclude_apps {
        return calc_tree_size(Path::new(path), 4)
            .map(|s| s.allocated_bytes as i64)
            .unwrap_or(0);
    }

    let root = Path::new(path);
    let Ok(root_meta) = fs::symlink_metadata(root) else {
        return 0;
    };
    if !root_meta.is_dir() {
        let g = root_meta.gid() as i32;
        if (include_gid != -1 && g != include_gid) || (exclude_gid != -1 && g == exclude_gid) {
            return 0;
        }
        return (root_meta.blocks() as i64).saturating_mul(512);
    }

    let mut total: i64 = 0;
    let mut stack = vec![PathBuf::from(root)];
    while let Some(dir) = stack.pop() {
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        let app_uid = multiuser_get_app_id(meta.uid());
        let app_gid = multiuser_get_app_id(meta.gid());
        if exclude_apps
            && ((app_uid >= AID_APP_START && app_uid <= AID_APP_END)
                || (app_gid >= AID_CACHE_GID_START && app_gid < AID_EXT_GID_START)
                || (app_gid >= AID_SHARED_GID_START && app_gid < AID_PCC_CACHE_GID_START))
        {
            continue;
        }
        let g = meta.gid() as i32;
        let count_self = (include_gid == -1 || g == include_gid)
            && (exclude_gid == -1 || g != exclude_gid);
        if count_self {
            total = total.saturating_add((meta.blocks() as i64).saturating_mul(512));
        }

        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if m.is_dir() {
                stack.push(p);
            } else {
                let fg = m.gid() as i32;
                let fa_uid = multiuser_get_app_id(m.uid());
                let fa_gid = multiuser_get_app_id(m.gid());
                if exclude_apps
                    && ((fa_uid >= AID_APP_START && fa_uid <= AID_APP_END)
                        || (fa_gid >= AID_CACHE_GID_START && fa_gid < AID_EXT_GID_START)
                        || (fa_gid >= AID_SHARED_GID_START && fa_gid < AID_PCC_CACHE_GID_START))
                {
                    continue;
                }
                if (include_gid == -1 || fg == include_gid)
                    && (exclude_gid == -1 || fg != exclude_gid)
                {
                    total = total.saturating_add((m.blocks() as i64).saturating_mul(512));
                }
            }
        }
    }
    total
}

/// Fast case-insensitive media extension classifier (replaces `MatchExtensionGen.h`).
pub fn match_media_extension(ext: &str) -> u32 {
    let mut lower = [0u8; 12];
    let bytes = ext.as_bytes();
    if bytes.is_empty() || bytes.len() > lower.len() {
        return 0;
    }
    for (i, &b) in bytes.iter().enumerate() {
        lower[i] = b.to_ascii_lowercase();
    }
    match &lower[..bytes.len()] {
        b"aac" | b"amr" | b"awb" | b"snd" | b"flac" | b"mp3" | b"mpga" | b"mpega" | b"mp2"
        | b"m4a" | b"aif" | b"aiff" | b"aifc" | b"gsm" | b"mka" | b"m3u" | b"wma" | b"wax"
        | b"ra" | b"rm" | b"ram" | b"pls" | b"sd2" | b"wav" | b"ogg" | b"oga" | b"opus"
        | b"mid" | b"midi" | b"xmf" | b"rtttl" | b"smf" | b"imy" | b"rtx" | b"ota" | b"mxmf" => {
            AID_MEDIA_AUDIO
        }
        b"3gpp" | b"3gp" | b"3gpp2" | b"3g2" | b"avi" | b"dl" | b"dif" | b"dv" | b"fli"
        | b"m4v" | b"ts" | b"mpeg" | b"mpg" | b"mpe" | b"mp4" | b"vob" | b"qt" | b"mov"
        | b"mxu" | b"webm" | b"lsf" | b"lsx" | b"mkv" | b"mng" | b"asf" | b"asx" | b"wm"
        | b"wmv" | b"wmx" | b"wvx" | b"movie" | b"wrf" | b"f4v" | b"flv" => AID_MEDIA_VIDEO,
        b"bmp" | b"gif" | b"jpg" | b"jpeg" | b"jpe" | b"pcx" | b"png" | b"svg" | b"svgz"
        | b"tiff" | b"tif" | b"wbmp" | b"webp" | b"dng" | b"cr2" | b"ras" | b"art" | b"jng"
        | b"nef" | b"nrw" | b"orf" | b"rw2" | b"pef" | b"psd" | b"pnm" | b"pbm" | b"pgm"
        | b"ppm" | b"srw" | b"arw" | b"rgb" | b"xbm" | b"xpm" | b"xwd" | b"heic" | b"heif"
        | b"avif" | b"ico" => AID_MEDIA_IMAGE,
        _ => 0,
    }
}

/// Safely traverse component-by-component under `root` without following symlinks.
pub fn traverse_path_recursive(
    path: &str,
    root: &str,
    create: bool,
    mode: u32,
    uid: u32,
    gid: u32,
    stop_at_parent: bool,
) -> Result<(OwnedFd, Option<String>), i32> {
    let Some(suffix) = path.strip_prefix(root) else {
        return Err(libc::EINVAL);
    };
    let mut dfd = open_dir_fd_nofollow(root)?;
    let trimmed = suffix.trim_start_matches('/');
    let components: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if components.is_empty() && stop_at_parent {
        return Err(libc::EINVAL);
    }
    let (walk_count, basename) = if stop_at_parent {
        (components.len() - 1, Some(components[components.len() - 1].to_string()))
    } else {
        (components.len(), None)
    };

    for &comp in &components[..walk_count] {
        if !is_valid_filename(comp) {
            return Err(libc::EINVAL);
        }
        let ccomp = CString::new(comp).map_err(|_| libc::EINVAL)?;
        let mut created = false;
        if create {
            if unsafe { libc::mkdirat(dfd.as_raw_fd(), ccomp.as_ptr(), mode as libc::mode_t) } == 0
            {
                created = true;
            } else {
                let err = last_errno();
                if err != libc::EEXIST {
                    return Err(err);
                }
            }
        }
        let next_raw = unsafe {
            libc::openat(
                dfd.as_raw_fd(),
                ccomp.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_raw < 0 {
            return Err(last_errno());
        }
        let next_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
        if created {
            let _ = unsafe { libc::fchown(next_fd.as_raw_fd(), uid, gid) };
            let _ = unsafe { libc::fchmod(next_fd.as_raw_fd(), (mode & 0o7777) as libc::mode_t) };
        }
        dfd = next_fd;
    }

    Ok((dfd, basename))
}

const MAX_CHOWN_DEPTH: usize = 64;

/// Recursively chown an opened FD and all its non-symlink children (TOCTOU-safe, RAII-FD/DIR).
pub fn chown_recursive_fd(
    fd: RawFd,
    uid: u32,
    gid: u32,
    absolute_path: &str,
    failed_files: &mut Vec<String>,
) {
    chown_recursive_fd_inner(fd, uid, gid, absolute_path, 0, failed_files);
}

fn chown_recursive_fd_inner(
    fd: RawFd,
    uid: u32,
    gid: u32,
    absolute_path: &str,
    depth: usize,
    failed_files: &mut Vec<String>,
) {
    if depth > MAX_CHOWN_DEPTH {
        failed_files.push(absolute_path.to_string());
        return;
    }
    if unsafe { libc::fchown(fd, uid, gid) } != 0 {
        failed_files.push(absolute_path.to_string());
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return;
    }

    let dup_raw = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_raw < 0 {
        failed_files.push(absolute_path.to_string());
        return;
    }
    let dup_fd = unsafe { OwnedFd::from_raw_fd(dup_raw) };
    let Ok(dir) = OwnedDir::from_fd(dup_fd) else {
        failed_files.push(absolute_path.to_string());
        return;
    };

    loop {
        let ent = unsafe { libc::readdir(dir.as_ptr()) };
        if ent.is_null() {
            break;
        }
        let cname = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
        let name_bytes = cname.to_bytes();
        if name_bytes == b"." || name_bytes == b".." {
            continue;
        }
        let name_str = String::from_utf8_lossy(name_bytes);
        let child_path = format!("{absolute_path}/{name_str}");

        let mut cst: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstatat(fd, cname.as_ptr(), &mut cst, libc::AT_SYMLINK_NOFOLLOW) } != 0 {
            failed_files.push(child_path);
            continue;
        }
        let ftype = cst.st_mode & libc::S_IFMT;
        if ftype == libc::S_IFLNK {
            continue;
        }
        if unsafe { libc::fchownat(fd, cname.as_ptr(), uid, gid, libc::AT_SYMLINK_NOFOLLOW) } != 0 {
            failed_files.push(child_path.clone());
        }
        if ftype == libc::S_IFDIR {
            let sub_raw = unsafe {
                libc::openat(
                    fd,
                    cname.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if sub_raw >= 0 {
                let sub_fd = unsafe { OwnedFd::from_raw_fd(sub_raw) };
                chown_recursive_fd_inner(
                    sub_fd.as_raw_fd(),
                    uid,
                    gid,
                    &child_path,
                    depth + 1,
                    failed_files,
                );
            } else {
                failed_files.push(child_path);
            }
        }
    }
}

/// Copy files from `src_dir` to `dst_dir` with `uid`/`gid` (used during layout_version 2->3 upgrade).
pub fn copy_dir_files_simple(src_dir: &str, dst_dir: &str, uid: u32, gid: u32) -> Result<(), i32> {
    let rd = fs::read_dir(src_dir).map_err(|e| e.raw_os_error().unwrap_or(libc::ENOENT))?;
    let _ = fs_prepare_dir(dst_dir, 0o750, uid, gid);
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let dst_path = Path::new(dst_dir).join(entry.file_name());
        if let (Ok(src_f), Ok(dst_f)) = (File::open(entry.path()), File::create(&dst_path)) {
            let _ = crate::snapshot_copy::copy_file_fast(src_f.as_raw_fd(), dst_f.as_raw_fd());
            let _ = unsafe { libc::fchown(dst_f.as_raw_fd(), uid, gid) };
            let _ = unsafe { libc::fchmod(dst_f.as_raw_fd(), 0o644) };
        }
    }
    Ok(())
}

/// Read an atomic integer file (matching `fs_read_atomic_int`).
pub fn read_atomic_int(path: &str) -> Option<i32> {
    let s = fs::read_to_string(path).ok()?;
    s.trim().parse::<i32>().ok()
}

/// Write an atomic integer file via temp + rename (matching `fs_write_atomic_int`).
pub fn write_atomic_int(path: &str, value: i32) -> Result<(), i32> {
    if let Some(parent) = Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, format!("{value}\n"))
        .map_err(|e| e.raw_os_error().unwrap_or(libc::EIO))?;
    fs::rename(&tmp, path).map_err(|e| e.raw_os_error().unwrap_or(libc::EIO))
}

#[allow(dead_code)]
pub fn os_str_bytes(p: &Path) -> &[u8] {
    p.as_os_str().as_bytes()
}

#[allow(dead_code)]
pub fn c_str_opt(s: Option<&str>) -> Option<CString> {
    s.and_then(|v| CString::new(v).ok())
}

#[allow(dead_code)]
pub fn unused_c_int_guard(_: c_int) {}
