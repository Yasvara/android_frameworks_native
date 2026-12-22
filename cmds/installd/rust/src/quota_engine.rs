//! Fast Android storage quota accounting engine for AOSP `installd` (`libinstalld_rs`).
//!
//! Mirrors AOSP `QuotaUtils.cpp` using Linux `quotactl(2)` directly over `std` with
//! zero external crate dependencies, zero-allocation `/proc/mounts` scanning, and
//! concurrent lock-light device lookups backed by `RwLock` + LSE-friendly `AtomicU64`.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString, OsStr};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Error};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

pub const DEFAULT_MOUNTS_PATH: &str = "/proc/mounts";
pub const USRQUOTA: u32 = 0;
pub const GRPQUOTA: u32 = 1;
pub const PRJQUOTA: u32 = 2;
pub const Q_GETQUOTA: u32 = 0x0080_0007;

const EPERM: i32 = 1;
const ESRCH: i32 = 3;
const ENOSYS: i32 = 38;
const MAX_QUOTA_DEVICES: usize = 1024;

#[inline]
pub const fn qcmd(cmd: u32, quota_type: u32) -> c_int {
    ((cmd << 8) | (quota_type & 0x00ff)) as c_int
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IfDqblk {
    pub dqb_bhardlimit: u64,
    pub dqb_bsoftlimit: u64,
    pub dqb_curspace: u64,
    pub dqb_ihardlimit: u64,
    pub dqb_isoftlimit: u64,
    pub dqb_curinodes: u64,
    pub dqb_btime: u64,
    pub dqb_itime: u64,
    pub dqb_valid: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<IfDqblk>() == 72);

extern "C" {
    fn quotactl(cmd: c_int, special: *const c_char, id: c_int, addr: *mut c_void) -> c_int;
}

#[inline]
pub fn get_occupied_space(quota_type: u32, device_cstr: &CStr, id: u32) -> i64 {
    let mut dq = IfDqblk::default();
    let cmd = qcmd(Q_GETQUOTA, quota_type);
    let rc = unsafe {
        quotactl(
            cmd,
            device_cstr.as_ptr(),
            id as c_int,
            (&mut dq as *mut IfDqblk).cast::<c_void>(),
        )
    };
    if rc != 0 {
        let errno = Error::last_os_error().raw_os_error().unwrap_or(0);
        return match errno {
            ESRCH | ENOSYS | EPERM => -1,
            _ => -1,
        };
    }
    dq.dqb_curspace as i64
}

pub struct QuotaDeviceCache {
    devices: RwLock<HashMap<u64, CString>>,
    generation: AtomicU64,
}

impl Default for QuotaDeviceCache {
    fn default() -> Self {
        Self::new()
    }
}

impl QuotaDeviceCache {
    pub fn new() -> Self {
        Self {
            devices: RwLock::new(HashMap::new()),
            generation: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn len(&self) -> usize {
        self.devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_device(&self, dev_id: u64) -> Option<CString> {
        let guard = self.devices.read().unwrap_or_else(|e| e.into_inner());
        guard.get(&dev_id).cloned()
    }

    pub fn refresh_mounts(&self, mounts_path: Option<&Path>) -> usize {
        let path = mounts_path.unwrap_or_else(|| Path::new(DEFAULT_MOUNTS_PATH));
        let Ok(file) = File::open(path) else {
            return 0;
        };

        let mut reader = BufReader::with_capacity(8192, file);
        let mut line_buf = Vec::with_capacity(256);
        let mut unescape_buf = Vec::with_capacity(256);
        let mut new_map: HashMap<u64, CString> = HashMap::new();

        loop {
            line_buf.clear();
            match reader.read_until(b'\n', &mut line_buf) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = trim_line_end(&line_buf);
                    if trimmed.is_empty() || trimmed[0] == b'#' {
                        continue;
                    }
                    let Some((device, mount_point, fs_type)) = split_mount_fields(trimmed) else {
                        continue;
                    };
                    if !is_supported_quota_fs(fs_type) || !is_block_device(device) {
                        continue;
                    }

                    let resolved_mount = unescape_mount_path(mount_point, &mut unescape_buf);
                    let mount_os = OsStr::from_bytes(resolved_mount);
                    let Ok(meta) = fs::metadata(Path::new(mount_os)) else {
                        continue;
                    };

                    let dev_id = meta.dev();
                    if new_map.len() < MAX_QUOTA_DEVICES {
                        if let std::collections::hash_map::Entry::Vacant(slot) =
                            new_map.entry(dev_id)
                        {
                            if let Ok(dev_cstr) = CString::new(device) {
                                slot.insert(dev_cstr);
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        }

        let count = new_map.len();
        {
            let mut guard = self.devices.write().unwrap_or_else(|e| e.into_inner());
            *guard = new_map;
        }
        self.generation.fetch_add(1, Ordering::Release);
        count
    }

    #[inline]
    pub fn get_space_for_dev(&self, quota_type: u32, dev_id: u64, id: u32) -> i64 {
        let guard = self.devices.read().unwrap_or_else(|e| e.into_inner());
        let Some(dev_cstr) = guard.get(&dev_id) else {
            return -1;
        };
        get_occupied_space(quota_type, dev_cstr.as_c_str(), id)
    }

    #[inline]
    pub fn get_uid_space(&self, dev_id: u64, uid: u32) -> i64 {
        self.get_space_for_dev(USRQUOTA, dev_id, uid)
    }

    #[inline]
    pub fn get_gid_space(&self, dev_id: u64, gid: u32) -> i64 {
        self.get_space_for_dev(GRPQUOTA, dev_id, gid)
    }

    #[inline]
    pub fn get_project_space(&self, dev_id: u64, proj_id: u32) -> i64 {
        self.get_space_for_dev(PRJQUOTA, dev_id, proj_id)
    }

    #[inline]
    pub fn get_space_for_path(&self, quota_type: u32, mount_path: &Path, id: u32) -> i64 {
        let Ok(meta) = fs::metadata(mount_path) else {
            return -1;
        };
        self.get_space_for_dev(quota_type, meta.dev(), id)
    }
}

#[inline]
fn trim_line_end(mut line: &[u8]) -> &[u8] {
    while let Some(&last) = line.last() {
        if last == b'\n' || last == b'\r' {
            line = &line[..line.len() - 1];
        } else {
            break;
        }
    }
    line
}

#[inline]
fn split_mount_fields(line: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let mut iter = line
        .split(|&b| b == b' ' || b == b'\t')
        .filter(|field| !field.is_empty());
    let device = iter.next()?;
    let mount_point = iter.next()?;
    let fs_type = iter.next()?;
    Some((device, mount_point, fs_type))
}

#[inline]
fn is_supported_quota_fs(fs_type: &[u8]) -> bool {
    matches!(fs_type, b"ext4" | b"f2fs" | b"sdcardfs" | b"fuse")
}

#[inline]
fn is_block_device(device: &[u8]) -> bool {
    device.starts_with(b"/dev/") && !device.contains(&0)
}

fn unescape_mount_path<'a>(raw: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    if !raw.contains(&b'\\') {
        return raw;
    }
    scratch.clear();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 3 < raw.len() {
            let d0 = raw[i + 1];
            let d1 = raw[i + 2];
            let d2 = raw[i + 3];
            if (b'0'..=b'3').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let byte = ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                scratch.push(byte);
                i += 4;
                continue;
            }
        }
        scratch.push(raw[i]);
        i += 1;
    }
    scratch.as_slice()
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_cache_new() -> *mut QuotaDeviceCache {
    Box::into_raw(Box::new(QuotaDeviceCache::new()))
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_cache_free(ptr: *mut QuotaDeviceCache) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_refresh_mounts(
    ptr: *mut QuotaDeviceCache,
    mounts_path_ptr: *const u8,
    mounts_path_len: usize,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    let cache = unsafe { &*ptr };
    if mounts_path_ptr.is_null() || mounts_path_len == 0 {
        cache.refresh_mounts(None)
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(mounts_path_ptr, mounts_path_len) };
        let path = Path::new(OsStr::from_bytes(bytes));
        cache.refresh_mounts(Some(path))
    }
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_get_uid_space(
    ptr: *const QuotaDeviceCache,
    dev_id: u64,
    uid: u32,
) -> i64 {
    if ptr.is_null() {
        return -1;
    }
    unsafe { &*ptr }.get_uid_space(dev_id, uid)
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_get_gid_space(
    ptr: *const QuotaDeviceCache,
    dev_id: u64,
    gid: u32,
) -> i64 {
    if ptr.is_null() {
        return -1;
    }
    unsafe { &*ptr }.get_gid_space(dev_id, gid)
}

#[no_mangle]
pub extern "C" fn installd_rs_quota_get_project_space(
    ptr: *const QuotaDeviceCache,
    dev_id: u64,
    proj_id: u32,
) -> i64 {
    if ptr.is_null() {
        return -1;
    }
    unsafe { &*ptr }.get_project_space(dev_id, proj_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::mem::{align_of, size_of};
    use std::ptr;

    #[test]
    fn if_dqblk_layout_is_exact_72_bytes() {
        assert_eq!(size_of::<IfDqblk>(), 72);
        assert_eq!(align_of::<IfDqblk>(), 8);
    }

    #[test]
    fn qcmd_macro_math_matches_linux_quota_header() {
        assert_eq!(qcmd(Q_GETQUOTA, USRQUOTA), 0x8000_0700_u32 as c_int);
        assert_eq!(qcmd(Q_GETQUOTA, GRPQUOTA), 0x8000_0701_u32 as c_int);
        assert_eq!(qcmd(Q_GETQUOTA, PRJQUOTA), 0x8000_0702_u32 as c_int);
    }

    #[test]
    fn mock_mounts_file_parsing_and_ffi_safety() {
        let base = std::env::temp_dir().join(format!("installd_rs_quota_test_{}", std::process::id()));
        let mount_dir = base.join("mock mount");
        fs::create_dir_all(&mount_dir).unwrap();
        let expected_dev_id = fs::metadata(&mount_dir).unwrap().dev();
        let escaped_mount = mount_dir.to_str().unwrap().replace(' ', "\\040");
        let mounts_file = base.join("mock_mounts");
        {
            let mut f = File::create(&mounts_file).unwrap();
            writeln!(f, "tmpfs /dev tmpfs rw 0 0").unwrap();
            writeln!(f, "/dev/block/dm-42 {escaped_mount} f2fs rw,lazytime 0 0").unwrap();
        }
        let cache = QuotaDeviceCache::new();
        assert_eq!(cache.refresh_mounts(Some(&mounts_file)), 1);
        assert_eq!(cache.generation(), 1);
        assert_eq!(
            cache.get_device(expected_dev_id).unwrap().as_c_str(),
            CStr::from_bytes_with_nul(b"/dev/block/dm-42\0").unwrap()
        );
        assert_eq!(installd_rs_quota_get_uid_space(ptr::null(), 0, 1000), -1);
        let _ = fs::remove_dir_all(&base);
    }
}
