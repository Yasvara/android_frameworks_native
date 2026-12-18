//! Native F2FS & ext4 `ioctl` engine for AOSP `installd` (`libinstalld_rs`).
//!
//! Designed to synergize with Yasvara OS `padat` F2FS transparent compression
//! on Poco F7 (SM8735). Pure `std` + `extern "C"` `ioctl` with zero external
//! crate dependencies.

use std::io;
use std::os::raw::{c_int, c_long, c_ulong};
use std::slice;

pub const FS_IOC_GETFLAGS: c_ulong = 0x8008_6601;
pub const FS_IOC_SETFLAGS: c_ulong = 0x4008_6602;
pub const FS_IOC_FSGETXATTR: c_ulong = 0x801c_581f;
pub const FS_IOC_FSSETXATTR: c_ulong = 0x401c_5820;

pub const F2FS_IOC_GET_COMPRESS_BLOCKS: c_ulong = 0x8008_f511;
pub const F2FS_IOC_RELEASE_COMPRESS_BLOCKS: c_ulong = 0x8008_f512;
pub const F2FS_IOC_RESERVE_COMPRESS_BLOCKS: c_ulong = 0x8008_f513;
pub const F2FS_IOC_GET_COMPRESS_OPTION: c_ulong = 0x8002_f515;
pub const F2FS_IOC_SET_COMPRESS_OPTION: c_ulong = 0x4002_f516;
pub const F2FS_IOC_DECOMPRESS_FILE: c_ulong = 0x0000_f517;
pub const F2FS_IOC_COMPRESS_FILE: c_ulong = 0x0000_f518;

pub const FS_COMPR_FL: u32 = 0x0000_0004;
pub const FS_IMMUTABLE_FL: u32 = 0x0000_0010;
pub const FS_NOCOMP_FL: u32 = 0x0000_0400;
pub const FS_VERITY_FL: u32 = 0x0010_0000;
pub const FS_XFLAG_PROJINHERIT: u32 = 0x0000_0200;

pub const F2FS_COMPRESS_LZO: u8 = 0;
pub const F2FS_COMPRESS_LZ4: u8 = 1;
pub const F2FS_COMPRESS_ZSTD: u8 = 2;
pub const F2FS_COMPRESS_LZORLE: u8 = 3;

pub const F2FS_MIN_LOG_CLUSTER_SIZE: u8 = 2;
pub const F2FS_MAX_LOG_CLUSTER_SIZE: u8 = 8;

pub const EBADF: i32 = 9;
pub const EINVAL: i32 = 22;
pub const ENOTTY: i32 = 25;
pub const EOPNOTSUPP: i32 = 95;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FsxAttr {
    pub fsx_xflags: u32,
    pub fsx_extsize: u32,
    pub fsx_nextents: u32,
    pub fsx_projid: u32,
    pub fsx_cowextsize: u32,
    pub fsx_pad: [u8; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct F2fsCompOption {
    pub algorithm: u8,
    pub log_cluster_size: u8,
}

impl F2fsCompOption {
    #[inline]
    pub const fn new(algorithm: u8, log_cluster_size: u8) -> Option<Self> {
        let opt = Self {
            algorithm,
            log_cluster_size,
        };
        if opt.is_valid() {
            Some(opt)
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.algorithm <= F2FS_COMPRESS_LZORLE
            && self.log_cluster_size >= F2FS_MIN_LOG_CLUSTER_SIZE
            && self.log_cluster_size <= F2FS_MAX_LOG_CLUSTER_SIZE
    }
}

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

#[inline]
fn last_neg_errno() -> i32 {
    match io::Error::last_os_error().raw_os_error() {
        Some(err) if err > 0 => -err,
        Some(err) if err < 0 => err,
        _ => -EINVAL,
    }
}

#[inline]
pub const fn is_unsupported_fs_err(rc: i32) -> bool {
    rc == -ENOTTY || rc == -EOPNOTSUPP
}

const INCOMPRESSIBLE_EXTS: &[&[u8]] = &[
    b".apk", b".zip", b".jar", b".gz", b".zst", b".xz", b".bz2", b".lz4", b".webp", b".png",
    b".jpg", b".jpeg", b".heic", b".avif", b".mp4", b".mkv", b".webm", b".mp3", b".aac", b".ogg",
    b".opus", b".flac", b".woff2",
];

const COMPRESSIBLE_EXTS: &[&[u8]] = &[
    b".odex", b".vdex", b".art", b".so", b".dex", b".db", b".db-wal", b".xml", b".json", b".txt",
    b".log", b".pb", b".prof", b".cfg", b".conf",
];

#[inline]
fn ends_with_ignore_ascii_case(haystack: &[u8], suffix: &[u8]) -> bool {
    if haystack.len() < suffix.len() {
        return false;
    }
    let start = haystack.len() - suffix.len();
    haystack[start..].eq_ignore_ascii_case(suffix)
}

pub fn is_compressible_ext(name: &[u8]) -> bool {
    if name.len() < 3 {
        return false;
    }
    for &ext in INCOMPRESSIBLE_EXTS {
        if ends_with_ignore_ascii_case(name, ext) {
            return false;
        }
    }
    for &ext in COMPRESSIBLE_EXTS {
        if ends_with_ignore_ascii_case(name, ext) {
            return true;
        }
    }
    false
}

pub fn f2fs_set_compress(fd: i32, enable: bool) -> i32 {
    if fd < 0 {
        return -EBADF;
    }
    let mut raw_flags: c_long = 0;
    let rc = unsafe { ioctl(fd as c_int, FS_IOC_GETFLAGS, &mut raw_flags as *mut c_long) };
    if rc < 0 {
        return last_neg_errno();
    }
    let current = raw_flags as u32;
    if (current & (FS_IMMUTABLE_FL | FS_VERITY_FL)) != 0 {
        return -EOPNOTSUPP;
    }
    let updated = if enable {
        (current | FS_COMPR_FL) & !FS_NOCOMP_FL
    } else {
        (current | FS_NOCOMP_FL) & !FS_COMPR_FL
    };
    if updated == current {
        return 0;
    }
    let new_raw_flags: c_long = updated as c_long;
    let rc = unsafe { ioctl(fd as c_int, FS_IOC_SETFLAGS, &new_raw_flags as *const c_long) };
    if rc < 0 {
        return last_neg_errno();
    }
    0
}

pub fn f2fs_compress_and_release(fd: i32, out_released_blocks: &mut u64) -> i32 {
    *out_released_blocks = 0;
    if fd < 0 {
        return -EBADF;
    }
    let rc = unsafe { ioctl(fd as c_int, F2FS_IOC_COMPRESS_FILE) };
    if rc < 0 {
        return last_neg_errno();
    }
    let mut released: u64 = 0;
    let rc = unsafe {
        ioctl(
            fd as c_int,
            F2FS_IOC_RELEASE_COMPRESS_BLOCKS,
            &mut released as *mut u64,
        )
    };
    if rc < 0 {
        return last_neg_errno();
    }
    *out_released_blocks = released;
    0
}

pub fn f2fs_get_compress_blocks(fd: i32, out_blocks: &mut u64) -> i32 {
    *out_blocks = 0;
    if fd < 0 {
        return -EBADF;
    }
    let mut blocks: u64 = 0;
    let rc = unsafe {
        ioctl(
            fd as c_int,
            F2FS_IOC_GET_COMPRESS_BLOCKS,
            &mut blocks as *mut u64,
        )
    };
    if rc < 0 {
        return last_neg_errno();
    }
    *out_blocks = blocks;
    0
}

pub fn f2fs_reserve_compress_blocks(fd: i32, out_reserved_blocks: &mut u64) -> i32 {
    *out_reserved_blocks = 0;
    if fd < 0 {
        return -EBADF;
    }
    let mut reserved: u64 = 0;
    let rc = unsafe {
        ioctl(
            fd as c_int,
            F2FS_IOC_RESERVE_COMPRESS_BLOCKS,
            &mut reserved as *mut u64,
        )
    };
    if rc < 0 {
        return last_neg_errno();
    }
    *out_reserved_blocks = reserved;
    0
}

pub fn f2fs_decompress_file(fd: i32) -> i32 {
    if fd < 0 {
        return -EBADF;
    }
    let rc = unsafe { ioctl(fd as c_int, F2FS_IOC_DECOMPRESS_FILE) };
    if rc < 0 {
        return last_neg_errno();
    }
    0
}

pub fn f2fs_get_compress_option(fd: i32, out_opt: &mut F2fsCompOption) -> i32 {
    *out_opt = F2fsCompOption::default();
    if fd < 0 {
        return -EBADF;
    }
    let mut opt = F2fsCompOption::default();
    let rc = unsafe {
        ioctl(
            fd as c_int,
            F2FS_IOC_GET_COMPRESS_OPTION,
            &mut opt as *mut F2fsCompOption,
        )
    };
    if rc < 0 {
        return last_neg_errno();
    }
    *out_opt = opt;
    0
}

pub fn f2fs_set_compress_option(fd: i32, opt: &F2fsCompOption) -> i32 {
    if !opt.is_valid() {
        return -EINVAL;
    }
    if fd < 0 {
        return -EBADF;
    }
    let rc = unsafe {
        ioctl(
            fd as c_int,
            F2FS_IOC_SET_COMPRESS_OPTION,
            opt as *const F2fsCompOption,
        )
    };
    if rc < 0 {
        return last_neg_errno();
    }
    0
}

pub fn set_project_id(fd: i32, proj_id: u32, inherit: bool) -> i32 {
    if fd < 0 {
        return -EBADF;
    }
    let mut attr = FsxAttr::default();
    let rc = unsafe { ioctl(fd as c_int, FS_IOC_FSGETXATTR, &mut attr as *mut FsxAttr) };
    if rc < 0 {
        return last_neg_errno();
    }
    attr.fsx_projid = proj_id;
    if inherit {
        attr.fsx_xflags |= FS_XFLAG_PROJINHERIT;
    } else {
        attr.fsx_xflags &= !FS_XFLAG_PROJINHERIT;
    }
    let rc = unsafe { ioctl(fd as c_int, FS_IOC_FSSETXATTR, &attr as *const FsxAttr) };
    if rc < 0 {
        return last_neg_errno();
    }
    0
}

pub fn get_project_id(fd: i32, out_proj_id: &mut u32) -> i32 {
    *out_proj_id = 0;
    if fd < 0 {
        return -EBADF;
    }
    let mut attr = FsxAttr::default();
    let rc = unsafe { ioctl(fd as c_int, FS_IOC_FSGETXATTR, &mut attr as *mut FsxAttr) };
    if rc < 0 {
        return last_neg_errno();
    }
    *out_proj_id = attr.fsx_projid;
    0
}

#[no_mangle]
pub extern "C" fn installd_rs_f2fs_set_compress(fd: i32, enable: bool) -> i32 {
    f2fs_set_compress(fd, enable)
}

#[no_mangle]
pub extern "C" fn installd_rs_f2fs_release_blocks(fd: i32, out_released_blocks: *mut u64) -> i32 {
    let mut released: u64 = 0;
    let rc = f2fs_compress_and_release(fd, &mut released);
    if !out_released_blocks.is_null() {
        unsafe {
            *out_released_blocks = released;
        }
    }
    rc
}

#[no_mangle]
pub extern "C" fn installd_rs_f2fs_get_compress_blocks(fd: i32, out_blocks: *mut u64) -> i32 {
    if out_blocks.is_null() {
        return -EINVAL;
    }
    let mut blocks: u64 = 0;
    let rc = f2fs_get_compress_blocks(fd, &mut blocks);
    unsafe {
        *out_blocks = blocks;
    }
    rc
}

#[no_mangle]
pub extern "C" fn installd_rs_set_project_id(fd: i32, proj_id: u32, inherit: bool) -> i32 {
    set_project_id(fd, proj_id, inherit)
}

#[no_mangle]
pub extern "C" fn installd_rs_get_project_id(fd: i32, out_proj_id: *mut u32) -> i32 {
    if out_proj_id.is_null() {
        return -EINVAL;
    }
    let mut proj_id: u32 = 0;
    let rc = get_project_id(fd, &mut proj_id);
    unsafe {
        *out_proj_id = proj_id;
    }
    rc
}

#[no_mangle]
pub extern "C" fn installd_rs_is_compressible_ext(name_ptr: *const u8, name_len: usize) -> bool {
    if name_ptr.is_null() || name_len == 0 || name_len > isize::MAX as usize {
        return false;
    }
    let name = unsafe { slice::from_raw_parts(name_ptr, name_len) };
    is_compressible_ext(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};
    use std::ptr;

    const IOC_NONE: c_ulong = 0;
    const IOC_WRITE: c_ulong = 1;
    const IOC_READ: c_ulong = 2;

    const fn linux_ioc(dir: c_ulong, magic: c_ulong, nr: c_ulong, size: c_ulong) -> c_ulong {
        (dir << 30) | (size << 16) | (magic << 8) | nr
    }

    #[test]
    fn test_struct_layouts() {
        assert_eq!(size_of::<FsxAttr>(), 28);
        assert_eq!(align_of::<FsxAttr>(), 4);
        assert_eq!(size_of::<F2fsCompOption>(), 2);
        assert_eq!(align_of::<F2fsCompOption>(), 1);
    }

    #[test]
    fn test_ioctl_constant_bit_layouts() {
        assert_eq!(FS_IOC_GETFLAGS, linux_ioc(IOC_READ, b'f' as c_ulong, 1, 8));
        assert_eq!(FS_IOC_SETFLAGS, linux_ioc(IOC_WRITE, b'f' as c_ulong, 2, 8));
        assert_eq!(
            FS_IOC_FSGETXATTR,
            linux_ioc(IOC_READ, b'X' as c_ulong, 31, size_of::<FsxAttr>() as c_ulong)
        );
        assert_eq!(
            FS_IOC_FSSETXATTR,
            linux_ioc(IOC_WRITE, b'X' as c_ulong, 32, size_of::<FsxAttr>() as c_ulong)
        );
        assert_eq!(
            F2FS_IOC_GET_COMPRESS_BLOCKS,
            linux_ioc(IOC_READ, 0xf5, 17, size_of::<u64>() as c_ulong)
        );
        assert_eq!(
            F2FS_IOC_RELEASE_COMPRESS_BLOCKS,
            linux_ioc(IOC_READ, 0xf5, 18, size_of::<u64>() as c_ulong)
        );
        assert_eq!(F2FS_IOC_DECOMPRESS_FILE, linux_ioc(IOC_NONE, 0xf5, 23, 0));
        assert_eq!(F2FS_IOC_COMPRESS_FILE, linux_ioc(IOC_NONE, 0xf5, 24, 0));
    }

    #[test]
    fn test_is_compressible_ext_classification() {
        assert!(!is_compressible_ext(b"base.apk"));
        assert!(!is_compressible_ext(b"thumb.WebP"));
        assert!(!is_compressible_ext(b"database.db.gz"));
        assert!(is_compressible_ext(b"/data/app/oat/arm64/base.odex"));
        assert!(is_compressible_ext(b"contacts2.DB-WAL"));
        assert!(is_compressible_ext(b"libart.so"));
        assert!(!installd_rs_is_compressible_ext(ptr::null(), 10));
        let valid = b"libvulkan.so";
        assert!(installd_rs_is_compressible_ext(valid.as_ptr(), valid.len()));
    }

    #[test]
    fn test_invalid_fd_graceful_errors() {
        assert_eq!(f2fs_set_compress(-1, true), -EBADF);
        let mut released = 99u64;
        assert_eq!(f2fs_compress_and_release(-1, &mut released), -EBADF);
        assert_eq!(released, 0);
        assert_eq!(set_project_id(-1, 10042, true), -EBADF);
        assert_eq!(installd_rs_get_project_id(-1, ptr::null_mut()), -EINVAL);
    }
}
