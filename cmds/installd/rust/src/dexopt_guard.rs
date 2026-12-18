//! Secure dexopt/ART artifact guard and atomic file installer for AOSP `installd`.
//!
//! Pure `std` + `extern "C"` libc implementation with zero external crate dependencies.

use std::ffi::{c_char, c_int, c_long, c_uint, c_void, CStr};
use std::io;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

const EPERM: i32 = 1;
const EINTR: i32 = 4;
const EIO: i32 = 5;
const EBADF: i32 = 9;
const EEXIST: i32 = 17;
const EINVAL: i32 = 22;

const O_WRONLY: c_int = 0x1;
const O_CREAT: c_int = 0o100;
const O_EXCL: c_int = 0o200;
const O_CLOEXEC: c_int = 0o2000000;

#[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
const O_NOFOLLOW: c_int = 0o100000;
#[cfg(not(any(target_arch = "arm", target_arch = "aarch64")))]
const O_NOFOLLOW: c_int = 0o400000;

const COPY_BUF_SIZE: usize = 64 * 1024;
const MAX_TMP_OPEN_ATTEMPTS: usize = 16;
const MAX_FILENAME_LEN: usize = 255;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

extern "C" {
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: c_long) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn fchmod(fd: c_int, mode: c_uint) -> c_int;
    fn fchown(fd: c_int, owner: c_uint, group: c_uint) -> c_int;
    fn fdatasync(fd: c_int) -> c_int;
    fn renameat(
        olddirfd: c_int,
        oldpath: *const c_char,
        newdirfd: c_int,
        newpath: *const c_char,
    ) -> c_int;
    fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    fn getpid() -> c_int;
    fn geteuid() -> c_uint;
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactKind {
    Unknown = 0,
    ElfOat = 1,
    Vdex = 2,
    Dex = 3,
    ArtImage = 4,
    Profile = 5,
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(EIO)
}

#[inline]
pub fn validate_isa(isa: &[u8]) -> bool {
    matches!(isa, b"arm" | b"arm64" | b"x86" | b"x86_64" | b"riscv64")
}

#[inline]
pub fn validate_compiler_filter(filter: &[u8]) -> bool {
    matches!(
        filter,
        b"assume-verified"
            | b"extract"
            | b"verify"
            | b"space-profile"
            | b"space"
            | b"speed-profile"
            | b"speed"
            | b"everything-profile"
            | b"everything"
    )
}

pub fn verify_artifact_magic(fd: i32) -> ArtifactKind {
    if fd < 0 {
        return ArtifactKind::Unknown;
    }
    let mut buf = [0u8; 8];
    let n = loop {
        let rc = unsafe { pread(fd as c_int, buf.as_mut_ptr().cast::<c_void>(), buf.len(), 0) };
        if rc < 0 {
            if last_errno() == EINTR {
                continue;
            }
            return ArtifactKind::Unknown;
        }
        break rc as usize;
    };
    if n < 4 {
        return ArtifactKind::Unknown;
    }
    match &buf[..4] {
        b"\x7fELF" => ArtifactKind::ElfOat,
        b"vdex" => ArtifactKind::Vdex,
        b"dex\n" => ArtifactKind::Dex,
        b"art\n" => ArtifactKind::ArtImage,
        b"pro\0" => ArtifactKind::Profile,
        _ => ArtifactKind::Unknown,
    }
}

fn validate_dst_name(dst_name: &CStr) -> bool {
    let bytes = dst_name.to_bytes();
    if bytes.is_empty() || bytes.len() > MAX_FILENAME_LEN || bytes == b"." || bytes == b".." {
        return false;
    }
    !bytes.contains(&b'/')
}

fn write_u64_dec(mut val: u64, out: &mut [u8], pos: &mut usize) {
    let mut digits = [0u8; 20];
    let mut n = 0usize;
    if val == 0 {
        digits[0] = b'0';
        n = 1;
    } else {
        while val > 0 {
            digits[n] = b'0' + (val % 10) as u8;
            val /= 10;
            n += 1;
        }
    }
    while n > 0 {
        n -= 1;
        out[*pos] = digits[n];
        *pos += 1;
    }
}

fn format_tmp_name(pid: u32, counter: u64, buf: &mut [u8; 64]) {
    let prefix = b".tmp.";
    let mut pos = 0usize;
    buf[..prefix.len()].copy_from_slice(prefix);
    pos += prefix.len();
    write_u64_dec(u64::from(pid), buf, &mut pos);
    buf[pos] = b'.';
    pos += 1;
    write_u64_dec(counter, buf, &mut pos);
    buf[pos] = 0;
}

struct TmpFileGuard {
    dir_fd: c_int,
    fd: c_int,
    name_buf: [u8; 64],
    committed: bool,
}

impl TmpFileGuard {
    fn open_unique(dir_fd: c_int) -> Result<Self, i32> {
        let pid = unsafe { getpid() } as u32;
        let flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;
        for _ in 0..MAX_TMP_OPEN_ATTEMPTS {
            let counter = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut name_buf = [0u8; 64];
            format_tmp_name(pid, counter, &mut name_buf);
            let fd = loop {
                let rc = unsafe {
                    openat(
                        dir_fd,
                        name_buf.as_ptr().cast::<c_char>(),
                        flags,
                        0o600 as c_uint,
                    )
                };
                if rc < 0 && last_errno() == EINTR {
                    continue;
                }
                break rc;
            };
            if fd >= 0 {
                return Ok(Self {
                    dir_fd,
                    fd,
                    name_buf,
                    committed: false,
                });
            }
            let err = last_errno();
            if err != EEXIST {
                return Err(err);
            }
        }
        Err(EEXIST)
    }

    #[inline]
    fn name_ptr(&self) -> *const c_char {
        self.name_buf.as_ptr().cast::<c_char>()
    }

    fn close_fd(&mut self) -> Result<(), i32> {
        if self.fd >= 0 {
            let fd = self.fd;
            self.fd = -1;
            let rc = unsafe { close(fd) };
            if rc < 0 {
                let err = last_errno();
                if err != EINTR {
                    return Err(err);
                }
            }
        }
        Ok(())
    }
}

impl Drop for TmpFileGuard {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                let _ = close(self.fd);
            }
            self.fd = -1;
        }
        if !self.committed {
            unsafe {
                let _ = unlinkat(self.dir_fd, self.name_ptr(), 0);
            }
        }
    }
}

fn write_all_fd(fd: c_int, data: &[u8]) -> Result<(), i32> {
    let mut written = 0usize;
    while written < data.len() {
        let rc = unsafe {
            write(
                fd,
                data.as_ptr().add(written).cast::<c_void>(),
                data.len() - written,
            )
        };
        if rc < 0 {
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(EIO);
        }
        written += rc as usize;
    }
    Ok(())
}

pub fn atomic_install_file(
    dir_fd: i32,
    src_fd: i32,
    dst_name: &CStr,
    mode: u32,
    uid: u32,
    gid: u32,
) -> Result<u64, i32> {
    if dir_fd < 0 || src_fd < 0 {
        return Err(EBADF);
    }
    if !validate_dst_name(dst_name) {
        return Err(EINVAL);
    }
    let mut guard = TmpFileGuard::open_unique(dir_fd as c_int)?;
    let mut buf = [0u8; COPY_BUF_SIZE];
    let mut total_bytes: u64 = 0;

    loop {
        let offset = c_long::try_from(total_bytes).map_err(|_| EINVAL)?;
        let rc = unsafe {
            pread(
                src_fd as c_int,
                buf.as_mut_ptr().cast::<c_void>(),
                buf.len(),
                offset,
            )
        };
        if rc < 0 {
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            break;
        }
        let n = rc as usize;
        write_all_fd(guard.fd, &buf[..n])?;
        total_bytes = total_bytes.checked_add(n as u64).ok_or(EINVAL)?;
    }

    loop {
        let rc = unsafe { fchmod(guard.fd, mode as c_uint) };
        if rc == 0 {
            break;
        }
        let err = last_errno();
        if err != EINTR {
            return Err(err);
        }
    }

    loop {
        let rc = unsafe { fchown(guard.fd, uid as c_uint, gid as c_uint) };
        if rc == 0 {
            break;
        }
        let err = last_errno();
        if err == EINTR {
            continue;
        }
        if err == EPERM && unsafe { geteuid() } != 0 {
            break;
        }
        return Err(err);
    }

    loop {
        let rc = unsafe { fdatasync(guard.fd) };
        if rc == 0 {
            break;
        }
        let err = last_errno();
        if err != EINTR {
            return Err(err);
        }
    }

    guard.close_fd()?;
    let rc = unsafe {
        renameat(
            guard.dir_fd,
            guard.name_ptr(),
            guard.dir_fd,
            dst_name.as_ptr(),
        )
    };
    if rc < 0 {
        return Err(last_errno());
    }
    guard.committed = true;
    Ok(total_bytes)
}

#[no_mangle]
pub extern "C" fn installd_rs_validate_isa(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 || len > 64 {
        return false;
    }
    validate_isa(unsafe { slice::from_raw_parts(ptr, len) })
}

#[no_mangle]
pub extern "C" fn installd_rs_validate_compiler_filter(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 || len > 64 {
        return false;
    }
    validate_compiler_filter(unsafe { slice::from_raw_parts(ptr, len) })
}

#[no_mangle]
pub extern "C" fn installd_rs_verify_artifact_magic(fd: i32) -> u32 {
    verify_artifact_magic(fd) as u32
}

#[no_mangle]
pub extern "C" fn installd_rs_atomic_install_file(
    dir_fd: i32,
    src_fd: i32,
    dst_ptr: *const u8,
    dst_len: usize,
    mode: u32,
    uid: u32,
    gid: u32,
    out_bytes: *mut u64,
) -> i32 {
    if dst_ptr.is_null() || dst_len == 0 || dst_len > MAX_FILENAME_LEN {
        return -EINVAL;
    }
    let dst_bytes = unsafe { slice::from_raw_parts(dst_ptr, dst_len) };
    if dst_bytes.contains(&0) {
        return -EINVAL;
    }
    let mut name_buf = [0u8; MAX_FILENAME_LEN + 1];
    name_buf[..dst_len].copy_from_slice(dst_bytes);
    name_buf[dst_len] = 0;
    let Ok(dst_cstr) = CStr::from_bytes_with_nul(&name_buf[..=dst_len]) else {
        return -EINVAL;
    };
    match atomic_install_file(dir_fd, src_fd, dst_cstr, mode, uid, gid) {
        Ok(bytes) => {
            if !out_bytes.is_null() {
                unsafe {
                    *out_bytes = bytes;
                }
            }
            0
        }
        Err(err) => if err > 0 { -err } else { -EIO },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs::{self, File};
    use std::io::Write;
    use std::os::unix::io::AsRawFd;

    #[test]
    fn test_validate_isa_and_filters() {
        assert!(validate_isa(b"arm64"));
        assert!(!validate_isa(b"mips64"));
        assert!(validate_compiler_filter(b"speed-profile"));
        assert!(!validate_compiler_filter(b"quicken"));
    }

    #[test]
    fn test_magic_and_atomic_install() {
        let dir = std::env::temp_dir().join(format!("dexopt_guard_t_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let src_p = dir.join("src.odex");
        let payload = b"\x7fELF\x02\x01\x01\x00test-oat-payload";
        {
            let mut f = File::create(&src_p).unwrap();
            f.write_all(payload).unwrap();
        }
        let src_f = File::open(&src_p).unwrap();
        assert_eq!(verify_artifact_magic(src_f.as_raw_fd()), ArtifactKind::ElfOat);

        let dir_f = File::open(&dir).unwrap();
        let dst_name = CString::new("base.odex").unwrap();
        let n = atomic_install_file(dir_f.as_raw_fd(), src_f.as_raw_fd(), &dst_name, 0o644, 0, 0).unwrap();
        assert_eq!(n, payload.len() as u64);
        assert_eq!(fs::read(dir.join("base.odex")).unwrap(), payload);
        let _ = fs::remove_dir_all(&dir);
    }
}
