//! Low-level Linux/Bionic syscall, property, privilege-dropping, and logging helpers.
//! Zero external crates: uses only `std` and raw `extern "C"` libc/bionic FFI.

#![allow(dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::sync::OnceLock;

pub const STDIN_FILENO: RawFd = 0;
pub const STDOUT_FILENO: RawFd = 1;
pub const STDERR_FILENO: RawFd = 2;

pub const AID_SHELL: u32 = 2000;

pub const O_RDONLY: c_int = 0;
pub const O_WRONLY: c_int = 1;
pub const O_RDWR: c_int = 2;
pub const O_CREAT: c_int = 0o100;
pub const O_TRUNC: c_int = 0o1000;
pub const O_APPEND: c_int = 0o2000;
pub const O_NONBLOCK: c_int = 0o4000;
pub const O_NOFOLLOW: c_int = 0o400000;
pub const O_CLOEXEC: c_int = 0o2000000;

pub const F_SETFD: c_int = 2;
pub const F_DUPFD_CLOEXEC: c_int = 1030;
pub const FD_CLOEXEC: c_int = 1;

pub const LOCK_EX: c_int = 2;
pub const LOCK_NB: c_int = 4;

pub const POLLIN: i16 = 0x0001;
pub const SOCK_CLOEXEC: c_int = 0o2000000;

pub const SIGPIPE: c_int = 13;
pub const SIGTERM: c_int = 15;
pub const SIGKILL: c_int = 9;
pub const SIG_IGN: usize = 1;

pub const PR_SET_PDEATHSIG: c_int = 1;
pub const PR_SET_KEEPCAPS: c_int = 8;

pub const EINTR: c_int = 4;
pub const EAGAIN: c_int = 11;
pub const EWOULDBLOCK: c_int = EAGAIN;
pub const ESRCH: c_int = 3;
pub const ETIMEDOUT: c_int = 110;

pub const WNOHANG: c_int = 1;
pub const WEXITED: c_int = 4;
pub const P_PIDFD: c_int = 3;

pub const CLD_EXITED: c_int = 1;
pub const CLD_KILLED: c_int = 2;
pub const CLD_DUMPED: c_int = 3;

pub const CLOCK_MONOTONIC: c_int = 1;
pub const CLOCK_REALTIME: c_int = 0;

// Linux unified syscall number for pidfd_open on aarch64, x86_64, arm, riscv64.
pub const SYS_PIDFD_OPEN: c_long = 434;

pub const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;
pub const CAP_SYSLOG: u32 = 34;
pub const CAP_BLOCK_SUSPEND: u32 = 36;

pub const PROP_VALUE_MAX: usize = 92;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PollFd {
    pub fd: c_int,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
pub struct Passwd {
    pub pw_name: *mut c_char,
    pub pw_passwd: *mut c_char,
    pub pw_uid: u32,
    pub pw_gid: u32,
    pub pw_gecos: *mut c_char,
    pub pw_dir: *mut c_char,
    pub pw_shell: *mut c_char,
}

#[repr(C)]
pub struct Group {
    pub gr_name: *mut c_char,
    pub gr_passwd: *mut c_char,
    pub gr_gid: u32,
    pub gr_mem: *mut *mut c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CapUserHeader {
    pub version: u32,
    pub pid: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CapUserData {
    pub effective: u32,
    pub permitted: u32,
    pub inheritable: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tm {
    pub tm_sec: c_int,
    pub tm_min: c_int,
    pub tm_hour: c_int,
    pub tm_mday: c_int,
    pub tm_mon: c_int,
    pub tm_year: c_int,
    pub tm_wday: c_int,
    pub tm_yday: c_int,
    pub tm_isdst: c_int,
    pub tm_gmtoff: c_long,
    pub tm_zone: *const c_char,
}

#[repr(C)]
pub struct SigInfo {
    pub si_signo: c_int,
    pub si_errno: c_int,
    pub si_code: c_int,
    pub _pad0: c_int,
    pub si_pid: c_int,
    pub si_uid: u32,
    pub si_status: c_int,
    pub _rest: [u8; 100],
}

#[repr(C)]
pub struct SockAddr {
    pub sa_family: u16,
    pub sa_data: [u8; 14],
}

unsafe extern "C" {
    pub fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    pub fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    pub fn fsync(fd: c_int) -> c_int;
    pub fn dup(oldfd: c_int) -> c_int;
    pub fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    pub fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    pub fn flock(fd: c_int, operation: c_int) -> c_int;
    pub fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    pub fn fork() -> c_int;
    pub fn execvp(file: *const c_char, argv: *const *const c_char) -> c_int;
    pub fn _exit(status: c_int) -> !;
    pub fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    pub fn waitid(idtype: c_int, id: u32, infop: *mut SigInfo, options: c_int) -> c_int;
    pub fn kill(pid: c_int, sig: c_int) -> c_int;
    pub fn prctl(option: c_int, ...) -> c_int;
    pub fn signal(signum: c_int, handler: usize) -> usize;
    pub fn syscall(number: c_long, ...) -> c_long;
    pub fn getpid() -> c_int;
    pub fn getuid() -> u32;
    pub fn getgid() -> u32;
    pub fn setuid(uid: u32) -> c_int;
    pub fn setgid(gid: u32) -> c_int;
    pub fn setgroups(size: usize, list: *const u32) -> c_int;
    pub fn getpwnam(name: *const c_char) -> *mut Passwd;
    pub fn getgrnam(name: *const c_char) -> *mut Group;
    pub fn chown(path: *const c_char, owner: u32, group: u32) -> c_int;
    pub fn chmod(path: *const c_char, mode: u32) -> c_int;
    pub fn mkdir(path: *const c_char, mode: u32) -> c_int;
    pub fn unlink(path: *const c_char) -> c_int;
    pub fn access(path: *const c_char, mode: c_int) -> c_int;
    pub fn listen(sockfd: c_int, backlog: c_int) -> c_int;
    pub fn accept4(
        sockfd: c_int,
        addr: *mut SockAddr,
        addrlen: *mut u32,
        flags: c_int,
    ) -> c_int;
    pub fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    pub fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    pub fn strerror(errnum: c_int) -> *const c_char;
    pub fn capget(hdrp: *mut CapUserHeader, datap: *mut CapUserData) -> c_int;
    pub fn capset(hdrp: *mut CapUserHeader, datap: *const CapUserData) -> c_int;

    #[cfg(target_os = "android")]
    pub fn __errno() -> *mut c_int;
    #[cfg(not(target_os = "android"))]
    pub fn __errno_location() -> *mut c_int;

    #[cfg(target_os = "android")]
    pub fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    #[cfg(target_os = "android")]
    pub fn __system_property_set(key: *const c_char, value: *const c_char) -> c_int;
}

#[inline]
pub fn errno() -> c_int {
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

pub fn strerror_string(err: c_int) -> String {
    unsafe {
        let p = strerror(err);
        if p.is_null() {
            format!("errno {}", err)
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub fn pidfd_open(pid: c_int, flags: c_uint) -> c_int {
    unsafe { syscall(SYS_PIDFD_OPEN, pid as c_long, flags as c_long) as c_int }
}

pub fn nanotime() -> u64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        clock_gettime(CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

pub fn now_epoch_secs() -> i64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        clock_gettime(CLOCK_REALTIME, &mut ts);
    }
    ts.tv_sec
}

pub fn format_time_local(epoch_secs: i64, sep_date: char, sep_time: char, sep_dt: char) -> String {
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    unsafe {
        if localtime_r(&epoch_secs, &mut tm).is_null() {
            return "1970-01-01 00:00:00".to_string();
        }
    }
    format!(
        "{:04}{}{:02}{}{:02}{}{:02}{}{:02}{}{:02}",
        tm.tm_year + 1900,
        sep_date,
        tm.tm_mon + 1,
        sep_date,
        tm.tm_mday,
        sep_dt,
        tm.tm_hour,
        sep_time,
        tm.tm_min,
        sep_time,
        tm.tm_sec
    )
}

pub fn format_header_date(epoch_secs: i64) -> String {
    format_time_local(epoch_secs, '-', ':', ' ')
}

pub fn format_filename_date(epoch_secs: i64) -> String {
    format_time_local(epoch_secs, '-', '-', '-')
}

pub fn format_slash_date(epoch_secs: i64) -> String {
    format_time_local(epoch_secs, '/', ':', ' ')
}

pub fn write_all_fd(fd: RawFd, mut data: &[u8]) -> Result<(), c_int> {
    while !data.is_empty() {
        let n = unsafe { write(fd, data.as_ptr() as *const c_void, data.len()) };
        if n < 0 {
            let e = errno();
            if e == EINTR {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            break;
        }
        data = &data[n as usize..];
    }
    Ok(())
}

pub fn write_str_fd(fd: RawFd, s: &str) {
    let _ = write_all_fd(fd, s.as_bytes());
}

pub fn ignore_sigpipe() {
    unsafe {
        signal(SIGPIPE, SIG_IGN);
    }
}

pub fn get_property(key: &str, default: &str) -> String {
    #[cfg(target_os = "android")]
    {
        if let Ok(ckey) = CString::new(key) {
            let mut buf = [0u8; PROP_VALUE_MAX];
            let len = unsafe { __system_property_get(ckey.as_ptr(), buf.as_mut_ptr() as *mut c_char) };
            if len > 0 {
                let s = String::from_utf8_lossy(&buf[..len as usize]).into_owned();
                if !s.is_empty() {
                    return s;
                }
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = key;
    }
    default.to_string()
}

pub fn get_bool_property(key: &str, default: bool) -> bool {
    let v = get_property(key, "");
    match v.as_str() {
        "1" | "y" | "yes" | "on" | "true" => true,
        "0" | "n" | "no" | "off" | "false" => false,
        _ => default,
    }
}

pub fn get_int_property(key: &str, default: i32) -> i32 {
    let v = get_property(key, "");
    v.trim().parse::<i32>().unwrap_or(default)
}

pub fn set_property(key: &str, value: &str) -> bool {
    #[cfg(target_os = "android")]
    {
        if let (Ok(ckey), Ok(cval)) = (CString::new(key), CString::new(value)) {
            return unsafe { __system_property_set(ckey.as_ptr(), cval.as_ptr()) == 0 };
        }
        false
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (key, value);
        true
    }
}

/// Cached system properties matching Android's `PropertiesHelper`.
pub struct PropertiesHelper;

impl PropertiesHelper {
    pub fn is_user_build() -> bool {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| get_property("ro.build.type", "user") == "user")
    }

    pub fn is_dry_run() -> bool {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| get_bool_property("dumpstate.dry_run", false))
    }

    pub fn is_unroot() -> bool {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| get_bool_property("dumpstate.unroot", false))
    }

    pub fn is_parallel_run() -> bool {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| get_bool_property("dumpstate.parallel_run", true))
    }

    pub fn is_strict_run() -> bool {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| get_bool_property("dumpstate.strict_run", true))
    }
}

pub fn set_oom_score_adj() {
    if fs::write("/proc/self/oom_score_adj", b"-1000").is_err() {
        let _ = fs::write("/proc/self/oom_adj", b"-17");
    }
}

pub fn acquire_wake_lock(name: &str) -> bool {
    if let Ok(mut f) = OpenOptions::new().write(true).open("/sys/power/wake_lock") {
        f.write_all(name.as_bytes()).is_ok()
    } else {
        false
    }
}

pub fn release_wake_lock(name: &str) {
    if let Ok(mut f) = OpenOptions::new().write(true).open("/sys/power/wake_unlock") {
        let _ = f.write_all(name.as_bytes());
    }
}

pub fn chown_shell(path: &str) {
    if let Ok(cpath) = CString::new(path) {
        unsafe {
            let _ = chown(cpath.as_ptr(), AID_SHELL, AID_SHELL);
        }
    }
}

pub fn create_parent_dirs(path: &str) {
    if let Some(parent) = Path::new(path).parent() {
        let mut current = std::path::PathBuf::new();
        for comp in parent.components() {
            current.push(comp);
            let s = current.to_string_lossy();
            if s.is_empty() || s == "/" {
                continue;
            }
            if !current.is_dir() {
                if let Ok(cpath) = CString::new(s.as_ref()) {
                    unsafe {
                        if mkdir(cpath.as_ptr(), 0o770) == 0 {
                            let _ = chown(cpath.as_ptr(), AID_SHELL, AID_SHELL);
                        }
                    }
                }
            }
        }
    }
}

pub enum LockResult {
    Acquired(RawFd),
    Occupied,
    Error(String),
}

pub fn acquire_bugreport_lock(dir: &str) -> LockResult {
    let lock_path = format!("{}/.bugreport_lock", dir);
    create_parent_dirs(&lock_path);
    let cpath = match CString::new(lock_path.as_str()) {
        Ok(c) => c,
        Err(e) => return LockResult::Error(e.to_string()),
    };
    let fd = unsafe {
        open(
            cpath.as_ptr(),
            O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
            0o644,
        )
    };
    if fd < 0 {
        return LockResult::Error(format!(
            "Failed to create {}: {}",
            lock_path,
            strerror_string(errno())
        ));
    }
    let rc = unsafe { flock(fd, LOCK_EX | LOCK_NB) };
    if rc == -1 {
        let e = errno();
        unsafe {
            close(fd);
        }
        if e == EWOULDBLOCK {
            return LockResult::Occupied;
        }
        return LockResult::Error(format!(
            "flock({}) failed: {}",
            lock_path,
            strerror_string(e)
        ));
    }
    LockResult::Acquired(fd)
}

pub fn redirect_fd_to_file(target_fd: RawFd, path: &str, append: bool) -> Result<(), String> {
    create_parent_dirs(path);
    let cpath = CString::new(path).map_err(|e| e.to_string())?;
    let trunc_or_append = if append { O_APPEND } else { O_TRUNC };
    let fd = unsafe {
        loop {
            let f = open(
                cpath.as_ptr(),
                O_WRONLY | O_CREAT | trunc_or_append | O_CLOEXEC | O_NOFOLLOW,
                0o644,
            );
            if f < 0 && errno() == EINTR {
                continue;
            }
            break f;
        }
    };
    if fd < 0 {
        return Err(format!("open({}): {}", path, strerror_string(errno())));
    }
    unsafe {
        loop {
            if dup2(fd, target_fd) < 0 {
                if errno() == EINTR {
                    continue;
                }
                let e = errno();
                close(fd);
                return Err(format!("dup2({}, {}): {}", fd, target_fd, strerror_string(e)));
            }
            break;
        }
        close(fd);
    }
    Ok(())
}

/// Switches from root to `shell` UID/GID + required supplementary groups while preserving
/// `CAP_SYSLOG` (if permitted) and `CAP_BLOCK_SUSPEND`, matching AOSP `DropRootUser()`.
pub fn drop_root_user() -> Result<(), String> {
    let shell_c = CString::new("shell").unwrap();
    let (shell_uid, shell_gid) = unsafe {
        let grp = getgrnam(shell_c.as_ptr());
        let pwd = getpwnam(shell_c.as_ptr());
        let gid = if grp.is_null() { 0 } else { (*grp).gr_gid };
        let uid = if pwd.is_null() { 0 } else { (*pwd).pw_uid };
        (uid, gid)
    };

    if shell_uid == 0 || shell_gid == 0 {
        return Err(format!("Unable to get AID_SHELL: {}", strerror_string(errno())));
    }

    unsafe {
        if getgid() == shell_gid && getuid() == shell_uid {
            return Ok(());
        }
        if prctl(PR_SET_KEEPCAPS, 1) < 0 {
            return Err(format!(
                "prctl(PR_SET_KEEPCAPS) failed: {}",
                strerror_string(errno())
            ));
        }
    }

    const GROUP_NAMES: &[&str] = &[
        "log",
        "sdcard_r",
        "sdcard_rw",
        "mount",
        "inet",
        "net_bw_stats",
        "readproc",
        "bluetooth",
        "wakelock",
        "nfc",
    ];
    let mut gids = Vec::with_capacity(GROUP_NAMES.len());
    for name in GROUP_NAMES {
        let cname = CString::new(*name).unwrap();
        let gid = unsafe {
            let grp = getgrnam(cname.as_ptr());
            if grp.is_null() { 0 } else { (*grp).gr_gid }
        };
        if gid == 0 {
            return Err(format!(
                "Unable to get required gid '{}': {}",
                name,
                strerror_string(errno())
            ));
        }
        gids.push(gid);
    }

    unsafe {
        if setgroups(gids.len(), gids.as_ptr()) != 0 {
            return Err(format!("setgroups failed: {}", strerror_string(errno())));
        }
        if setgid(shell_gid) != 0 {
            return Err(format!("setgid failed: {}", strerror_string(errno())));
        }
        if setuid(shell_uid) != 0 {
            return Err(format!("setuid failed: {}", strerror_string(errno())));
        }
    }

    let mut hdr = CapUserHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let mut data = [CapUserData::default(); 2];
    unsafe {
        if capget(&mut hdr, data.as_mut_ptr()) != 0 {
            return Err(format!("capget failed: {}", strerror_string(errno())));
        }
    }

    let syslog_idx = (CAP_SYSLOG >> 5) as usize;
    let syslog_mask = 1u32 << (CAP_SYSLOG & 31);
    let has_syslog = (data[syslog_idx].permitted & syslog_mask) != 0;

    data = [CapUserData::default(); 2];
    if has_syslog {
        data[syslog_idx].permitted |= syslog_mask;
        data[syslog_idx].effective |= syslog_mask;
    }

    let bs_idx = (CAP_BLOCK_SUSPEND >> 5) as usize;
    let bs_mask = 1u32 << (CAP_BLOCK_SUSPEND & 31);
    data[bs_idx].permitted |= bs_mask;
    data[bs_idx].effective |= bs_mask;

    unsafe {
        if capset(&mut hdr, data.as_ptr()) != 0 {
            return Err(format!("capset failed: {}", strerror_string(errno())));
        }
    }

    Ok(())
}

pub fn file_mtime(path: &str, default_mtime: i64) -> i64 {
    if let Ok(meta) = fs::metadata(path) {
        if let Ok(modified) = meta.modified() {
            if let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH) {
                return dur.as_secs() as i64;
            }
        }
    }
    default_mtime
}

pub fn copy_file_to_fd(path: &str, dst_fd: RawFd) -> Result<(), String> {
    let mut file = fs::File::open(path).map_err(|e| format!("open({}): {}", path, e))?;
    let mut buf = [0u8; 65536];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)
            .map_err(|e| format!("read({}): {}", path, e))?;
        if n == 0 {
            break;
        }
        write_all_fd(dst_fd, &buf[..n])
            .map_err(|e| format!("write(fd {}): {}", dst_fd, strerror_string(e)))?;
    }
    Ok(())
}

pub fn log_msg(level: char, msg: &str) {
    let line = format!("[dumpstate/{}] {}\n", level, msg);
    write_str_fd(STDERR_FILENO, &line);
}

#[macro_export]
macro_rules! mylogd {
    ($($arg:tt)*) => {
        $crate::sys::log_msg('D', &format!($($arg)*))
    };
}

#[macro_export]
macro_rules! mylogi {
    ($($arg:tt)*) => {
        $crate::sys::log_msg('I', &format!($($arg)*))
    };
}

#[macro_export]
macro_rules! mylogw {
    ($($arg:tt)*) => {
        $crate::sys::log_msg('W', &format!($($arg)*))
    };
}

#[macro_export]
macro_rules! myloge {
    ($($arg:tt)*) => {
        $crate::sys::log_msg('E', &format!($($arg)*))
    };
}
