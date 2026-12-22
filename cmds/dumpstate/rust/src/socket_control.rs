//! Unix control socket protocol (`/dev/socket/dumpstate` for `bugreportz` / `dumpstatez`)
//! and empirical progress tracking (`dumpstate-stats.txt`).
//! Protocol lines: `BEGIN:<path>\n`, `PROGRESS:<cur>/<max>\n`, `OK:<path>\n`, `FAIL:<msg>\n`.

#![allow(dead_code)]

use std::env;
use std::fs;
use std::os::unix::io::RawFd;

use crate::sys::{self, FD_CLOEXEC, F_SETFD, SOCK_CLOEXEC, SockAddr};
use crate::{mylogd, mylogi, mylogw};

pub const PROGRESS_DEFAULT_MAX: i32 = 5000;
const PROGRESS_GROWTH_FACTOR: f32 = 1.1;

/// Wraps the accepted client connection from init's `ANDROID_SOCKET_<service>` listener.
pub struct ControlSocket {
    fd: RawFd,
}

impl ControlSocket {
    /// Looks up `ANDROID_SOCKET_<service>`, calls `listen(s, 0)` + `accept4(..., SOCK_CLOEXEC)`,
    /// and closes the listening socket immediately to match AOSP `open_socket()`.
    pub fn open(service: &str) -> Result<Self, String> {
        let env_key = format!("ANDROID_SOCKET_{}", service);
        let fd_str = env::var(&env_key)
            .map_err(|_| format!("Environment variable {} not set", env_key))?;
        let listen_fd: RawFd = fd_str
            .trim()
            .parse::<RawFd>()
            .map_err(|e| format!("Invalid fd in {}: {}", env_key, e))?;

        unsafe {
            sys::fcntl(listen_fd, F_SETFD, FD_CLOEXEC);
            if sys::listen(listen_fd, 0) < 0 {
                let err = sys::strerror_string(sys::errno());
                return Err(format!("listen(control socket): {}", err));
            }

            let mut addr: SockAddr = std::mem::zeroed();
            let mut alen: u32 = std::mem::size_of::<SockAddr>() as u32;
            let client_fd = sys::accept4(listen_fd, &mut addr, &mut alen, SOCK_CLOEXEC);

            // Close listening socket right after accept so concurrent clients fail cleanly.
            sys::close(listen_fd);

            if client_fd < 0 {
                let err = sys::strerror_string(sys::errno());
                return Err(format!("accept4(control socket): {}", err));
            }
            Ok(Self { fd: client_fd })
        }
    }

    pub fn fd(&self) -> RawFd {
        self.fd
    }

    pub fn send_begin(&self, path: &str) {
        let line = format!("BEGIN:{}\n", path);
        sys::write_str_fd(self.fd, &line);
        unsafe {
            sys::fsync(self.fd);
        }
    }

    pub fn send_progress(&self, progress: i32, max: i32) {
        let line = format!("PROGRESS:{}/{}\n", progress, max);
        sys::write_str_fd(self.fd, &line);
        unsafe {
            sys::fsync(self.fd);
        }
    }

    pub fn send_ok(&self, path: &str) {
        let line = format!("OK:{}\n", path);
        sys::write_str_fd(self.fd, &line);
        unsafe {
            sys::fsync(self.fd);
        }
    }

    pub fn send_fail(&self, message: &str) {
        let line = format!("FAIL:{}\n", message);
        sys::write_str_fd(self.fd, &line);
        unsafe {
            sys::fsync(self.fd);
        }
    }

    pub fn stream_file(&self, path: &str) -> Result<(), String> {
        sys::copy_file_to_fd(path, self.fd)
    }
}

impl Drop for ControlSocket {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                sys::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

/// Empirical progress tracker matching AOSP `Progress` class in `dumpstate.cpp`.
pub struct Progress {
    initial_max: i32,
    progress: i32,
    max: i32,
    growth_factor: f32,
    n_runs: i32,
    average_max: i32,
    path: String,
}

impl Progress {
    pub fn new(stats_path: &str) -> Self {
        let mut p = Self {
            initial_max: PROGRESS_DEFAULT_MAX,
            progress: 0,
            max: PROGRESS_DEFAULT_MAX,
            growth_factor: PROGRESS_GROWTH_FACTOR,
            n_runs: 0,
            average_max: 0,
            path: stats_path.to_string(),
        };
        p.load();
        p
    }

    fn load(&mut self) {
        if self.path.is_empty() {
            return;
        }
        if let Ok(contents) = fs::read_to_string(&self.path) {
            let mut parts = contents.split_whitespace();
            if let (Some(n_str), Some(avg_str)) = (parts.next(), parts.next()) {
                if let (Ok(n), Ok(avg)) = (n_str.parse::<i32>(), avg_str.parse::<i32>()) {
                    if n > 0 && avg > 0 {
                        self.n_runs = n;
                        self.average_max = avg;
                        self.initial_max = avg;
                        self.max = avg;
                        mylogi!(
                            "Average max progress: {} in {} runs; estimated max: {}",
                            self.average_max,
                            self.n_runs,
                            self.max
                        );
                        return;
                    }
                }
            }
        }
        self.initial_max = PROGRESS_DEFAULT_MAX;
        self.max = PROGRESS_DEFAULT_MAX;
    }

    pub fn save(&mut self) {
        if self.path.is_empty() || self.progress <= 0 {
            return;
        }
        let new_n = self.n_runs.saturating_add(1);
        let new_avg = if self.n_runs > 0 {
            ((self.average_max as i64 * self.n_runs as i64 + self.progress as i64) / new_n as i64)
                as i32
        } else {
            self.progress
        };
        self.n_runs = new_n;
        self.average_max = new_avg;

        let content = format!("{} {}\n", self.n_runs, self.average_max);
        if let Err(e) = fs::write(&self.path, content) {
            mylogw!("Could not save progress stats to {}: {}", self.path, e);
        } else {
            sys::chown_shell(&self.path);
            mylogd!(
                "Saved progress stats: {} runs, average max {}",
                self.n_runs,
                self.average_max
            );
        }
    }

    pub fn get(&self) -> i32 {
        self.progress
    }

    pub fn get_max(&self) -> i32 {
        self.max
    }

    pub fn get_initial_max(&self) -> i32 {
        self.initial_max
    }

    /// Increments progress by `delta`. Automatically scales `max` if `progress` approaches `max`.
    pub fn inc(&mut self, delta: i32) -> bool {
        if delta <= 0 {
            return false;
        }
        self.progress = self.progress.saturating_add(delta);
        if self.progress >= self.max {
            let grown = ((self.progress as f32) * self.growth_factor).ceil() as i32;
            self.max = grown.max(self.progress + 1);
            true
        } else {
            false
        }
    }

    pub fn dump(&self, fd: RawFd, prefix: &str) {
        sys::write_str_fd(
            fd,
            &format!(
                "{}progress: {}\n{}max: {}\n{}initial_max: {}\n{}n_runs: {}\n{}average_max: {}\n",
                prefix,
                self.progress,
                prefix,
                self.max,
                prefix,
                self.initial_max,
                prefix,
                self.n_runs,
                prefix,
                self.average_max
            ),
        );
    }
}
