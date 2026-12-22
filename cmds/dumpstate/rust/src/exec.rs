//! Subprocess execution with per-command timeouts (`pidfd_open` + `poll` + `SIGTERM`/`SIGKILL`),
//! `dumpsys` timeout forwarding, file-to-FD dumping, and section duration reporting.

#![allow(dead_code)]

use std::ffi::{CString, c_char, c_int, c_void};
use std::os::unix::io::RawFd;
use std::ptr;

use crate::sys::{
    self, CLD_DUMPED, CLD_EXITED, CLD_KILLED, EINTR, ESRCH, ETIMEDOUT, O_CLOEXEC, O_NONBLOCK,
    O_RDONLY, O_WRONLY, P_PIDFD, POLLIN, PR_SET_PDEATHSIG, PropertiesHelper, PollFd, SIGKILL,
    SIGTERM, STDERR_FILENO, STDIN_FILENO, STDOUT_FILENO, SigInfo, WEXITED, WNOHANG,
};
use crate::{myloge, mylogi};

const SU_PATH: &str = "/system/xbin/su";
const NANOS_PER_SEC: f64 = 1_000_000_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivilegeMode {
    DropRoot,
    DontDropRoot,
    SuRoot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    NormalOutput,
    RedirectToStderr,
}

#[derive(Debug, Clone)]
pub struct CommandOptions {
    pub timeout_ms: i64,
    pub always: bool,
    pub close_all_fds_on_exec: bool,
    pub privilege_mode: PrivilegeMode,
    pub output_mode: OutputMode,
    pub logging_message: String,
}

impl CommandOptions {
    pub fn with_timeout(secs: i64) -> Self {
        Self::with_timeout_ms(secs * 1000)
    }

    pub fn with_timeout_ms(timeout_ms: i64) -> Self {
        Self {
            timeout_ms,
            always: false,
            close_all_fds_on_exec: false,
            privilege_mode: PrivilegeMode::DontDropRoot,
            output_mode: OutputMode::NormalOutput,
            logging_message: String::new(),
        }
    }

    pub fn default_cmd() -> Self {
        Self::with_timeout(10)
    }

    pub fn as_root_cmd() -> Self {
        Self::with_timeout(10).as_root()
    }

    pub fn default_dumpsys() -> Self {
        Self::with_timeout(90)
    }

    pub fn always(mut self) -> Self {
        self.always = true;
        self
    }

    pub fn as_root(mut self) -> Self {
        if !PropertiesHelper::is_unroot() {
            self.privilege_mode = PrivilegeMode::SuRoot;
        }
        self
    }

    pub fn as_root_if_available(self) -> Self {
        if !PropertiesHelper::is_user_build() {
            self.as_root()
        } else {
            self
        }
    }

    pub fn drop_root(mut self) -> Self {
        self.privilege_mode = PrivilegeMode::DropRoot;
        self
    }

    pub fn redirect_stderr(mut self) -> Self {
        self.output_mode = OutputMode::RedirectToStderr;
        self
    }

    pub fn close_all_fds_on_exec(mut self) -> Self {
        self.close_all_fds_on_exec = true;
        self
    }

    pub fn log_msg(mut self, msg: &str) -> Self {
        self.logging_message = msg.to_string();
        self
    }
}

#[derive(Default)]
struct ExitStatus {
    exited: bool,
    exit_code_or_signal: i32,
}

/// Waits for `pid` to exit within `timeout_ms` using `pidfd_open` + `poll` + `waitid(P_PIDFD)`.
/// Falls back to `waitpid(WNOHANG)` polling if `pidfd_open` is unsupported.
fn waitpid_with_timeout(
    pid: c_int,
    mut timeout_ms: i32,
    ret_on_signal: bool,
    status: &mut ExitStatus,
) -> Result<(), c_int> {
    let pidfd = sys::pidfd_open(pid, 0);
    if pidfd < 0 {
        let e = sys::errno();
        if e == ESRCH {
            status.exited = true;
            return Ok(());
        }
        // Fallback for older kernels without pidfd_open
        return waitpid_poll_fallback(pid, timeout_ms, ret_on_signal, status);
    }

    let mut pfd = PollFd {
        fd: pidfd,
        events: POLLIN,
        revents: 0,
    };

    let mut ready;
    loop {
        let begin_ns = sys::nanotime();
        ready = unsafe { sys::poll(&mut pfd, 1, timeout_ms) };
        let end_ns = sys::nanotime();
        let waited_ms = ((end_ns.saturating_sub(begin_ns)) / 1_000_000) as i32;
        timeout_ms = (timeout_ms - waited_ms).max(0);
        if !(timeout_ms > 0 && ready == -1 && sys::errno() == EINTR) {
            break;
        }
    }

    if ready < 0 {
        let e = sys::errno();
        unsafe {
            sys::close(pidfd);
        }
        return Err(e);
    }
    if ready == 0 {
        unsafe {
            sys::close(pidfd);
        }
        return Err(ETIMEDOUT);
    }

    if (pfd.revents & POLLIN) != 0 {
        let mut info: SigInfo = unsafe { std::mem::zeroed() };
        let rc = unsafe { sys::waitid(P_PIDFD, pidfd as u32, &mut info, WEXITED | WNOHANG) };
        unsafe {
            sys::close(pidfd);
        }
        if rc == 0 {
            status.exit_code_or_signal = info.si_status;
            if info.si_code == CLD_EXITED {
                status.exited = true;
            } else if info.si_code == CLD_KILLED || info.si_code == CLD_DUMPED {
                status.exited = ret_on_signal;
            }
            return Ok(());
        }
        return Err(sys::errno());
    }

    unsafe {
        sys::close(pidfd);
    }
    Ok(())
}

fn waitpid_poll_fallback(
    pid: c_int,
    timeout_ms: i32,
    ret_on_signal: bool,
    status: &mut ExitStatus,
) -> Result<(), c_int> {
    let deadline_ns = sys::nanotime() + (timeout_ms.max(0) as u64) * 1_000_000;
    loop {
        let mut raw_status: c_int = 0;
        let r = unsafe { sys::waitpid(pid, &mut raw_status, WNOHANG) };
        if r == pid {
            if (raw_status & 0x7f) == 0 {
                status.exited = true;
                status.exit_code_or_signal = (raw_status >> 8) & 0xff;
            } else {
                status.exited = ret_on_signal;
                status.exit_code_or_signal = raw_status & 0x7f;
            }
            return Ok(());
        }
        if r < 0 {
            let e = sys::errno();
            if e == EINTR {
                continue;
            }
            return Err(e);
        }
        if sys::nanotime() >= deadline_ns {
            return Err(ETIMEDOUT);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Forks and executes `full_command`, writing its stdout to `out_fd`, enforcing `options.timeout_ms`.
pub fn run_command_to_fd(
    out_fd: RawFd,
    title: &str,
    full_command: &[&str],
    options: &CommandOptions,
) -> i32 {
    if full_command.is_empty() {
        myloge!("No arguments on run_command_to_fd({})", title);
        return -1;
    }

    let mut argv_strings: Vec<String> = Vec::with_capacity(full_command.len() + 2);
    if options.privilege_mode == PrivilegeMode::SuRoot {
        argv_strings.push(SU_PATH.to_string());
        argv_strings.push("root".to_string());
    }
    for &arg in full_command {
        argv_strings.push(arg.to_string());
    }

    let command_string = argv_strings.join(" ");

    if options.privilege_mode == PrivilegeMode::SuRoot && PropertiesHelper::is_user_build() {
        sys::write_str_fd(
            out_fd,
            &format!("Skipping '{}' on user build.\n", command_string),
        );
        return 0;
    }

    if !title.is_empty() {
        sys::write_str_fd(
            out_fd,
            &format!("------ {} ({}) ------\n", title, command_string),
        );
    }

    if !options.logging_message.is_empty() {
        mylogi!("{}: {}", options.logging_message, command_string);
    }

    let silent = options.output_mode == OutputMode::RedirectToStderr || options.close_all_fds_on_exec;
    let redirecting_to_fd = out_fd != STDOUT_FILENO;

    if PropertiesHelper::is_dry_run() && !options.always {
        if !title.is_empty() {
            sys::write_str_fd(out_fd, "\t(skipped on dry run)\n");
        } else if redirecting_to_fd {
            sys::write_str_fd(
                out_fd,
                &format!("{}: skipped on dry run\n", command_string),
            );
        }
        return 0;
    }

    // Prepare CStrings before fork so the child performs zero heap allocations.
    let c_args: Vec<CString> = match argv_strings
        .iter()
        .map(|s| CString::new(s.as_str()))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(v) => v,
        Err(_) => return -1,
    };
    let mut ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    ptrs.push(ptr::null());
    let devnull_c = CString::new("/dev/null").unwrap();

    let start_ns = sys::nanotime();
    let pid = unsafe { sys::fork() };

    if pid < 0 {
        let e = sys::strerror_string(sys::errno());
        if !silent {
            sys::write_str_fd(out_fd, &format!("*** fork: {}\n", e));
        }
        myloge!("*** fork: {}", e);
        return -1;
    }

    if pid == 0 {
        // Child process
        if options.privilege_mode == PrivilegeMode::DropRoot && sys::drop_root_user().is_err() {
            unsafe {
                sys::_exit(1);
            }
        }

        unsafe {
            if options.close_all_fds_on_exec {
                let dn_in = sys::open(devnull_c.as_ptr(), O_RDONLY);
                if dn_in >= 0 {
                    sys::dup2(dn_in, STDIN_FILENO);
                    sys::close(dn_in);
                }
                let dn_out = sys::open(devnull_c.as_ptr(), O_WRONLY);
                if dn_out >= 0 {
                    sys::dup2(dn_out, STDOUT_FILENO);
                    sys::dup2(dn_out, STDERR_FILENO);
                    sys::close(dn_out);
                }
                for fd in 3..1000 {
                    sys::close(fd);
                }
            } else if silent {
                sys::dup2(STDERR_FILENO, STDOUT_FILENO);
            } else if redirecting_to_fd {
                sys::dup2(out_fd, STDOUT_FILENO);
                sys::close(out_fd);
            }

            sys::prctl(PR_SET_PDEATHSIG, SIGKILL);
            sys::ignore_sigpipe();
            sys::execvp(ptrs[0], ptrs.as_ptr());
            sys::_exit(127);
        }
    }

    // Parent process
    let mut status = ExitStatus::default();
    let timeout_ms = options.timeout_ms.clamp(0, i32::MAX as i64) as i32;
    let wait_res = waitpid_with_timeout(pid, timeout_ms, false, &mut status);
    let elapsed_s = (sys::nanotime().saturating_sub(start_ns)) as f64 / NANOS_PER_SEC;

    if let Err(err) = wait_res {
        if err == ETIMEDOUT {
            let msg = format!(
                "*** command '{}' timed out after {:.3}s (killing pid {})\n",
                command_string, elapsed_s, pid
            );
            if !silent {
                sys::write_str_fd(out_fd, &msg);
            }
            myloge!("{}", msg.trim_end());
        } else {
            let msg = format!(
                "*** command '{}': Error after {:.4}s (killing pid {})\n",
                command_string, elapsed_s, pid
            );
            if !silent {
                sys::write_str_fd(out_fd, &msg);
            }
            myloge!("{}", msg.trim_end());
        }

        unsafe {
            sys::kill(pid, SIGTERM);
        }
        if waitpid_with_timeout(pid, 5001, true, &mut status).is_err() {
            unsafe {
                sys::kill(pid, SIGKILL);
            }
            if waitpid_with_timeout(pid, 5002, true, &mut status).is_err() {
                let msg = format!(
                    "could not kill command '{}' (pid {}) even with SIGKILL.\n",
                    command_string, pid
                );
                if !silent {
                    sys::write_str_fd(out_fd, &msg);
                }
                myloge!("{}", msg.trim_end());
            }
        }
        return -1;
    }

    if !status.exited {
        let msg = format!(
            "*** command '{}' failed: killed by signal {}\n",
            command_string, status.exit_code_or_signal
        );
        if !silent {
            sys::write_str_fd(out_fd, &msg);
        }
        myloge!("{}", msg.trim_end());
    } else if status.exit_code_or_signal != 0 {
        let msg = format!(
            "*** command '{}' failed: exit code {}\n",
            command_string, status.exit_code_or_signal
        );
        if !silent {
            sys::write_str_fd(out_fd, &msg);
        }
        myloge!("{}", msg.trim_end());
    }

    status.exit_code_or_signal
}

/// Runs `/system/bin/dumpsys -T <timeout_ms> <dumpsys_args...>`.
pub fn run_dumpsys_to_fd(
    out_fd: RawFd,
    title: &str,
    dumpsys_args: &[&str],
    options: &CommandOptions,
    dumpsys_timeout_ms: i64,
) -> i32 {
    let t_ms = if dumpsys_timeout_ms > 0 {
        dumpsys_timeout_ms
    } else {
        options.timeout_ms
    };
    let t_str = t_ms.to_string();
    let mut full: Vec<&str> = Vec::with_capacity(dumpsys_args.len() + 3);
    full.push("/system/bin/dumpsys");
    full.push("-T");
    full.push(&t_str);
    full.extend_from_slice(dumpsys_args);
    run_command_to_fd(out_fd, title, &full, options)
}

/// Dumps a file from path into `out_fd` with exact AOSP section header and 30s initial read timeout.
pub fn dump_file_to_fd(out_fd: RawFd, title: &str, path: &str) -> i32 {
    let cpath = match CString::new(path) {
        Ok(c) => c,
        Err(_) => return -1,
    };
    let fd = unsafe {
        loop {
            let f = sys::open(cpath.as_ptr(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if f < 0 && sys::errno() == EINTR {
                continue;
            }
            break f;
        }
    };
    if fd < 0 {
        let err = sys::strerror_string(sys::errno());
        if title.is_empty() {
            sys::write_str_fd(out_fd, &format!("*** Error dumping {}: {}\n", path, err));
        } else {
            sys::write_str_fd(
                out_fd,
                &format!("*** Error dumping {} ({}): {}\n", path, title, err),
            );
        }
        return -1;
    }

    let rc = dump_file_from_fd_to_fd(out_fd, title, path, fd, PropertiesHelper::is_dry_run());
    unsafe {
        sys::close(fd);
    }
    rc
}

pub fn dump_file_from_fd_to_fd(
    out_fd: RawFd,
    title: &str,
    path: &str,
    fd: RawFd,
    dry_run: bool,
) -> i32 {
    if !title.is_empty() {
        let show_mtime = !path.starts_with("/proc/")
            && !path.starts_with("/sys/")
            && !path.starts_with("/d/");
        if show_mtime {
            let mtime = sys::file_mtime(path, 0);
            if mtime > 0 {
                let stamp = sys::format_header_date(mtime);
                sys::write_str_fd(out_fd, &format!("------ {} ({}: {}) ------\n", title, path, stamp));
            } else {
                sys::write_str_fd(out_fd, &format!("------ {} ({}) ------\n", title, path));
            }
        } else {
            sys::write_str_fd(out_fd, &format!("------ {} ({}) ------\n", title, path));
        }
        unsafe {
            sys::fsync(out_fd);
        }
    }

    if dry_run {
        if out_fd != STDOUT_FILENO {
            sys::write_str_fd(out_fd, &format!("{}: skipped on dry run\n", path));
        } else if !title.is_empty() {
            sys::write_str_fd(out_fd, "\t(skipped on dry run)\n");
        }
        unsafe {
            sys::fsync(out_fd);
        }
        return 0;
    }

    let mut newline = false;
    let mut poll_timeout_ms: c_int = 30_000;
    let mut buf = [0u8; 65536];

    loop {
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        let ret = unsafe {
            loop {
                let r = sys::poll(&mut pfd, 1, poll_timeout_ms);
                if r < 0 && sys::errno() == EINTR {
                    continue;
                }
                break r;
            }
        };
        if ret == -1 {
            sys::write_str_fd(
                out_fd,
                &format!(
                    "*** {}: poll failed: {}\n",
                    path,
                    sys::strerror_string(sys::errno())
                ),
            );
            newline = true;
            break;
        } else if ret == 0 && poll_timeout_ms != 0 {
            sys::write_str_fd(
                out_fd,
                &format!("*** {}: Timed out after {}s\n", path, poll_timeout_ms / 1000),
            );
            newline = true;
            break;
        } else {
            let n = unsafe {
                loop {
                    let r = sys::read(fd, buf.as_mut_ptr() as *mut c_void, buf.len());
                    if r < 0 && sys::errno() == EINTR {
                        continue;
                    }
                    break r;
                }
            };
            if n > 0 {
                let slice = &buf[..n as usize];
                let _ = sys::write_all_fd(out_fd, slice);
                newline = slice[slice.len() - 1] == b'\n';
            } else {
                if n < 0 {
                    sys::write_str_fd(
                        out_fd,
                        &format!(
                            "*** {}: Failed to read from fd: {}",
                            path,
                            sys::strerror_string(sys::errno())
                        ),
                    );
                    newline = true;
                }
                break;
            }
        }
        poll_timeout_ms = 0;
    }

    if !newline {
        sys::write_str_fd(out_fd, "\n");
    }
    if !title.is_empty() {
        sys::write_str_fd(out_fd, "\n");
    }
    0
}

/// RAII duration logger matching `DurationReporter`.
pub struct DurationReporter {
    title: String,
    logcat_only: bool,
    out_fd: RawFd,
    started_ns: u64,
}

impl DurationReporter {
    pub fn new(title: &str, logcat_only: bool, out_fd: RawFd) -> Self {
        Self {
            title: title.to_string(),
            logcat_only,
            out_fd,
            started_ns: sys::nanotime(),
        }
    }
}

impl Drop for DurationReporter {
    fn drop(&mut self) {
        let elapsed_s = (sys::nanotime().saturating_sub(self.started_ns)) as f64 / NANOS_PER_SEC;
        if self.logcat_only {
            mylogi!("Duration of '{}': {:.2}s", self.title, elapsed_s);
        } else {
            sys::write_str_fd(
                self.out_fd,
                &format!("------ {:.3}s was the duration of '{}' ------\n\n", elapsed_s, self.title),
            );
        }
    }
}
