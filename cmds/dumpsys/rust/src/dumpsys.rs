// Copyright (C) 2009 The Android Open Source Project
// Copyright (C) 2026 Yasvara OS (Pure Rust rewrite)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Core `dumpsys` CLI parsing, service enumeration, pipe-redirected threaded dump
//! execution, `poll(2)` timeout enforcement, and exact AOSP output formatting.

use std::io::Write;
use std::os::raw::{c_char, c_int, c_long, c_short, c_void};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::binder_ffi::{
    self, BinderIoctlClient, ServiceBinder, DUMP_FLAG_PRIORITY_ALL, DUMP_FLAG_PRIORITY_CRITICAL,
    DUMP_FLAG_PRIORITY_DEFAULT, DUMP_FLAG_PRIORITY_HIGH, DUMP_FLAG_PRIORITY_NORMAL,
    DUMP_FLAG_PROTO, STATUS_INVALID_OPERATION, STATUS_NAME_NOT_FOUND, STATUS_OK, STATUS_TIMED_OUT,
};

const STDOUT_FILENO: c_int = 1;
const EINTR: c_int = 4;
const POLLIN: c_short = 0x0001;

const PROTO_ARG: &str = "--proto";
const PRIORITY_ARG: &str = "--dump-priority";
const PRIORITY_ARG_CRITICAL: &str = "CRITICAL";
const PRIORITY_ARG_HIGH: &str = "HIGH";
const PRIORITY_ARG_NORMAL: &str = "NORMAL";

const TYPE_DUMP: u32 = 0x1;
const TYPE_PID: u32 = 0x2;
const TYPE_STABILITY: u32 = 0x4;
const TYPE_THREAD: u32 = 0x8;
const TYPE_CLIENTS: u32 = 0x10;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ServiceBehavior {
    DumpIfStarted,
    WaitUntilStarted,
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

#[repr(C)]
#[derive(Default)]
struct Tm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

extern "C" {
    fn pipe(fds: *mut c_int) -> c_int;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
    fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
}

struct OwnedFd(c_int);

impl OwnedFd {
    fn raw(&self) -> c_int {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe { close(self.0) };
            self.0 = -1;
        }
    }
}

fn write_fully(fd: c_int, mut data: &[u8]) -> Result<(), c_int> {
    while !data.is_empty() {
        let n = unsafe { write(fd, data.as_ptr() as *const c_void, data.len()) };
        if n < 0 {
            let err = binder_ffi::last_errno();
            if err == EINTR {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(binder_ffi::last_errno());
        }
        data = &data[n as usize..];
    }
    Ok(())
}

fn write_str_to_fd(s: &str, fd: c_int) -> bool {
    write_fully(fd, s.as_bytes()).is_ok()
}

fn usage() {
    let _ = write!(
        std::io::stderr(),
        "usage: dumpsys\n\
         \x20        To dump all services.\n\
         or:\n\
         \x20      dumpsys [-t TIMEOUT] [--priority LEVEL] [--clients] [--dump] [--pid] [--thread] \
         [--help | -l | --skip SERVICES | [-w] SERVICE [ARGS]]\n\
         \x20        --help: shows this help\n\
         \x20        -l: only list services, do not dump them\n\
         \x20        -t TIMEOUT_SEC: TIMEOUT to use in seconds instead of default 10 seconds\n\
         \x20        -T TIMEOUT_MS: TIMEOUT to use in milliseconds instead of default 10 seconds\n\
         \x20        --clients: dump client PIDs instead of usual dump\n\
         \x20        --dump: ask the service to dump itself (this is the default)\n\
         \x20        --pid: dump PID instead of usual dump\n\
         \x20        --proto: filter services that support dumping data in proto format. Dumps\n\
         \x20              will be in proto format.\n\
         \x20        --priority LEVEL: filter services based on specified priority\n\
         \x20              LEVEL must be one of CRITICAL | HIGH | NORMAL\n\
         \x20        --skip SERVICES: dumps all services but SERVICES (comma-separated list)\n\
         \x20        --stability: dump binder stability information instead of usual dump\n\
         \x20        --thread: dump thread usage instead of usual dump\n\
         \x20        -w: wait for service indefinitely to be ready before dumping\n\
         \x20        SERVICE [ARGS]: dumps only service SERVICE, optionally passing ARGS to it\n"
    );
}

fn convert_priority_type_to_bitmask(priority_type: &str) -> Option<i32> {
    match priority_type {
        PRIORITY_ARG_CRITICAL => Some(DUMP_FLAG_PRIORITY_CRITICAL),
        PRIORITY_ARG_HIGH => Some(DUMP_FLAG_PRIORITY_HIGH),
        PRIORITY_ARG_NORMAL => Some(DUMP_FLAG_PRIORITY_NORMAL),
        _ => None,
    }
}

fn convert_bitmask_to_priority_type(bitmask: i32) -> &'static str {
    match bitmask {
        DUMP_FLAG_PRIORITY_CRITICAL => PRIORITY_ARG_CRITICAL,
        DUMP_FLAG_PRIORITY_HIGH => PRIORITY_ARG_HIGH,
        DUMP_FLAG_PRIORITY_NORMAL => PRIORITY_ARG_NORMAL,
        _ => "",
    }
}

fn is_skipped(skipped: &[String], service: &str) -> bool {
    skipped.iter().any(|s| s == service)
}

fn report_dump_error(service_name: &str, error: i32, context: &str) {
    if error == STATUS_OK {
        return;
    }
    eprintln!(
        "Error with service '{}' while {}: {}",
        service_name,
        context,
        binder_ffi::status_to_string(error)
    );
}

fn dump_pid_to_fd(service_name: &str, fd: c_int, exclusive: bool) -> i32 {
    let client = match BinderIoctlClient::open() {
        Ok(c) => c,
        Err(e) => return e,
    };
    let handle = match client.check_service_handle(service_name) {
        Ok(Some(h)) => h,
        Ok(None) => return STATUS_NAME_NOT_FOUND,
        Err(e) => return e,
    };
    let pid_res = client.get_debug_pid(handle);
    client.release_handle(handle);

    match pid_res {
        Ok(pid) => {
            if !exclusive {
                write_str_to_fd("Service host process PID: ", fd);
            }
            write_str_to_fd(&format!("{pid}\n"), fd);
            STATUS_OK
        }
        Err(e) => e,
    }
}

fn dump_stability_to_fd(service: &ServiceBinder, fd: c_int) -> i32 {
    let msg = format!("Stability: {}\n", service.stability_string());
    write_str_to_fd(&msg, fd);
    STATUS_OK
}

fn dump_threads_to_fd(service_name: &str, fd: c_int) -> i32 {
    let client = match BinderIoctlClient::open() {
        Ok(c) => c,
        Err(e) => return e,
    };
    let handle = match client.check_service_handle(service_name) {
        Ok(Some(h)) => h,
        Ok(None) => return STATUS_NAME_NOT_FOUND,
        Err(e) => return e,
    };
    let pid_res = client.get_debug_pid(handle);
    client.release_handle(handle);

    let pid = match pid_res {
        Ok(p) => p,
        Err(e) => return e,
    };
    let info = match binder_ffi::get_binder_pid_info(pid) {
        Ok(i) => i,
        Err(e) => return e,
    };
    let msg = format!("Threads in use: {}/{}\n", info.thread_usage, info.thread_count);
    write_str_to_fd(&msg, fd);
    STATUS_OK
}

fn dump_clients_to_fd(service: &ServiceBinder, service_name: &str, fd: c_int) -> i32 {
    if !service.is_remote() {
        write_str_to_fd("Client PIDs are not available for local binders.\n", fd);
        return STATUS_OK;
    }
    let client = match BinderIoctlClient::open() {
        Ok(c) => c,
        Err(e) => return e,
    };
    let handle = match client.check_service_handle(service_name) {
        Ok(Some(h)) => h,
        Ok(None) => return STATUS_OK,
        Err(e) => return e,
    };
    let service_pid = match client.get_debug_pid(handle) {
        Ok(p) => p,
        Err(e) => {
            client.release_handle(handle);
            return e;
        }
    };
    let my_pid = unsafe { binder_ffi::getpid() };
    let pids_res = binder_ffi::get_binder_client_pids(my_pid, service_pid, handle);
    client.release_handle(handle);

    match pids_res {
        Ok(pids) => {
            let joined = pids
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            write_str_to_fd(&format!("Client PIDs: {joined}\n"), fd);
            STATUS_OK
        }
        Err(e) => e,
    }
}

pub struct Dumpsys {
    active_thread: Option<JoinHandle<()>>,
    redirect_fd: Option<OwnedFd>,
}

impl Dumpsys {
    pub fn new() -> Self {
        Self {
            active_thread: None,
            redirect_fd: None,
        }
    }

    pub fn run(&mut self, raw_args: &[String]) -> i32 {
        let mut services: Vec<String> = Vec::new();
        let mut args: Vec<String> = Vec::new();
        let mut skipped_services: Vec<String> = Vec::new();
        let mut show_list_only = false;
        let mut skip_services = false;
        let mut wait_for_service = false;
        let mut as_proto = false;
        let mut dump_type_flags: u32 = 0;
        let mut timeout_arg_ms: i64 = 10_000;
        let mut priority_flags: i32 = DUMP_FLAG_PRIORITY_ALL;

        // Parse options matching `getopt_long(argc, argv, "+t:T:lw", longOptions, ...)`.
        // The leading '+' enforces POSIX order: stop option parsing at the first
        // non-option argument so trailing flags are forwarded to the target service.
        let mut idx = 0usize;
        while idx < raw_args.len() {
            let arg = &raw_args[idx];
            if arg == "--" {
                idx += 1;
                break;
            }
            if !arg.starts_with('-') || arg == "-" {
                break;
            }

            if let Some(long_opt) = arg.strip_prefix("--") {
                let (opt_name, inline_val) = match long_opt.split_once('=') {
                    Some((k, v)) => (k, Some(v)),
                    None => (long_opt, None),
                };
                match opt_name {
                    "help" => {
                        usage();
                        return 0;
                    }
                    "skip" => skip_services = true,
                    "proto" => as_proto = true,
                    "dump" => dump_type_flags |= TYPE_DUMP,
                    "pid" => dump_type_flags |= TYPE_PID,
                    "stability" => dump_type_flags |= TYPE_STABILITY,
                    "thread" => dump_type_flags |= TYPE_THREAD,
                    "clients" => dump_type_flags |= TYPE_CLIENTS,
                    "priority" => {
                        let val = if let Some(v) = inline_val {
                            v
                        } else {
                            idx += 1;
                            if idx >= raw_args.len() {
                                eprintln!();
                                usage();
                                return -1;
                            }
                            &raw_args[idx]
                        };
                        match convert_priority_type_to_bitmask(val) {
                            Some(mask) => priority_flags = mask,
                            None => {
                                eprintln!();
                                usage();
                                return -1;
                            }
                        }
                    }
                    _ => {
                        eprintln!();
                        usage();
                        return -1;
                    }
                }
                idx += 1;
            } else {
                // Short options: -t <sec>, -T <ms>, -l, -w (supports bundled flags e.g. -lw or -t5).
                let chars: Vec<char> = arg[1..].chars().collect();
                let mut ci = 0usize;
                while ci < chars.len() {
                    match chars[ci] {
                        'l' => {
                            show_list_only = true;
                            ci += 1;
                        }
                        'w' => {
                            wait_for_service = true;
                            ci += 1;
                        }
                        't' => {
                            let val_str = if ci + 1 < chars.len() {
                                let rest: String = chars[ci + 1..].iter().collect();
                                ci = chars.len();
                                rest
                            } else {
                                idx += 1;
                                if idx >= raw_args.len() {
                                    eprintln!();
                                    usage();
                                    return -1;
                                }
                                ci = chars.len();
                                raw_args[idx].clone()
                            };
                            match val_str.parse::<i64>() {
                                Ok(secs) if secs > 0 && secs.checked_mul(1000).is_some() => {
                                    timeout_arg_ms = secs * 1000;
                                }
                                _ => {
                                    eprintln!(
                                        "Error: invalid timeout(seconds) number: '{val_str}'"
                                    );
                                    return -1;
                                }
                            }
                        }
                        'T' => {
                            let val_str = if ci + 1 < chars.len() {
                                let rest: String = chars[ci + 1..].iter().collect();
                                ci = chars.len();
                                rest
                            } else {
                                idx += 1;
                                if idx >= raw_args.len() {
                                    eprintln!();
                                    usage();
                                    return -1;
                                }
                                ci = chars.len();
                                raw_args[idx].clone()
                            };
                            match val_str.parse::<i64>() {
                                Ok(ms) if ms > 0 => {
                                    timeout_arg_ms = ms;
                                }
                                _ => {
                                    eprintln!(
                                        "Error: invalid timeout(milliseconds) number: '{val_str}'"
                                    );
                                    return -1;
                                }
                            }
                        }
                        _ => {
                            eprintln!();
                            usage();
                            return -1;
                        }
                    }
                }
                idx += 1;
            }
        }

        if dump_type_flags == 0 {
            dump_type_flags = TYPE_DUMP;
        }

        let first_positional = idx;
        for (offset, item) in raw_args[first_positional..].iter().enumerate() {
            if skip_services {
                skipped_services.push(item.clone());
            } else if offset == 0 {
                services.push(item.clone());
            } else {
                // Backward compatibility: if --proto is passed as a service arg,
                // treat the dump request as proto as well.
                if !as_proto && item == PROTO_ARG {
                    as_proto = true;
                }
                args.push(item.clone());
            }
        }

        if (skip_services && skipped_services.is_empty())
            || (wait_for_service && services.is_empty())
            || (show_list_only && (!services.is_empty() || !skipped_services.is_empty()))
        {
            usage();
            return -1;
        }

        if services.is_empty() || show_list_only {
            services = Self::list_services(priority_flags, as_proto);
            Self::set_service_args(&mut args, as_proto, priority_flags);
        }

        let n = services.len();
        if n > 1 || show_list_only {
            println!("Currently running services:");
            for svc in &services {
                if ServiceBinder::check_service(svc).is_some() {
                    let skipped = is_skipped(&skipped_services, svc);
                    if skipped {
                        println!("  {svc} (skipped)");
                    } else {
                        println!("  {svc}");
                    }
                }
            }
            let _ = std::io::stdout().flush();
        }

        if show_list_only {
            return 0;
        }

        let behavior = if wait_for_service {
            ServiceBehavior::WaitUntilStarted
        } else {
            ServiceBehavior::DumpIfStarted
        };

        let timeout = Duration::from_millis(timeout_arg_ms as u64);
        for service_name in &services {
            if is_skipped(&skipped_services, service_name) {
                continue;
            }

            if self.start_dump_thread(dump_type_flags, service_name, &args, behavior) == STATUS_OK {
                let add_separator = n > 1;
                if add_separator {
                    Self::write_dump_header(STDOUT_FILENO, service_name, priority_flags);
                }

                let (status, elapsed, _bytes_written) =
                    self.write_dump(STDOUT_FILENO, service_name, timeout, as_proto);

                if status == STATUS_TIMED_OUT {
                    println!(
                        "\n*** SERVICE '{service_name}' DUMP TIMEOUT ({timeout_arg_ms}ms) EXPIRED ***\n"
                    );
                    let _ = std::io::stdout().flush();
                }

                if add_separator {
                    Self::write_dump_footer(STDOUT_FILENO, service_name, elapsed);
                }

                let dump_complete = status == STATUS_OK;
                self.stop_dump_thread(dump_complete);
            }
        }

        0
    }

    pub fn list_services(priority_filter_flags: i32, filter_by_proto: bool) -> Vec<String> {
        let Ok(client) = BinderIoctlClient::open() else {
            return Vec::new();
        };
        let mut services = client
            .list_services(priority_filter_flags)
            .unwrap_or_default();
        services.sort();

        if filter_by_proto {
            let mut proto_services = client
                .list_services(DUMP_FLAG_PROTO)
                .unwrap_or_default();
            proto_services.sort();

            let mut intersection = Vec::new();
            let mut i = 0usize;
            let mut j = 0usize;
            while i < services.len() && j < proto_services.len() {
                match services[i].cmp(&proto_services[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        intersection.push(services[i].clone());
                        i += 1;
                        j += 1;
                    }
                }
            }
            services = intersection;
        }

        services
    }

    pub fn set_service_args(args: &mut Vec<String>, as_proto: bool, priority_flags: i32) {
        if as_proto {
            args.insert(0, PROTO_ARG.to_string());
        }

        if priority_flags == DUMP_FLAG_PRIORITY_ALL
            || priority_flags == DUMP_FLAG_PRIORITY_NORMAL
            || priority_flags == DUMP_FLAG_PRIORITY_DEFAULT
        {
            args.insert(0, "-a".to_string());
        }

        if priority_flags == DUMP_FLAG_PRIORITY_CRITICAL
            || priority_flags == DUMP_FLAG_PRIORITY_HIGH
            || priority_flags == DUMP_FLAG_PRIORITY_NORMAL
        {
            let priority_type = convert_bitmask_to_priority_type(priority_flags);
            args.insert(0, PRIORITY_ARG.to_string());
            args.insert(1, priority_type.to_string());
        }
    }

    fn start_dump_thread(
        &mut self,
        dump_type_flags: u32,
        service_name: &str,
        args: &[String],
        behavior: ServiceBehavior,
    ) -> i32 {
        let service = match behavior {
            ServiceBehavior::WaitUntilStarted => ServiceBinder::wait_for_service(service_name),
            ServiceBehavior::DumpIfStarted => ServiceBinder::check_service(service_name),
        };
        let Some(service) = service else {
            eprintln!("Can't find service: {service_name}");
            return STATUS_NAME_NOT_FOUND;
        };

        let mut fds = [-1 as c_int; 2];
        if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
            let err = binder_ffi::last_errno();
            eprintln!(
                "Failed to create pipe to dump service info for {}: {}",
                service_name,
                binder_ffi::errno_string(err)
            );
            return -err;
        }

        self.redirect_fd = Some(OwnedFd(fds[0]));
        let remote_end = OwnedFd(fds[1]);
        let name_owned = service_name.to_string();
        let args_owned = args.to_vec();

        let handle = thread::spawn(move || {
            let fd = remote_end.raw();
            if (dump_type_flags & TYPE_PID) != 0 {
                let err = dump_pid_to_fd(&name_owned, fd, dump_type_flags == TYPE_PID);
                report_dump_error(&name_owned, err, "dumping PID");
            }
            if (dump_type_flags & TYPE_STABILITY) != 0 {
                let err = dump_stability_to_fd(&service, fd);
                report_dump_error(&name_owned, err, "dumping stability");
            }
            if (dump_type_flags & TYPE_THREAD) != 0 {
                let err = dump_threads_to_fd(&name_owned, fd);
                report_dump_error(&name_owned, err, "dumping thread info");
            }
            if (dump_type_flags & TYPE_CLIENTS) != 0 {
                let err = dump_clients_to_fd(&service, &name_owned, fd);
                report_dump_error(&name_owned, err, "dumping clients info");
            }
            // Other types always act as a header; actual dump is usually longer.
            if (dump_type_flags & TYPE_DUMP) != 0 {
                let err = service.dump(fd, &args_owned);
                report_dump_error(&name_owned, err, "dumping");
            }
            drop(remote_end);
        });

        self.active_thread = Some(handle);
        STATUS_OK
    }

    fn stop_dump_thread(&mut self, dump_complete: bool) {
        if let Some(handle) = self.active_thread.take() {
            if dump_complete {
                let _ = handle.join();
            }
            // If not complete (e.g. timed out), dropping JoinHandle detaches the thread.
        }
        // Close read end of the dump output redirection pipe.
        self.redirect_fd = None;
    }

    fn write_dump_header(fd: c_int, service_name: &str, priority_flags: i32) {
        let mut msg = String::from(
            "-------------------------------------------------------------------------------\n",
        );
        if priority_flags == DUMP_FLAG_PRIORITY_ALL
            || priority_flags == DUMP_FLAG_PRIORITY_NORMAL
            || priority_flags == DUMP_FLAG_PRIORITY_DEFAULT
        {
            msg.push_str(&format!("DUMP OF SERVICE {service_name}:\n"));
        } else {
            let priority_type = convert_bitmask_to_priority_type(priority_flags);
            msg.push_str(&format!("DUMP OF SERVICE {priority_type} {service_name}:\n"));
        }
        write_str_to_fd(&msg, fd);
    }

    fn write_dump(
        &self,
        fd: c_int,
        service_name: &str,
        timeout: Duration,
        as_proto: bool,
    ) -> (i32, Duration, usize) {
        let mut status = STATUS_OK;
        let mut total_bytes = 0usize;
        let start = Instant::now();
        let end = start + timeout;

        let Some(ref redirect) = self.redirect_fd else {
            return (STATUS_INVALID_OPERATION, Duration::ZERO, 0);
        };
        let service_dump_fd = redirect.raw();

        let mut pfd = PollFd {
            fd: service_dump_fd,
            events: POLLIN,
            revents: 0,
        };
        let mut buf = [0u8; 4096];

        loop {
            let time_left_ms = || -> c_int {
                let now = Instant::now();
                if now >= end {
                    0
                } else {
                    let ms = (end - now).as_millis();
                    ms.min(c_int::MAX as u128) as c_int
                }
            };

            let rc = loop {
                let left = time_left_ms();
                let r = unsafe { poll(&mut pfd as *mut PollFd, 1, left) };
                if r < 0 && binder_ffi::last_errno() == EINTR {
                    continue;
                }
                break r;
            };

            if rc < 0 {
                let err = binder_ffi::last_errno();
                eprintln!(
                    "Error in poll while dumping service {} : {}",
                    service_name,
                    binder_ffi::errno_string(err)
                );
                status = -err;
                break;
            } else if rc == 0 || time_left_ms() == 0 {
                status = STATUS_TIMED_OUT;
                break;
            }

            let read_rc = loop {
                let r = unsafe {
                    read(
                        service_dump_fd,
                        buf.as_mut_ptr() as *mut c_void,
                        buf.len(),
                    )
                };
                if r < 0 && binder_ffi::last_errno() == EINTR {
                    continue;
                }
                break r;
            };

            if read_rc < 0 {
                let err = binder_ffi::last_errno();
                eprintln!(
                    "Failed to read while dumping service {}: {}",
                    service_name,
                    binder_ffi::errno_string(err)
                );
                status = -err;
                break;
            } else if read_rc == 0 {
                // EOF.
                break;
            }

            let n = read_rc as usize;
            if let Err(err) = write_fully(fd, &buf[..n]) {
                eprintln!(
                    "Failed to write while dumping service {}: {}",
                    service_name,
                    binder_ffi::errno_string(err)
                );
                status = -err;
                break;
            }
            total_bytes += n;
        }

        if status == STATUS_TIMED_OUT && !as_proto {
            let msg = format!(
                "\n*** SERVICE '{}' DUMP TIMEOUT ({}ms) EXPIRED ***\n\n",
                service_name,
                timeout.as_millis()
            );
            write_str_to_fd(&msg, fd);
        }

        (status, start.elapsed(), total_bytes)
    }

    fn write_dump_footer(fd: c_int, service_name: &str, elapsed: Duration) {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut tm = Tm::default();
        unsafe { localtime_r(&now_secs as *const i64, &mut tm as *mut Tm) };

        let timestamp = format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        );
        let msg = format!(
            "--------- {:.3}s was the duration of dumpsys {}, ending at: {}\n",
            elapsed.as_secs_f64(),
            service_name,
            timestamp
        );
        write_str_to_fd(&msg, fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_service_args_priority_and_proto() {
        let mut args = vec!["extra".to_string()];
        Dumpsys::set_service_args(&mut args, true, DUMP_FLAG_PRIORITY_CRITICAL);
        assert_eq!(args, vec!["--dump-priority", "CRITICAL", "--proto", "extra"]);

        let mut args_normal = Vec::new();
        Dumpsys::set_service_args(&mut args_normal, false, DUMP_FLAG_PRIORITY_NORMAL);
        assert_eq!(args_normal, vec!["--dump-priority", "NORMAL", "-a"]);

        let mut args_all = Vec::new();
        Dumpsys::set_service_args(&mut args_all, true, DUMP_FLAG_PRIORITY_ALL);
        assert_eq!(args_all, vec!["-a", "--proto"]);
    }

    #[test]
    fn priority_conversion_roundtrip() {
        assert_eq!(
            convert_priority_type_to_bitmask("CRITICAL"),
            Some(DUMP_FLAG_PRIORITY_CRITICAL)
        );
        assert_eq!(
            convert_priority_type_to_bitmask("HIGH"),
            Some(DUMP_FLAG_PRIORITY_HIGH)
        );
        assert_eq!(
            convert_priority_type_to_bitmask("NORMAL"),
            Some(DUMP_FLAG_PRIORITY_NORMAL)
        );
        assert_eq!(convert_priority_type_to_bitmask("INVALID"), None);
        assert_eq!(
            convert_bitmask_to_priority_type(DUMP_FLAG_PRIORITY_HIGH),
            "HIGH"
        );
    }
}
