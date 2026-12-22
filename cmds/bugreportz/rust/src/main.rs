// Copyright (C) 2016 The Android Open Source Project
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

//! Pure Rust rewrite of Android `bugreportz` (`frameworks/native/cmds/bugreportz`).
//! Zero external crates (`std` + raw Bionic libc FFI only).

use std::ffi::{CStr, CString};
use std::io::Write;
use std::os::raw::{c_char, c_int, c_long, c_uint, c_void};
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

const VERSION: &str = "1.2";
const BEGIN_PREFIX: &[u8] = b"BEGIN:";
const PROGRESS_PREFIX: &[u8] = b"PROGRESS:";
const DUMPSTATE_SOCKET_PATH: &[u8] = b"/dev/socket/dumpstate";

const AF_UNIX: c_int = 1;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 1;
const SO_RCVTIMEO: c_int = 20;
const STDOUT_FILENO: c_int = 1;
const EINTR: c_int = 4;
const EAGAIN: c_int = 11;
const ETIMEDOUT: c_int = 110;

#[repr(C)]
struct TimeVal {
    tv_sec: c_long,
    tv_usec: c_long,
}

#[repr(C)]
struct SockAddrUn {
    sun_family: u16,
    sun_path: [u8; 108],
}

extern "C" {
    fn __system_property_set(key: *const c_char, value: *const c_char) -> c_int;
    fn socket(domain: c_int, sock_type: c_int, protocol: c_int) -> c_int;
    fn connect(sockfd: c_int, addr: *const SockAddrUn, addrlen: c_uint) -> c_int;
    fn setsockopt(
        sockfd: c_int,
        level: c_int,
        optname: c_int,
        optval: *const c_void,
        optlen: c_uint,
    ) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
    fn strerror(errnum: c_int) -> *const c_char;
    #[cfg_attr(target_os = "android", link_name = "__errno")]
    #[cfg_attr(not(target_os = "android"), link_name = "__errno_location")]
    fn errno_location() -> *mut c_int;
}

#[inline]
fn last_errno() -> c_int {
    unsafe { *errno_location() }
}

fn errno_string(err: c_int) -> String {
    unsafe {
        let ptr = strerror(err);
        if ptr.is_null() {
            format!("Unknown error {err}")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

fn property_set(key: &str, value: &str) -> c_int {
    let Ok(c_key) = CString::new(key) else {
        return -1;
    };
    let Ok(c_val) = CString::new(value) else {
        return -1;
    };
    unsafe { __system_property_set(c_key.as_ptr(), c_val.as_ptr()) }
}

fn show_usage() {
    let _ = write!(
        std::io::stderr(),
        "usage: bugreportz [-hpsv]\n\
         \x20 -h: to display this help message\n\
         \x20 -p: display progress\n\
         \x20 -s: stream content to standard output\n\
         \x20 -v: to display the version\n\
         \x20 or no arguments to generate a zipped bugreport\n"
    );
}

fn show_version() {
    let _ = writeln!(std::io::stderr(), "{VERSION}");
}

/// Connects to `/dev/socket/dumpstate` (matching `socket_local_client("dumpstate",
/// ANDROID_SOCKET_NAMESPACE_RESERVED, SOCK_STREAM)`).
fn connect_dumpstate_socket() -> Result<c_int, c_int> {
    let fd = unsafe { socket(AF_UNIX, SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(last_errno());
    }

    let mut addr = SockAddrUn {
        sun_family: AF_UNIX as u16,
        sun_path: [0u8; 108],
    };
    let path_len = DUMPSTATE_SOCKET_PATH.len();
    addr.sun_path[..path_len].copy_from_slice(DUMPSTATE_SOCKET_PATH);
    let addr_len = (std::mem::size_of::<u16>() + path_len + 1) as c_uint;

    let rc = unsafe { connect(fd, &addr as *const SockAddrUn, addr_len) };
    if rc < 0 {
        let err = last_errno();
        unsafe {
            close(fd);
        }
        return Err(err);
    }

    Ok(fd)
}

fn read_retry(fd: c_int, buf: &mut [u8]) -> Result<usize, c_int> {
    loop {
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n >= 0 {
            return Ok(n as usize);
        }
        let err = last_errno();
        if err == EINTR {
            continue;
        }
        return Err(err);
    }
}

fn write_fully(fd: c_int, mut data: &[u8]) -> Result<(), c_int> {
    while !data.is_empty() {
        let n = unsafe { write(fd, data.as_ptr() as *const c_void, data.len()) };
        if n < 0 {
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(last_errno());
        }
        data = &data[n as usize..];
    }
    Ok(())
}

fn write_line(out_fd: c_int, line: &[u8], show_progress: bool) {
    if line.is_empty() {
        return;
    }

    // When not invoked with the -p option, skip BEGIN and PROGRESS lines
    // so adb (which expects either OK or FAIL) is not broken.
    if !show_progress
        && (line.starts_with(PROGRESS_PREFIX) || line.starts_with(BEGIN_PREFIX))
    {
        return;
    }

    let _ = write_fully(out_fd, line);
}

fn bugreportz(sock_fd: c_int, out_fd: c_int, show_progress: bool) -> bool {
    let mut line = Vec::with_capacity(256);
    let mut buffer = [0u8; 65536];

    loop {
        match read_retry(sock_fd, &mut buffer) {
            Ok(0) => break,
            Ok(bytes_read) => {
                for &b in &buffer[..bytes_read] {
                    line.push(b);
                    if b == b'\n' {
                        write_line(out_fd, &line, show_progress);
                        line.clear();
                    }
                }
            }
            Err(mut err) => {
                // EAGAIN really means time out, so change the errno.
                if err == EAGAIN {
                    err = ETIMEDOUT;
                }
                println!(
                    "FAIL:Bugreport read terminated abnormally ({})",
                    errno_string(err)
                );
                return false;
            }
        }
    }

    // Process final line, in case it didn't finish with newline.
    write_line(out_fd, &line, show_progress);
    true
}

fn bugreportz_stream(sock_fd: c_int, out_fd: c_int) -> bool {
    let mut buffer = [0u8; 65536];

    loop {
        match read_retry(sock_fd, &mut buffer) {
            Ok(0) => break,
            Ok(bytes_read) => {
                if let Err(err) = write_fully(out_fd, &buffer[..bytes_read]) {
                    println!(
                        "Failed to write data to stdout: trying to send {} bytes ({})",
                        bytes_read,
                        errno_string(err)
                    );
                    return false;
                }
            }
            Err(mut err) => {
                // EAGAIN really means time out, so change the errno.
                if err == EAGAIN {
                    err = ETIMEDOUT;
                }
                println!(
                    "FAIL:Bugreport read terminated abnormally ({})",
                    errno_string(err)
                );
                return false;
            }
        }
    }

    true
}

fn main() -> ExitCode {
    let mut show_progress = false;
    let mut stream_data = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--" {
            if args.next().is_some() {
                show_usage();
                return ExitCode::FAILURE;
            }
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            show_usage();
            return ExitCode::FAILURE;
        }
        for ch in arg[1..].chars() {
            match ch {
                'h' => {
                    show_usage();
                    return ExitCode::SUCCESS;
                }
                'p' => show_progress = true,
                's' => stream_data = true,
                'v' => {
                    show_version();
                    return ExitCode::SUCCESS;
                }
                _ => {
                    show_usage();
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    // Start the dumpstate / dumpstatez service.
    if stream_data {
        property_set("ctl.start", "dumpstate");
    } else {
        property_set("ctl.start", "dumpstatez");
    }

    // Socket will not be available until service starts.
    let mut sock_fd: c_int = -1;
    let mut last_err: c_int = 0;
    for _ in 0..20 {
        match connect_dumpstate_socket() {
            Ok(fd) => {
                sock_fd = fd;
                break;
            }
            Err(err) => {
                last_err = err;
                thread::sleep(Duration::from_secs(1));
            }
        }
    }

    if sock_fd < 0 {
        println!(
            "FAIL:Failed to connect to dumpstatez service: {}",
            errno_string(last_err)
        );
        return ExitCode::FAILURE;
    }

    // Set a timeout so that if nothing is read in 10 minutes, we'll stop
    // reading and quit. No timeout in dumpstate is longer than 60 seconds,
    // so this gives lots of leeway in case of unforeseen time outs.
    let tv = TimeVal {
        tv_sec: 10 * 60,
        tv_usec: 0,
    };
    let rc = unsafe {
        setsockopt(
            sock_fd,
            SOL_SOCKET,
            SO_RCVTIMEO,
            &tv as *const TimeVal as *const c_void,
            std::mem::size_of::<TimeVal>() as c_uint,
        )
    };
    if rc == -1 {
        eprintln!(
            "WARNING: Cannot set socket timeout, bugreportz might hang indefinitely: {}",
            errno_string(last_errno())
        );
    }

    let mut ok = if stream_data {
        bugreportz_stream(sock_fd, STDOUT_FILENO)
    } else {
        bugreportz(sock_fd, STDOUT_FILENO, show_progress)
    };

    if unsafe { close(sock_fd) } == -1 {
        eprintln!(
            "WARNING: error closing socket: {}",
            errno_string(last_errno())
        );
        ok = false;
    }

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn pipe(fds: *mut c_int) -> c_int;
    }

    fn run_bugreportz_pipe(chunks: &[&[u8]], show_progress: bool) -> String {
        let mut in_pipe = [-1 as c_int; 2];
        let mut out_pipe = [-1 as c_int; 2];
        assert_eq!(unsafe { pipe(in_pipe.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { pipe(out_pipe.as_mut_ptr()) }, 0);

        for chunk in chunks {
            write_fully(in_pipe[1], chunk).expect("write to input pipe");
        }
        unsafe { close(in_pipe[1]) };

        let ok = bugreportz(in_pipe[0], out_pipe[1], show_progress);
        assert!(ok);
        unsafe {
            close(in_pipe[0]);
            close(out_pipe[1]);
        }

        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = read_retry(out_pipe[0], &mut buf).expect("read output pipe");
            if n == 0 {
                break;
            }
            captured.extend_from_slice(&buf[..n]);
        }
        unsafe { close(out_pipe[0]) };

        String::from_utf8(captured).expect("valid utf8")
    }

    #[test]
    fn no_argument_filters_progress_and_begin() {
        let out = run_bugreportz_pipe(
            &[
                b"BEGIN:THE IGNORED PATH WARS HAS!\n",
                b"What happens on 'dumpstate',",
                b"stays on 'bugreportz'.\n",
                b"PROGRESS:Y U NO OMITTED?\n",
                b"But ",
                b"PROGRESS IN THE MIDDLE",
                b" is accepted\n",
            ],
            false,
        );
        assert_eq!(
            out,
            "What happens on 'dumpstate',stays on 'bugreportz'.\n\
             But PROGRESS IN THE MIDDLE is accepted\n"
        );
    }

    #[test]
    fn with_progress_echoes_all_lines() {
        let out = run_bugreportz_pipe(
            &[
                b"BEGIN:I AM YOUR PATH\n",
                b"What happens on 'dumpstate',",
                b"stays on 'bugreportz'.\n",
                b"PROGRESS:IS INEVITABLE\n",
                b"PROG",
                b"RESS:IS NOT AUTOMATIC\n",
                b"Newline is optional",
            ],
            true,
        );
        assert_eq!(
            out,
            "BEGIN:I AM YOUR PATH\n\
             What happens on 'dumpstate',stays on 'bugreportz'.\n\
             PROGRESS:IS INEVITABLE\n\
             PROGRESS:IS NOT AUTOMATIC\n\
             Newline is optional"
        );
    }
}
