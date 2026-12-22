// Copyright (C) 2026 The Android Open Source Project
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

//! Trace streaming (`trace_pipe` -> stdout) and dumping (`trace` -> raw/zlib output)
//! using RAII file descriptors and raw `libz` FFI (zero external Rust crates).

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr};
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

const TRACE_PATH: &str = "trace";
const TRACE_STREAM_PATH: &str = "trace_pipe";
const DUMP_BUF_SIZE: usize = 64 * 1024;
const STREAM_BUF_SIZE: usize = 4096;

const Z_OK: c_int = 0;
const Z_STREAM_END: c_int = 1;
const Z_NO_FLUSH: c_int = 0;
const Z_FINISH: c_int = 4;
const Z_DEFAULT_COMPRESSION: c_int = -1;

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: *mut c_void,
    zfree: *mut c_void,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

#[link(name = "z")]
extern "C" {
    fn zlibVersion() -> *const c_char;
    fn deflateInit_(
        strm: *mut ZStream,
        level: c_int,
        version: *const c_char,
        stream_size: c_int,
    ) -> c_int;
    fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn deflateEnd(strm: *mut ZStream) -> c_int;
}

/// RAII wrapper ensuring `deflateEnd` is always called on exit or error.
/// `ZStream` is heap-pinned in a `Box` before `deflateInit_` because zlib's
/// `deflate_state` stores a back-pointer (`s->strm = strm`).
struct DeflateStream {
    strm: Box<ZStream>,
    active: bool,
}

impl DeflateStream {
    fn new(level: c_int) -> io::Result<Self> {
        let mut strm: Box<ZStream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            deflateInit_(
                &mut *strm,
                level,
                zlibVersion(),
                size_of::<ZStream>() as c_int,
            )
        };
        if rc != Z_OK {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("error initializing zlib: {}", rc),
            ));
        }
        Ok(Self { strm, active: true })
    }

    fn last_msg(&self) -> String {
        if self.strm.msg.is_null() {
            "unknown zlib error".to_string()
        } else {
            unsafe { CStr::from_ptr(self.strm.msg) }
                .to_string_lossy()
                .into_owned()
        }
    }

    fn finish(mut self) -> io::Result<()> {
        self.active = false;
        let rc = unsafe { deflateEnd(&mut *self.strm) };
        if rc != Z_OK {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("error cleaning up zlib: {}", rc),
            ));
        }
        Ok(())
    }
}

impl Drop for DeflateStream {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            unsafe {
                deflateEnd(&mut *self.strm);
            }
        }
    }
}

/// Read data from `<trace_folder>/trace_pipe` and forward to stdout.
///
/// Fixes the C++ `traceFD` leak via RAII `File` and checks every `write_all`/`flush` result.
pub fn stream_trace(trace_folder: &str, aborted: &AtomicBool) {
    let full_path = format!("{trace_folder}{TRACE_STREAM_PATH}");
    let mut trace_file = match OpenOptions::new().read(true).write(true).open(&full_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "error opening {TRACE_STREAM_PATH}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            return;
        }
    };

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut buf = [0u8; STREAM_BUF_SIZE];

    while !aborted.load(Ordering::Acquire) {
        match trace_file.read(&mut buf) {
            Ok(0) => {
                if !aborted.load(Ordering::Acquire) {
                    eprintln!("read returned 0 bytes from {TRACE_STREAM_PATH}");
                }
                break;
            }
            Ok(n) => {
                if let Err(e) = out.write_all(&buf[..n]).and_then(|()| out.flush()) {
                    if e.kind() != io::ErrorKind::BrokenPipe && !aborted.load(Ordering::Acquire) {
                        let _ = writeln!(
                            io::stderr(),
                            "error writing streamed trace: {e} ({})",
                            e.raw_os_error().unwrap_or(-1)
                        );
                    }
                    break;
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {
                continue;
            }
            Err(e) => {
                if !aborted.load(Ordering::Acquire) {
                    eprintln!(
                        "read error on {TRACE_STREAM_PATH}: {e} ({})",
                        e.raw_os_error().unwrap_or(-1)
                    );
                }
                break;
            }
        }
    }
}

/// Write the `"TRACE:\n"` header followed by the contents of `<trace_folder>/trace`
/// to `out`, either raw (64 KiB buffered copy) or zlib-compressed (`-z`).
///
/// Fixes the C++ `std::unique_ptr<uint8_t>(new uint8_t[...])` mismatched `new[]`/`delete` UB.
pub fn dump_trace(trace_folder: &str, out: &mut dyn Write, compress: bool) -> io::Result<()> {
    out.write_all(b"TRACE:\n")?;
    out.flush()?;

    let full_path = format!("{trace_folder}{TRACE_PATH}");
    let mut trace_file = match OpenOptions::new().read(true).write(true).open(&full_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "error opening {TRACE_PATH}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            return Err(e);
        }
    };

    if compress {
        dump_trace_compressed(&mut trace_file, out)
    } else {
        dump_trace_raw(&mut trace_file, out)
    }
}

fn dump_trace_raw(trace_file: &mut impl Read, out: &mut dyn Write) -> io::Result<()> {
    let mut buf = vec![0u8; DUMP_BUF_SIZE];
    loop {
        match trace_file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Err(e) = out.write_all(&buf[..n]) {
                    if e.kind() == io::ErrorKind::BrokenPipe {
                        return Ok(());
                    }
                    let _ = writeln!(io::stderr(), "error writing trace: {e}");
                    return Err(e);
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                let _ = writeln!(io::stderr(), "error dumping trace: {e}");
                return Err(e);
            }
        }
    }
    match out.flush() {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

fn dump_trace_compressed(trace_file: &mut impl Read, out: &mut dyn Write) -> io::Result<()> {
    let mut z = DeflateStream::new(Z_DEFAULT_COMPRESSION)?;
    let mut in_buf = vec![0u8; DUMP_BUF_SIZE];
    let mut out_buf = vec![0u8; DUMP_BUF_SIZE];
    let mut flush = Z_NO_FLUSH;

    z.strm.next_out = out_buf.as_mut_ptr();
    z.strm.avail_out = DUMP_BUF_SIZE as c_uint;

    loop {
        if z.strm.avail_in == 0 && flush != Z_FINISH {
            match trace_file.read(&mut in_buf) {
                Ok(0) => {
                    flush = Z_FINISH;
                }
                Ok(n) => {
                    z.strm.next_in = in_buf.as_ptr();
                    z.strm.avail_in = n as c_uint;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = writeln!(
                        io::stderr(),
                        "error reading trace: {e} ({})",
                        e.raw_os_error().unwrap_or(-1)
                    );
                    return Err(e);
                }
            }
        }

        let rc = unsafe { deflate(&mut *z.strm, flush) };
        if rc != Z_OK && rc != Z_STREAM_END {
            let msg = z.last_msg();
            let _ = writeln!(io::stderr(), "error deflating trace: {msg} ({rc})");
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("error deflating trace: {msg} ({rc})"),
            ));
        }

        if z.strm.avail_out == 0 || rc == Z_STREAM_END {
            let produced = DUMP_BUF_SIZE - z.strm.avail_out as usize;
            if produced > 0 {
                if let Err(e) = out.write_all(&out_buf[..produced]) {
                    if e.kind() == io::ErrorKind::BrokenPipe {
                        return Ok(());
                    }
                    let _ = writeln!(
                        io::stderr(),
                        "error writing deflated trace: {e} ({})",
                        e.raw_os_error().unwrap_or(-1)
                    );
                    return Err(e);
                }
            }
            z.strm.next_out = out_buf.as_mut_ptr();
            z.strm.avail_out = DUMP_BUF_SIZE as c_uint;
        }

        if rc == Z_STREAM_END {
            break;
        }
    }

    z.finish()?;
    match out.flush() {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}
