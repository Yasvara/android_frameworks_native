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

//! Tracefs (`/sys/kernel/tracing/`) control helpers for `atrace`.

use std::ffi::{c_char, c_int, c_long, CString};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;

const TRACEFS_PATH: &str = "/sys/kernel/tracing/";
const TRACE_CLOCK_PATH: &str = "trace_clock";
const TRACE_BUFFER_SIZE_PATH: &str = "buffer_size_kb";
const TRACING_OVERWRITE_ENABLE_PATH: &str = "options/overwrite";
const CURRENT_TRACER_PATH: &str = "current_tracer";
const PRINT_TGID_PATH: &str = "options/print-tgid";
const RECORD_TGID_PATH: &str = "options/record-tgid";
const FUNCGRAPH_ABS_TIME_PATH: &str = "options/funcgraph-abstime";
const FUNCGRAPH_CPU_PATH: &str = "options/funcgraph-cpu";
const FUNCGRAPH_PROC_PATH: &str = "options/funcgraph-proc";
const FTRACE_FILTER_PATH: &str = "set_ftrace_filter";
const TRACING_ON_PATH: &str = "tracing_on";
const TRACE_PATH: &str = "trace";
const TRACE_MARKER_PATH: &str = "trace_marker";

const F_OK: c_int = 0;
const W_OK: c_int = 2;
const CLOCK_REALTIME: c_int = 0;
const CLOCK_MONOTONIC: c_int = 1;

#[repr(C)]
struct Timespec {
    tv_sec: c_long,
    tv_nsec: c_long,
}

extern "C" {
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
}

pub fn file_exists(trace_folder: &str, filename: &str) -> bool {
    let Ok(c_path) = CString::new(format!("{trace_folder}{filename}")) else {
        return false;
    };
    unsafe { access(c_path.as_ptr(), F_OK) != -1 }
}

pub fn file_is_writable(trace_folder: &str, filename: &str) -> bool {
    let Ok(c_path) = CString::new(format!("{trace_folder}{filename}")) else {
        return false;
    };
    unsafe { access(c_path.as_ptr(), W_OK) != -1 }
}

pub fn find_trace_files() -> Option<String> {
    if !file_exists(TRACEFS_PATH, TRACE_MARKER_PATH) {
        eprintln!("Error: Did not find trace folder");
        return None;
    }
    Some(TRACEFS_PATH.to_string())
}

pub fn truncate_file(trace_folder: &str, path: &str) -> bool {
    let full = format!("{trace_folder}{path}");
    match OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0)
        .open(&full)
    {
        Ok(_) => true,
        Err(e) => {
            eprintln!(
                "error truncating {full}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            false
        }
    }
}

fn write_str_inner(trace_folder: &str, filename: &str, content: &str, append: bool) -> bool {
    let full = format!("{trace_folder}{filename}");
    let mut opts = OpenOptions::new();
    opts.write(true);
    if append {
        opts.append(true);
    }
    let mut file = match opts.open(&full) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "error opening {full}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            return false;
        }
    };
    if let Err(e) = file.write_all(content.as_bytes()) {
        eprintln!(
            "error writing to {full}: {e} ({})",
            e.raw_os_error().unwrap_or(-1)
        );
        return false;
    }
    true
}

pub fn write_str(trace_folder: &str, filename: &str, content: &str) -> bool {
    write_str_inner(trace_folder, filename, content, false)
}

pub fn append_str(trace_folder: &str, filename: &str, content: &str) -> bool {
    write_str_inner(trace_folder, filename, content, true)
}

pub fn set_kernel_option_enable(trace_folder: &str, filename: &str, enable: bool) -> bool {
    write_str(trace_folder, filename, if enable { "1" } else { "0" })
}

pub fn set_trace_overwrite_enable(trace_folder: &str, enable: bool) -> bool {
    set_kernel_option_enable(trace_folder, TRACING_OVERWRITE_ENABLE_PATH, enable)
}

pub fn set_trace_buffer_size_kb(trace_folder: &str, size: i32) -> bool {
    let clamped = if size < 1 { 1 } else { size };
    write_str(trace_folder, TRACE_BUFFER_SIZE_PATH, &clamped.to_string())
}

pub fn start_trace(trace_folder: &str) -> bool {
    set_kernel_option_enable(trace_folder, TRACING_ON_PATH, true)
}

pub fn stop_trace(trace_folder: &str) {
    let _ = set_kernel_option_enable(trace_folder, TRACING_ON_PATH, false);
}

pub fn clear_trace(trace_folder: &str) -> bool {
    truncate_file(trace_folder, TRACE_PATH)
}

fn clock_ns(clk_id: c_int) -> i64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    if unsafe { clock_gettime(clk_id, &mut ts) } != 0 {
        return 0;
    }
    (ts.tv_sec as i64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as i64)
}

pub fn write_clock_sync_marker(trace_folder: &str) {
    let full = format!("{trace_folder}{TRACE_MARKER_PATH}");
    let mut file = match OpenOptions::new().write(true).open(&full) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "error opening {TRACE_MARKER_PATH}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            return;
        }
    };

    let now_in_seconds = (clock_ns(CLOCK_MONOTONIC) as f64 / 1_000_000_000.0) as f32;
    let parent_line = format!("trace_event_clock_sync: parent_ts={now_in_seconds:.6}\n");
    if let Err(e) = file.write_all(parent_line.as_bytes()) {
        eprintln!(
            "error writing clock sync marker {e} ({})",
            e.raw_os_error().unwrap_or(-1)
        );
    }

    let realtime_in_ms = clock_ns(CLOCK_REALTIME) / 1_000_000;
    let rt_line = format!("trace_event_clock_sync: realtime_ts={realtime_in_ms}\n");
    if let Err(e) = file.write_all(rt_line.as_bytes()) {
        eprintln!(
            "error writing clock sync marker {e} ({})",
            e.raw_os_error().unwrap_or(-1)
        );
    }
}

pub fn set_clock(trace_folder: &str) -> bool {
    let full = format!("{trace_folder}{TRACE_CLOCK_PATH}");
    let clock_str = fs::read_to_string(&full).unwrap_or_default();

    let new_clock = if clock_str.contains("boot") {
        "boot"
    } else if clock_str.contains("mono") {
        "mono"
    } else {
        "global"
    };

    if let (Some(begin), Some(end)) = (clock_str.find('['), clock_str.find(']')) {
        if begin + 1 <= end && &clock_str[begin + 1..end] == new_clock {
            return true;
        }
    }

    write_str(trace_folder, TRACE_CLOCK_PATH, new_clock)
}

pub fn set_print_tgid_enable_if_present(trace_folder: &str, enable: bool) -> bool {
    if file_exists(trace_folder, PRINT_TGID_PATH) {
        return set_kernel_option_enable(trace_folder, PRINT_TGID_PATH, enable);
    }
    if file_exists(trace_folder, RECORD_TGID_PATH) {
        return set_kernel_option_enable(trace_folder, RECORD_TGID_PATH, enable);
    }
    true
}

fn verify_kernel_trace_funcs(trace_folder: &str, funcs: &str) -> bool {
    let full = format!("{trace_folder}{FTRACE_FILTER_PATH}");
    let buf = match fs::read_to_string(&full) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "error opening {FTRACE_FILTER_PATH}: {e} ({})",
                e.raw_os_error().unwrap_or(-1)
            );
            return false;
        }
    };

    let func_list = format!("\n{buf}");
    let mut ok = true;
    for func in funcs.split(',').filter(|s| !s.is_empty()) {
        if !func.contains('*') {
            let needle = format!("\n{func}\n");
            if !func_list.contains(&needle) {
                eprintln!("error: \"{func}\" is not a valid kernel function to trace.");
                ok = false;
            }
        }
    }
    ok
}

pub fn set_kernel_trace_funcs(trace_folder: &str, funcs: Option<&str>) -> bool {
    let mut ok = true;
    match funcs {
        None | Some("") => {
            if file_is_writable(trace_folder, CURRENT_TRACER_PATH) {
                ok &= write_str(trace_folder, CURRENT_TRACER_PATH, "nop");
            }
            if file_is_writable(trace_folder, FTRACE_FILTER_PATH) {
                ok &= truncate_file(trace_folder, FTRACE_FILTER_PATH);
            }
        }
        Some(list) => {
            ok &= write_str(trace_folder, CURRENT_TRACER_PATH, "function_graph");
            ok &= set_kernel_option_enable(trace_folder, FUNCGRAPH_ABS_TIME_PATH, true);
            ok &= set_kernel_option_enable(trace_folder, FUNCGRAPH_CPU_PATH, true);
            ok &= set_kernel_option_enable(trace_folder, FUNCGRAPH_PROC_PATH, true);
            ok &= truncate_file(trace_folder, FTRACE_FILTER_PATH);
            for func in list.split(',').filter(|s| !s.is_empty()) {
                ok &= append_str(trace_folder, FTRACE_FILTER_PATH, func);
            }
            if ok {
                ok &= verify_kernel_trace_funcs(trace_folder, list);
            }
        }
    }
    ok
}
