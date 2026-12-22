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

//! Pure Rust `atrace` binary (Android 17 QPR2 Yasvara OS, SM8735).
//! Zero external Rust crates: uses only `std`, raw Bionic/Linux `sigaction` FFI,
//! and `shared_libs: ["libz"]` inside `dump.rs`.

mod categories;
mod dump;
mod props;
mod tracefs;

use std::env;
use std::ffi::{c_int, c_ulong};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const SIGHUP: c_int = 1;
const SIGINT: c_int = 2;
const SIGQUIT: c_int = 3;
const SIGTERM: c_int = 15;

// Matches Bionic LP64 `struct sigaction` in `bionic/libc/include/bits/signal_types.h`.
#[cfg(target_pointer_width = "64")]
#[repr(C)]
struct SigSet {
    bits: [c_ulong; 1],
}

#[cfg(target_pointer_width = "32")]
#[repr(C)]
struct SigSet {
    bits: [c_ulong; 2],
}

#[cfg(target_pointer_width = "64")]
#[repr(C)]
struct SigAction {
    sa_flags: c_int,
    sa_handler: extern "C" fn(c_int),
    sa_mask: SigSet,
    sa_restorer: Option<extern "C" fn()>,
}

#[cfg(target_pointer_width = "32")]
#[repr(C)]
struct SigAction {
    sa_handler: extern "C" fn(c_int),
    sa_flags: c_int,
    sa_restorer: Option<extern "C" fn()>,
    sa_mask: SigSet,
}

extern "C" {
    fn sigemptyset(set: *mut SigSet) -> c_int;
    fn sigaction(signum: c_int, act: *const SigAction, oldact: *mut SigAction) -> c_int;
}

/// Async-signal-safe flags (fixes C++ non-atomic `g_traceAborted` UB).
static G_TRACE_ABORTED: AtomicBool = AtomicBool::new(false);
static G_NOHUP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_signo: c_int) {
    if !G_NOHUP.load(Ordering::Relaxed) {
        G_TRACE_ABORTED.store(true, Ordering::Release);
    }
}

fn register_sig_handler() {
    let mut sa_mask = SigSet {
        #[cfg(target_pointer_width = "64")]
        bits: [0],
        #[cfg(target_pointer_width = "32")]
        bits: [0, 0],
    };
    unsafe {
        sigemptyset(&mut sa_mask);
    }
    let sa = SigAction {
        sa_flags: 0,
        sa_handler: handle_signal,
        sa_mask,
        sa_restorer: None,
    };
    for &sig in &[SIGHUP, SIGINT, SIGQUIT, SIGTERM] {
        unsafe {
            sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

struct Options {
    trace_duration_secs: i32,
    trace_overwrite: bool,
    trace_buffer_size_kb: i32,
    compress: bool,
    nohup: bool,
    initial_sleep_secs: i32,
    categories_file: Option<String>,
    kernel_trace_funcs: Option<String>,
    debug_app_cmdline: String,
    output_file: Option<String>,
    async_mode: bool,
    trace_start: bool,
    trace_stop: bool,
    trace_dump: bool,
    trace_stream: bool,
    prefer_sdk: bool,
    only_userspace: bool,
    list_categories: bool,
    show_help: bool,
    categories: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            trace_duration_secs: 5,
            trace_overwrite: false,
            trace_buffer_size_kb: 2048,
            compress: false,
            nohup: false,
            initial_sleep_secs: 0,
            categories_file: None,
            kernel_trace_funcs: None,
            debug_app_cmdline: String::new(),
            output_file: None,
            async_mode: false,
            trace_start: true,
            trace_stop: true,
            trace_dump: true,
            trace_stream: false,
            prefer_sdk: false,
            only_userspace: false,
            list_categories: false,
            show_help: false,
            categories: Vec::new(),
        }
    }
}

fn show_help(cmd: &str) {
    eprintln!("usage: {cmd} [options] [categories...]");
    eprint!(
        "options include:\n\
         \x20 -a appname      enable app-level tracing for a comma separated list of cmdlines; * is a wildcard matching any process\n\
         \x20 -b N            use a trace buffer size of N KB\n\
         \x20 -c              trace into a circular buffer\n\
         \x20 -f filename     use the categories written in a file as space-separated values in a line\n\
         \x20 -k fname,...    trace the listed kernel functions\n\
         \x20 -n              ignore signals\n\
         \x20 -s N            sleep for N seconds before tracing [default 0]\n\
         \x20 -t N            trace for N seconds [default 5]\n\
         \x20 -z              compress the trace dump\n\
         \x20 --async_start   start circular trace and return immediately\n\
         \x20 --async_dump    dump the current contents of circular trace buffer\n\
         \x20 --async_stop    stop tracing and dump the current contents of circular trace buffer\n\
         \x20 --only_userspace\n\
         \x20                 only update userspace trace properties (requires --async_start or --async_stop)\n\
         \x20 --stream        stream trace to stdout as it enters the trace buffer\n\
         \x20                 Note: this can take significant CPU time, and is best used for measuring\n\
         \x20                 things that are not affected by CPU performance, like pagecache usage.\n\
         \x20 --list_categories\n\
         \x20                 list the available tracing categories\n\
         \x20 --prefer_sdk    prefer the perfetto sdk over legacy atrace for categories and exits immediately\n\
         \x20 -o filename     write the trace to the specified file instead of stdout.\n\
         \x20 --help          show this help message\n"
    );
}

fn parse_i32_arg(opt: &str, val: &str) -> Result<i32, String> {
    val.parse::<i32>()
        .map_err(|_| format!("invalid integer for {opt}: '{val}'"))
}

fn next_opt_value<'a>(
    opt: char,
    rest: &str,
    iter: &mut impl Iterator<Item = &'a str>,
) -> Result<String, String> {
    if !rest.is_empty() {
        Ok(rest.to_string())
    } else {
        iter.next()
            .map(|s| s.to_string())
            .ok_or_else(|| format!("option requires an argument -- '{opt}'"))
    }
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut iter = args.iter().skip(1).map(|s| s.as_str());
    let mut after_double_dash = false;

    while let Some(arg) = iter.next() {
        if after_double_dash || !arg.starts_with('-') || arg == "-" {
            opts.categories.push(arg.to_string());
            continue;
        }
        if arg == "--" {
            after_double_dash = true;
            continue;
        }
        if arg.starts_with("--") {
            match arg {
                "--async_start" => {
                    opts.async_mode = true;
                    opts.trace_stop = false;
                    opts.trace_dump = false;
                    opts.trace_overwrite = true;
                }
                "--async_stop" => {
                    opts.async_mode = true;
                    opts.trace_start = false;
                }
                "--async_dump" => {
                    opts.async_mode = true;
                    opts.trace_start = false;
                    opts.trace_stop = false;
                }
                "--only_userspace" => {
                    opts.only_userspace = true;
                }
                "--list_categories" => {
                    opts.list_categories = true;
                }
                "--stream" => {
                    opts.trace_stream = true;
                    opts.trace_dump = false;
                }
                "--prefer_sdk" => {
                    opts.prefer_sdk = true;
                }
                "--help" => {
                    opts.show_help = true;
                }
                _ => {
                    return Err(format!("unrecognized option '{arg}'"));
                }
            }
            continue;
        }

        let bytes = arg.as_bytes();
        let mut idx = 1;
        while idx < bytes.len() {
            let ch = bytes[idx] as char;
            let rest = &arg[idx + 1..];
            match ch {
                'a' => {
                    opts.debug_app_cmdline = next_opt_value(ch, rest, &mut iter)?;
                    break;
                }
                'b' => {
                    let v = next_opt_value(ch, rest, &mut iter)?;
                    opts.trace_buffer_size_kb = parse_i32_arg("-b", &v)?;
                    break;
                }
                'c' => {
                    opts.trace_overwrite = true;
                    idx += 1;
                }
                'f' => {
                    opts.categories_file = Some(next_opt_value(ch, rest, &mut iter)?);
                    break;
                }
                'k' => {
                    opts.kernel_trace_funcs = Some(next_opt_value(ch, rest, &mut iter)?);
                    break;
                }
                'n' => {
                    opts.nohup = true;
                    idx += 1;
                }
                's' => {
                    let v = next_opt_value(ch, rest, &mut iter)?;
                    opts.initial_sleep_secs = parse_i32_arg("-s", &v)?;
                    break;
                }
                't' => {
                    let v = next_opt_value(ch, rest, &mut iter)?;
                    opts.trace_duration_secs = parse_i32_arg("-t", &v)?;
                    break;
                }
                'z' => {
                    opts.compress = true;
                    idx += 1;
                }
                'o' => {
                    opts.output_file = Some(next_opt_value(ch, rest, &mut iter)?);
                    break;
                }
                _ => {
                    return Err(format!("invalid option -- '{ch}'"));
                }
            }
        }
    }

    Ok(opts)
}

fn set_up_userspace_tracing(
    state: &categories::CategoryState,
    debug_app_cmdline: &str,
) -> bool {
    let tags = state.enabled_tags();
    let mut package_list = debug_app_cmdline.to_string();
    if state.is_core_services_enabled() {
        let core_services = props::get_core_services_prop();
        if !package_list.is_empty() && !core_services.is_empty() {
            package_list.push(',');
        }
        package_list.push_str(&core_services);
    }

    let mut ok = true;
    ok &= props::set_app_cmdline_property(&package_list);
    ok &= props::set_tags_property(tags);
    ok
}

fn clean_up_userspace_tracing() {
    props::clear_app_properties();
    props::set_tags_property(0);
}

fn set_up_kernel_tracing(
    trace_folder: &str,
    opts: &Options,
    state: &mut categories::CategoryState,
) -> bool {
    let mut ok = true;
    ok &= props::set_user_initiated_trace_property(true);

    if let Some(ref cat_file) = opts.categories_file {
        ok &= state.enable_categories_from_file(trace_folder, cat_file);
    }
    ok &= tracefs::set_trace_overwrite_enable(trace_folder, opts.trace_overwrite);
    ok &= tracefs::set_trace_buffer_size_kb(trace_folder, opts.trace_buffer_size_kb);
    ok &= tracefs::set_clock(trace_folder);
    ok &= tracefs::set_print_tgid_enable_if_present(trace_folder, true);
    ok &= tracefs::set_kernel_trace_funcs(trace_folder, opts.kernel_trace_funcs.as_deref());

    ok &= state.disable_kernel_events(trace_folder);
    ok &= state.enable_kernel_events(trace_folder);
    ok
}

fn clean_up_kernel_tracing(trace_folder: &str, state: &categories::CategoryState) {
    state.disable_kernel_events(trace_folder);
    tracefs::set_trace_overwrite_enable(trace_folder, true);
    tracefs::set_trace_buffer_size_kb(trace_folder, 1);
    tracefs::set_print_tgid_enable_if_present(trace_folder, false);
    tracefs::set_kernel_trace_funcs(trace_folder, None);
    props::set_user_initiated_trace_property(false);
}

fn sleep_until_aborted(duration_secs: i32) {
    if duration_secs <= 0 {
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(duration_secs as u64);
    let poll_step = Duration::from_millis(50);
    while !G_TRACE_ABORTED.load(Ordering::Acquire) {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        thread::sleep(remaining.min(poll_step));
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("atrace");

    if args.len() == 2 && args[1] == "--help" {
        show_help(cmd);
        process::exit(0);
    }

    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{cmd}: {msg}\n");
            show_help(cmd);
            process::exit(-1);
        }
    };

    if opts.show_help {
        show_help(cmd);
        process::exit(0);
    }

    let trace_folder = match tracefs::find_trace_files() {
        Some(path) => path,
        None => {
            eprintln!("No trace folder found");
            process::exit(-1);
        }
    };

    let mut cat_state = categories::CategoryState::init_vendor_categories();

    if opts.list_categories {
        cat_state.list_supported_categories(&trace_folder);
        process::exit(0);
    }

    for cat in &opts.categories {
        cat_state.set_category_enable(&trace_folder, cat);
    }

    if opts.prefer_sdk {
        let ok = props::set_prefer_sdk_property(cat_state.enabled_tags());
        process::exit(if ok { 0 } else { 1 });
    }

    if opts.only_userspace && (!opts.async_mode || !(opts.trace_start || opts.trace_stop)) {
        eprintln!("--only_userspace can only be used with --async_start or --async_stop");
        process::exit(1);
    }

    G_NOHUP.store(opts.nohup, Ordering::Relaxed);
    register_sig_handler();

    if opts.initial_sleep_secs > 0 {
        thread::sleep(Duration::from_secs(opts.initial_sleep_secs as u64));
    }

    let mut ok = true;

    if opts.trace_start {
        ok &= set_up_userspace_tracing(&cat_state, &opts.debug_app_cmdline);
    }

    if ok && opts.trace_start && !opts.only_userspace {
        ok &= set_up_kernel_tracing(&trace_folder, &opts, &mut cat_state);
        ok &= cat_state.set_up_vendor_hal();
        ok &= tracefs::start_trace(&trace_folder);
    }

    if ok && opts.trace_start {
        if !opts.trace_stream && !opts.only_userspace {
            print!("capturing trace...");
            let _ = io::stdout().flush();
        }

        if !opts.only_userspace {
            ok = tracefs::clear_trace(&trace_folder);
            tracefs::write_clock_sync_marker(&trace_folder);
        }

        if ok && !opts.async_mode && !opts.trace_stream {
            sleep_until_aborted(opts.trace_duration_secs);
        }

        if opts.trace_stream {
            dump::stream_trace(&trace_folder, &G_TRACE_ABORTED);
        }
    }

    if opts.trace_stop && !opts.only_userspace {
        tracefs::stop_trace(&trace_folder);
    }

    if ok && opts.trace_dump && !opts.only_userspace {
        if !G_TRACE_ABORTED.load(Ordering::Acquire) {
            println!(" done");
            let _ = io::stdout().flush();

            match opts.output_file.as_deref() {
                Some(path) => match OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(path)
                {
                    Ok(mut file) => {
                        let _ = dump::dump_trace(&trace_folder, &mut file, opts.compress);
                    }
                    Err(e) => {
                        println!(
                            "Failed to open '{path}', err={}",
                            e.raw_os_error().unwrap_or(-1)
                        );
                    }
                },
                None => {
                    let stdout = io::stdout();
                    let mut out = stdout.lock();
                    let _ = dump::dump_trace(&trace_folder, &mut out, opts.compress);
                }
            }
        } else {
            println!("\ntrace aborted.");
            let _ = io::stdout().flush();
        }
        tracefs::clear_trace(&trace_folder);
    } else if !ok {
        eprintln!("unable to start tracing");
    }

    if opts.trace_stop {
        clean_up_userspace_tracing();
        if !opts.only_userspace {
            cat_state.clean_up_vendor_hal();
            clean_up_kernel_tracing(&trace_folder, &cat_state);
        }
    }

    process::exit(if G_TRACE_ABORTED.load(Ordering::Acquire) {
        1
    } else {
        0
    });
}
