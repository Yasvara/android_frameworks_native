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

//! Pure Rust rewrite of Android `dumpsys` (`frameworks/native/cmds/dumpsys`).
//! Zero external crates (`std` + raw Bionic libc + `libbinder_ndk` only).

mod binder_ffi;
mod dumpsys;

use std::io::Write;
use std::os::raw::c_int;
use std::process::ExitCode;

use dumpsys::Dumpsys;

const SIGPIPE: c_int = 13;
const SIG_DFL: usize = 0;

extern "C" {
    fn signal(signum: c_int, handler: usize) -> usize;
}

fn main() -> ExitCode {
    unsafe {
        signal(SIGPIPE, SIG_DFL);
    }

    binder_ffi::start_thread_pool();
    let _ = std::io::stdout().flush();

    // Verify we can reach the default service manager via /dev/binder (or /dev/vndbinder).
    if binder_ffi::BinderIoctlClient::open().is_err() {
        eprintln!("dumpsys: Unable to get default service manager!");
        return ExitCode::from(20);
    }

    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut app = Dumpsys::new();
    let rc = app.run(&raw_args);
    ExitCode::from((rc & 0xFF) as u8)
}
