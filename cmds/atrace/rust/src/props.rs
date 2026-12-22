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

//! System property FFI helpers for `atrace` (zero external crates).

use std::ffi::{c_char, c_int, CStr, CString};

const TRACE_TAGS_PROPERTY: &str = "debug.atrace.tags.enableflags";
const USER_INITIATED_TRACE_PROPERTY: &str = "debug.atrace.user_initiated";
const TRACE_PREFER_SDK_PROPERTY: &str = "debug.atrace.prefer_sdk";
const TRACE_APPS_NUMBER_PROPERTY: &str = "debug.atrace.app_number";
const CORE_SERVICES_PROP: &str = "ro.atrace.core.services";

const PROP_VALUE_MAX: usize = 92;

extern "C" {
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    fn __system_property_set(key: *const c_char, value: *const c_char) -> c_int;
}

pub fn get_property(key: &str) -> String {
    let Ok(c_key) = CString::new(key) else {
        return String::new();
    };
    let mut buf = [0u8; PROP_VALUE_MAX];
    let len = unsafe { __system_property_get(c_key.as_ptr(), buf.as_mut_ptr() as *mut c_char) };
    if len <= 0 {
        return String::new();
    }
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
    cstr.to_string_lossy().into_owned()
}

pub fn set_property(key: &str, value: &str) -> bool {
    let Ok(c_key) = CString::new(key) else {
        return false;
    };
    let Ok(c_val) = CString::new(value) else {
        return false;
    };
    unsafe { __system_property_set(c_key.as_ptr(), c_val.as_ptr()) == 0 }
}

pub fn get_core_services_prop() -> String {
    get_property(CORE_SERVICES_PROP)
}

pub fn set_user_initiated_trace_property(enable: bool) -> bool {
    if !set_property(USER_INITIATED_TRACE_PROPERTY, if enable { "1" } else { "" }) {
        eprintln!("error setting user initiated strace system property");
        return false;
    }
    true
}

pub fn set_tags_property(tags: u64) -> bool {
    let value = format!("{tags:#x}");
    if !set_property(TRACE_TAGS_PROPERTY, &value) {
        eprintln!("error setting trace tags system property");
        return false;
    }
    true
}

pub fn set_prefer_sdk_property(tags: u64) -> bool {
    let value = format!("{tags:#x}");
    if !set_property(TRACE_PREFER_SDK_PROPERTY, &value) {
        eprintln!("error setting prefer_sdk system property");
        return false;
    }
    true
}

pub fn clear_app_properties() {
    if !set_property(TRACE_APPS_NUMBER_PROPERTY, "") {
        eprint!("failed to clear system property: {TRACE_APPS_NUMBER_PROPERTY}");
    }
}

pub fn set_app_cmdline_property(cmdline: &str) -> bool {
    let mut i: usize = 0;
    for app in cmdline.split(',') {
        let key = format!("debug.atrace.app_{i}");
        if !set_property(&key, app) {
            eprintln!("error setting trace app {i} property to {key}");
            clear_app_properties();
            return false;
        }
        i += 1;
    }

    let value = i.to_string();
    if !set_property(TRACE_APPS_NUMBER_PROPERTY, &value) {
        eprintln!("error setting trace app number property to {value}");
        clear_app_properties();
        return false;
    }
    true
}
