// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `/proc/<pid>` and `/dev/binderfs/binder_logs/proc/<pid>` inspection.
//! Parity with `libprocpartition` and `libbinderdebug` (`getBinderPidInfo`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::table::{Partition, NO_PID};

/// Parsed hwbinder state for a server PID from binder_logs.
#[derive(Default, Clone, Debug)]
pub struct BinderPidInfo {
    /// Map from remote binder node `u<ptr>` address -> client PIDs referencing it.
    pub ref_pids: BTreeMap<u64, Vec<i32>>,
    /// Number of binder looper threads currently in use.
    pub thread_usage: u32,
    /// Total number of binder looper threads.
    pub thread_count: u32,
}

/// Read `/proc/<pid>/cmdline`, replacing NUL delimiters with spaces (trimming trailing NULs).
pub fn get_cmdline(pid: i32) -> String {
    if pid == NO_PID || pid <= 0 {
        return String::new();
    }
    let path = format!("/proc/{}/cmdline", pid);
    let Ok(bytes) = fs::read(&path) else {
        return String::new();
    };
    if bytes.is_empty() {
        return String::new();
    }
    // Trim trailing NUL bytes, then replace interior NULs with spaces.
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == 0 {
        end -= 1;
    }
    if end == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(end);
    for &b in &bytes[..end] {
        if b == 0 {
            out.push(' ');
        } else {
            out.push(b as char);
        }
    }
    out
}

/// Classify a filesystem path into its Android partition.
fn partition_from_path(path: &str) -> Partition {
    if path.starts_with("/vendor/") {
        Partition::Vendor
    } else if path.starts_with("/odm/") {
        Partition::Odm
    } else if path.starts_with("/system/")
        || path.starts_with("/system_ext/")
        || path.starts_with("/product/")
        || path.starts_with("/apex/")
    {
        Partition::System
    } else {
        Partition::Unknown
    }
}

/// Infer the Android partition of a running process via `/proc/<pid>/exe` and `/proc/<pid>/cmdline`.
pub fn get_partition(pid: i32) -> Partition {
    if pid == NO_PID || pid <= 0 {
        return Partition::Unknown;
    }
    let exe_path = format!("/proc/{}/exe", pid);
    if let Ok(target) = fs::read_link(&exe_path) {
        if let Some(s) = target.to_str() {
            let p = partition_from_path(s);
            if p != Partition::Unknown {
                return p;
            }
        }
    }
    let cmd = get_cmdline(pid);
    if let Some(first) = cmd.split_whitespace().next() {
        let p = partition_from_path(first);
        if p != Partition::Unknown {
            return p;
        }
    }
    Partition::Unknown
}

pub fn parse_partition(s: &str) -> Partition {
    match s {
        "system" => Partition::System,
        "vendor" => Partition::Vendor,
        "odm" => Partition::Odm,
        _ => Partition::Unknown,
    }
}

/// Parse `/dev/binderfs/binder_logs/proc/<pid>` (or fallback `/d/binder/proc/<pid>`)
/// for the `hwbinder` context. Matches `libbinderdebug/BinderDebug.cpp::getBinderPidInfo`.
pub fn get_hwbinder_pid_info(pid: i32) -> Option<BinderPidInfo> {
    if pid == NO_PID || pid <= 0 {
        return None;
    }
    let primary = format!("/dev/binderfs/binder_logs/proc/{}", pid);
    let fallback = format!("/d/binder/proc/{}", pid);
    let file = File::open(&primary).or_else(|_| File::open(&fallback)).ok()?;
    let reader = BufReader::new(file);

    let mut info = BinderPidInfo::default();
    let mut in_hwbinder = false;

    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            break;
        };
        if line.starts_with("context") {
            in_hwbinder = line.split(' ').next_back() == Some("hwbinder");
            continue;
        }
        if !in_hwbinder {
            continue;
        }

        if line.starts_with("  node ") {
            parse_binder_node_line(&line, &mut info);
        } else if line.starts_with("  thread ") {
            parse_binder_thread_line(&line, &mut info);
        }
    }

    Some(info)
}

/// Example line:
/// `  node 66730: u00007590061890e0 c0000759036130950 pri 0:120 hs 1 hw 1 ls 0 lw 0 is 2 iw 2 tr 1 proc 2300 1790`
fn parse_binder_node_line(line: &str, info: &mut BinderPidInfo) {
    let mut ptr: u64 = 0;
    let mut in_pids = false;

    for token in line.split_whitespace() {
        if !in_pids && token.starts_with('u') && token.len() > 1 {
            if let Ok(val) = u64::from_str_radix(&token[1..], 16) {
                ptr = val;
            } else {
                return;
            }
        } else if token == "proc" {
            in_pids = true;
        } else if in_pids {
            let Ok(client_pid) = token.parse::<i32>() else {
                return;
            };
            if ptr == 0 {
                return;
            }
            info.ref_pids.entry(ptr).or_default().push(client_pid);
        }
    }
}

/// Example line:
/// `  thread 2999: l 00 need_return 1 tr 0`
fn parse_binder_thread_line(line: &str, info: &mut BinderPidInfo) {
    let Some(pos) = line.find("l ") else {
        return;
    };
    let bytes = line.as_bytes();
    if pos + 3 >= bytes.len() {
        return;
    }
    // '1' is waiting in binder driver; anything else is considered in use.
    let is_in_use = bytes[pos + 2] != b'1';
    // '0' is a thread that called into binder (not a looper thread);
    // '1' is looper thread; '2' is main looper thread.
    let is_binder_thread = bytes[pos + 3] != b'0';
    if !is_binder_thread {
        return;
    }
    if is_in_use {
        info.thread_usage += 1;
    }
    info.thread_count += 1;
}

/// Scan `/proc/<pid>/maps` across all running processes and return the sorted list of PIDs
/// that have each library full path mapped. Matches `ServiceManagement.cpp::fetchPidsForPassthroughLibraries`.
pub fn scan_proc_maps_for_libs(lib_paths: &BTreeSet<String>) -> BTreeMap<String, Vec<i32>> {
    let mut found: BTreeMap<String, BTreeSet<i32>> = BTreeMap::new();
    if lib_paths.is_empty() {
        return BTreeMap::new();
    }

    let Ok(proc_dir) = fs::read_dir(Path::new("/proc")) else {
        return BTreeMap::new();
    };

    for entry in proc_dir.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        let Ok(pid) = name_str.parse::<i32>() else {
            continue;
        };
        if pid <= 0 {
            continue;
        }
        let maps_path = format!("/proc/{}/maps", pid);
        let Ok(file) = File::open(&maps_path) else {
            continue;
        };
        let reader = BufReader::new(file);
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            // Fast pre-filter matching AOSP: ends with 'o' (.so) and contains '@'
            if !line.ends_with('o') || !line.contains('@') {
                continue;
            }
            let Some(space_pos) = line.rfind(' ') else {
                continue;
            };
            let lib_path = &line[space_pos + 1..];
            if lib_paths.contains(lib_path) {
                found.entry(lib_path.to_string()).or_default().insert(pid);
            }
        }
    }

    found
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}
