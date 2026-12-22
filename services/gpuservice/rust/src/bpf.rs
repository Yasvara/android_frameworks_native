// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Linux `SYS_bpf` reader for `gpuMem` eBPF maps (zero libbpf/Perfetto overhead).

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fmt::Write as _;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};

const BPF_MAP_LOOKUP_ELEM: libc::c_int = 1;
const BPF_MAP_GET_NEXT_KEY: libc::c_int = 4;
const BPF_OBJ_GET: libc::c_int = 7;

const GPU_MEM_TOTAL_MAP_PATH: &str = "/sys/fs/bpf/map_gpuMem_gpu_mem_total_map";

#[repr(C)]
#[derive(Clone, Copy)]
struct BpfAttrObj {
    pathname: u64,
    bpf_fd: u32,
    file_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BpfAttrMapElem {
    map_fd: u32,
    _pad: u32,
    key: u64,
    value_or_next: u64,
    flags: u64,
}

fn bpf_obj_get(path: &str, flags: u32) -> Option<OwnedFd> {
    let cpath = CString::new(path).ok()?;
    let attr = BpfAttrObj {
        pathname: cpath.as_ptr() as u64,
        bpf_fd: 0,
        file_flags: flags,
    };
    let fd = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_OBJ_GET,
            &attr as *const BpfAttrObj,
            std::mem::size_of::<BpfAttrObj>(),
        )
    };
    if fd >= 0 {
        // SAFETY: `SYS_bpf(BPF_OBJ_GET)` returned a newly opened, owned file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
    } else {
        None
    }
}

fn bpf_map_get_next_key(fd: RawFd, key: Option<&u64>) -> Option<u64> {
    let mut next_key = 0u64;
    let attr = BpfAttrMapElem {
        map_fd: fd as u32,
        _pad: 0,
        key: key.map(|k| k as *const u64 as u64).unwrap_or(0),
        value_or_next: &mut next_key as *mut u64 as u64,
        flags: 0,
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_MAP_GET_NEXT_KEY,
            &attr as *const BpfAttrMapElem,
            std::mem::size_of::<BpfAttrMapElem>(),
        )
    };
    if rc == 0 { Some(next_key) } else { None }
}

fn bpf_map_lookup(fd: RawFd, key: &u64) -> Option<u64> {
    let mut val = 0u64;
    let attr = BpfAttrMapElem {
        map_fd: fd as u32,
        _pad: 0,
        key: key as *const u64 as u64,
        value_or_next: &mut val as *mut u64 as u64,
        flags: 0,
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            BPF_MAP_LOOKUP_ELEM,
            &attr as *const BpfAttrMapElem,
            std::mem::size_of::<BpfAttrMapElem>(),
        )
    };
    if rc == 0 { Some(val) } else { None }
}

/// Reads all `(gpu_id, pid, bytes)` snapshots from the pinned `gpu_mem_total_map`.
pub fn dump_gpu_mem_map() -> String {
    // BPF_F_RDONLY = 1 << 3 = 8
    let Some(fd) = bpf_obj_get(GPU_MEM_TOTAL_MAP_PATH, 8)
        .or_else(|| bpf_obj_get(GPU_MEM_TOTAL_MAP_PATH, 0))
    else {
        return "GPU memory eBPF map unavailable\n".to_string();
    };

    let mut by_gpu: BTreeMap<u32, Vec<(u32, u64)>> = BTreeMap::new();
    let raw_fd = fd.as_raw_fd();
    let mut cur = bpf_map_get_next_key(raw_fd, None);
    let mut guard = 0usize;
    while let Some(k) = cur {
        guard += 1;
        if guard > 4096 {
            break;
        }
        if let Some(size) = bpf_map_lookup(raw_fd, &k) {
            let gpu_id = (k >> 32) as u32;
            let pid = (k & 0xFFFF_FFFF) as u32;
            by_gpu.entry(gpu_id).or_default().push((pid, size));
        }
        cur = bpf_map_get_next_key(raw_fd, Some(&k));
    }
    drop(fd);

    if by_gpu.is_empty() {
        return "GPU memory total usage map is empty\n".to_string();
    }

    let mut out = String::with_capacity(by_gpu.len() * 256);
    let mut sizes = Vec::new();
    let mut gpu_totals = Vec::with_capacity(by_gpu.len());
    for (gpu_id, mut list) in by_gpu {
        list.sort_by_key(|&(pid, _)| pid);
        sizes.clear();
        sizes.extend(list.iter().filter(|&&(pid, _)| pid != 0).map(|&(_, s)| s));
        let (proc_min, proc_max, proc_sum) = crate::simd::neon_stats_u64(&sizes);
        gpu_totals.push(proc_sum);
        let _ = writeln!(out, "Memory snapshot for GPU {gpu_id}:");
        for &(pid, size) in &list {
            if pid == 0 {
                let _ = writeln!(out, "Global total: {size}");
            } else {
                let _ = writeln!(out, "Proc {pid} total: {size}");
            }
        }
        let _ = writeln!(
            out,
            "Per-process NEON stats: count={} sum={proc_sum} min={proc_min} max={proc_max}",
            sizes.len()
        );
    }
    if gpu_totals.len() > 1 {
        let all_gpu_sum = crate::simd::neon_sum_u64(&gpu_totals);
        let _ = writeln!(out, "All-GPU per-process NEON sum: {all_gpu_sum}");
    }
    out
}
