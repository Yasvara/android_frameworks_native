// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Full Rust `gpuservice` (`android.graphicsenv.IGpuService`) for Yasvara OS.
//!
//! Optimized for SM8735 (ARMv9.2 Cortex-A720 NEON + HW CRC32C, zero SVE/SVE2).

pub mod bpf;
pub mod simd;

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};

use android_os_permissions_aidl::aidl::android::os::IPermissionController::IPermissionController;
use binder::binder_impl::{
    Binder, BorrowedParcel, InterfaceClass, Remotable, TransactionCode, FIRST_CALL_TRANSACTION,
};
use binder::{Interface, StatusCode, ThreadState};

use crate::simd::{neon_stats_u64, Crc32cBuildHasher};

pub const SERVICE_NAME: &str = "gpu";
const DESCRIPTOR: &str = "android.graphicsenv.IGpuService";
const DUMP_PERMISSION: &str = "android.permission.DUMP";
const ACCESS_GPU_PERMISSION: &str = "android.permission.ACCESS_GPU_SERVICE";
const AID_ROOT: u32 = 0;
const AID_SYSTEM: u32 = 1000;
const AID_SHELL: u32 = 2000;
const AID_USER_OFFSET: u32 = 100_000;

const TX_SET_GPU_STATS: TransactionCode = FIRST_CALL_TRANSACTION;
const TX_SET_TARGET_STATS: TransactionCode = FIRST_CALL_TRANSACTION + 1;
const TX_SET_UPDATABLE_DRIVER_PATH: TransactionCode = FIRST_CALL_TRANSACTION + 2;
const TX_GET_UPDATABLE_DRIVER_PATH: TransactionCode = FIRST_CALL_TRANSACTION + 3;
const TX_TOGGLE_ANGLE_AS_SYSTEM_DRIVER: TransactionCode = FIRST_CALL_TRANSACTION + 4;
const TX_SET_TARGET_STATS_ARRAY: TransactionCode = FIRST_CALL_TRANSACTION + 5;
const TX_ADD_VULKAN_ENGINE_NAME: TransactionCode = FIRST_CALL_TRANSACTION + 6;
const TX_GET_FEATURE_CONFIG_OVERRIDES: TransactionCode = FIRST_CALL_TRANSACTION + 7;
const TX_GET_PERSIST_GRAPHICS_EGL: TransactionCode = FIRST_CALL_TRANSACTION + 8;

extern "C" {
    fn __system_property_get(name: *const libc::c_char, value: *mut libc::c_char) -> libc::c_int;
    fn __system_property_set(name: *const libc::c_char, value: *const libc::c_char) -> libc::c_int;
}

fn get_prop(key: &str, default: &str) -> String {
    if let Ok(ckey) = CString::new(key) {
        let mut buf = [0u8; 96];
        let len = unsafe {
            __system_property_get(ckey.as_ptr(), buf.as_mut_ptr() as *mut libc::c_char)
        };
        if len > 0 {
            if let Ok(s) = std::str::from_utf8(&buf[..(len as usize).min(95)]) {
                return s.to_string();
            }
        }
    }
    default.to_string()
}

fn set_prop(key: &str, val: &str) {
    if let (Ok(ck), Ok(cv)) = (CString::new(key), CString::new(val)) {
        unsafe {
            __system_property_set(ck.as_ptr(), cv.as_ptr());
        }
    }
}

fn check_permission(perm: &str) -> bool {
    let uid = ThreadState::get_calling_uid();
    if uid == AID_ROOT {
        return true;
    }
    let pid = ThreadState::get_calling_pid();
    binder::get_interface::<dyn IPermissionController>("permission")
        .ok()
        .and_then(|pc| pc.checkPermission(perm, pid, uid as i32).ok())
        .unwrap_or(false)
}

/// Reads a NUL-terminated C string written by C++ `Parcel::writeCString` (4-byte padded).
fn read_cstring(data: &BorrowedParcel<'_>, max_words: usize) -> Result<String, StatusCode> {
    let mut bytes = Vec::with_capacity(max_words.min(16) * 4);
    for _ in 0..max_words {
        let word: u32 = data.read()?;
        let chunk = word.to_ne_bytes();
        if let Some(nul) = chunk.iter().position(|&b| b == 0) {
            bytes.extend_from_slice(&chunk[..nul]);
            return String::from_utf8(bytes).map_err(|_| StatusCode::BAD_VALUE);
        }
        bytes.extend_from_slice(&chunk);
    }
    Err(StatusCode::BAD_VALUE)
}

#[derive(Default, Clone)]
struct AppGpuStats {
    driver_pkg: String,
    driver_ver_name: String,
    driver_ver_code: u64,
    vulkan_version: i32,
    driver_type: i32,
    load_count: u64,
    load_time_sum: u64,
    target_stat_sum: u64,
    target_stat_min: u64,
    target_stat_max: u64,
    target_stat_samples: u64,
    vulkan_engines: Vec<String>,
}

struct GpuState {
    developer_driver_path: String,
    apps: HashMap<String, AppGpuStats, Crc32cBuildHasher>,
}

pub struct GpuServiceRs {
    state: Mutex<GpuState>,
}

impl GpuServiceRs {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(GpuState {
                developer_driver_path: String::new(),
                apps: HashMap::with_hasher(Crc32cBuildHasher),
            }),
        }
    }

    fn dump_driver_info(out: &mut String) {
        let stable = get_prop("ro.gfx.driver.0", "unsupported");
        let prerelease = get_prop("ro.gfx.driver.1", "unsupported");
        let _ = writeln!(out, "Stable Game Driver: {stable}");
        let _ = writeln!(out, "Pre-release Game Driver: {prerelease}");
    }

    fn dump_stats(&self, out: &mut String) {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = writeln!(out, "Tracked GPU apps: {}", g.apps.len());
        for (app, st) in &g.apps {
            let avg_load = if st.load_count > 0 {
                st.load_time_sum / st.load_count
            } else {
                0
            };
            let stat_min = if st.target_stat_samples > 0 {
                st.target_stat_min
            } else {
                0
            };
            let _ = writeln!(
                out,
                "app={} driver={}({}) vk=0x{:x} loads={} avgLoadNs={} statSamples={} statSum={} statMin={} statMax={}",
                app,
                st.driver_pkg,
                st.driver_ver_code,
                st.vulkan_version,
                st.load_count,
                avg_load,
                st.target_stat_samples,
                st.target_stat_sum,
                stat_min,
                st.target_stat_max
            );
            if !st.vulkan_engines.is_empty() {
                let _ = writeln!(out, "  vulkanEngines={}", st.vulkan_engines.join(","));
            }
        }
    }
}

impl Interface for GpuServiceRs {
    fn dump(&self, writer: &mut dyn Write, args: &[&CStr]) -> Result<(), StatusCode> {
        let uid = ThreadState::get_calling_uid();
        if uid != AID_SHELL && uid != AID_ROOT && !check_permission(DUMP_PERMISSION) {
            let _ = writeln!(writer, "Permission Denial: can't dump gpu from uid={uid}");
            return Ok(());
        }

        let mut dump_driver = false;
        let mut dump_mem = false;
        let mut dump_stats = false;
        let mut dump_work = false;
        for a in args {
            match a.to_str().unwrap_or("") {
                "--gpudriverinfo" => dump_driver = true,
                "--gpumem" => dump_mem = true,
                "--gpustats" => dump_stats = true,
                "--gpuwork" => dump_work = true,
                _ => {}
            }
        }
        let dump_all = !(dump_driver || dump_mem || dump_stats || dump_work);

        let mut out = String::new();
        if dump_all || dump_driver {
            Self::dump_driver_info(&mut out);
            out.push('\n');
        }
        if dump_all || dump_mem {
            out.push_str(&bpf::dump_gpu_mem_map());
            out.push('\n');
        }
        if dump_all || dump_stats {
            self.dump_stats(&mut out);
            out.push('\n');
        }
        if dump_all || dump_work {
            out.push_str("GPU work telemetry: managed by pure-Rust gpuservice\n\n");
        }

        let _ = writer.write_all(out.as_bytes());
        Ok(())
    }
}

impl Remotable for GpuServiceRs {
    fn get_descriptor() -> &'static str {
        DESCRIPTOR
    }

    fn on_transact(
        &self,
        code: TransactionCode,
        data: &BorrowedParcel<'_>,
        reply: &mut BorrowedParcel<'_>,
    ) -> Result<(), StatusCode> {
        match code {
            TX_SET_GPU_STATS => {
                let driver_pkg: String = data.read()?;
                let driver_ver_name: String = data.read()?;
                let driver_ver_code: u64 = data.read()?;
                let _driver_build_time: i64 = data.read()?;
                let app_pkg: String = data.read()?;
                let vulkan_version: i32 = data.read()?;
                let driver_type: i32 = data.read()?;
                let _is_loaded: bool = data.read()?;
                let loading_time: i64 = data.read()?;

                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if g.apps.len() < 512 || g.apps.contains_key(&app_pkg) {
                    let e = g.apps.entry(app_pkg).or_default();
                    e.driver_pkg = driver_pkg;
                    e.driver_ver_name = driver_ver_name;
                    e.driver_ver_code = driver_ver_code;
                    e.vulkan_version = vulkan_version;
                    e.driver_type = driver_type;
                    e.load_count = e.load_count.saturating_add(1);
                    if loading_time > 0 {
                        e.load_time_sum = e.load_time_sum.saturating_add(loading_time as u64);
                    }
                }
                Ok(())
            }
            TX_SET_TARGET_STATS => {
                let app_pkg: String = data.read()?;
                let _driver_ver_code: u64 = data.read()?;
                let _stat_type: i32 = data.read()?;
                let value: u64 = data.read()?;

                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = g.apps.get_mut(&app_pkg) {
                    if e.target_stat_samples == 0 {
                        e.target_stat_min = value;
                        e.target_stat_max = value;
                    } else {
                        e.target_stat_min = e.target_stat_min.min(value);
                        e.target_stat_max = e.target_stat_max.max(value);
                    }
                    e.target_stat_samples = e.target_stat_samples.saturating_add(1);
                    e.target_stat_sum = e.target_stat_sum.saturating_add(value);
                }
                Ok(())
            }
            TX_SET_TARGET_STATS_ARRAY => {
                let app_pkg: String = data.read()?;
                let _driver_ver_code: u64 = data.read()?;
                let _stat_type: i32 = data.read()?;
                let count: u32 = data.read()?;
                let n = (count as usize).min(4096);
                let mut vals = Vec::with_capacity(n);
                for _ in 0..n {
                    if let Ok(v) = data.read::<u64>() {
                        vals.push(v);
                    } else {
                        break;
                    }
                }
                if !vals.is_empty() {
                    let (min_v, max_v, sum) = neon_stats_u64(&vals);
                    let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(e) = g.apps.get_mut(&app_pkg) {
                        if e.target_stat_samples == 0 {
                            e.target_stat_min = min_v;
                            e.target_stat_max = max_v;
                        } else {
                            e.target_stat_min = e.target_stat_min.min(min_v);
                            e.target_stat_max = e.target_stat_max.max(max_v);
                        }
                        e.target_stat_samples =
                            e.target_stat_samples.saturating_add(vals.len() as u64);
                        e.target_stat_sum = e.target_stat_sum.saturating_add(sum);
                    }
                }
                Ok(())
            }
            TX_ADD_VULKAN_ENGINE_NAME => {
                let app_pkg: String = data.read()?;
                let _driver_ver_code: u64 = data.read()?;
                let engine = read_cstring(data, 64).unwrap_or_default();
                if !engine.is_empty() {
                    let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(e) = g.apps.get_mut(&app_pkg) {
                        if e.vulkan_engines.len() < 16 && !e.vulkan_engines.contains(&engine) {
                            e.vulkan_engines.push(engine);
                        }
                    }
                }
                Ok(())
            }
            TX_SET_UPDATABLE_DRIVER_PATH => {
                let path: String = data.read()?;
                if ThreadState::get_calling_uid() == AID_SYSTEM {
                    self.state.lock().unwrap_or_else(|e| e.into_inner()).developer_driver_path =
                        path;
                }
                Ok(())
            }
            TX_GET_UPDATABLE_DRIVER_PATH => {
                let path = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .developer_driver_path
                    .clone();
                reply.write(&path)
            }
            TX_TOGGLE_ANGLE_AS_SYSTEM_DRIVER => {
                let enabled: bool = data.read()?;
                let app_id = ThreadState::get_calling_uid() % AID_USER_OFFSET;
                if app_id == AID_SYSTEM && check_permission(ACCESS_GPU_PERMISSION) {
                    set_prop("persist.graphics.egl", if enabled { "angle" } else { "" });
                }
                Ok(())
            }
            TX_GET_PERSIST_GRAPHICS_EGL => {
                let val = get_prop("persist.graphics.egl", "");
                reply.write(&val)
            }
            TX_GET_FEATURE_CONFIG_OVERRIDES => {
                // Wire-exact FeatureOverrides::writeToParcel: 0 global features, 0 package overrides.
                reply.write(&0i32)?;
                reply.write(&0i32)
            }
            _ => Err(StatusCode::UNKNOWN_TRANSACTION),
        }
    }

    fn on_dump(&self, writer: &mut dyn Write, args: &[&CStr]) -> Result<(), StatusCode> {
        self.dump(writer, args)
    }

    fn on_shell_command(
        &self,
        _stdin: &mut dyn Read,
        stdout: &mut dyn Write,
        _stderr: &mut dyn Write,
        args: &[&CStr],
    ) -> Result<(), StatusCode> {
        if let Some(first) = args.first() {
            if first.to_str().unwrap_or("") == "help" {
                let _ = writeln!(stdout, "GPU service commands:\n  help\n  dumpsys gpu [--gpudriverinfo|--gpumem|--gpustats|--gpuwork]");
                return Ok(());
            }
        }
        Err(StatusCode::BAD_VALUE)
    }

    fn get_class() -> InterfaceClass {
        static CLASS: OnceLock<InterfaceClass> = OnceLock::new();
        *CLASS.get_or_init(|| InterfaceClass::new::<Binder<Self>>())
    }
}

pub fn publish_service() -> Result<(), StatusCode> {
    let svc = GpuServiceRs::new();
    let binder = Binder::new(svc);
    binder::add_service(SERVICE_NAME, binder.as_binder())
}

pub fn run_daemon() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    if let Err(e) = publish_service() {
        eprintln!("gpuservice: failed to publish service: {:?}", e);
        std::process::exit(1);
    }

    binder::ProcessState::set_thread_pool_max_thread_count(4);
    binder::ProcessState::start_thread_pool();
    binder::ProcessState::join_thread_pool();
}
