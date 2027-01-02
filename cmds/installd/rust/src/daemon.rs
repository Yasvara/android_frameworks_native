// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// daemon.rs — Full Rust `installd` daemon bootstrap, layout_version migration,
// SELinux initialization, and Binder service registration.

use std::fs;
use std::path::Path;

use binder::{BinderFeatures, ProcessState};
use installd_aidl_interface::aidl::android::os::IInstalld::BnInstalld;

use crate::paths::{
    copy_dir_files_simple, delete_dir_contents_compat, ensure_config_user_dirs, globals,
    init_globals, multiuser_get_uid, read_atomic_int, write_atomic_int, AID_SYSTEM,
};
use crate::selinux_ffi::{get_sysprop, init_selinux, log_error, log_info};
use crate::service::InstalldNativeService;

pub const SERVICE_NAME: &str = "installd";

fn initialize_directories() -> Result<(), String> {
    let g = globals();
    let version_path = format!("{}misc/installd/layout_version", g.android_data_dir);

    let old_version = read_atomic_int(&version_path).unwrap_or(0);
    let mut version = old_version;

    if version < 2 {
        log_info("Assuming device has multi-user storage layout; upgrade no longer supported");
        version = 2;
    }

    ensure_config_user_dirs(0)
        .map_err(|e| format!("Failed to setup misc for user 0: errno={e}"))?;

    if version == 2 {
        log_info("Upgrading to /data/misc/user directories");
        let misc_dir = format!("{}misc", g.android_data_dir);
        let keychain_added = format!("{misc_dir}/keychain/cacerts-added");
        let keychain_removed = format!("{misc_dir}/keychain/cacerts-removed");

        if let Ok(rd) = fs::read_dir("/data/user") {
            for entry in rd.flatten() {
                let name_os = entry.file_name();
                let Some(name) = name_os.to_str() else {
                    continue;
                };
                if name == "." || name == ".." {
                    continue;
                }
                let Ok(user_id) = name.parse::<u32>() else {
                    continue;
                };
                ensure_config_user_dirs(user_id)
                    .map_err(|e| format!("Failed to setup misc for user {user_id}: errno={e}"))?;

                let uid = multiuser_get_uid(user_id, AID_SYSTEM);
                if Path::new(&keychain_added).exists() {
                    let dst = format!("{misc_dir}/user/{name}/cacerts-added");
                    if let Err(e) = copy_dir_files_simple(&keychain_added, &dst, uid, uid) {
                        log_error(&format!("Failed copying cacerts-added for user {name}: {e}"));
                    }
                }
                if Path::new(&keychain_removed).exists() {
                    let dst = format!("{misc_dir}/user/{name}/cacerts-removed");
                    if let Err(e) = copy_dir_files_simple(&keychain_removed, &dst, uid, uid) {
                        log_error(&format!("Failed copying cacerts-removed for user {name}: {e}"));
                    }
                }
            }
            if Path::new(&keychain_added).exists() {
                let _ = delete_dir_contents_compat(&keychain_added, true, true);
            }
            if Path::new(&keychain_removed).exists() {
                let _ = delete_dir_contents_compat(&keychain_removed, true, true);
            }
        }
        version = 3;
    }

    if version != old_version {
        write_atomic_int(&version_path, version)
            .map_err(|e| format!("Failed to save layout_version to {version_path}: errno={e}"))?;
    }

    Ok(())
}

/// Main entrypoint for the full Rust `installd` daemon.
pub fn run_daemon() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    log_info("installd (Rust SM8735 Wave 2) firing up");

    if let Err(e) = init_globals() {
        log_error(&format!("Could not initialize globals: {e}; exiting."));
        std::process::exit(1);
    }

    if let Err(e) = initialize_directories() {
        log_error(&format!("Could not initialize directories: {e}; exiting."));
        std::process::exit(1);
    }

    if let Err(e) = init_selinux() {
        log_error(&format!("Could not initialize SELinux status: errno={e}; exiting."));
        std::process::exit(1);
    }

    let svc = InstalldNativeService::new();
    let binder_svc = BnInstalld::new_binder(svc, BinderFeatures::default());

    if let Err(e) = binder::add_service(SERVICE_NAME, binder_svc.as_binder()) {
        log_error(&format!("Unable to register installd binder service: {e:?}"));
        std::process::exit(1);
    }

    ProcessState::set_thread_pool_max_thread_count(15);
    ProcessState::start_thread_pool();
    spawn_boot_prewarm();
    ProcessState::join_thread_pool();

    log_info("installd shutting down");
}

/// Asynchronous UFS page-cache pre-warmer for cold boot.
/// Queues kernel readahead (`POSIX_FADV_WILLNEED`) at `IOPRIO_CLASS_IDLE` + `nice +10`
/// across 4 worker threads in two staggered waves so page faults hit warm RAM for
/// `zygote64`, `system_server`, and `SystemUI` without contending with early HAL/ADSP init.
fn spawn_boot_prewarm() {
    if get_sysprop("sys.boot_completed") == "1" {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("boot_prewarm".into())
        .spawn(|| {
            use std::ffi::CString;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::time::{Duration, Instant};

            // (path, max_bytes: 0 = whole file)
            const WAVE1: &[(&str, libc::off_t)] = &[
                ("/system/framework/arm64/boot-framework.art", 0),
                ("/system/framework/arm64/boot-framework.oat", 0),
                ("/system/framework/boot-framework.vdex", 0),
                ("/system/framework/framework-res.apk", 0),
                ("/system/framework/arm64/boot-core-icu4j.art", 0),
                ("/system/framework/arm64/boot-core-icu4j.oat", 0),
                ("/system/framework/arm64/boot-core-libart.art", 0),
                ("/system/framework/arm64/boot-core-libart.oat", 0),
                ("/system/framework/oat/arm64/services.art", 0),
                ("/system/framework/oat/arm64/services.vdex", 0),
                ("/system/framework/oat/arm64/services.odex", 16 * 1024 * 1024),
            ];
            const WAVE2: &[(&str, libc::off_t)] = &[
                ("/apex/com.android.wifi/javalib/service-wifi.jar", 0),
                ("/apex/com.android.tethering/javalib/service-connectivity.jar", 0),
                ("/system_ext/priv-app/SystemUI/oat/arm64/SystemUI.vdex", 0),
                ("/system_ext/priv-app/SystemUI/oat/arm64/SystemUI.odex", 16 * 1024 * 1024),
                ("/system_ext/priv-app/SystemUI/SystemUI.apk", 12 * 1024 * 1024),
            ];

            fn prewarm_wave(items: &[(&str, libc::off_t)], ok_count: &AtomicUsize) {
                const WORKERS: usize = 4;
                let chunk_size = (items.len() + WORKERS - 1) / WORKERS;
                std::thread::scope(|s| {
                    for chunk in items.chunks(chunk_size) {
                        s.spawn(move || {
                            unsafe {
                                libc::setpriority(libc::PRIO_PROCESS, 0, 10);
                                // IOPRIO_WHO_PROCESS = 1, IOPRIO_CLASS_IDLE = 3 << 13
                                libc::syscall(libc::SYS_ioprio_set, 1i32, 0i32, 3i32 << 13);
                            }
                            for &(p, len) in chunk {
                                let Ok(cp) = CString::new(p) else { continue };
                                let fd = unsafe {
                                    libc::open(cp.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC)
                                };
                                if fd >= 0 {
                                    unsafe {
                                        libc::posix_fadvise(fd, 0, len, libc::POSIX_FADV_WILLNEED);
                                        libc::close(fd);
                                    }
                                    ok_count.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        });
                    }
                });
            }

            let t0 = Instant::now();
            let count = AtomicUsize::new(0);
            prewarm_wave(WAVE1, &count);
            std::thread::sleep(Duration::from_millis(400));
            prewarm_wave(WAVE2, &count);
            log_info(&format!(
                "boot_prewarm: queued {} files in {}ms",
                count.load(Ordering::Relaxed),
                t0.elapsed().as_millis()
            ));
        });
}
