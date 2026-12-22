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

//! Built-in and vendor ftrace/userspace tracing categories for `atrace`.

use std::fs;
use std::path::Path;
use std::process;

use crate::props;
use crate::tracefs;

const ATRACE_TAG_GRAPHICS: u64 = 1 << 1;
const ATRACE_TAG_INPUT: u64 = 1 << 2;
const ATRACE_TAG_VIEW: u64 = 1 << 3;
const ATRACE_TAG_WEBVIEW: u64 = 1 << 4;
const ATRACE_TAG_WINDOW_MANAGER: u64 = 1 << 5;
const ATRACE_TAG_ACTIVITY_MANAGER: u64 = 1 << 6;
const ATRACE_TAG_SYNC_MANAGER: u64 = 1 << 7;
const ATRACE_TAG_AUDIO: u64 = 1 << 8;
const ATRACE_TAG_VIDEO: u64 = 1 << 9;
const ATRACE_TAG_CAMERA: u64 = 1 << 10;
const ATRACE_TAG_HAL: u64 = 1 << 11;
const ATRACE_TAG_RESOURCES: u64 = 1 << 13;
const ATRACE_TAG_DALVIK: u64 = 1 << 14;
const ATRACE_TAG_RS: u64 = 1 << 15;
const ATRACE_TAG_BIONIC: u64 = 1 << 16;
const ATRACE_TAG_POWER: u64 = 1 << 17;
const ATRACE_TAG_PACKAGE_MANAGER: u64 = 1 << 18;
const ATRACE_TAG_SYSTEM_SERVER: u64 = 1 << 19;
const ATRACE_TAG_DATABASE: u64 = 1 << 20;
const ATRACE_TAG_NETWORK: u64 = 1 << 21;
const ATRACE_TAG_ADB: u64 = 1 << 22;
const ATRACE_TAG_VIBRATOR: u64 = 1 << 23;
const ATRACE_TAG_AIDL: u64 = 1 << 24;
const ATRACE_TAG_NNAPI: u64 = 1 << 25;
const ATRACE_TAG_RRO: u64 = 1 << 26;
const ATRACE_TAG_THERMAL: u64 = 1 << 27;

const CORE_SERVICE_CATEGORY: &str = "core_services";
const VENDOR_CATEGORIES_PATH: &str = "/vendor/etc/atrace/atrace_categories.txt";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Req {
    Opt,
    Req,
}

struct SysFile {
    required: Req,
    path: &'static str,
}

struct TracingCategory {
    name: &'static str,
    longname: &'static str,
    tags: u64,
    sysfiles: &'static [SysFile],
}

const CATEGORIES: &[TracingCategory] = &[
    TracingCategory {
        name: "gfx",
        longname: "Graphics",
        tags: ATRACE_TAG_GRAPHICS,
        sysfiles: &[SysFile { required: Req::Opt, path: "events/gpu_mem/gpu_mem_total/enable" }],
    },
    TracingCategory { name: "input", longname: "Input", tags: ATRACE_TAG_INPUT, sysfiles: &[] },
    TracingCategory { name: "view", longname: "View System", tags: ATRACE_TAG_VIEW, sysfiles: &[] },
    TracingCategory { name: "webview", longname: "WebView", tags: ATRACE_TAG_WEBVIEW, sysfiles: &[] },
    TracingCategory { name: "wm", longname: "Window Manager", tags: ATRACE_TAG_WINDOW_MANAGER, sysfiles: &[] },
    TracingCategory { name: "am", longname: "Activity Manager", tags: ATRACE_TAG_ACTIVITY_MANAGER, sysfiles: &[] },
    TracingCategory { name: "sm", longname: "Sync Manager", tags: ATRACE_TAG_SYNC_MANAGER, sysfiles: &[] },
    TracingCategory { name: "audio", longname: "Audio", tags: ATRACE_TAG_AUDIO, sysfiles: &[] },
    TracingCategory { name: "video", longname: "Video", tags: ATRACE_TAG_VIDEO, sysfiles: &[] },
    TracingCategory { name: "camera", longname: "Camera", tags: ATRACE_TAG_CAMERA, sysfiles: &[] },
    TracingCategory { name: "hal", longname: "Hardware Modules", tags: ATRACE_TAG_HAL, sysfiles: &[] },
    TracingCategory { name: "res", longname: "Resource Loading", tags: ATRACE_TAG_RESOURCES, sysfiles: &[] },
    TracingCategory { name: "dalvik", longname: "Dalvik VM", tags: ATRACE_TAG_DALVIK, sysfiles: &[] },
    TracingCategory { name: "rs", longname: "RenderScript", tags: ATRACE_TAG_RS, sysfiles: &[] },
    TracingCategory { name: "bionic", longname: "Bionic C Library", tags: ATRACE_TAG_BIONIC, sysfiles: &[] },
    TracingCategory { name: "power", longname: "Power Management", tags: ATRACE_TAG_POWER, sysfiles: &[] },
    TracingCategory { name: "pm", longname: "Package Manager", tags: ATRACE_TAG_PACKAGE_MANAGER, sysfiles: &[] },
    TracingCategory { name: "ss", longname: "System Server", tags: ATRACE_TAG_SYSTEM_SERVER, sysfiles: &[] },
    TracingCategory { name: "database", longname: "Database", tags: ATRACE_TAG_DATABASE, sysfiles: &[] },
    TracingCategory { name: "network", longname: "Network", tags: ATRACE_TAG_NETWORK, sysfiles: &[] },
    TracingCategory { name: "adb", longname: "ADB", tags: ATRACE_TAG_ADB, sysfiles: &[] },
    TracingCategory { name: "vibrator", longname: "Vibrator", tags: ATRACE_TAG_VIBRATOR, sysfiles: &[] },
    TracingCategory { name: "aidl", longname: "AIDL calls", tags: ATRACE_TAG_AIDL, sysfiles: &[] },
    TracingCategory { name: "nnapi", longname: "NNAPI", tags: ATRACE_TAG_NNAPI, sysfiles: &[] },
    TracingCategory { name: "rro", longname: "Runtime Resource Overlay", tags: ATRACE_TAG_RRO, sysfiles: &[] },
    TracingCategory { name: CORE_SERVICE_CATEGORY, longname: "Core services", tags: 0, sysfiles: &[] },
    TracingCategory {
        name: "sched",
        longname: "CPU Scheduling",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/sched/sched_switch/enable" },
            SysFile { required: Req::Req, path: "events/sched/sched_wakeup/enable" },
            SysFile { required: Req::Opt, path: "events/sched/sched_waking/enable" },
            SysFile { required: Req::Opt, path: "events/sched/sched_blocked_reason/enable" },
            SysFile { required: Req::Opt, path: "events/sched/sched_cpu_hotplug/enable" },
            SysFile { required: Req::Opt, path: "events/sched/sched_pi_setprio/enable" },
            SysFile { required: Req::Opt, path: "events/sched/sched_process_exit/enable" },
            SysFile { required: Req::Opt, path: "events/cgroup/enable" },
            SysFile { required: Req::Opt, path: "events/oom/oom_score_adj_update/enable" },
            SysFile { required: Req::Opt, path: "events/task/task_rename/enable" },
            SysFile { required: Req::Opt, path: "events/task/task_newtask/enable" },
        ],
    },
    TracingCategory {
        name: "irq",
        longname: "IRQ Events",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/irq/enable" },
            SysFile { required: Req::Opt, path: "events/ipi/enable" },
        ],
    },
    TracingCategory {
        name: "irqoff",
        longname: "IRQ-disabled code section tracing",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/preemptirq/irq_enable/enable" },
            SysFile { required: Req::Req, path: "events/preemptirq/irq_disable/enable" },
        ],
    },
    TracingCategory {
        name: "preemptoff",
        longname: "Preempt-disabled code section tracing",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/preemptirq/preempt_enable/enable" },
            SysFile { required: Req::Req, path: "events/preemptirq/preempt_disable/enable" },
        ],
    },
    TracingCategory {
        name: "i2c",
        longname: "I2C Events",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/i2c/enable" },
            SysFile { required: Req::Req, path: "events/i2c/i2c_read/enable" },
            SysFile { required: Req::Req, path: "events/i2c/i2c_write/enable" },
            SysFile { required: Req::Req, path: "events/i2c/i2c_result/enable" },
            SysFile { required: Req::Req, path: "events/i2c/i2c_reply/enable" },
            SysFile { required: Req::Opt, path: "events/i2c/smbus_read/enable" },
            SysFile { required: Req::Opt, path: "events/i2c/smbus_write/enable" },
            SysFile { required: Req::Opt, path: "events/i2c/smbus_result/enable" },
            SysFile { required: Req::Opt, path: "events/i2c/smbus_reply/enable" },
        ],
    },
    TracingCategory {
        name: "freq",
        longname: "CPU Frequency",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/power/cpu_frequency/enable" },
            SysFile { required: Req::Opt, path: "events/power/clock_set_rate/enable" },
            SysFile { required: Req::Opt, path: "events/power/clock_disable/enable" },
            SysFile { required: Req::Opt, path: "events/power/clock_enable/enable" },
            SysFile { required: Req::Opt, path: "events/clk/clk_set_rate/enable" },
            SysFile { required: Req::Opt, path: "events/clk/clk_disable/enable" },
            SysFile { required: Req::Opt, path: "events/clk/clk_enable/enable" },
            SysFile { required: Req::Opt, path: "events/power/cpu_frequency_limits/enable" },
            SysFile { required: Req::Opt, path: "events/power/suspend_resume/enable" },
            SysFile { required: Req::Opt, path: "events/cpuhp/cpuhp_enter/enable" },
            SysFile { required: Req::Opt, path: "events/cpuhp/cpuhp_exit/enable" },
            SysFile { required: Req::Opt, path: "events/cpuhp/cpuhp_pause/enable" },
        ],
    },
    TracingCategory {
        name: "membus",
        longname: "Memory Bus Utilization",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/memory_bus/enable" }],
    },
    TracingCategory {
        name: "idle",
        longname: "CPU Idle",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/power/cpu_idle/enable" }],
    },
    TracingCategory {
        name: "disk",
        longname: "Disk I/O",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_sync_file_enter/enable" },
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_sync_file_exit/enable" },
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_write_begin/enable" },
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_write_end/enable" },
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_iostat/enable" },
            SysFile { required: Req::Opt, path: "events/f2fs/f2fs_iostat_latency/enable" },
            SysFile { required: Req::Opt, path: "events/ext4/ext4_da_write_begin/enable" },
            SysFile { required: Req::Opt, path: "events/ext4/ext4_da_write_end/enable" },
            SysFile { required: Req::Opt, path: "events/ext4/ext4_sync_file_enter/enable" },
            SysFile { required: Req::Opt, path: "events/ext4/ext4_sync_file_exit/enable" },
            SysFile { required: Req::Opt, path: "events/block/block_bio_queue/enable" },
            SysFile { required: Req::Opt, path: "events/block/block_bio_complete/enable" },
            SysFile { required: Req::Opt, path: "events/ufs/ufshcd_command/enable" },
        ],
    },
    TracingCategory {
        name: "mmc",
        longname: "eMMC commands",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/mmc/enable" }],
    },
    TracingCategory {
        name: "load",
        longname: "CPU Load",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/cpufreq_interactive/enable" }],
    },
    TracingCategory {
        name: "sync",
        longname: "Synchronization",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Opt, path: "events/sync/enable" },
            SysFile { required: Req::Opt, path: "events/fence/enable" },
            SysFile { required: Req::Opt, path: "events/dma_fence/enable" },
        ],
    },
    TracingCategory {
        name: "workq",
        longname: "Kernel Workqueues",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/workqueue/enable" }],
    },
    TracingCategory {
        name: "memreclaim",
        longname: "Kernel Memory Reclaim",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/vmscan/mm_vmscan_direct_reclaim_begin/enable" },
            SysFile { required: Req::Req, path: "events/vmscan/mm_vmscan_direct_reclaim_end/enable" },
            SysFile { required: Req::Req, path: "events/vmscan/mm_vmscan_kswapd_wake/enable" },
            SysFile { required: Req::Req, path: "events/vmscan/mm_vmscan_kswapd_sleep/enable" },
            SysFile { required: Req::Opt, path: "events/lowmemorykiller/enable" },
        ],
    },
    TracingCategory {
        name: "regulators",
        longname: "Voltage and Current Regulators",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/regulator/enable" }],
    },
    TracingCategory {
        name: "binder_driver",
        longname: "Binder Kernel driver",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/binder/binder_transaction/enable" },
            SysFile { required: Req::Req, path: "events/binder/binder_transaction_received/enable" },
            SysFile { required: Req::Req, path: "events/binder/binder_transaction_alloc_buf/enable" },
            SysFile { required: Req::Opt, path: "events/binder/binder_set_priority/enable" },
        ],
    },
    TracingCategory {
        name: "binder_lock",
        longname: "Binder global lock trace",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Opt, path: "events/binder/binder_lock/enable" },
            SysFile { required: Req::Opt, path: "events/binder/binder_locked/enable" },
            SysFile { required: Req::Opt, path: "events/binder/binder_unlock/enable" },
        ],
    },
    TracingCategory {
        name: "pagecache",
        longname: "Page cache",
        tags: 0,
        sysfiles: &[SysFile { required: Req::Req, path: "events/filemap/enable" }],
    },
    TracingCategory {
        name: "memory",
        longname: "Memory",
        tags: 0,
        sysfiles: &[
            SysFile { required: Req::Opt, path: "events/mm_event/mm_event_record/enable" },
            SysFile { required: Req::Opt, path: "events/synthetic/rss_stat_throttled/enable" },
            SysFile { required: Req::Opt, path: "events/gpu_mem/gpu_mem_total/enable" },
            SysFile { required: Req::Opt, path: "events/fastrpc/fastrpc_dma_stat/enable" },
        ],
    },
    TracingCategory {
        name: "thermal",
        longname: "Thermal event",
        tags: ATRACE_TAG_THERMAL,
        sysfiles: &[
            SysFile { required: Req::Req, path: "events/thermal/thermal_temperature/enable" },
            SysFile { required: Req::Opt, path: "events/thermal/cdev_update/enable" },
        ],
    },
];

struct VendorFileCategory {
    name: String,
    enabled: bool,
    ftrace_enable_paths: Vec<String>,
}

pub struct CategoryState {
    enabled: Vec<bool>,
    vendor_file_categories: Vec<VendorFileCategory>,
}

fn is_category_supported(trace_folder: &str, cat: &TracingCategory) -> bool {
    if cat.name == CORE_SERVICE_CATEGORY {
        return !props::get_core_services_prop().is_empty();
    }
    let mut ok = cat.tags != 0;
    for sf in cat.sysfiles {
        if tracefs::file_is_writable(trace_folder, sf.path) {
            ok = true;
        } else if sf.required == Req::Req {
            return false;
        }
    }
    ok
}

fn is_category_supported_for_root(trace_folder: &str, cat: &TracingCategory) -> bool {
    let mut ok = cat.tags != 0;
    for sf in cat.sysfiles {
        if sf.required == Req::Req {
            if !tracefs::file_exists(trace_folder, sf.path) {
                return false;
            }
            ok = true;
        } else {
            ok |= tracefs::file_exists(trace_folder, sf.path);
        }
    }
    ok
}

impl CategoryState {
    pub fn init_vendor_categories() -> Self {
        let mut vendor_file_categories: Vec<VendorFileCategory> = Vec::new();
        if Path::new(VENDOR_CATEGORIES_PATH).exists() {
            if let Ok(content) = fs::read_to_string(VENDOR_CATEGORIES_PATH) {
                for line in content.lines() {
                    if line.is_empty() {
                        continue;
                    }
                    if line.starts_with(' ') || line.starts_with('\t') {
                        let Some(last) = vendor_file_categories.last_mut() else {
                            eprintln!("Malformed vendor categories file");
                            process::exit(1);
                        };
                        let trimmed = line.trim_start_matches(|c| c == ' ' || c == '\t');
                        if trimmed.is_empty() {
                            continue;
                        }
                        last.ftrace_enable_paths
                            .push(format!("events/{trimmed}/enable"));
                    } else {
                        vendor_file_categories.push(VendorFileCategory {
                            name: line.to_string(),
                            enabled: false,
                            ftrace_enable_paths: Vec::new(),
                        });
                    }
                }
            }
        }

        Self {
            enabled: vec![false; CATEGORIES.len()],
            vendor_file_categories,
        }
    }

    pub fn enabled_tags(&self) -> u64 {
        let mut tags = 0u64;
        for (i, cat) in CATEGORIES.iter().enumerate() {
            if self.enabled[i] {
                tags |= cat.tags;
            }
        }
        tags
    }

    pub fn is_core_services_enabled(&self) -> bool {
        for (i, cat) in CATEGORIES.iter().enumerate() {
            if cat.name == CORE_SERVICE_CATEGORY {
                return self.enabled[i];
            }
        }
        false
    }

    pub fn set_category_enable(&mut self, trace_folder: &str, name: &str) -> bool {
        let mut vendor_found = false;
        for vc in &mut self.vendor_file_categories {
            if vc.name == name {
                vc.enabled = true;
                vendor_found = true;
            }
        }

        for (i, cat) in CATEGORIES.iter().enumerate() {
            if cat.name == name {
                if is_category_supported(trace_folder, cat) {
                    self.enabled[i] = true;
                    return true;
                }
                if is_category_supported_for_root(trace_folder, cat) {
                    eprintln!("error: category \"{name}\" requires root privileges.");
                } else {
                    eprintln!("error: category \"{name}\" is not supported on this device.");
                }
                return false;
            }
        }

        if vendor_found {
            return true;
        }
        eprintln!("error: unknown tracing category \"{name}\"");
        false
    }

    pub fn enable_categories_from_file(&mut self, trace_folder: &str, path: &str) -> bool {
        let Ok(content) = fs::read_to_string(path) else {
            return false;
        };
        let first_line = content.lines().next().unwrap_or("");
        let mut ok = true;
        for token in first_line.split(' ').filter(|t| !t.is_empty()) {
            ok &= self.set_category_enable(trace_folder, token);
        }
        ok
    }

    pub fn list_supported_categories(&self, trace_folder: &str) {
        for cat in CATEGORIES {
            if is_category_supported(trace_folder, cat) {
                println!("  {:>10} - {}", cat.name, cat.longname);
            }
        }
        for vc in &self.vendor_file_categories {
            println!("  {:>10} - (VENDOR)", vc.name);
        }
    }

    pub fn disable_kernel_events(&self, trace_folder: &str) -> bool {
        let mut ok = true;
        for cat in CATEGORIES {
            for sf in cat.sysfiles {
                if tracefs::file_is_writable(trace_folder, sf.path) {
                    ok &= tracefs::set_kernel_option_enable(trace_folder, sf.path, false);
                }
            }
        }
        for vc in &self.vendor_file_categories {
            for path in &vc.ftrace_enable_paths {
                if tracefs::file_is_writable(trace_folder, path) {
                    ok &= tracefs::set_kernel_option_enable(trace_folder, path, false);
                }
            }
        }
        ok
    }

    pub fn enable_kernel_events(&self, trace_folder: &str) -> bool {
        let mut ok = true;
        for (i, cat) in CATEGORIES.iter().enumerate() {
            if self.enabled[i] {
                for sf in cat.sysfiles {
                    if tracefs::file_is_writable(trace_folder, sf.path) {
                        ok &= tracefs::set_kernel_option_enable(trace_folder, sf.path, true);
                    } else if sf.required == Req::Req {
                        eprintln!("error writing file {}", sf.path);
                        ok = false;
                    }
                }
            }
        }
        for vc in &self.vendor_file_categories {
            if vc.enabled {
                for path in &vc.ftrace_enable_paths {
                    if tracefs::file_is_writable(trace_folder, path) {
                        ok &= tracefs::set_kernel_option_enable(trace_folder, path, true);
                    }
                }
            }
        }
        ok
    }

    pub fn set_up_vendor_hal(&self) -> bool {
        true
    }

    pub fn clean_up_vendor_hal(&self) -> bool {
        true
    }
}
