//! Full Android 17 `dumpstate` section orchestration:
//! - Header printing, critical/high/normal `dumpsys`, proto dumps (`proto/*.proto`)
//! - Root-phase dumps (`logcat`, `tombstones`, `anr`, `iptables`, `ip6tables`, `ss`, `iotop`,
//!   `dmabuf_dump`, `/proc/pressure/*`, `lpdump`, `FS/...` directories) + `drop_root_user()`
//! - Post-root dumps (`uptime`, `top`, `ps`, `free`, `df`, `mount`, `vmstat`, `/proc/*`, `/sys/*`,
//!   `lshal`, `dmesg`, `bpftool`, `ip`, `getprop`, `storaged`, binder logs, `SurfaceFlinger`,
//!   `screencap`, `IDumpstateDevice` board HAL -> `dumpstate_board.txt`)
//! - Zip finalization (`version.txt`, `main_entry.txt`, `bugreport-*.txt`, `dumpstate_log.txt`),
//!   control socket reporting (`BEGIN:`, `PROGRESS:`, `OK:`, `FAIL:`), and `ctl.stop` cleanup.

#![allow(dead_code)]

use std::ffi::CString;
use std::fs;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::binder_service::{
    self, BUGREPORT_ERROR_NO_BUGREPORT_TO_RETRIEVE, BUGREPORT_ERROR_RUNTIME_ERROR, ListenerProxy,
};
use crate::exec::{
    CommandOptions, DurationReporter, dump_file_to_fd, run_command_to_fd, run_dumpsys_to_fd,
};
use crate::options::{DUMPSTATE_DIRECTORY, DumpOptions, RunStatus, VERSION_CURRENT};
use crate::socket_control::{ControlSocket, Progress};
use crate::sys::{
    self, LockResult, O_CLOEXEC, O_CREAT, O_NOFOLLOW, O_TRUNC, O_WRONLY, PropertiesHelper,
    STDOUT_FILENO,
};
use crate::zip_writer::ZipWriter;
use crate::{mylogd, myloge, mylogi, mylogw};

const WAKE_LOCK_NAME: &str = "dumpstate_wakelock";
const PROPERTY_LAST_ID: &str = "dumpstate.last_id";
const DUMPSTATE_BOARD_FILES: &[&str] = &["dumpstate_board.txt", "dumpstate_board.bin"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitStatus {
    Ok,
    Error,
    LockOccupied,
}

pub struct DumpstateRunner {
    pub id: u32,
    pub pid: i32,
    pub now: i64,
    pub options: DumpOptions,
    pub bugreport_internal_dir: String,
    pub base_name: String,
    pub name: String,
    pub path: String,
    pub tmp_path: String,
    pub log_path: String,
    pub screenshot_path: String,
    pub version: String,
    pub last_reported_percent: i32,
    pub do_early_screenshot: bool,
    pub control_socket: Option<ControlSocket>,
    pub progress: Option<Progress>,
    pub zip_writer: Option<ZipWriter>,
    pub listener: Option<ListenerProxy>,
    lock_fd: RawFd,
    cmdline_buf: String,
    cancelled: Arc<AtomicBool>,
}

impl Drop for DumpstateRunner {
    fn drop(&mut self) {
        if self.lock_fd >= 0 {
            unsafe {
                sys::close(self.lock_fd);
            }
            self.lock_fd = -1;
        }
        sys::release_wake_lock(WAKE_LOCK_NAME);
    }
}

impl DumpstateRunner {
    pub fn new(options: DumpOptions) -> Self {
        let version = if options.version.is_empty() {
            VERSION_CURRENT.to_string()
        } else {
            options.version.clone()
        };
        Self {
            id: 0,
            pid: unsafe { sys::getpid() },
            now: sys::now_epoch_secs(),
            options,
            bugreport_internal_dir: DUMPSTATE_DIRECTORY.to_string(),
            base_name: String::new(),
            name: String::new(),
            path: String::new(),
            tmp_path: String::new(),
            log_path: String::new(),
            screenshot_path: String::new(),
            version,
            last_reported_percent: 0,
            do_early_screenshot: false,
            control_socket: None,
            progress: None,
            zip_writer: None,
            listener: None,
            lock_fd: -1,
            cmdline_buf: String::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_listener(&mut self, listener: ListenerProxy) {
        self.listener = Some(listener);
    }

    pub fn get_path(&self, suffix: &str) -> String {
        self.get_path_in(&self.bugreport_internal_dir, suffix)
    }

    pub fn get_path_in(&self, dir: &str, suffix: &str) -> String {
        format!("{}/{}-{}{}", dir, self.base_name, self.name, suffix)
    }

    pub fn initialize(&mut self) -> InitStatus {
        if let Ok(resolved) = fs::read_link(&self.bugreport_internal_dir) {
            self.bugreport_internal_dir = resolved.to_string_lossy().into_owned();
        }

        match sys::acquire_bugreport_lock(&self.bugreport_internal_dir) {
            LockResult::Acquired(fd) => self.lock_fd = fd,
            LockResult::Occupied => {
                mylogw!("Another bugreport is already in-progress");
                return InitStatus::LockOccupied;
            }
            LockResult::Error(e) => {
                myloge!("{}", e);
                return InitStatus::Error;
            }
        }

        let last_id = sys::get_int_property(PROPERTY_LAST_ID, 0).max(0) as u32;
        self.id = last_id.wrapping_add(1);
        sys::set_property(PROPERTY_LAST_ID, &self.id.to_string());
        InitStatus::Ok
    }

    pub fn pre_dump_ui_data(&mut self) {
        mylogi!("Pre-dumping UI data");
        // Snapshot lightweight UI trace state when available.
        let _ = run_command_to_fd(
            STDOUT_FILENO,
            "",
            &["/system/bin/perfetto", "--save-for-bugreport"],
            &CommandOptions::with_timeout(15)
                .always()
                .redirect_stderr(),
        );
    }

    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.cleanup_tmp_files();
        std::process::exit(0);
    }

    fn cleanup_tmp_files(&self) {
        for p in [&self.tmp_path, &self.path, &self.screenshot_path] {
            if !p.is_empty() && Path::new(p).exists() {
                let _ = fs::remove_file(p);
            }
        }
    }

    pub fn dump_state_summary(&self, fd: RawFd) {
        let dest = if self.options.bugreport_fd >= 0 {
            format!("[fd:{}]", self.options.bugreport_fd)
        } else {
            self.bugreport_internal_dir.clone()
        };
        sys::write_str_fd(
            fd,
            &format!(
                "id: {}\npid: {}\nupdate_progress: {}\nlast_percent_progress: {}\n",
                self.id, self.pid, self.options.do_progress_updates, self.last_reported_percent
            ),
        );
        if let Some(ref p) = self.progress {
            sys::write_str_fd(fd, "progress:\n");
            p.dump(fd, "  ");
        }
        sys::write_str_fd(
            fd,
            &format!(
                "args: {}\nbugreport_mode: {}\nversion: {}\nbugreport_dir: {}\n\
                 screenshot_path: {}\nlog_path: {}\ntmp_path: {}\npath: {}\n\
                 base_name: {}\nname: {}\nnow: {}\n",
                self.options.args,
                self.options.bugreport_mode.as_str(),
                self.version,
                dest,
                self.screenshot_path,
                self.log_path,
                self.tmp_path,
                self.path,
                self.base_name,
                self.name,
                self.now
            ),
        );
    }

    pub fn update_progress(&mut self, delta: i32) {
        let Some(ref mut prog) = self.progress else {
            return;
        };
        prog.inc(delta);
        if !self.options.do_progress_updates {
            return;
        }
        let cur = prog.get();
        let max = prog.get_max().max(1);
        let percent = (100 * cur / max).clamp(0, 100);
        if self.last_reported_percent > 0 && percent <= self.last_reported_percent {
            return;
        }
        self.last_reported_percent = percent;

        if let Some(ref sock) = self.control_socket {
            sock.send_progress(cur, max);
        }
        if let Some(ref listener) = self.listener {
            if percent % 10 == 0 {
                mylogd!("Setting progress: {}/{} ({}%)", cur, max, percent);
            }
            listener.on_progress(percent);
        }
    }

    pub fn print_header(&self, out_fd: RawFd) {
        let build = sys::get_property("ro.build.display.id", "(unknown)");
        let fingerprint = sys::get_property("ro.build.fingerprint", "(unknown)");
        let radio = sys::get_property("gsm.version.baseband", "(unknown)");
        let bootloader = sys::get_property("ro.bootloader", "(unknown)");
        let network = sys::get_property("gsm.operator.alpha", "(unknown)");
        let sdkversion = sys::get_property("ro.build.version.sdk", "(unknown)");
        let date = sys::format_header_date(self.now);

        sys::write_str_fd(
            out_fd,
            &format!(
                "========================================================\n\
                 == dumpstate: {}\n\
                 ========================================================\n\n\
                 Build: {}\n\
                 Build fingerprint: '{}'\n\
                 Bootloader: {}\n\
                 Radio: {}\n\
                 Network: {}\n\
                 Android SDK version: {}\n",
                date, build, fingerprint, bootloader, radio, network, sdkversion
            ),
        );

        sys::write_str_fd(out_fd, "SDK extensions: ");
        run_command_to_fd(
            out_fd,
            "",
            &["/apex/com.android.sdkext/bin/derive_sdk", "--header"],
            &CommandOptions::with_timeout(1).always().drop_root(),
        );

        sys::write_str_fd(out_fd, "Kernel: ");
        dump_file_to_fd(out_fd, "", "/proc/version");

        let cmdline_line = self
            .cmdline_buf
            .lines()
            .next()
            .unwrap_or("")
            .trim_end();
        sys::write_str_fd(out_fd, &format!("Command line: {}\n", cmdline_line));

        sys::write_str_fd(out_fd, "Bootconfig: ");
        dump_file_to_fd(out_fd, "", "/proc/bootconfig");

        sys::write_str_fd(out_fd, "Uptime: ");
        run_command_to_fd(
            out_fd,
            "",
            &["uptime", "-p"],
            &CommandOptions::with_timeout(1).always(),
        );

        sys::write_str_fd(
            out_fd,
            &format!(
                "Bugreport format version: {}\n\
                 Dumpstate info: id={} pid={} dry_run={} parallel_run={} strict_run={} args={} bugreport_mode={}\n\n",
                self.version,
                self.id,
                self.pid,
                PropertiesHelper::is_dry_run() as i32,
                PropertiesHelper::is_parallel_run() as i32,
                PropertiesHelper::is_strict_run() as i32,
                self.options.args,
                self.options.bugreport_mode.as_str()
            ),
        );
    }

    fn prepare_to_write_to_file(&mut self) -> Result<(), String> {
        let build_id = sys::get_property("ro.build.id", "UNKNOWN_BUILD");
        let device_name = sys::get_property("ro.product.name", "UNKNOWN_DEVICE");
        self.base_name = format!("bugreport-{}-{}", device_name, build_id);
        self.name = sys::format_filename_date(self.now);

        if self.options.telephony_only {
            self.base_name.push_str("-telephony");
        } else if self.options.wifi_only {
            self.base_name.push_str("-wifi");
        } else if self.options.bluetooth_only {
            self.base_name.push_str("-bluetooth");
        }

        if self.options.do_screenshot {
            if self.options.multi_display_screenshot {
                self.screenshot_path = self.get_path(if self.options.called_by_api() {
                    "-screenshots-zip.tmp"
                } else {
                    "-screenshots.zip"
                });
            } else {
                self.screenshot_path = self.get_path(if self.options.called_by_api() {
                    "-png.tmp"
                } else {
                    ".png"
                });
            }
        }

        self.tmp_path = self.get_path(".tmp");
        self.log_path = self.get_path(&format!("-dumpstate_log-{}.txt", self.pid));
        self.path = self.get_path(if self.options.called_by_api() {
            "-zip.tmp"
        } else {
            ".zip"
        });

        mylogd!(
            "Creating initial .zip file ({}), tmp=({}), log=({})",
            self.path,
            self.tmp_path,
            self.log_path
        );
        let mut zw = ZipWriter::create(&self.path, self.now)
            .map_err(|e| format!("Failed to create zip {}: {}", self.path, e))?;
        zw.add_text_entry("version.txt", &self.version)
            .map_err(|e| format!("Failed to write version.txt: {}", e))?;
        self.zip_writer = Some(zw);
        sys::chown_shell(&self.path);
        Ok(())
    }

    fn send_broadcast(&self, action: &str, extra_args: &[&str], user_id: i32) {
        let uid_str = user_id.to_string();
        let mut cmd: Vec<&str> = vec![
            "/system/bin/cmd",
            "activity",
            "broadcast",
            "--user",
            &uid_str,
            "--receiver-foreground",
            "--receiver-include-background",
            "-a",
            action,
        ];
        cmd.extend_from_slice(extra_args);
        run_command_to_fd(
            STDOUT_FILENO,
            "",
            &cmd,
            &CommandOptions::with_timeout(20)
                .log_msg("Sending broadcast")
                .always()
                .drop_root()
                .redirect_stderr(),
        );
    }

    fn vibrate(&self, duration_ms: i32) {
        let dur_str = duration_ms.to_string();
        run_command_to_fd(
            STDOUT_FILENO,
            "",
            &[
                "cmd",
                "vibrator_manager",
                "synced",
                "-f",
                "-d",
                "dumpstate",
                "oneshot",
                &dur_str,
            ],
            &CommandOptions::with_timeout(10)
                .log_msg("Vibrate")
                .always()
                .redirect_stderr(),
        );
    }

    fn take_screenshot(&self) {
        if self.screenshot_path.is_empty() {
            return;
        }
        mylogi!("Taking screenshot to {}", self.screenshot_path);
        let rc = run_command_to_fd(
            STDOUT_FILENO,
            "",
            &["/system/bin/screencap", "-p", &self.screenshot_path],
            &CommandOptions::with_timeout(10)
                .always()
                .redirect_stderr(),
        );
        let ok = rc == 0 && Path::new(&self.screenshot_path).exists();
        if ok {
            sys::chown_shell(&self.screenshot_path);
        }
        if let Some(ref listener) = self.listener {
            listener.on_screenshot_taken(ok);
        }
    }

    fn dump_proto_service(&mut self, service: &str, extra_args: &[&str], entry_name: &str) {
        let tmp_proto = format!("{}/proto_{}.tmp", self.bugreport_internal_dir, service);
        let cpath = match CString::new(tmp_proto.as_str()) {
            Ok(c) => c,
            Err(_) => return,
        };
        let fd = unsafe {
            sys::open(
                cpath.as_ptr(),
                O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
                0o644,
            )
        };
        if fd < 0 {
            return;
        }
        let mut args: Vec<&str> = vec![service, "--proto"];
        args.extend_from_slice(extra_args);
        run_dumpsys_to_fd(fd, "", &args, &CommandOptions::with_timeout(30), 10_000);
        unsafe {
            sys::close(fd);
        }
        if let Ok(meta) = fs::metadata(&tmp_proto) {
            if meta.len() > 0 {
                if let Some(ref mut zw) = self.zip_writer {
                    let _ = zw.add_file_entry(entry_name, &tmp_proto);
                }
            }
        }
        let _ = fs::remove_file(&tmp_proto);
    }

    fn dumpstate_board(&mut self, out_fd: RawFd) {
        sys::write_str_fd(
            out_fd,
            "========================================================\n\
             == Board\n\
             ========================================================\n",
        );

        let mount_debugfs =
            sys::get_bool_property("ro.product.debugfs_restrictions.enabled", false);
        if mount_debugfs {
            let root20 = CommandOptions::with_timeout(20).as_root();
            run_command_to_fd(
                out_fd,
                "mount debugfs",
                &["mount", "-t", "debugfs", "debugfs", "/sys/kernel/debug"],
                &root20,
            );
            run_command_to_fd(
                out_fd,
                "chmod debugfs",
                &["chmod", "0755", "/sys/kernel/debug"],
                &root20,
            );
        }

        let mut paths = Vec::new();
        let mut fds = Vec::new();
        for name in DUMPSTATE_BOARD_FILES {
            let p = format!("{}/{}", self.bugreport_internal_dir, name);
            let cpath = CString::new(p.as_str()).unwrap();
            let fd = unsafe {
                sys::open(
                    cpath.as_ptr(),
                    O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
                    0o644,
                )
            };
            if fd < 0 {
                myloge!("Could not open board dump file {}", p);
                for open_fd in fds {
                    unsafe {
                        sys::close(open_fd);
                    }
                }
                return;
            }
            paths.push(p);
            fds.push(fd);
        }

        let _ = binder_service::invoke_dumpstate_board_hal(&fds, self.options.bugreport_mode, 45);

        for fd in fds {
            unsafe {
                sys::close(fd);
            }
        }

        if mount_debugfs {
            let keep = sys::get_property("persist.dbg.keep_debugfs_mounted", "");
            if keep.is_empty() {
                run_command_to_fd(
                    out_fd,
                    "unmount debugfs",
                    &["umount", "/sys/kernel/debug"],
                    &CommandOptions::with_timeout(20).as_root(),
                );
            }
        }

        for (i, name) in DUMPSTATE_BOARD_FILES.iter().enumerate() {
            if let Ok(meta) = fs::metadata(&paths[i]) {
                if meta.len() > 0 {
                    if let Some(ref mut zw) = self.zip_writer {
                        let _ = zw.add_file_entry(name, &paths[i]);
                    }
                    sys::write_str_fd(out_fd, &format!("*** See {} entry ***\n", name));
                }
            }
            let _ = fs::remove_file(&paths[i]);
        }
    }

    fn dump_iptables_as_root(&self, out_fd: RawFd) {
        let opts = CommandOptions::default_cmd();
        run_command_to_fd(out_fd, "IPTABLES", &["iptables", "-L", "-nvx"], &opts);
        run_command_to_fd(out_fd, "IP6TABLES", &["ip6tables", "-L", "-nvx"], &opts);
        run_command_to_fd(
            out_fd,
            "IPTABLES NAT",
            &["iptables", "-t", "nat", "-L", "-nvx"],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "IPTABLES MANGLE",
            &["iptables", "-t", "mangle", "-L", "-nvx"],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "IP6TABLES MANGLE",
            &["ip6tables", "-t", "mangle", "-L", "-nvx"],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "IPTABLES RAW",
            &["iptables", "-t", "raw", "-L", "-nvx"],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "IP6TABLES RAW",
            &["ip6tables", "-t", "raw", "-L", "-nvx"],
            &opts,
        );
    }

    fn dump_route_tables(&self, out_fd: RawFd) {
        let opts = CommandOptions::default_cmd();
        run_command_to_fd(
            out_fd,
            "IPv4 ROUTE TABLES",
            &["ip", "-4", "route", "show", "table", "all"],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "IPv6 ROUTE TABLES",
            &["ip", "-6", "route", "show", "table", "all"],
            &opts,
        );
    }

    fn dump_ip_addr_and_rules(&self, out_fd: RawFd) {
        let opts = CommandOptions::default_cmd();
        run_command_to_fd(out_fd, "IPv4 ADDRESSES", &["ip", "-4", "addr", "show"], &opts);
        run_command_to_fd(out_fd, "IPv6 ADDRESSES", &["ip", "-6", "addr", "show"], &opts);
        run_command_to_fd(out_fd, "IP RULES", &["ip", "-4", "rule", "show"], &opts);
        run_command_to_fd(out_fd, "IP RULES v6", &["ip", "-6", "rule", "show"], &opts);
    }

    fn do_logcat(&self, out_fd: RawFd) {
        let opts = CommandOptions::with_timeout(20);
        run_command_to_fd(
            out_fd,
            "SYSTEM LOG",
            &[
                "logcat",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "EVENT LOG",
            &[
                "logcat",
                "-b",
                "events",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "STATS LOG",
            &[
                "logcat",
                "-b",
                "stats",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "RADIO LOG",
            &[
                "logcat",
                "-b",
                "radio",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &opts,
        );
        run_command_to_fd(
            out_fd,
            "LAST LOGCAT",
            &[
                "logcat",
                "-L",
                "-b",
                "all",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &opts,
        );
    }

    fn do_dmesg(&self, out_fd: RawFd) {
        if sys::get_bool_property("ro.logd.kernel", false) {
            run_command_to_fd(
                out_fd,
                "KERNEL LOG",
                &[
                    "logcat",
                    "-b",
                    "kernel",
                    "-v",
                    "threadtime",
                    "-v",
                    "printable",
                    "-v",
                    "uid",
                    "-d",
                    "*:v",
                ],
                &CommandOptions::with_timeout(20),
            );
        } else {
            run_command_to_fd(out_fd, "KERNEL LOG", &["dmesg"], &CommandOptions::default_cmd());
        }
    }

    fn dump_blocked_wchans(&self, out_fd: RawFd) {
        sys::write_str_fd(out_fd, "------ BLOCKED PROCESS WAIT-CHANNELS ------\n");
        if PropertiesHelper::is_dry_run() {
            sys::write_str_fd(out_fd, "\t(skipped on dry run)\n\n");
            return;
        }
        if let Ok(entries) = fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let pid_str = name.to_string_lossy();
                if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let task_dir = format!("/proc/{}/task", pid_str);
                if let Ok(tasks) = fs::read_dir(&task_dir) {
                    for t in tasks.flatten() {
                        let tid_str = t.file_name().to_string_lossy().into_owned();
                        let wchan_path = format!("{}/{}/wchan", task_dir, tid_str);
                        if let Ok(wchan) = fs::read_to_string(&wchan_path) {
                            let w = wchan.trim();
                            if !w.is_empty() && w != "0" {
                                let comm_path = format!("{}/{}/comm", task_dir, tid_str);
                                let comm = fs::read_to_string(&comm_path)
                                    .unwrap_or_default()
                                    .trim()
                                    .to_string();
                                sys::write_str_fd(
                                    out_fd,
                                    &format!("{} ({}) tid={} wchan={}\n", pid_str, comm, tid_str, w),
                                );
                            }
                        }
                    }
                }
            }
        }
        sys::write_str_fd(out_fd, "\n");
    }

    fn dump_critical_sections(&mut self, out_fd: RawFd) {
        let _dur = DurationReporter::new("DUMPSYS CRITICAL", false, out_fd);
        if self.options.do_screenshot && self.do_early_screenshot {
            self.take_screenshot();
        }
        run_dumpsys_to_fd(
            out_fd,
            "DUMPSYS CRITICAL",
            &["--priority", "CRITICAL"],
            &CommandOptions::with_timeout(90),
            5_000,
        );
        self.dump_proto_service("cpuinfo", &[], "proto/cpuinfo_CRITICAL.proto");
        self.update_progress(250);
    }

    fn dump_root_sections(&mut self, out_fd: RawFd) -> RunStatus {
        self.do_logcat(out_fd);
        self.update_progress(400);

        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/tombstones", false);
            zw.add_dir("/data/anr", false);
            zw.add_dir("/data/system/shutdown-checkpoints", false);
            zw.add_dir("/cache/recovery", true);
            zw.add_dir("/data/misc/recovery", true);
            zw.add_dir("/data/misc/update_engine_log", true);
            zw.add_dir("/data/misc/logd", false);
            zw.add_dir("/data/ota_package/metadata", true);
            for p in ["/proc/cpuinfo", "/proc/meminfo", "/proc/self/mountinfo", "/proc/config.gz"] {
                if Path::new(p).exists() {
                    let entry = format!("FS/{}", p.trim_start_matches('/'));
                    let _ = zw.add_file_entry(&entry, p);
                }
            }
        }
        self.update_progress(350);

        self.dump_iptables_as_root(out_fd);
        run_command_to_fd(
            out_fd,
            "DYNAMIC PARTITIONS",
            &["lpdump", "--all"],
            &CommandOptions::default_cmd(),
        );
        run_command_to_fd(
            out_fd,
            "IP XFRM POLICY",
            &["ip", "xfrm", "policy"],
            &CommandOptions::default_cmd(),
        );
        dump_file_to_fd(out_fd, "XFRM STATS", "/proc/net/xfrm_stat");
        run_command_to_fd(
            out_fd,
            "DETAILED SOCKET STATE",
            &["ss", "-eionptu"],
            &CommandOptions::default_cmd(),
        );
        run_command_to_fd(
            out_fd,
            "IOTOP",
            &["iotop", "-n", "1", "-m", "100"],
            &CommandOptions::default_cmd(),
        );
        run_command_to_fd(out_fd, "Dmabuf dump", &["dmabuf_dump"], &CommandOptions::default_cmd());
        run_command_to_fd(
            out_fd,
            "Dmabuf per-buffer/per-exporter/per-device stats",
            &["dmabuf_dump", "-b"],
            &CommandOptions::default_cmd(),
        );
        dump_file_to_fd(out_fd, "PSI cpu", "/proc/pressure/cpu");
        dump_file_to_fd(out_fd, "PSI memory", "/proc/pressure/memory");
        dump_file_to_fd(out_fd, "PSI io", "/proc/pressure/io");
        self.update_progress(400);

        // Drop root privileges before running unprivileged framework dumps.
        if let Err(e) = sys::drop_root_user() {
            mylogw!("drop_root_user failed (continuing if non-root): {}", e);
        }

        RunStatus::Ok
    }

    fn dump_main_sections(&mut self, out_fd: RawFd) -> RunStatus {
        let _dur = DurationReporter::new("DUMPSTATE", false, out_fd);
        let default_opts = CommandOptions::default_cmd();
        let as_root_opts = CommandOptions::as_root_cmd();

        run_command_to_fd(out_fd, "UPTIME", &["uptime"], &default_opts);
        dump_file_to_fd(out_fd, "MEMORY INFO", "/proc/meminfo");
        run_command_to_fd(out_fd, "FREE MEMORY", &["free", "-h"], &default_opts);
        run_command_to_fd(
            out_fd,
            "CPU INFO",
            &[
                "top",
                "-b",
                "-n",
                "1",
                "-H",
                "-s",
                "6",
                "-o",
                "pid,tid,user,pr,ni,%cpu,s,virt,res,pcy,cmd,name",
            ],
            &default_opts,
        );
        run_command_to_fd(
            out_fd,
            "BUGREPORT_PROCDUMP",
            &["bugreport_procdump"],
            &as_root_opts,
        );
        self.update_progress(350);

        dump_file_to_fd(out_fd, "VIRTUAL MEMORY STATS", "/proc/vmstat");
        dump_file_to_fd(out_fd, "VMALLOC INFO", "/proc/vmallocinfo");
        dump_file_to_fd(out_fd, "SLAB INFO", "/proc/slabinfo");
        dump_file_to_fd(out_fd, "ZONEINFO", "/proc/zoneinfo");
        dump_file_to_fd(out_fd, "PAGETYPEINFO", "/proc/pagetypeinfo");
        dump_file_to_fd(out_fd, "BUDDYINFO", "/proc/buddyinfo");
        dump_file_to_fd(out_fd, "MGLRU", "/sys/kernel/mm/lru_gen/enabled");
        dump_file_to_fd(
            out_fd,
            "KERNEL CPUFREQ",
            "/sys/devices/system/cpu/cpu0/cpufreq/stats/time_in_state",
        );

        run_command_to_fd(
            out_fd,
            "PROCESSES AND THREADS",
            &["ps", "-A", "-T", "-Z", "-O", "pri,nice,rtprio,sched,pcy,time"],
            &default_opts,
        );
        run_command_to_fd(
            out_fd,
            "HARDWARE HALS",
            &["lshal", "--all", "--types=all"],
            &CommandOptions::with_timeout(30),
        );
        self.update_progress(400);

        run_command_to_fd(out_fd, "PRINTENV", &["printenv"], &default_opts);
        run_command_to_fd(out_fd, "NETSTAT", &["netstat", "-nW"], &default_opts);
        if Path::new("/proc/modules").exists() {
            run_command_to_fd(out_fd, "LSMOD", &["lsmod"], &default_opts);
        }

        self.do_dmesg(out_fd);
        run_command_to_fd(out_fd, "LIST OF OPEN FILES", &["lsof"], &as_root_opts);
        self.dump_blocked_wchans(out_fd);
        self.update_progress(350);

        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/misc/nfc/logs", true);
        }

        if self.options.do_screenshot && !self.do_early_screenshot {
            self.take_screenshot();
        }
        if let Some(ref listener) = self.listener {
            listener.on_ui_intensive_bugreport_dumps_finished();
        }

        run_command_to_fd(
            out_fd,
            "BPF PROGRAMS",
            &["/system/bin/bpftool", "prog", "show"],
            &as_root_opts,
        );
        run_dumpsys_to_fd(
            out_fd,
            "EBPF MAP STATS",
            &["connectivity", "trafficcontroller"],
            &CommandOptions::default_dumpsys(),
            10_000,
        );

        self.dump_ip_addr_and_rules(out_fd);
        self.dump_route_tables(out_fd);
        run_command_to_fd(out_fd, "ARP CACHE", &["ip", "-4", "neigh", "show"], &default_opts);
        run_command_to_fd(
            out_fd,
            "IPv6 ND CACHE",
            &["ip", "-6", "neigh", "show"],
            &default_opts,
        );
        run_command_to_fd(out_fd, "MULTICAST ADDRESSES", &["ip", "maddr"], &default_opts);
        self.update_progress(350);

        // DUMPSYS HIGH + SurfaceFlinger
        run_dumpsys_to_fd(
            out_fd,
            "DUMPSYS HIGH",
            &["--priority", "HIGH"],
            &CommandOptions::with_timeout(90),
            10_000,
        );
        run_dumpsys_to_fd(
            out_fd,
            "SURFACEFLINGER",
            &["SurfaceFlinger"],
            &CommandOptions::with_timeout(30),
            10_000,
        );
        run_dumpsys_to_fd(
            out_fd,
            "SERVICE HIGH connectivity",
            &["connectivity", "--dump-priority", "HIGH"],
            &CommandOptions::with_timeout(10),
            10_000,
        );
        self.dump_proto_service("meminfo", &[], "proto/meminfo_HIGH.proto");
        self.update_progress(400);

        run_command_to_fd(out_fd, "SYSTEM PROPERTIES", &["getprop"], &default_opts);
        dump_file_to_fd(
            out_fd,
            "SYSTEM BUILD-TIME RELEASE FLAGS",
            "/system/etc/build_flags.json",
        );
        dump_file_to_fd(
            out_fd,
            "VENDOR BUILD-TIME RELEASE FLAGS",
            "/vendor/etc/build_flags.json",
        );
        run_command_to_fd(
            out_fd,
            "STORAGED IO INFO",
            &["storaged", "-u", "-p"],
            &default_opts,
        );
        run_command_to_fd(out_fd, "FILESYSTEMS & FREE SPACE", &["df"], &default_opts);
        run_command_to_fd(out_fd, "MOUNT TABLE", &["mount"], &default_opts);

        // Binder logs
        let binder_dir = if Path::new("/dev/binderfs/binder_logs").exists() {
            "/dev/binderfs/binder_logs"
        } else {
            "/sys/kernel/debug/binder"
        };
        let tx_path = if Path::new(&format!("{}/transactions", binder_dir)).exists() {
            format!("{}/transactions", binder_dir)
        } else {
            format!("{}/transactions_hashed", binder_dir)
        };
        let state_path = if Path::new(&format!("{}/state", binder_dir)).exists() {
            format!("{}/state", binder_dir)
        } else {
            format!("{}/state_hashed", binder_dir)
        };
        dump_file_to_fd(
            out_fd,
            "BINDER FAILED TRANSACTION LOG",
            &format!("{}/failed_transaction_log", binder_dir),
        );
        dump_file_to_fd(
            out_fd,
            "BINDER TRANSACTION LOG",
            &format!("{}/transaction_log", binder_dir),
        );
        dump_file_to_fd(out_fd, "BINDER TRANSACTIONS", &tx_path);
        dump_file_to_fd(out_fd, "BINDER STATS", &format!("{}/stats", binder_dir));
        dump_file_to_fd(out_fd, "BINDER STATE", &state_path);
        self.update_progress(400);

        // Vendor board dumpstate HAL
        self.dumpstate_board(out_fd);
        self.update_progress(400);

        // Android Framework Services (NORMAL priority)
        sys::write_str_fd(
            out_fd,
            "========================================================\n\
             == Android Framework Services\n\
             ========================================================\n",
        );
        run_dumpsys_to_fd(
            out_fd,
            "DUMPSYS",
            &["--priority", "NORMAL"],
            &CommandOptions::with_timeout(120),
            10_000,
        );
        self.dump_proto_service("activity", &[], "proto/activity.proto");
        self.dump_proto_service("window", &[], "proto/window.proto");
        self.dump_proto_service("package", &[], "proto/package.proto");
        self.update_progress(800);

        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/misc/bluetooth/logs", true);
            zw.add_dir("/linkerconfig", true);
        }

        // Dropbox crashes
        sys::write_str_fd(
            out_fd,
            "========================================================\n\
             == Dropbox crashes\n\
             ========================================================\n",
        );
        run_dumpsys_to_fd(
            out_fd,
            "DROPBOX SYSTEM SERVER CRASHES",
            &["dropbox", "-p", "system_server_crash"],
            &CommandOptions::default_dumpsys(),
            10_000,
        );
        run_dumpsys_to_fd(
            out_fd,
            "DROPBOX SYSTEM APP CRASHES",
            &["dropbox", "-p", "system_app_crash"],
            &CommandOptions::default_dumpsys(),
            10_000,
        );

        let (cur, max, init_max) = self
            .progress
            .as_ref()
            .map(|p| (p.get(), p.get_max(), p.get_initial_max()))
            .unwrap_or((0, 0, 0));

        sys::write_str_fd(
            out_fd,
            &format!(
                "========================================================\n\
                 == Final progress (pid {}): {}/{} (estimated {})\n\
                 ========================================================\n\
                 == dumpstate: done (id {})\n\
                 ========================================================\n\
                 == Obtaining statsd metadata\n\
                 ========================================================\n",
                self.pid, cur, max, init_max, self.id
            ),
        );
        run_dumpsys_to_fd(
            out_fd,
            "STATSDSTATS",
            &["stats", "--metadata"],
            &CommandOptions::default_dumpsys(),
            10_000,
        );
        dump_file_to_fd(out_fd, "Cgroups", "/proc/cgroups");
        self.update_progress(350);

        RunStatus::Ok
    }

    fn dump_telephony_only(&mut self, out_fd: RawFd) {
        let _dur = DurationReporter::new("DUMPSTATE", false, out_fd);
        self.dump_iptables_as_root(out_fd);
        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/misc/logd", false);
        }
        let _ = sys::drop_root_user();
        run_command_to_fd(
            out_fd,
            "RADIO LOG",
            &[
                "logcat",
                "-b",
                "radio",
                "-v",
                "threadtime",
                "-v",
                "printable",
                "-v",
                "uid",
                "-d",
                "*:v",
            ],
            &CommandOptions::with_timeout(20),
        );
        self.dump_ip_addr_and_rules(out_fd);
        self.dump_route_tables(out_fd);
        for svc in [
            "connectivity",
            "vcn_management",
            "carrier_config",
            "wifi",
            "netpolicy",
            "network_management",
            "telephony.registry",
            "isub",
            "telecom",
        ] {
            run_dumpsys_to_fd(
                out_fd,
                "DUMPSYS",
                &[svc],
                &CommandOptions::with_timeout(90),
                10_000,
            );
        }
        self.dumpstate_board(out_fd);
    }

    fn dump_wifi_only(&mut self, out_fd: RawFd) {
        let _dur = DurationReporter::new("DUMPSTATE", false, out_fd);
        self.dump_iptables_as_root(out_fd);
        let _ = sys::drop_root_user();
        self.do_dmesg(out_fd);
        self.do_logcat(out_fd);
        self.dump_ip_addr_and_rules(out_fd);
        self.dump_route_tables(out_fd);
        for svc in ["connectivity", "wifi"] {
            run_dumpsys_to_fd(
                out_fd,
                "DUMPSYS",
                &[svc],
                &CommandOptions::with_timeout(90),
                10_000,
            );
        }
    }

    fn dump_bluetooth_only(&mut self, out_fd: RawFd) {
        let _dur = DurationReporter::new("DUMPSTATE", false, out_fd);
        for svc in ["bluetooth_manager", "package"] {
            run_dumpsys_to_fd(
                out_fd,
                "DUMPSYS",
                &[svc],
                &CommandOptions::with_timeout(90),
                10_000,
            );
        }
        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/misc/bluetooth/logs", true);
        }
    }

    fn dump_onboarding_only(&mut self) {
        if let Some(ref mut zw) = self.zip_writer {
            zw.add_dir("/data/misc/logd", false);
        }
    }

    fn finish_zip_file(&mut self) -> bool {
        let entry_name = format!("{}-{}.txt", self.base_name, self.name);
        let now_end = sys::now_epoch_secs();
        let date_str = sys::format_slash_date(now_end);
        mylogd!(
            "dumpstate id {} finished around {} ({} s)",
            self.id,
            date_str,
            now_end - self.now
        );

        let Some(mut zw) = self.zip_writer.take() else {
            return false;
        };

        if let Err(e) = zw.add_file_entry(&entry_name, &self.tmp_path) {
            myloge!("Failed to add main entry {} to zip: {}", entry_name, e);
            return false;
        }
        if let Err(e) = zw.add_text_entry("main_entry.txt", &entry_name) {
            myloge!("Failed to add main_entry.txt to zip: {}", e);
            return false;
        }
        mylogi!("dumpstate_log.txt entry on zip file logged up to here");
        if Path::new(&self.log_path).exists() {
            let _ = zw.add_file_entry("dumpstate_log.txt", &self.log_path);
        }
        if let Err(e) = zw.finish() {
            myloge!("zip_writer.finish() failed: {}", e);
            return false;
        }

        if !self.options.keep_tmp_files {
            let _ = fs::remove_file(&self.tmp_path);
        }
        true
    }

    pub fn run(&mut self, calling_uid: i32, calling_package: &str) -> RunStatus {
        sys::set_oom_score_adj();
        sys::ignore_sigpipe();

        if self.version != VERSION_CURRENT {
            myloge!(
                "invalid version requested ('{}'); supported: '{}'",
                self.version,
                VERSION_CURRENT
            );
            return RunStatus::InvalidInput;
        }

        // Read /proc/cmdline while still root.
        self.cmdline_buf = fs::read_to_string("/proc/cmdline").unwrap_or_default();

        if self.options.show_header_only {
            self.print_header(STDOUT_FILENO);
            return RunStatus::Ok;
        }

        mylogd!(
            "dumpstate calling_uid = {} ; calling_package = {}",
            calling_uid,
            calling_package
        );

        let stats_path = format!("{}/dumpstate-stats.txt", self.bugreport_internal_dir);
        self.progress = Some(Progress::new(&stats_path));
        let _ = sys::acquire_wake_lock(WAKE_LOCK_NAME);
        self.do_early_screenshot = self.options.do_progress_updates;

        if self.options.stream_to_socket || self.options.progress_updates_to_socket {
            match ControlSocket::open("dumpstate") {
                Ok(sock) => {
                    self.control_socket = Some(sock);
                    if self.options.progress_updates_to_socket {
                        self.options.do_progress_updates = true;
                    }
                }
                Err(e) => {
                    myloge!("Failed to open control socket: {}", e);
                    return RunStatus::Error;
                }
            }
        }

        if let Err(e) = self.prepare_to_write_to_file() {
            myloge!("{}", e);
            if let Some(ref sock) = self.control_socket {
                sock.send_fail(&e);
            }
            if let Some(ref l) = self.listener {
                l.on_error(BUGREPORT_ERROR_RUNTIME_ERROR);
            }
            return RunStatus::Error;
        }

        if self.options.do_progress_updates {
            let user_id = (calling_uid / 100_000).max(0);
            self.send_broadcast(
                "com.android.internal.intent.action.BUGREPORT_STARTED",
                &["--receiver-permission", "android.permission.DUMP"],
                user_id,
            );
            if self.options.progress_updates_to_socket {
                if let Some(ref sock) = self.control_socket {
                    sock.send_begin(&self.path);
                }
            }
        }

        if self.options.do_vibrate {
            self.vibrate(150);
        }

        // Redirect stderr -> log_path and stdout -> tmp_path.
        if let Err(e) = sys::redirect_fd_to_file(sys::STDERR_FILENO, &self.log_path, false) {
            myloge!("Failed to redirect stderr: {}", e);
            return RunStatus::Error;
        }
        sys::chown_shell(&self.log_path);

        if let Err(e) = sys::redirect_fd_to_file(STDOUT_FILENO, &self.tmp_path, false) {
            myloge!("Failed to redirect stdout: {}", e);
            return RunStatus::Error;
        }
        sys::chown_shell(&self.tmp_path);

        self.print_header(STDOUT_FILENO);

        // Dispatch by mode
        if self.options.log_only {
            self.do_logcat(STDOUT_FILENO);
            self.do_dmesg(STDOUT_FILENO);
        } else if self.options.telephony_only {
            self.dump_telephony_only(STDOUT_FILENO);
        } else if self.options.wifi_only {
            self.dump_wifi_only(STDOUT_FILENO);
        } else if self.options.bluetooth_only {
            self.dump_bluetooth_only(STDOUT_FILENO);
        } else if self.options.onboarding_only {
            self.dump_onboarding_only();
        } else {
            self.dump_critical_sections(STDOUT_FILENO);
            let _ = self.dump_root_sections(STDOUT_FILENO);
            let _ = self.dump_main_sections(STDOUT_FILENO);
        }

        if let Some(ref mut prog) = self.progress {
            prog.save();
        }

        // Finalize ZIP and deliver output
        let zip_ok = self.finish_zip_file();
        let mut final_path = self.path.clone();
        if self.options.output_to_custom_file() {
            final_path = self.get_path_in(&self.options.out_dir, ".zip");
            let _ = fs::copy(&self.path, &final_path);
        }

        if self.options.called_by_api() && zip_ok {
            if let Err(e) = sys::copy_file_to_fd(&final_path, self.options.bugreport_fd) {
                myloge!("Failed to copy bugreport to caller fd: {}", e);
                if let Some(ref l) = self.listener {
                    l.on_error(BUGREPORT_ERROR_RUNTIME_ERROR);
                }
                return RunStatus::Error;
            }
            if self.options.do_screenshot
                && self.options.screenshot_fd >= 0
                && Path::new(&self.screenshot_path).exists()
            {
                let _ = sys::copy_file_to_fd(&self.screenshot_path, self.options.screenshot_fd);
            }
        }

        if self.options.stream_to_socket {
            if let Some(ref sock) = self.control_socket {
                let _ = sock.stream_file(&final_path);
            }
        } else if self.options.progress_updates_to_socket {
            if let Some(ref sock) = self.control_socket {
                if zip_ok {
                    sock.send_ok(&final_path);
                } else {
                    sock.send_fail(&format!(
                        "could not create zip file, check {} for more details",
                        self.log_path
                    ));
                }
            }
        }

        if self.options.do_broadcast {
            let user_id = (calling_uid / 100_000).max(0);
            self.send_broadcast(
                "com.android.internal.intent.action.BUGREPORT_FINISHED",
                &["--receiver-permission", "android.permission.DUMP"],
                user_id,
            );
        }

        if self.options.do_vibrate {
            self.vibrate(75);
        }

        if let Some(ref listener) = self.listener {
            if zip_ok {
                listener.on_progress(100);
                listener.on_finished(&final_path);
            } else {
                listener.on_error(BUGREPORT_ERROR_RUNTIME_ERROR);
            }
        }

        if zip_ok {
            RunStatus::Ok
        } else {
            RunStatus::Error
        }
    }

    pub fn retrieve(
        &mut self,
        _calling_uid: i32,
        _calling_package: &str,
        bugreport_file: &str,
        keep_bugreport_on_retrieval: bool,
        _skip_user_consent: bool,
    ) -> RunStatus {
        if !Path::new(bugreport_file).exists() {
            myloge!("No bugreport found at {}", bugreport_file);
            if let Some(ref l) = self.listener {
                l.on_error(BUGREPORT_ERROR_NO_BUGREPORT_TO_RETRIEVE);
            }
            return RunStatus::Error;
        }
        if let Err(e) = sys::copy_file_to_fd(bugreport_file, self.options.bugreport_fd) {
            myloge!("Failed to copy bugreport {} to fd: {}", bugreport_file, e);
            if let Some(ref l) = self.listener {
                l.on_error(BUGREPORT_ERROR_RUNTIME_ERROR);
            }
            return RunStatus::Error;
        }
        if !keep_bugreport_on_retrieval {
            let _ = fs::remove_file(bugreport_file);
        }
        if let Some(ref l) = self.listener {
            l.on_finished(bugreport_file);
        }
        RunStatus::Ok
    }
}
