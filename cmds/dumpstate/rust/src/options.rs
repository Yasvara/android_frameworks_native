//! Command-line option parsing, BugreportMode/BugreportFlag definitions, and option validation.
//! Maintains full parity with Android 17 `dumpstate` CLI flags and `IDumpstate.aidl` modes.

#![allow(dead_code)]

use std::os::unix::io::RawFd;
use crate::sys::{self, F_DUPFD_CLOEXEC};

pub const VERSION_CURRENT: &str = "2.0";
pub const VERSION_DEFAULT: &str = "default";
pub const DUMPSTATE_DIRECTORY: &str = "/bugreports";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    Ok,
    Help,
    InvalidInput,
    Error,
    UserConsentDenied,
    UserConsentTimedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum BugreportMode {
    Full = 0,
    Interactive = 1,
    Remote = 2,
    Wear = 3,
    Telephony = 4,
    Wifi = 5,
    Default = 6,
    Onboarding = 7,
    Bluetooth = 8,
}

impl BugreportMode {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Full),
            1 => Some(Self::Interactive),
            2 => Some(Self::Remote),
            3 => Some(Self::Wear),
            4 => Some(Self::Telephony),
            5 => Some(Self::Wifi),
            6 => Some(Self::Default),
            7 => Some(Self::Onboarding),
            8 => Some(Self::Bluetooth),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Full => "BUGREPORT_FULL",
            Self::Interactive => "BUGREPORT_INTERACTIVE",
            Self::Remote => "BUGREPORT_REMOTE",
            Self::Wear => "BUGREPORT_WEAR",
            Self::Telephony => "BUGREPORT_TELEPHONY",
            Self::Wifi => "BUGREPORT_WIFI",
            Self::Default => "BUGREPORT_DEFAULT",
            Self::Onboarding => "BUGREPORT_ONBOARDING",
            Self::Bluetooth => "BUGREPORT_BLUETOOTH",
        }
    }
}

pub const BUGREPORT_FLAG_USE_PREDUMPED_UI_DATA: i32 = 0x1;
pub const BUGREPORT_FLAG_DEFER_CONSENT: i32 = 0x2;
pub const BUGREPORT_FLAG_KEEP_BUGREPORT_ON_RETRIEVAL: i32 = 0x4;
pub const BUGREPORT_FLAG_CAPTURE_MULTI_DISPLAY_SCREENSHOT: i32 = 0x8;

#[derive(Debug)]
pub struct DumpOptions {
    pub do_vibrate: bool,
    pub stream_to_socket: bool,
    pub progress_updates_to_socket: bool,
    pub do_screenshot: bool,
    pub multi_display_screenshot: bool,
    pub is_screenshot_copied: bool,
    pub is_consent_deferred: bool,
    pub skip_user_consent: bool,
    pub is_remote_mode: bool,
    pub show_header_only: bool,
    pub telephony_only: bool,
    pub wifi_only: bool,
    pub onboarding_only: bool,
    pub bluetooth_only: bool,
    pub limited_only: bool,
    pub do_progress_updates: bool,
    pub do_broadcast: bool,
    pub do_wait_service: bool,
    pub keep_tmp_files: bool,
    pub log_only: bool,
    pub use_predumped_ui_data: bool,
    pub bugreport_mode: BugreportMode,
    pub bugreport_fd: RawFd,
    pub screenshot_fd: RawFd,
    pub out_dir: String,
    pub version: String,
    pub args: String,
    pub notification_title: String,
    pub notification_description: String,
}

impl Default for DumpOptions {
    fn default() -> Self {
        Self {
            do_vibrate: true,
            stream_to_socket: false,
            progress_updates_to_socket: false,
            do_screenshot: false,
            multi_display_screenshot: false,
            is_screenshot_copied: false,
            is_consent_deferred: false,
            skip_user_consent: false,
            is_remote_mode: false,
            show_header_only: false,
            telephony_only: false,
            wifi_only: false,
            onboarding_only: false,
            bluetooth_only: false,
            limited_only: false,
            do_progress_updates: false,
            do_broadcast: false,
            do_wait_service: false,
            keep_tmp_files: false,
            log_only: false,
            use_predumped_ui_data: false,
            bugreport_mode: BugreportMode::Default,
            bugreport_fd: -1,
            screenshot_fd: -1,
            out_dir: String::new(),
            version: VERSION_CURRENT.to_string(),
            args: String::new(),
            notification_title: String::new(),
            notification_description: String::new(),
        }
    }
}

impl Drop for DumpOptions {
    fn drop(&mut self) {
        if self.bugreport_fd >= 0 {
            unsafe {
                sys::close(self.bugreport_fd);
            }
            self.bugreport_fd = -1;
        }
        if self.screenshot_fd >= 0 {
            unsafe {
                sys::close(self.screenshot_fd);
            }
            self.screenshot_fd = -1;
        }
    }
}

impl DumpOptions {
    pub fn called_by_api(&self) -> bool {
        self.bugreport_fd >= 0
    }

    pub fn output_to_custom_file(&self) -> bool {
        self.limited_only && !self.out_dir.is_empty() && self.bugreport_fd < 0
    }

    /// Initializes options from Binder `IDumpstate::startBugreport` arguments.
    pub fn initialize_from_mode(
        &mut self,
        mode: BugreportMode,
        flags: i32,
        bugreport_fd_in: RawFd,
        screenshot_fd_in: RawFd,
        is_screenshot_requested: bool,
        skip_user_consent: bool,
    ) {
        self.bugreport_mode = mode;
        self.use_predumped_ui_data = (flags & BUGREPORT_FLAG_USE_PREDUMPED_UI_DATA) != 0;
        self.is_consent_deferred = (flags & BUGREPORT_FLAG_DEFER_CONSENT) != 0;
        self.multi_display_screenshot =
            (flags & BUGREPORT_FLAG_CAPTURE_MULTI_DISPLAY_SCREENSHOT) != 0;
        self.skip_user_consent = skip_user_consent;

        if bugreport_fd_in >= 0 {
            self.bugreport_fd = unsafe { sys::fcntl(bugreport_fd_in, F_DUPFD_CLOEXEC, 0) };
        }
        if screenshot_fd_in >= 0 {
            self.screenshot_fd = unsafe { sys::fcntl(screenshot_fd_in, F_DUPFD_CLOEXEC, 0) };
        }

        match mode {
            BugreportMode::Full => {
                self.do_progress_updates = false;
                self.do_screenshot = true;
            }
            BugreportMode::Interactive => {
                self.do_progress_updates = true;
                self.do_screenshot = true;
            }
            BugreportMode::Remote => {
                self.is_remote_mode = true;
                self.do_vibrate = false;
                self.do_screenshot = false;
                self.do_progress_updates = false;
            }
            BugreportMode::Wear => {
                self.do_progress_updates = true;
                self.do_screenshot = true;
            }
            BugreportMode::Telephony => {
                self.telephony_only = true;
                self.do_progress_updates = true;
                self.do_screenshot = is_screenshot_requested;
            }
            BugreportMode::Wifi => {
                self.wifi_only = true;
                self.do_screenshot = false;
            }
            BugreportMode::Onboarding => {
                self.onboarding_only = true;
                self.do_screenshot = false;
            }
            BugreportMode::Bluetooth => {
                self.bluetooth_only = true;
                self.do_screenshot = false;
            }
            BugreportMode::Default => {
                self.do_screenshot = is_screenshot_requested;
            }
        }
    }

    /// Parses POSIX/getopt-compatible CLI arguments:
    /// `-d`, `-z`, `-o <dir>`, `-s`, `-S`, `-p`, `-v`, `-q`, `-B`, `-P`, `-R`, `-w`, `-m`,
    /// `-k`, `-l`, `-L`, `-V <version>`, `-h`.
    pub fn parse_args(&mut self, argv: &[String]) -> RunStatus {
        self.args = argv.join(" ");
        let mut status = RunStatus::Ok;
        let mut i = 1;

        while i < argv.len() {
            let arg = &argv[i];
            if arg == "--" {
                break;
            }
            if !arg.starts_with('-') || arg == "-" {
                i += 1;
                continue;
            }

            let chars: Vec<char> = arg[1..].chars().collect();
            let mut j = 0;
            while j < chars.len() {
                let c = chars[j];
                match c {
                    'o' => {
                        let val = if j + 1 < chars.len() {
                            chars[j + 1..].iter().collect::<String>()
                        } else if i + 1 < argv.len() {
                            i += 1;
                            argv[i].clone()
                        } else {
                            eprintln!("Option -o requires an argument");
                            return RunStatus::InvalidInput;
                        };
                        self.out_dir = val;
                        break;
                    }
                    'V' => {
                        let val = if j + 1 < chars.len() {
                            chars[j + 1..].iter().collect::<String>()
                        } else if i + 1 < argv.len() {
                            i += 1;
                            argv[i].clone()
                        } else {
                            eprintln!("Option -V requires an argument");
                            return RunStatus::InvalidInput;
                        };
                        self.version = val;
                        break;
                    }
                    's' => self.stream_to_socket = true,
                    'S' => self.progress_updates_to_socket = true,
                    'v' => self.show_header_only = true,
                    'q' => self.do_vibrate = false,
                    'p' => self.do_screenshot = true,
                    'm' => self.multi_display_screenshot = true,
                    'P' => self.do_progress_updates = true,
                    'B' => self.do_broadcast = true,
                    'R' => self.is_remote_mode = true,
                    'L' => self.limited_only = true,
                    'l' => self.log_only = true,
                    'k' => self.keep_tmp_files = true,
                    'w' => self.do_wait_service = true,
                    'd' | 'z' => {
                        // Compatibility no-ops (date suffix and zip are always enabled in v2.0)
                    }
                    'h' => status = RunStatus::Help,
                    _ => {
                        eprintln!("Invalid option: {}", c);
                        status = RunStatus::InvalidInput;
                    }
                }
                j += 1;
            }
            i += 1;
        }

        if self.version == VERSION_DEFAULT {
            self.version = VERSION_CURRENT.to_string();
        }
        status
    }

    /// Mirrors `Dumpstate::DumpOptions::ValidateOptions()`.
    pub fn validate(&self) -> bool {
        if self.bugreport_fd >= 0 && self.stream_to_socket {
            return false;
        }
        if (self.progress_updates_to_socket || self.do_progress_updates) && self.stream_to_socket {
            return false;
        }
        if self.is_remote_mode && (self.do_progress_updates || self.stream_to_socket) {
            return false;
        }
        true
    }
}

/// Fast pre-scan matching `ShouldStartServiceAndWait()` in `main.cpp`.
pub fn should_start_service_and_wait(argv: &[String]) -> bool {
    let mut i = 1;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "--" {
            break;
        }
        if arg.starts_with('-') && arg.len() > 1 {
            let chars: Vec<char> = arg[1..].chars().collect();
            for (idx, &c) in chars.iter().enumerate() {
                if c == 'o' || c == 'V' {
                    if idx + 1 == chars.len() {
                        i += 1;
                    }
                    break;
                }
                if c == 'w' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

pub fn show_usage() {
    eprintln!(
        "usage: dumpstate [-h] [-d] [-z] [-o directory] [-p] [-m] [-s] [-S] [-q] [-B] [-P] [-R] [-L] [-l] [-k] [-w] [-V version] [-v]\n\
         \x20 -h: display this help message\n\
         \x20 -d: append date to filename (compatibility no-op)\n\
         \x20 -z: generate zipped bugreport (compatibility no-op)\n\
         \x20 -o: write to custom directory (only in limited mode)\n\
         \x20 -p: capture screenshot to filename.png\n\
         \x20 -m: capture screenshots of all displays to filename.zip\n\
         \x20 -s: write zipped file to control socket (for init)\n\
         \x20 -S: write file location to control socket (for init)\n\
         \x20 -q: disable vibrate\n\
         \x20 -B: send broadcast when finished\n\
         \x20 -P: send broadcast when started and finished and do progress updates\n\
         \x20 -R: take bugreport in remote mode (shouldn't be used with -P)\n\
         \x20 -w: start binder service and make it wait for a call to startBugreport\n\
         \x20 -L: output limited information that is safe for submission in feedback reports\n\
         \x20 -l: dump logs only\n\
         \x20 -k: keep temporary files after zipping\n\
         \x20 -V: bugreport format version (default: 2.0)\n\
         \x20 -v: prints the dumpstate header and exit"
    );
}
