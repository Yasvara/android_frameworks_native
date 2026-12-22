//! Raw `libbinder_ndk.so` FFI for:
//! - `android.os.IDumpstate` service (`"dumpstate"`, started via `dumpstate -w` / `bugreportd`)
//! - `android.os.IDumpstateListener` oneway callback client proxy
//! - `android.hardware.dumpstate.IDumpstateDevice` AIDL HAL client proxy (`dumpstateBoard`)
//!
//! Zero external Rust crates: links directly against `libbinder_ndk`.

#![allow(dead_code)]

use std::ffi::{CString, c_char, c_int, c_void};
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::options::{BugreportMode, DumpOptions};
use crate::sections::{DumpstateRunner, InitStatus};
use crate::sys;
use crate::{mylogd, myloge, mylogi};

// IDumpstateListener error codes (IDumpstateListener.aidl)
pub const BUGREPORT_ERROR_INVALID_INPUT: i32 = 1;
pub const BUGREPORT_ERROR_RUNTIME_ERROR: i32 = 2;
pub const BUGREPORT_ERROR_USER_DENIED_CONSENT: i32 = 3;
pub const BUGREPORT_ERROR_USER_CONSENT_TIMED_OUT: i32 = 4;
pub const BUGREPORT_ERROR_ANOTHER_REPORT_IN_PROGRESS: i32 = 5;
pub const BUGREPORT_ERROR_NO_BUGREPORT_TO_RETRIEVE: i32 = 6;

// Binder constants
const FIRST_CALL_TRANSACTION: u32 = 1;
const FLAG_ONEWAY: u32 = 0x01;
const STATUS_OK: i32 = 0;
const STATUS_UNKNOWN_TRANSACTION: i32 = -2;
const EX_SECURITY: i32 = -1;
const EX_SERVICE_SPECIFIC: i32 = -8;

// android.os.IDumpstate transaction codes (declaration order in IDumpstate.aidl)
const TX_PRE_DUMP_UI_DATA: u32 = FIRST_CALL_TRANSACTION;
const TX_START_BUGREPORT: u32 = FIRST_CALL_TRANSACTION + 1;
const TX_CANCEL_BUGREPORT: u32 = FIRST_CALL_TRANSACTION + 2;
const TX_RETRIEVE_BUGREPORT: u32 = FIRST_CALL_TRANSACTION + 3;

// android.os.IDumpstateListener transaction codes (declaration order in IDumpstateListener.aidl)
const TX_LISTENER_ON_PROGRESS: u32 = FIRST_CALL_TRANSACTION;
const TX_LISTENER_ON_ERROR: u32 = FIRST_CALL_TRANSACTION + 1;
const TX_LISTENER_ON_FINISHED: u32 = FIRST_CALL_TRANSACTION + 2;
const TX_LISTENER_ON_SCREENSHOT_TAKEN: u32 = FIRST_CALL_TRANSACTION + 3;
const TX_LISTENER_ON_UI_INTENSIVE_FINISHED: u32 = FIRST_CALL_TRANSACTION + 4;

// android.hardware.dumpstate.IDumpstateDevice transaction code
const TX_HAL_DUMPSTATE_BOARD: u32 = FIRST_CALL_TRANSACTION;

const IDUMPSTATE_DESCRIPTOR: &str = "android.os.IDumpstate";
const IDUMPSTATE_SERVICE_NAME: &str = "dumpstate";
const IDUMPSTATE_DEVICE_DESCRIPTOR: &str = "android.hardware.dumpstate.IDumpstateDevice";
const IDUMPSTATE_DEVICE_INSTANCE: &str = "android.hardware.dumpstate.IDumpstateDevice/default";

#[repr(C)]
pub struct AIBinder {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AIBinder_Class {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AParcel {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AStatus {
    _private: [u8; 0],
}

type OnCreateFn = unsafe extern "C" fn(args: *mut c_void) -> *mut c_void;
type OnDestroyFn = unsafe extern "C" fn(user_data: *mut c_void);
type OnTransactFn = unsafe extern "C" fn(
    binder: *mut AIBinder,
    code: u32,
    in_parcel: *const AParcel,
    out_parcel: *mut AParcel,
) -> i32;
type OnDumpFn = unsafe extern "C" fn(
    binder: *mut AIBinder,
    fd: c_int,
    args: *mut *const c_char,
    num_args: u32,
) -> i32;
type StringAllocatorFn = unsafe extern "C" fn(
    string_data: *mut c_void,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool;

#[link(name = "binder_ndk")]
unsafe extern "C" {
    fn AIBinder_Class_define(
        interface_descriptor: *const c_char,
        on_create: OnCreateFn,
        on_destroy: OnDestroyFn,
        on_transact: OnTransactFn,
    ) -> *mut AIBinder_Class;
    fn AIBinder_Class_setOnDump(clazz: *mut AIBinder_Class, on_dump: OnDumpFn);
    fn AIBinder_new(clazz: *const AIBinder_Class, args: *mut c_void) -> *mut AIBinder;
    fn AIBinder_getUserData(binder: *mut AIBinder) -> *mut c_void;
    fn AIBinder_incStrong(binder: *mut AIBinder);
    fn AIBinder_decStrong(binder: *mut AIBinder);
    fn AIBinder_prepareTransaction(binder: *mut AIBinder, in_parcel: *mut *mut AParcel) -> i32;
    fn AIBinder_transact(
        binder: *mut AIBinder,
        code: u32,
        in_parcel: *mut *mut AParcel,
        out_parcel: *mut *mut AParcel,
        flags: u32,
    ) -> i32;

    fn AServiceManager_addService(binder: *mut AIBinder, instance: *const c_char) -> i32;
    fn AServiceManager_isDeclared(instance: *const c_char) -> bool;
    fn AServiceManager_waitForService(instance: *const c_char) -> *mut AIBinder;

    fn ABinderProcess_setThreadPoolMaxThreadCount(num_threads: u32) -> bool;
    fn ABinderProcess_startThreadPool();
    fn ABinderProcess_joinThreadPool();

    fn AParcel_delete(parcel: *mut AParcel);
    fn AParcel_readInt32(parcel: *const AParcel, value: *mut i32) -> i32;
    fn AParcel_writeInt32(parcel: *mut AParcel, value: i32) -> i32;
    fn AParcel_writeInt64(parcel: *mut AParcel, value: i64) -> i32;
    fn AParcel_readBool(parcel: *const AParcel, value: *mut bool) -> i32;
    fn AParcel_writeBool(parcel: *mut AParcel, value: bool) -> i32;
    fn AParcel_readString(
        parcel: *const AParcel,
        string_data: *mut c_void,
        allocator: StringAllocatorFn,
    ) -> i32;
    fn AParcel_writeString(parcel: *mut AParcel, string: *const c_char, length: i32) -> i32;
    fn AParcel_readParcelFileDescriptor(parcel: *const AParcel, fd: *mut c_int) -> i32;
    fn AParcel_writeParcelFileDescriptor(parcel: *mut AParcel, fd: c_int) -> i32;
    fn AParcel_readStrongBinder(parcel: *const AParcel, binder: *mut *mut AIBinder) -> i32;
    fn AParcel_writeStatusHeader(parcel: *mut AParcel, status: *const AStatus) -> i32;
    fn AParcel_readStatusHeader(parcel: *const AParcel, status: *mut *mut AStatus) -> i32;

    fn AStatus_newOk() -> *mut AStatus;
    fn AStatus_fromExceptionCodeWithMessage(
        exception: i32,
        message: *const c_char,
    ) -> *mut AStatus;
    fn AStatus_isOk(status: *const AStatus) -> bool;
    fn AStatus_delete(status: *mut AStatus);
}

unsafe extern "C" fn rust_string_allocator(
    string_data: *mut c_void,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool {
    if length < 0 {
        return true;
    }
    let out = unsafe { &mut *(string_data as *mut Vec<u8>) };
    out.resize(length as usize, 0);
    unsafe {
        *buffer = out.as_mut_ptr() as *mut c_char;
    }
    true
}

fn parcel_read_string(parcel: *const AParcel) -> Result<String, i32> {
    let mut buf: Vec<u8> = Vec::new();
    let status = unsafe {
        AParcel_readString(
            parcel,
            &mut buf as *mut Vec<u8> as *mut c_void,
            rust_string_allocator,
        )
    };
    if status != STATUS_OK {
        return Err(status);
    }
    if let Some(&0) = buf.last() {
        buf.pop();
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parcel_write_string(parcel: *mut AParcel, s: &str) -> i32 {
    let bytes = s.as_bytes();
    unsafe { AParcel_writeString(parcel, bytes.as_ptr() as *const c_char, bytes.len() as i32) }
}

fn parcel_write_ok(out_parcel: *mut AParcel) -> i32 {
    unsafe {
        let st = AStatus_newOk();
        let rc = AParcel_writeStatusHeader(out_parcel, st);
        AStatus_delete(st);
        rc
    }
}

fn parcel_write_exception(out_parcel: *mut AParcel, code: i32, msg: &str) -> i32 {
    let cmsg = CString::new(msg).unwrap_or_else(|_| CString::new("error").unwrap());
    unsafe {
        let st = AStatus_fromExceptionCodeWithMessage(code, cmsg.as_ptr());
        let rc = AParcel_writeStatusHeader(out_parcel, st);
        AStatus_delete(st);
        rc
    }
}

/// Client proxy for `android.os.IDumpstateListener`.
pub struct ListenerProxy {
    binder: *mut AIBinder,
}

unsafe impl Send for ListenerProxy {}
unsafe impl Sync for ListenerProxy {}

impl Clone for ListenerProxy {
    fn clone(&self) -> Self {
        if !self.binder.is_null() {
            unsafe {
                AIBinder_incStrong(self.binder);
            }
        }
        Self {
            binder: self.binder,
        }
    }
}

impl Drop for ListenerProxy {
    fn drop(&mut self) {
        if !self.binder.is_null() {
            unsafe {
                AIBinder_decStrong(self.binder);
            }
            self.binder = ptr::null_mut();
        }
    }
}

impl ListenerProxy {
    pub unsafe fn from_raw(binder: *mut AIBinder) -> Option<Self> {
        if binder.is_null() {
            None
        } else {
            Some(Self { binder })
        }
    }

    fn transact_oneway<F>(&self, code: u32, write_args: F)
    where
        F: FnOnce(*mut AParcel) -> i32,
    {
        if self.binder.is_null() {
            return;
        }
        unsafe {
            let mut in_parcel: *mut AParcel = ptr::null_mut();
            if AIBinder_prepareTransaction(self.binder, &mut in_parcel) != STATUS_OK {
                return;
            }
            if write_args(in_parcel) != STATUS_OK {
                AParcel_delete(in_parcel);
                return;
            }
            let mut out_parcel: *mut AParcel = ptr::null_mut();
            let _ = AIBinder_transact(
                self.binder,
                code,
                &mut in_parcel,
                &mut out_parcel,
                FLAG_ONEWAY,
            );
            if !out_parcel.is_null() {
                AParcel_delete(out_parcel);
            }
        }
    }

    pub fn on_progress(&self, progress: i32) {
        self.transact_oneway(TX_LISTENER_ON_PROGRESS, |p| unsafe {
            AParcel_writeInt32(p, progress)
        });
    }

    pub fn on_error(&self, error_code: i32) {
        self.transact_oneway(TX_LISTENER_ON_ERROR, |p| unsafe {
            AParcel_writeInt32(p, error_code)
        });
    }

    pub fn on_finished(&self, bugreport_file: &str) {
        self.transact_oneway(TX_LISTENER_ON_FINISHED, |p| {
            parcel_write_string(p, bugreport_file)
        });
    }

    pub fn on_screenshot_taken(&self, success: bool) {
        self.transact_oneway(TX_LISTENER_ON_SCREENSHOT_TAKEN, |p| unsafe {
            AParcel_writeBool(p, success)
        });
    }

    pub fn on_ui_intensive_bugreport_dumps_finished(&self) {
        self.transact_oneway(TX_LISTENER_ON_UI_INTENSIVE_FINISHED, |_| STATUS_OK);
    }
}

/// Maps `BugreportMode` to `android.hardware.dumpstate.IDumpstateDevice.DumpstateMode`.
fn map_hal_mode(mode: BugreportMode) -> i32 {
    match mode {
        BugreportMode::Full => 0,
        BugreportMode::Interactive => 1,
        BugreportMode::Remote => 2,
        BugreportMode::Wear => 3,
        BugreportMode::Telephony => 4, // CONNECTIVITY
        BugreportMode::Wifi => 5,
        BugreportMode::Default | BugreportMode::Onboarding | BugreportMode::Bluetooth => 6,
    }
}

/// Invokes `android.hardware.dumpstate.IDumpstateDevice/default::dumpstateBoard(fds, mode, timeout)`
/// with a watchdog thread that restarts the HAL via `ctl.interface_restart` on timeout.
pub fn invoke_dumpstate_board_hal(fds: &[RawFd], mode: BugreportMode, timeout_sec: u64) -> bool {
    let instance_c = CString::new(IDUMPSTATE_DEVICE_INSTANCE).unwrap();
    let declared = unsafe { AServiceManager_isDeclared(instance_c.as_ptr()) };
    if !declared {
        myloge!("IDumpstateDevice AIDL HAL is not declared");
        return false;
    }

    let binder = unsafe { AServiceManager_waitForService(instance_c.as_ptr()) };
    if binder.is_null() {
        myloge!("Could not find IDumpstateDevice implementation");
        return false;
    }

    mylogi!("Using IDumpstateDevice AIDL HAL");
    let hal_mode = map_hal_mode(mode);
    let fds_copy: Vec<RawFd> = fds.to_vec();
    let done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let done_bg = Arc::clone(&done);
    let binder_addr = binder as usize;

    thread::spawn(move || {
        let b = binder_addr as *mut AIBinder;
        let ok = unsafe {
            let mut in_parcel: *mut AParcel = ptr::null_mut();
            let mut success = false;
            if AIBinder_prepareTransaction(b, &mut in_parcel) == STATUS_OK {
                // ParcelFileDescriptor[] array: length followed by each fd
                let mut rc = AParcel_writeInt32(in_parcel, fds_copy.len() as i32);
                for &fd in &fds_copy {
                    if rc != STATUS_OK {
                        break;
                    }
                    rc = AParcel_writeParcelFileDescriptor(in_parcel, fd);
                }
                if rc == STATUS_OK {
                    rc = AParcel_writeInt32(in_parcel, hal_mode);
                }
                if rc == STATUS_OK {
                    rc = AParcel_writeInt64(in_parcel, (timeout_sec * 1000) as i64);
                }
                if rc == STATUS_OK {
                    let mut out_parcel: *mut AParcel = ptr::null_mut();
                    let trc = AIBinder_transact(
                        b,
                        TX_HAL_DUMPSTATE_BOARD,
                        &mut in_parcel,
                        &mut out_parcel,
                        0,
                    );
                    if trc == STATUS_OK && !out_parcel.is_null() {
                        let mut status: *mut AStatus = ptr::null_mut();
                        if AParcel_readStatusHeader(out_parcel, &mut status) == STATUS_OK
                            && !status.is_null()
                        {
                            success = AStatus_isOk(status);
                            AStatus_delete(status);
                        }
                        AParcel_delete(out_parcel);
                    }
                } else {
                    AParcel_delete(in_parcel);
                }
            }
            AIBinder_decStrong(b);
            success
        };

        if !ok {
            myloge!("dumpstateBoard HAL call failed");
        }
        let (lock, cv) = &*done_bg;
        if let Ok(mut guard) = lock.lock() {
            *guard = true;
            cv.notify_all();
        }
    });

    let (lock, cv) = &*done;
    let guard = lock.lock().unwrap();
    let (guard, timeout_res) = cv
        .wait_timeout_while(guard, Duration::from_secs(timeout_sec), |finished| !*finished)
        .unwrap();

    if timeout_res.timed_out() && !*guard {
        myloge!(
            "dumpstateBoard timed out after {}s, killing dumpstate HAL",
            timeout_sec
        );
        let restart_val = format!("{}/default", IDUMPSTATE_DEVICE_DESCRIPTOR);
        if !sys::set_property("ctl.interface_restart", &restart_val) {
            myloge!("Couldn't restart dumpstate HAL");
        }
        let _ = cv.wait_timeout_while(guard, Duration::from_secs(10), |finished| !*finished);
        return false;
    }

    true
}

/// Shared state for the oneshot `android.os.IDumpstate` Binder service (`bugreportd`).
struct ServiceState {
    in_use: bool,
    calling_uid: i32,
    calling_package: String,
    runner: Option<Arc<Mutex<DumpstateRunner>>>,
}

struct DumpstateServiceContext {
    state: Mutex<ServiceState>,
}

impl DumpstateServiceContext {
    fn new() -> Self {
        Self {
            state: Mutex::new(ServiceState {
                in_use: false,
                calling_uid: -1,
                calling_package: String::new(),
                runner: None,
            }),
        }
    }
}

unsafe extern "C" fn service_on_create(args: *mut c_void) -> *mut c_void {
    args
}

unsafe extern "C" fn service_on_destroy(user_data: *mut c_void) {
    if !user_data.is_null() {
        unsafe {
            let _ = Box::from_raw(user_data as *mut DumpstateServiceContext);
        }
    }
}

unsafe extern "C" fn service_on_dump(
    binder: *mut AIBinder,
    fd: c_int,
    _args: *mut *const c_char,
    _num_args: u32,
) -> i32 {
    let ctx = unsafe { &*(AIBinder_getUserData(binder) as *const DumpstateServiceContext) };
    if let Ok(state) = ctx.state.lock() {
        if let Some(ref runner_arc) = state.runner {
            if let Ok(runner) = runner_arc.lock() {
                runner.dump_state_summary(fd);
                return STATUS_OK;
            }
        }
    }
    sys::write_str_fd(fd, "Bugreport not in progress yet\n");
    STATUS_OK
}

unsafe extern "C" fn service_on_transact(
    binder: *mut AIBinder,
    code: u32,
    in_parcel: *const AParcel,
    out_parcel: *mut AParcel,
) -> i32 {
    let ctx = unsafe { &*(AIBinder_getUserData(binder) as *const DumpstateServiceContext) };

    match code {
        TX_PRE_DUMP_UI_DATA => {
            let calling_pkg = match parcel_read_string(in_parcel) {
                Ok(s) => s,
                Err(e) => return e,
            };
            mylogi!("preDumpUiData({})", calling_pkg);
            let mut state = ctx.state.lock().unwrap();
            if state.in_use {
                return parcel_write_exception(
                    out_parcel,
                    EX_SERVICE_SPECIFIC,
                    "DumpstateService is already being used",
                );
            }
            let runner = Arc::new(Mutex::new(DumpstateRunner::new(DumpOptions::default())));
            runner.lock().unwrap().pre_dump_ui_data();
            state.runner = Some(runner);
            parcel_write_ok(out_parcel)
        }

        TX_START_BUGREPORT => {
            let mut calling_uid: i32 = -1;
            let mut bugreport_fd: c_int = -1;
            let mut screenshot_fd: c_int = -1;
            let mut bugreport_mode: i32 = 0;
            let mut bugreport_flags: i32 = 0;
            let mut listener_raw: *mut AIBinder = ptr::null_mut();
            let mut is_screenshot_requested: bool = false;
            let mut skip_user_consent: bool = false;

            unsafe {
                if AParcel_readInt32(in_parcel, &mut calling_uid) != STATUS_OK {
                    return -1;
                }
            }
            let calling_package = match parcel_read_string(in_parcel) {
                Ok(s) => s,
                Err(e) => return e,
            };
            unsafe {
                let _ = AParcel_readParcelFileDescriptor(in_parcel, &mut bugreport_fd);
                let _ = AParcel_readParcelFileDescriptor(in_parcel, &mut screenshot_fd);
                if AParcel_readInt32(in_parcel, &mut bugreport_mode) != STATUS_OK
                    || AParcel_readInt32(in_parcel, &mut bugreport_flags) != STATUS_OK
                    || AParcel_readStrongBinder(in_parcel, &mut listener_raw) != STATUS_OK
                    || AParcel_readBool(in_parcel, &mut is_screenshot_requested) != STATUS_OK
                    || AParcel_readBool(in_parcel, &mut skip_user_consent) != STATUS_OK
                {
                    return -1;
                }
            }

            let listener = unsafe { ListenerProxy::from_raw(listener_raw) };
            mylogi!("startBugreport() with mode: {}", bugreport_mode);

            let mut state = ctx.state.lock().unwrap();
            if state.in_use {
                myloge!("DumpstateService is currently already being used.");
                if let Some(ref l) = listener {
                    l.on_error(BUGREPORT_ERROR_ANOTHER_REPORT_IN_PROGRESS);
                }
                return parcel_write_exception(
                    out_parcel,
                    EX_SERVICE_SPECIFIC,
                    "DumpstateService is already being used",
                );
            }

            let listener = match listener {
                Some(l) => l,
                None => {
                    myloge!("Invalid input: no listener");
                    std::process::exit(0);
                }
            };

            let mode = match BugreportMode::from_i32(bugreport_mode) {
                Some(m) => m,
                None => {
                    myloge!("Invalid input: bad bugreport mode: {}", bugreport_mode);
                    listener.on_error(BUGREPORT_ERROR_INVALID_INPUT);
                    std::process::exit(0);
                }
            };

            let mut opts = DumpOptions::default();
            opts.initialize_from_mode(
                mode,
                bugreport_flags,
                bugreport_fd,
                screenshot_fd,
                is_screenshot_requested,
                skip_user_consent,
            );
            // Close the parcel's original fds since initialize_from_mode duplicated them.
            if bugreport_fd >= 0 {
                unsafe {
                    sys::close(bugreport_fd);
                }
            }
            if screenshot_fd >= 0 {
                unsafe {
                    sys::close(screenshot_fd);
                }
            }

            if opts.bugreport_fd < 0 || (opts.do_screenshot && opts.screenshot_fd < 0) {
                myloge!("Invalid file descriptor");
                listener.on_error(BUGREPORT_ERROR_INVALID_INPUT);
                std::process::exit(0);
            }

            let mut runner = DumpstateRunner::new(opts);
            runner.set_listener(listener.clone());

            match runner.initialize() {
                InitStatus::Ok => {}
                InitStatus::LockOccupied => {
                    myloge!("Another bugreport is in progress on the system.");
                    listener.on_error(BUGREPORT_ERROR_ANOTHER_REPORT_IN_PROGRESS);
                    std::process::exit(0);
                }
                InitStatus::Error => {
                    myloge!("Unexpected error initializing bugreport session.");
                    listener.on_error(BUGREPORT_ERROR_RUNTIME_ERROR);
                    std::process::exit(0);
                }
            }

            let runner_arc = Arc::new(Mutex::new(runner));
            state.in_use = true;
            state.calling_uid = calling_uid;
            state.calling_package = calling_package.clone();
            state.runner = Some(Arc::clone(&runner_arc));
            drop(state);

            thread::spawn(move || {
                let mut r = runner_arc.lock().unwrap();
                let _ = r.run(calling_uid, &calling_package);
                mylogd!("Finished taking a bugreport. Exiting.");
                std::process::exit(0);
            });

            parcel_write_ok(out_parcel)
        }

        TX_CANCEL_BUGREPORT => {
            let mut calling_uid: i32 = -1;
            unsafe {
                if AParcel_readInt32(in_parcel, &mut calling_uid) != STATUS_OK {
                    return -1;
                }
            }
            let calling_package = match parcel_read_string(in_parcel) {
                Ok(s) => s,
                Err(e) => return e,
            };

            let state = ctx.state.lock().unwrap();
            if calling_uid != state.calling_uid || calling_package != state.calling_package {
                let msg = format!(
                    "Cancellation requested by {}/{} does not match report in progress",
                    calling_uid, calling_package
                );
                return parcel_write_exception(out_parcel, EX_SECURITY, &msg);
            }
            if let Some(ref runner_arc) = state.runner {
                if let Ok(mut runner) = runner_arc.lock() {
                    runner.cancel();
                }
            }
            parcel_write_ok(out_parcel)
        }

        TX_RETRIEVE_BUGREPORT => {
            let mut calling_uid: i32 = -1;
            let mut user_id: i32 = -1;
            let mut bugreport_fd: c_int = -1;
            let mut keep_on_retrieval: bool = false;
            let mut skip_user_consent: bool = false;
            let mut listener_raw: *mut AIBinder = ptr::null_mut();

            unsafe {
                if AParcel_readInt32(in_parcel, &mut calling_uid) != STATUS_OK {
                    return -1;
                }
            }
            let calling_package = match parcel_read_string(in_parcel) {
                Ok(s) => s,
                Err(e) => return e,
            };
            unsafe {
                if AParcel_readInt32(in_parcel, &mut user_id) != STATUS_OK {
                    return -1;
                }
                let _ = AParcel_readParcelFileDescriptor(in_parcel, &mut bugreport_fd);
            }
            let bugreport_file = match parcel_read_string(in_parcel) {
                Ok(s) => s,
                Err(e) => return e,
            };
            unsafe {
                if AParcel_readBool(in_parcel, &mut keep_on_retrieval) != STATUS_OK
                    || AParcel_readBool(in_parcel, &mut skip_user_consent) != STATUS_OK
                    || AParcel_readStrongBinder(in_parcel, &mut listener_raw) != STATUS_OK
                {
                    return -1;
                }
            }

            let listener = unsafe { ListenerProxy::from_raw(listener_raw) };
            let mut opts = DumpOptions::default();
            opts.initialize_from_mode(
                BugreportMode::Default,
                0,
                bugreport_fd,
                -1,
                false,
                skip_user_consent,
            );
            if bugreport_fd >= 0 {
                unsafe {
                    sys::close(bugreport_fd);
                }
            }
            if opts.bugreport_fd < 0 {
                if let Some(ref l) = listener {
                    l.on_error(BUGREPORT_ERROR_INVALID_INPUT);
                }
                std::process::exit(0);
            }

            let mut runner = DumpstateRunner::new(opts);
            if let Some(l) = listener {
                runner.set_listener(l);
            }
            let runner_arc = Arc::new(Mutex::new(runner));

            thread::spawn(move || {
                let mut r = runner_arc.lock().unwrap();
                let _ = r.retrieve(
                    calling_uid,
                    &calling_package,
                    &bugreport_file,
                    keep_on_retrieval,
                    skip_user_consent,
                );
                mylogd!("Finished retrieving a bugreport. Exiting.");
                std::process::exit(0);
            });

            parcel_write_ok(out_parcel)
        }

        _ => STATUS_UNKNOWN_TRANSACTION,
    }
}

/// Registers the `"dumpstate"` (`android.os.IDumpstate`) Binder service and joins the thread pool.
pub fn start_and_join() -> ! {
    let desc_c = CString::new(IDUMPSTATE_DESCRIPTOR).unwrap();
    let name_c = CString::new(IDUMPSTATE_SERVICE_NAME).unwrap();

    unsafe {
        ABinderProcess_setThreadPoolMaxThreadCount(4);

        let clazz = AIBinder_Class_define(
            desc_c.as_ptr(),
            service_on_create,
            service_on_destroy,
            service_on_transact,
        );
        if clazz.is_null() {
            myloge!("Failed to define AIBinder_Class for {}", IDUMPSTATE_DESCRIPTOR);
            std::process::exit(1);
        }
        AIBinder_Class_setOnDump(clazz, service_on_dump);

        let ctx = Box::into_raw(Box::new(DumpstateServiceContext::new())) as *mut c_void;
        let binder = AIBinder_new(clazz, ctx);
        if binder.is_null() {
            myloge!("Failed to instantiate AIBinder for dumpstate");
            std::process::exit(1);
        }

        let rc = AServiceManager_addService(binder, name_c.as_ptr());
        if rc != STATUS_OK {
            myloge!("Unable to start 'dumpstate' service: {}", rc);
            AIBinder_decStrong(binder);
            std::process::exit(1);
        }

        mylogi!("'dumpstate' service started and will wait for a call");
        ABinderProcess_startThreadPool();
        ABinderProcess_joinThreadPool();
    }

    std::process::exit(0);
}
