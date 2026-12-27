// SPDX-License-Identifier: Apache-2.0
//! SELinux access control engine for Yasvara Rust `servicemanager`.
//!
//! Includes:
//! - Direct `libselinux` FFI on Android (`selinux_check_access`, `selabel_lookup`,
//!   policy-reload-aware `selabel` context caching).
//! - Quiet `can_find_quiet` (preserving Yasvara commit 17baeaad8d8) to filter
//!   restricted services from `listServices` without spamming SELinux audit logs.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CallingContext {
    pub debug_pid: i32,
    pub uid: u32,
    pub sid: String,
}

impl CallingContext {
    pub fn to_debug_string(&self) -> String {
        format!(
            "Caller(pid={},uid={},sid={})",
            self.debug_pid, self.uid, self.sid
        )
    }
}

impl fmt::Display for CallingContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Caller(pid={},uid={},sid={})",
            self.debug_pid, self.uid, self.sid
        )
    }
}

/// Abstract access-control interface (backed by `SelinuxAccess` on Android,
/// mockable on host unit tests).
pub trait AccessControl {
    fn get_calling_context(&self) -> CallingContext;
    fn can_find(&mut self, ctx: &CallingContext, name: &str) -> bool;
    fn can_find_quiet(&mut self, ctx: &CallingContext, name: &str) -> bool;
    fn can_add(&mut self, ctx: &CallingContext, name: &str) -> bool;
    fn can_list(&mut self, ctx: &CallingContext) -> bool;
}

#[cfg(target_os = "android")]
pub mod android_selinux {
    use super::{AccessControl, CallingContext};
    use crate::hash::{fast_map_with_capacity, FastMap};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::ptr;

    const SELINUX_CB_AUDIT: c_int = 1;
    const SELABEL_CTX_ANDROID_SERVICE: c_int = 2;

    const MAX_LABEL_CACHE_ENTRIES: usize = 2048;

    #[repr(C)]
    struct SelabelHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    union SelinuxCallback {
        func_audit: unsafe extern "C" fn(*mut c_void, u16, *mut c_char, usize) -> c_int,
    }

    #[repr(C)]
    struct AuditCallbackData<'a> {
        debug_pid: i32,
        uid: u32,
        tname: &'a CStr,
    }

    extern "C" {
        fn selinux_set_callback(cb_type: c_int, cb: SelinuxCallback);
        fn selinux_status_open(fallback: c_int) -> c_int;
        fn selinux_status_updated() -> c_int;
        fn selinux_android_service_context_handle() -> *mut SelabelHandle;
        fn selinux_android_vendor_service_context_handle() -> *mut SelabelHandle;
        fn selabel_lookup(
            handle: *mut SelabelHandle,
            con: *mut *mut c_char,
            key: *const c_char,
            typ: c_int,
        ) -> c_int;
        fn selabel_close(handle: *mut SelabelHandle);
        fn selinux_check_access(
            scon: *const c_char,
            tcon: *const c_char,
            tclass: *const c_char,
            perm: *const c_char,
            aux: *mut c_void,
        ) -> c_int;
        fn getcon(con: *mut *mut c_char) -> c_int;
        fn getpidcon(pid: i32, con: *mut *mut c_char) -> c_int;
        fn freecon(con: *mut c_char);
        fn sm_bridge_get_calling_context(
            out_pid: *mut i32,
            out_uid: *mut u32,
            out_sid: *mut *const c_char,
        );
    }

    unsafe extern "C" fn audit_callback(
        data: *mut c_void,
        _cls: u16,
        buf: *mut c_char,
        len: usize,
    ) -> c_int {
        use std::fmt::Write as _;
        if data.is_null() || buf.is_null() || len == 0 {
            return 0;
        }
        struct StackFmt<'a> {
            dst: &'a mut [u8],
            pos: usize,
        }
        impl std::fmt::Write for StackFmt<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let avail = self.dst.len().saturating_sub(self.pos);
                let n = s.len().min(avail);
                if n > 0 {
                    self.dst[self.pos..self.pos + n].copy_from_slice(&s.as_bytes()[..n]);
                    self.pos += n;
                }
                Ok(())
            }
        }
        let ad = &*(data as *const AuditCallbackData<'_>);
        let name_str = ad.tname.to_str().unwrap_or("<invalid>");
        let out = std::slice::from_raw_parts_mut(buf as *mut u8, len);
        let max_text = len.saturating_sub(1);
        let mut w = StackFmt {
            dst: &mut out[..max_text],
            pos: 0,
        };
        let _ = write!(w, "pid={} uid={} name={}", ad.debug_pid, ad.uid, name_str);
        out[w.pos] = 0;
        0
    }

    // Note: C variadic callback shim is installed via binder_vintf_bridge.cpp so
    // `vsnprintf` formatting of libselinux's varargs works safely on AArch64 ABI.
    extern "C" {
        fn sm_bridge_install_selinux_log_callback(is_vendor: bool);
        fn sm_bridge_set_quiet_selinux_log(quiet: bool) -> bool;
    }

    pub struct SelinuxAccess {
        this_process_context: CString,
        sehandle: *mut SelabelHandle,
        is_vendor: bool,
        /// Policy-reload-invalidated cache of `service_name -> tctx`.
        label_cache: FastMap<String, CString>,
    }

    impl SelinuxAccess {
        pub fn new(is_vendor: bool) -> Self {
            unsafe {
                let cb = SelinuxCallback {
                    func_audit: audit_callback,
                };
                selinux_set_callback(SELINUX_CB_AUDIT, cb);
                sm_bridge_install_selinux_log_callback(is_vendor);

                let st = selinux_status_open(1);
                assert!(st >= 0, "selinux_status_open failed: {st}");

                let mut raw_con: *mut c_char = ptr::null_mut();
                let rc = getcon(&mut raw_con);
                assert!(rc == 0 && !raw_con.is_null(), "getcon failed: {rc}");
                let this_process_context = CStr::from_ptr(raw_con).to_owned();
                freecon(raw_con);

                Self {
                    this_process_context,
                    sehandle: ptr::null_mut(),
                    is_vendor,
                    label_cache: fast_map_with_capacity(256),
                }
            }
        }

        fn ensure_sehandle(&mut self) -> *mut SelabelHandle {
            unsafe {
                if !self.sehandle.is_null() && selinux_status_updated() != 0 {
                    selabel_close(self.sehandle);
                    self.sehandle = ptr::null_mut();
                    self.label_cache.clear();
                }
                if self.sehandle.is_null() {
                    self.sehandle = if self.is_vendor {
                        selinux_android_vendor_service_context_handle()
                    } else {
                        selinux_android_service_context_handle()
                    };
                    assert!(
                        !self.sehandle.is_null(),
                        "Failed to open SELinux service context handle"
                    );
                }
                self.sehandle
            }
        }

        fn lookup_tctx(&mut self, name: &str) -> Option<CString> {
            // Check policy status first so stale cache entries are never served.
            let handle = self.ensure_sehandle();
            if let Some(cached) = self.label_cache.get(name) {
                return Some(cached.clone());
            }
            let c_name = CString::new(name).ok()?;
            let mut raw_tctx: *mut c_char = ptr::null_mut();
            let rc = unsafe {
                selabel_lookup(
                    handle,
                    &mut raw_tctx,
                    c_name.as_ptr(),
                    SELABEL_CTX_ANDROID_SERVICE,
                )
            };
            if rc != 0 || raw_tctx.is_null() {
                return None;
            }
            let tctx = unsafe {
                let owned = CStr::from_ptr(raw_tctx).to_owned();
                freecon(raw_tctx);
                owned
            };
            if self.label_cache.len() < MAX_LABEL_CACHE_ENTRIES {
                self.label_cache.insert(name.to_owned(), tctx.clone());
            }
            Some(tctx)
        }

        fn action_allowed(
            &self,
            sctx: &CallingContext,
            tctx: &CStr,
            perm: &CStr,
            tname: &str,
        ) -> bool {
            let Ok(c_scon) = CString::new(sctx.sid.as_str()) else {
                return false;
            };
            let Ok(c_tname) = CString::new(tname) else {
                return false;
            };
            let mut data = AuditCallbackData {
                debug_pid: sctx.debug_pid,
                uid: sctx.uid,
                tname: c_tname.as_c_str(),
            };
            unsafe {
                selinux_check_access(
                    c_scon.as_ptr(),
                    tctx.as_ptr(),
                    c"service_manager".as_ptr(),
                    perm.as_ptr(),
                    (&mut data as *mut AuditCallbackData<'_>).cast::<c_void>(),
                ) == 0
            }
        }

        fn action_allowed_from_lookup(
            &mut self,
            sctx: &CallingContext,
            name: &str,
            perm: &CStr,
            quiet: bool,
        ) -> bool {
            let Some(tctx) = self.lookup_tctx(name) else {
                return false;
            };
            if quiet {
                let prev = unsafe { sm_bridge_set_quiet_selinux_log(true) };
                let allowed = self.action_allowed(sctx, tctx.as_c_str(), perm, name);
                unsafe {
                    sm_bridge_set_quiet_selinux_log(prev);
                }
                allowed
            } else {
                self.action_allowed(sctx, tctx.as_c_str(), perm, name)
            }
        }
    }

    impl Drop for SelinuxAccess {
        fn drop(&mut self) {
            if !self.sehandle.is_null() {
                unsafe { selabel_close(self.sehandle) };
                self.sehandle = ptr::null_mut();
            }
        }
    }

    impl AccessControl for SelinuxAccess {
        fn get_calling_context(&self) -> CallingContext {
            let mut pid: i32 = 0;
            let mut uid: u32 = 0;
            let mut raw_sid: *const c_char = ptr::null();
            unsafe {
                sm_bridge_get_calling_context(&mut pid, &mut uid, &mut raw_sid);
            }
            let sid = if !raw_sid.is_null() {
                unsafe { CStr::from_ptr(raw_sid).to_string_lossy().into_owned() }
            } else {
                let mut lookup: *mut c_char = ptr::null_mut();
                let rc = unsafe { getpidcon(pid, &mut lookup) };
                if rc >= 0 && !lookup.is_null() {
                    let s = unsafe { CStr::from_ptr(lookup).to_string_lossy().into_owned() };
                    unsafe { freecon(lookup) };
                    s
                } else {
                    String::new()
                }
            };
            CallingContext {
                debug_pid: pid,
                uid,
                sid,
            }
        }

        fn can_find(&mut self, ctx: &CallingContext, name: &str) -> bool {
            self.action_allowed_from_lookup(ctx, name, c"find", false)
        }

        fn can_find_quiet(&mut self, ctx: &CallingContext, name: &str) -> bool {
            self.action_allowed_from_lookup(ctx, name, c"find", true)
        }

        fn can_add(&mut self, ctx: &CallingContext, name: &str) -> bool {
            self.action_allowed_from_lookup(ctx, name, c"add", false)
        }

        fn can_list(&mut self, ctx: &CallingContext) -> bool {
            let tctx = self.this_process_context.clone();
            self.action_allowed(ctx, tctx.as_c_str(), c"list", "service_manager")
        }
    }
}
