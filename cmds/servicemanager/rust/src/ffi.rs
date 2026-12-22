// SPDX-License-Identifier: Apache-2.0
//! FFI bridge connecting `ServiceManagerCore` (Rust) with the thin C++
//! `libbinder` + `libvintf` wire layer (`binder_vintf_bridge.cpp`).

use crate::access::android_selinux::SelinuxAccess;
use crate::access::CallingContext;
use crate::registry::{
    BinderHandle, BinderOps, ConnectionInfo, ServiceManagerCore, ServiceResult, SmError, VintfOps,
};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;

#[repr(C)]
pub struct SmStatusOut {
    pub exception_code: i32,
    pub message: *mut c_char,
}

impl SmStatusOut {
    fn ok() -> Self {
        Self {
            exception_code: 0,
            message: ptr::null_mut(),
        }
    }

    fn from_err(err: SmError) -> Self {
        let msg = CString::new(err.message)
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut());
        Self {
            exception_code: err.code as i32,
            message: msg,
        }
    }
}

type StringPushCb = unsafe extern "C" fn(*mut c_void, *const c_char, usize);
type DebugInfoPushCb = unsafe extern "C" fn(*mut c_void, *const c_char, usize, i32);

extern "C" {
    fn sm_bridge_binder_retain(h: usize);
    fn sm_bridge_binder_release(h: usize);
    fn sm_bridge_binder_is_remote(h: usize) -> bool;
    fn sm_bridge_binder_link_to_death(h: usize) -> bool;
    fn sm_bridge_binder_strong_ref_count(h: usize) -> isize;
    fn sm_bridge_binder_requires_vintf(h: usize) -> bool;
    fn sm_bridge_notify_registration(cb: usize, name: *const c_char, service: usize);
    fn sm_bridge_notify_clients(cb: usize, service: usize, has_clients: bool);
    fn sm_bridge_try_start_lazy_service(
        pid: i32,
        uid: u32,
        sid: *const c_char,
        name: *const c_char,
    );

    fn sm_bridge_vintf_is_declared(
        pid: i32,
        uid: u32,
        sid: *const c_char,
        name: *const c_char,
    ) -> bool;
    fn sm_bridge_vintf_get_instances(
        interface: *const c_char,
        ctx: *mut c_void,
        push: StringPushCb,
    );
    fn sm_bridge_vintf_get_updatable_apex(
        name: *const c_char,
        ctx: *mut c_void,
        push: StringPushCb,
    ) -> bool;
    fn sm_bridge_vintf_get_updatable_names(
        apex_name: *const c_char,
        ctx: *mut c_void,
        push: StringPushCb,
    );
    fn sm_bridge_vintf_get_accessor_name(
        name: *const c_char,
        ctx: *mut c_void,
        push: StringPushCb,
    ) -> bool;
    fn sm_bridge_vintf_get_connection_info(
        name: *const c_char,
        out_port: *mut i32,
        ctx: *mut c_void,
        push_ip: StringPushCb,
    ) -> bool;
}

unsafe extern "C" fn push_vec_string(ctx: *mut c_void, ptr: *const c_char, len: usize) {
    if ctx.is_null() || ptr.is_null() {
        return;
    }
    let vec = &mut *(ctx as *mut Vec<String>);
    let slice = std::slice::from_raw_parts(ptr as *const u8, len);
    vec.push(String::from_utf8_lossy(slice).into_owned());
}

unsafe extern "C" fn push_opt_string(ctx: *mut c_void, ptr: *const c_char, len: usize) {
    if ctx.is_null() || ptr.is_null() {
        return;
    }
    let opt = &mut *(ctx as *mut Option<String>);
    let slice = std::slice::from_raw_parts(ptr as *const u8, len);
    *opt = Some(String::from_utf8_lossy(slice).into_owned());
}

pub struct BridgeBinderOps;

impl BinderOps for BridgeBinderOps {
    fn retain(&mut self, h: BinderHandle) {
        unsafe { sm_bridge_binder_retain(h.0) };
    }
    fn release(&mut self, h: BinderHandle) {
        unsafe { sm_bridge_binder_release(h.0) };
    }
    fn is_remote(&self, h: BinderHandle) -> bool {
        unsafe { sm_bridge_binder_is_remote(h.0) }
    }
    fn link_to_death(&mut self, h: BinderHandle) -> bool {
        unsafe { sm_bridge_binder_link_to_death(h.0) }
    }
    fn get_node_strong_ref_count(&self, h: BinderHandle) -> isize {
        unsafe { sm_bridge_binder_strong_ref_count(h.0) }
    }
    fn requires_vintf_declaration(&self, h: BinderHandle) -> bool {
        unsafe { sm_bridge_binder_requires_vintf(h.0) }
    }
    fn notify_registration(&mut self, cb: BinderHandle, name: &str, service: BinderHandle) {
        if let Ok(c_name) = CString::new(name) {
            unsafe { sm_bridge_notify_registration(cb.0, c_name.as_ptr(), service.0) };
        }
    }
    fn notify_clients(&mut self, cb: BinderHandle, service: BinderHandle, has_clients: bool) {
        unsafe { sm_bridge_notify_clients(cb.0, service.0, has_clients) };
    }
    fn try_start_lazy_service(&mut self, ctx: &CallingContext, name: &str) {
        if let (Ok(c_sid), Ok(c_name)) = (CString::new(ctx.sid.as_str()), CString::new(name)) {
            unsafe {
                sm_bridge_try_start_lazy_service(
                    ctx.debug_pid,
                    ctx.uid,
                    c_sid.as_ptr(),
                    c_name.as_ptr(),
                );
            }
        }
    }
}

pub struct BridgeVintfOps;

impl VintfOps for BridgeVintfOps {
    fn is_declared(&self, ctx: &CallingContext, name: &str) -> bool {
        let (Ok(c_sid), Ok(c_name)) = (CString::new(ctx.sid.as_str()), CString::new(name)) else {
            return false;
        };
        unsafe {
            sm_bridge_vintf_is_declared(ctx.debug_pid, ctx.uid, c_sid.as_ptr(), c_name.as_ptr())
        }
    }

    fn get_declared_instances(&self, interface: &str) -> Vec<String> {
        let Ok(c_iface) = CString::new(interface) else {
            return Vec::new();
        };
        let mut out: Vec<String> = Vec::new();
        unsafe {
            sm_bridge_vintf_get_instances(
                c_iface.as_ptr(),
                (&mut out as *mut Vec<String>).cast(),
                push_vec_string,
            );
        }
        out
    }

    fn get_updatable_apex(&self, name: &str) -> Option<String> {
        let Ok(c_name) = CString::new(name) else {
            return None;
        };
        let mut out: Option<String> = None;
        let found = unsafe {
            sm_bridge_vintf_get_updatable_apex(
                c_name.as_ptr(),
                (&mut out as *mut Option<String>).cast(),
                push_opt_string,
            )
        };
        if found { out } else { None }
    }

    fn get_updatable_names(&self, apex_name: &str) -> Vec<String> {
        let Ok(c_apex) = CString::new(apex_name) else {
            return Vec::new();
        };
        let mut out: Vec<String> = Vec::new();
        unsafe {
            sm_bridge_vintf_get_updatable_names(
                c_apex.as_ptr(),
                (&mut out as *mut Vec<String>).cast(),
                push_vec_string,
            );
        }
        out
    }

    fn get_accessor_name(&self, name: &str) -> Option<String> {
        let Ok(c_name) = CString::new(name) else {
            return None;
        };
        let mut out: Option<String> = None;
        let found = unsafe {
            sm_bridge_vintf_get_accessor_name(
                c_name.as_ptr(),
                (&mut out as *mut Option<String>).cast(),
                push_opt_string,
            )
        };
        if found { out } else { None }
    }

    fn get_connection_info(&self, name: &str) -> Option<ConnectionInfo> {
        let Ok(c_name) = CString::new(name) else {
            return None;
        };
        let mut port: i32 = 0;
        let mut ip: Option<String> = None;
        let found = unsafe {
            sm_bridge_vintf_get_connection_info(
                c_name.as_ptr(),
                &mut port,
                (&mut ip as *mut Option<String>).cast(),
                push_opt_string,
            )
        };
        if found {
            Some(ConnectionInfo {
                ip_address: ip.unwrap_or_default(),
                port,
            })
        } else {
            None
        }
    }
}

pub type SmHandle = ServiceManagerCore<SelinuxAccess, BridgeBinderOps, BridgeVintfOps>;

#[inline]
unsafe fn cstr_to_str<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        ""
    } else {
        CStr::from_ptr(p).to_str().unwrap_or("")
    }
}

#[no_mangle]
pub extern "C" fn sm_rs_free_string(p: *mut c_char) {
    if !p.is_null() {
        unsafe {
            let _ = CString::from_raw(p);
        }
    }
}

#[no_mangle]
pub extern "C" fn sm_rs_create(is_vendor: bool) -> *mut SmHandle {
    let access = SelinuxAccess::new(is_vendor);
    let sm = ServiceManagerCore::new(access, BridgeBinderOps, BridgeVintfOps, is_vendor);
    Box::into_raw(Box::new(sm))
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_destroy(handle: *mut SmHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_service(
    handle: *mut SmHandle,
    name: *const c_char,
    start_if_not_found: bool,
    out_binder: *mut usize,
) -> SmStatusOut {
    let sm = &mut *handle;
    let res = if start_if_not_found {
        sm.get_service(cstr_to_str(name))
    } else {
        sm.check_service(cstr_to_str(name))
    };
    match res {
        Ok(h) => {
            *out_binder = h.map(|b| b.0).unwrap_or(0);
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_service2(
    handle: *mut SmHandle,
    name: *const c_char,
    start_if_not_found: bool,
    out_is_accessor: *mut bool,
    out_binder: *mut usize,
    out_is_lazy: *mut bool,
) -> SmStatusOut {
    let sm = &mut *handle;
    let res = if start_if_not_found {
        sm.get_service2(cstr_to_str(name))
    } else {
        sm.check_service2(cstr_to_str(name))
    };
    match res {
        Ok(ServiceResult::Accessor(h)) => {
            *out_is_accessor = true;
            *out_binder = h.map(|b| b.0).unwrap_or(0);
            *out_is_lazy = false;
            SmStatusOut::ok()
        }
        Ok(ServiceResult::ServiceWithMetadata(meta)) => {
            *out_is_accessor = false;
            *out_binder = meta.service.map(|b| b.0).unwrap_or(0);
            *out_is_lazy = meta.is_lazy_service;
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_add_service(
    handle: *mut SmHandle,
    name: *const c_char,
    binder: usize,
    allow_isolated: bool,
    dump_priority: i32,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.add_service(
        cstr_to_str(name),
        BinderHandle(binder),
        allow_isolated,
        dump_priority,
    ) {
        Ok(()) => SmStatusOut::ok(),
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_list_services(
    handle: *mut SmHandle,
    dump_priority: i32,
    ctx: *mut c_void,
    push: StringPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.list_services(dump_priority) {
        Ok(list) => {
            for s in list {
                push(ctx, s.as_ptr() as *const c_char, s.len());
            }
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_register_for_notifications(
    handle: *mut SmHandle,
    name: *const c_char,
    callback: usize,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.register_for_notifications(cstr_to_str(name), BinderHandle(callback)) {
        Ok(()) => SmStatusOut::ok(),
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_unregister_for_notifications(
    handle: *mut SmHandle,
    name: *const c_char,
    callback: usize,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.unregister_for_notifications(cstr_to_str(name), BinderHandle(callback)) {
        Ok(()) => SmStatusOut::ok(),
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_is_declared(
    handle: *mut SmHandle,
    name: *const c_char,
    out_declared: *mut bool,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.is_declared(cstr_to_str(name)) {
        Ok(v) => {
            *out_declared = v;
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_declared_instances(
    handle: *mut SmHandle,
    interface: *const c_char,
    ctx: *mut c_void,
    push: StringPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.get_declared_instances(cstr_to_str(interface)) {
        Ok(list) => {
            for s in list {
                push(ctx, s.as_ptr() as *const c_char, s.len());
            }
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_updatable_via_apex(
    handle: *mut SmHandle,
    name: *const c_char,
    out_has_value: *mut bool,
    ctx: *mut c_void,
    push: StringPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.updatable_via_apex(cstr_to_str(name)) {
        Ok(Some(s)) => {
            *out_has_value = true;
            push(ctx, s.as_ptr() as *const c_char, s.len());
            SmStatusOut::ok()
        }
        Ok(None) => {
            *out_has_value = false;
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_updatable_names(
    handle: *mut SmHandle,
    apex_name: *const c_char,
    ctx: *mut c_void,
    push: StringPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.get_updatable_names(cstr_to_str(apex_name)) {
        Ok(list) => {
            for s in list {
                push(ctx, s.as_ptr() as *const c_char, s.len());
            }
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_connection_info(
    handle: *mut SmHandle,
    name: *const c_char,
    out_has_value: *mut bool,
    out_port: *mut i32,
    ctx: *mut c_void,
    push_ip: StringPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.get_connection_info(cstr_to_str(name)) {
        Ok(Some(info)) => {
            *out_has_value = true;
            *out_port = info.port;
            push_ip(ctx, info.ip_address.as_ptr() as *const c_char, info.ip_address.len());
            SmStatusOut::ok()
        }
        Ok(None) => {
            *out_has_value = false;
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_register_client_callback(
    handle: *mut SmHandle,
    name: *const c_char,
    service: usize,
    cb: usize,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.register_client_callback(cstr_to_str(name), BinderHandle(service), BinderHandle(cb)) {
        Ok(()) => SmStatusOut::ok(),
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_try_unregister_service(
    handle: *mut SmHandle,
    name: *const c_char,
    binder: usize,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.try_unregister_service(cstr_to_str(name), BinderHandle(binder)) {
        Ok(()) => SmStatusOut::ok(),
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_get_service_debug_info(
    handle: *mut SmHandle,
    ctx: *mut c_void,
    push: DebugInfoPushCb,
) -> SmStatusOut {
    let sm = &mut *handle;
    match sm.get_service_debug_info() {
        Ok(list) => {
            for info in list {
                push(ctx, info.name.as_ptr() as *const c_char, info.name.len(), info.debug_pid);
            }
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_check_service_access(
    handle: *mut SmHandle,
    caller_pid: i32,
    caller_uid: u32,
    caller_sid: *const c_char,
    name: *const c_char,
    permission: *const c_char,
    out_allowed: *mut bool,
) -> SmStatusOut {
    let sm = &mut *handle;
    let ctx = CallingContext {
        debug_pid: caller_pid,
        uid: caller_uid,
        sid: cstr_to_str(caller_sid).to_owned(),
    };
    match sm.check_service_access(&ctx, cstr_to_str(name), cstr_to_str(permission)) {
        Ok(v) => {
            *out_allowed = v;
            SmStatusOut::ok()
        }
        Err(e) => SmStatusOut::from_err(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_binder_died(handle: *mut SmHandle, who: usize) {
    let sm = &mut *handle;
    sm.binder_died(BinderHandle(who));
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_handle_client_callbacks(handle: *mut SmHandle) {
    let sm = &mut *handle;
    sm.handle_client_callbacks();
}

#[no_mangle]
pub unsafe extern "C" fn sm_rs_clear(handle: *mut SmHandle) {
    let sm = &mut *handle;
    sm.clear();
}

#[allow(dead_code)]
const _: c_int = 0;
