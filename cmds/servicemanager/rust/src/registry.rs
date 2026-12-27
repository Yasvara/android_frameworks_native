// SPDX-License-Identifier: Apache-2.0
//! Core Android `IServiceManager` state machine in pure Rust.
//!
//! Replaces AOSP `ServiceManager.cpp` with O(1) hardware-CRC32C `FastMap` lookups,
//! strict ownership of `BinderHandle` references, faithful lazy-HAL refcount
//! tracking (`guarantee_client` / `has_clients` / `tryUnregisterService`),
//! and Yasvara's quiet SELinux `listServices` filtering (commit 17baeaad8d8).

use crate::access::{AccessControl, CallingContext};
use crate::hash::{fast_map_with_capacity, FastMap};
use crate::name::{is_app_uid, is_multiuser_uid_isolated, is_valid_service_name};

pub const DUMP_FLAG_PRIORITY_CRITICAL: i32 = 1 << 0;
pub const DUMP_FLAG_PRIORITY_HIGH: i32 = 1 << 2;
pub const DUMP_FLAG_PRIORITY_NORMAL: i32 = 1 << 3;
pub const DUMP_FLAG_PRIORITY_DEFAULT: i32 = 1 << 4;
pub const DUMP_FLAG_PRIORITY_ALL: i32 = DUMP_FLAG_PRIORITY_CRITICAL
    | DUMP_FLAG_PRIORITY_HIGH
    | DUMP_FLAG_PRIORITY_NORMAL
    | DUMP_FLAG_PRIORITY_DEFAULT;
pub const FLAG_IS_LAZY_SERVICE: i32 = 1 << 30;

/// Mirror of `android::binder::Status::Exception`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ExceptionCode {
    None = 0,
    Security = -1,
    IllegalArgument = -3,
    NullPointer = -4,
    IllegalState = -5,
    UnsupportedOperation = -7,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmError {
    pub code: ExceptionCode,
    pub message: String,
}

impl SmError {
    pub fn new(code: ExceptionCode, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }
}

pub type SmResult<T> = Result<T, SmError>;

/// Opaque non-null Binder object handle (e.g. raw `IBinder*` in C++ bridge or
/// mock ID in host unit tests). Refcount is managed via [`BinderOps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BinderHandle(pub usize);

impl BinderHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceWithMetadata {
    pub service: Option<BinderHandle>,
    pub is_lazy_service: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceResult {
    ServiceWithMetadata(ServiceWithMetadata),
    Accessor(Option<BinderHandle>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionInfo {
    pub ip_address: String,
    pub port: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceDebugInfo {
    pub name: String,
    pub debug_pid: i32,
}

/// Low-level Binder operations supplied by the thin `libbinder` bridge on
/// Android, or mocked in host unit tests.
pub trait BinderOps {
    fn retain(&mut self, h: BinderHandle);
    fn release(&mut self, h: BinderHandle);
    fn is_remote(&self, h: BinderHandle) -> bool;
    fn link_to_death(&mut self, h: BinderHandle) -> bool;
    fn get_node_strong_ref_count(&self, h: BinderHandle) -> isize;
    fn requires_vintf_declaration(&self, h: BinderHandle) -> bool;
    fn notify_registration(&mut self, cb: BinderHandle, name: &str, service: BinderHandle);
    fn notify_clients(&mut self, cb: BinderHandle, service: BinderHandle, has_clients: bool);
    fn try_start_lazy_service(&mut self, ctx: &CallingContext, name: &str);
}

/// VINTF manifest query interface (no-op for `vndservicemanager`).
pub trait VintfOps {
    fn is_declared(&self, ctx: &CallingContext, name: &str) -> bool;
    fn get_declared_instances(&self, interface: &str) -> Vec<String>;
    fn get_updatable_apex(&self, name: &str) -> Option<String>;
    fn get_updatable_names(&self, apex_name: &str) -> Vec<String>;
    fn get_accessor_name(&self, name: &str) -> Option<String>;
    fn get_connection_info(&self, name: &str) -> Option<ConnectionInfo>;
}

/// No-op VINTF implementation used by `vndservicemanager`.
pub struct NoopVintf;

impl VintfOps for NoopVintf {
    fn is_declared(&self, _ctx: &CallingContext, _name: &str) -> bool {
        false
    }
    fn get_declared_instances(&self, _interface: &str) -> Vec<String> {
        Vec::new()
    }
    fn get_updatable_apex(&self, _name: &str) -> Option<String> {
        None
    }
    fn get_updatable_names(&self, _apex_name: &str) -> Vec<String> {
        Vec::new()
    }
    fn get_accessor_name(&self, _name: &str) -> Option<String> {
        None
    }
    fn get_connection_info(&self, _name: &str) -> Option<ConnectionInfo> {
        None
    }
}

struct ServiceEntry {
    binder: BinderHandle,
    allow_isolated: bool,
    dump_priority: i32,
    has_clients: bool,
    guarantee_client: bool,
    ctx: CallingContext,
}

#[derive(Clone)]
struct RegistrationCallback {
    callback: BinderHandle,
    ctx: CallingContext,
}

pub struct ServiceManagerCore<A: AccessControl, B: BinderOps, V: VintfOps> {
    services: FastMap<String, ServiceEntry>,
    reg_callbacks: FastMap<String, Vec<RegistrationCallback>>,
    client_callbacks: FastMap<String, Vec<BinderHandle>>,
    access: A,
    binder: B,
    vintf: V,
    is_vendor: bool,
}

impl<A: AccessControl, B: BinderOps, V: VintfOps> ServiceManagerCore<A, B, V> {
    pub fn new(access: A, binder: B, vintf: V, is_vendor: bool) -> Self {
        Self {
            services: fast_map_with_capacity(256),
            reg_callbacks: fast_map_with_capacity(64),
            client_callbacks: fast_map_with_capacity(64),
            access,
            binder,
            vintf,
            is_vendor,
        }
    }

    pub fn access_mut(&mut self) -> &mut A {
        &mut self.access
    }

    pub fn binder_mut(&mut self) -> &mut B {
        &mut self.binder
    }

    pub fn service_count(&self) -> usize {
        self.services.len()
    }

    pub fn get_service(&mut self, name: &str) -> SmResult<Option<BinderHandle>> {
        Ok(self.try_get_binder(name, true).service)
    }

    pub fn get_service2(&mut self, name: &str) -> SmResult<ServiceResult> {
        Ok(self.try_get_service(name, true))
    }

    pub fn check_service(&mut self, name: &str) -> SmResult<Option<BinderHandle>> {
        Ok(self.try_get_binder(name, false).service)
    }

    pub fn check_service2(&mut self, name: &str) -> SmResult<ServiceResult> {
        Ok(self.try_get_service(name, false))
    }

    fn try_get_service(&mut self, name: &str, start_if_not_found: bool) -> ServiceResult {
        let accessor_name = if self.is_vendor {
            None
        } else {
            self.vintf.get_accessor_name(name)
        };
        if let Some(acc) = accessor_name {
            let ctx = self.access.get_calling_context();
            if !self.access.can_find(&ctx, name) {
                return ServiceResult::Accessor(None);
            }
            let h = self.try_get_binder(&acc, start_if_not_found).service;
            ServiceResult::Accessor(h)
        } else {
            ServiceResult::ServiceWithMetadata(self.try_get_binder(name, start_if_not_found))
        }
    }

    fn try_get_binder(&mut self, name: &str, start_if_not_found: bool) -> ServiceWithMetadata {
        let ctx = self.access.get_calling_context();

        let (found_binder, is_lazy) = match self.services.get(name) {
            Some(entry) => {
                if !entry.allow_isolated && is_multiuser_uid_isolated(ctx.uid) {
                    return ServiceWithMetadata {
                        service: None,
                        is_lazy_service: false,
                    };
                }
                (
                    Some(entry.binder),
                    (entry.dump_priority & FLAG_IS_LAZY_SERVICE) != 0,
                )
            }
            None => (None, false),
        };

        if !self.access.can_find(&ctx, name) {
            return ServiceWithMetadata {
                service: None,
                is_lazy_service: false,
            };
        }

        if found_binder.is_none() && start_if_not_found {
            self.binder.try_start_lazy_service(&ctx, name);
        }

        if let Some(h) = found_binder {
            // Retain a reference for the caller returning across FFI.
            self.binder.retain(h);

            // Force onClients(true) and keep guarantee_client armed across the
            // next timerfd interval (matches AOSP ServiceManager::tryGetBinder).
            if let Some(entry) = self.services.get_mut(name) {
                entry.guarantee_client = true;
            }
            let _ = self.handle_service_client_callback(2, name, false);
            if let Some(entry) = self.services.get_mut(name) {
                entry.guarantee_client = true;
            }
        }

        ServiceWithMetadata {
            service: found_binder,
            is_lazy_service: is_lazy,
        }
    }

    pub fn add_service(
        &mut self,
        name: &str,
        binder: BinderHandle,
        allow_isolated: bool,
        dump_priority: i32,
    ) -> SmResult<()> {
        let ctx = self.access.get_calling_context();

        if is_app_uid(ctx.uid) {
            return Err(SmError::new(
                ExceptionCode::Security,
                "App UIDs cannot add services.",
            ));
        }

        self.can_add_service(&ctx, name)?;

        if binder.is_null() {
            return Err(SmError::new(
                ExceptionCode::IllegalArgument,
                "Null binder.",
            ));
        }

        if !is_valid_service_name(name) {
            return Err(SmError::new(
                ExceptionCode::IllegalArgument,
                "Invalid service name.",
            ));
        }

        if !self.is_vendor && self.binder.requires_vintf_declaration(binder) {
            if !self.vintf.is_declared(&ctx, name) {
                return Err(SmError::new(
                    ExceptionCode::IllegalArgument,
                    "VINTF declaration error.",
                ));
            }
        }

        if self.binder.is_remote(binder) && !self.binder.link_to_death(binder) {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Couldn't linkToDeath.",
            ));
        }

        // Retain the new binder before releasing any overwritten entry so
        // re-registering the same IBinder pointer stays safely alive.
        self.binder.retain(binder);

        let prev_clients = if let Some(old) = self.services.remove(name) {
            let had = old.has_clients;
            self.binder.release(old.binder);
            had
        } else {
            false
        };

        self.services.insert(
            name.to_owned(),
            ServiceEntry {
                binder,
                allow_isolated,
                dump_priority,
                has_clients: prev_clients,
                guarantee_client: false,
                ctx,
            },
        );

        if let Some(callbacks) = self.reg_callbacks.get(name).cloned() {
            if let Some(entry) = self.services.get_mut(name) {
                entry.guarantee_client = true;
            }
            let _ = self.handle_service_client_callback(2, name, false);
            if let Some(entry) = self.services.get_mut(name) {
                entry.guarantee_client = true;
            }
            self.dispatch_registration_callbacks(name, binder, allow_isolated, &callbacks);
        }

        Ok(())
    }

    pub fn list_services(&mut self, dump_priority: i32) -> SmResult<Vec<String>> {
        let ctx = self.access.get_calling_context();
        if !self.access.can_list(&ctx) {
            return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
        }

        let filter_by_find = is_app_uid(ctx.uid);

        let mut matching: Vec<String> = self
            .services
            .iter()
            .filter_map(|(name, svc)| {
                if (svc.dump_priority & dump_priority) != 0 {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect();

        if filter_by_find {
            matching.retain(|name| {
                !name.starts_with("yasvara_") && self.access.can_find_quiet(&ctx, name)
            });
        }

        // Keep deterministic sorted output (matching std::map order in AOSP).
        matching.sort_unstable();
        Ok(matching)
    }

    pub fn register_for_notifications(
        &mut self,
        name: &str,
        callback: BinderHandle,
    ) -> SmResult<()> {
        let ctx = self.access.get_calling_context();
        self.can_find_service(&ctx, name)?;

        if !is_valid_service_name(name) {
            return Err(SmError::new(
                ExceptionCode::IllegalArgument,
                "Invalid service name.",
            ));
        }

        if callback.is_null() {
            return Err(SmError::new(ExceptionCode::NullPointer, "Null callback."));
        }

        if !self.binder.link_to_death(callback) {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Couldn't link to death.",
            ));
        }

        self.binder.retain(callback);
        let reg = RegistrationCallback { callback, ctx };
        self.reg_callbacks
            .entry(name.to_owned())
            .or_default()
            .push(reg.clone());

        if let Some(entry) = self.services.get(name) {
            let binder = entry.binder;
            let allow_isolated = entry.allow_isolated;
            self.dispatch_registration_callbacks(name, binder, allow_isolated, &[reg]);
        }

        Ok(())
    }

    pub fn unregister_for_notifications(
        &mut self,
        name: &str,
        callback: BinderHandle,
    ) -> SmResult<()> {
        let ctx = self.access.get_calling_context();
        self.can_find_service(&ctx, name)?;

        let mut found = false;
        if let Some(list) = self.reg_callbacks.get_mut(name) {
            let mut i = 0;
            while i < list.len() {
                if list[i].callback == callback {
                    found = true;
                    let removed = list.swap_remove(i);
                    self.binder.release(removed.callback);
                } else {
                    i += 1;
                }
            }
            if list.is_empty() {
                self.reg_callbacks.remove(name);
            }
        }

        if !found {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Nothing to unregister.",
            ));
        }

        Ok(())
    }

    pub fn is_declared(&mut self, name: &str) -> SmResult<bool> {
        let ctx = self.access.get_calling_context();
        self.can_find_service(&ctx, name)?;
        if self.is_vendor {
            Ok(false)
        } else {
            Ok(self.vintf.is_declared(&ctx, name))
        }
    }

    pub fn get_declared_instances(&mut self, interface: &str) -> SmResult<Vec<String>> {
        let ctx = self.access.get_calling_context();
        let all_instances = if self.is_vendor {
            Vec::new()
        } else {
            self.vintf.get_declared_instances(interface)
        };

        let mut out = Vec::with_capacity(all_instances.len());
        let mut full = String::with_capacity(interface.len() + 1 + 32);
        full.push_str(interface);
        full.push('/');
        let prefix_len = full.len();
        for instance in &all_instances {
            full.truncate(prefix_len);
            full.push_str(instance);
            if self.can_find_service(&ctx, &full).is_ok() {
                out.push(instance.clone());
            }
        }

        if out.is_empty() && !all_instances.is_empty() {
            return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
        }
        Ok(out)
    }

    pub fn updatable_via_apex(&mut self, name: &str) -> SmResult<Option<String>> {
        let ctx = self.access.get_calling_context();
        self.can_find_service(&ctx, name)?;
        if self.is_vendor {
            Ok(None)
        } else {
            Ok(self.vintf.get_updatable_apex(name))
        }
    }

    pub fn get_updatable_names(&mut self, apex_name: &str) -> SmResult<Vec<String>> {
        let ctx = self.access.get_calling_context();
        let all_names = if self.is_vendor {
            Vec::new()
        } else {
            self.vintf.get_updatable_names(apex_name)
        };

        let mut out = Vec::with_capacity(all_names.len());
        for name in &all_names {
            if self.can_find_service(&ctx, name).is_ok() {
                out.push(name.clone());
            }
        }

        if out.is_empty() && !all_names.is_empty() {
            return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
        }
        Ok(out)
    }

    pub fn get_connection_info(&mut self, name: &str) -> SmResult<Option<ConnectionInfo>> {
        let ctx = self.access.get_calling_context();
        self.can_find_service(&ctx, name)?;
        if self.is_vendor {
            Ok(None)
        } else {
            Ok(self.vintf.get_connection_info(name))
        }
    }

    pub fn register_client_callback(
        &mut self,
        name: &str,
        service: BinderHandle,
        cb: BinderHandle,
    ) -> SmResult<()> {
        if cb.is_null() {
            return Err(SmError::new(ExceptionCode::NullPointer, "Callback null."));
        }

        let ctx = self.access.get_calling_context();
        self.can_add_service(&ctx, name)?;

        let (entry_pid, entry_binder, entry_has_clients) = match self.services.get(name) {
            Some(e) => (e.ctx.debug_pid, e.binder, e.has_clients),
            None => {
                return Err(SmError::new(
                    ExceptionCode::IllegalArgument,
                    "Service doesn't exist.",
                ));
            }
        };

        if entry_pid != ctx.debug_pid {
            return Err(SmError::new(
                ExceptionCode::UnsupportedOperation,
                "Only service can register client callback for itself.",
            ));
        }

        if entry_binder != service {
            return Err(SmError::new(
                ExceptionCode::IllegalArgument,
                "Service mismatch.",
            ));
        }

        if !self.binder.link_to_death(cb) {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Couldn't linkToDeath.",
            ));
        }

        // b/278038751: notify immediately if service already has clients
        if entry_has_clients {
            self.binder.notify_clients(cb, service, true);
        }

        self.binder.retain(cb);
        self.client_callbacks
            .entry(name.to_owned())
            .or_default()
            .push(cb);

        // b/285202885: flush updated info (especially if guarantee_client && !has_clients)
        let _ = self.handle_service_client_callback(2, name, false);
        Ok(())
    }

    pub fn try_unregister_service(&mut self, name: &str, binder: BinderHandle) -> SmResult<()> {
        if binder.is_null() {
            return Err(SmError::new(ExceptionCode::NullPointer, "Null service."));
        }

        let ctx = self.access.get_calling_context();
        self.can_add_service(&ctx, name)?;

        let (entry_pid, stored_binder, guarantee_client) = match self.services.get(name) {
            Some(e) => (e.ctx.debug_pid, e.binder, e.guarantee_client),
            None => {
                return Err(SmError::new(
                    ExceptionCode::IllegalState,
                    "Service not registered.",
                ));
            }
        };

        if entry_pid != ctx.debug_pid {
            return Err(SmError::new(
                ExceptionCode::UnsupportedOperation,
                "Service can only unregister itself.",
            ));
        }

        if binder != stored_binder {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Different service registered under this name.",
            ));
        }

        if guarantee_client {
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Can't unregister, pending client.",
            ));
        }

        // kKnownClients = 2 (kernel transaction + servicemanager)
        if self.handle_service_client_callback(2, name, false) {
            if let Some(e) = self.services.get_mut(name) {
                e.guarantee_client = true;
            }
            return Err(SmError::new(
                ExceptionCode::IllegalState,
                "Can't unregister, known client.",
            ));
        }

        if let Some(removed) = self.services.remove(name) {
            self.binder.release(removed.binder);
        }
        Ok(())
    }

    pub fn handle_client_callbacks(&mut self) {
        let names: Vec<String> = self.client_callbacks.keys().cloned().collect();
        for name in names {
            let _ = self.handle_service_client_callback(1, &name, true);
        }
    }

    fn handle_service_client_callback(
        &mut self,
        known_clients: usize,
        service_name: &str,
        is_called_on_interval: bool,
    ) -> bool {
        let Some(entry) = self.services.get(service_name) else {
            return true;
        };
        if !self.client_callbacks.contains_key(service_name) {
            return true;
        }

        let count = self.binder.get_node_strong_ref_count(entry.binder);
        if count == -1 {
            return true;
        }

        let has_kernel_clients = (count as usize) > known_clients;
        let guarantee = entry.guarantee_client;
        let mut has_clients = entry.has_clients;

        if guarantee {
            if !has_clients && !has_kernel_clients {
                self.send_client_callback_notifications(service_name, true);
                has_clients = true;
            }
            if let Some(e) = self.services.get_mut(service_name) {
                e.guarantee_client = false;
            }
        }

        if has_kernel_clients && !has_clients {
            self.send_client_callback_notifications(service_name, true);
            has_clients = true;
        }

        if is_called_on_interval && !has_kernel_clients && has_clients {
            self.send_client_callback_notifications(service_name, false);
            has_clients = false;
        }

        has_clients
    }

    fn send_client_callback_notifications(&mut self, service_name: &str, has_clients: bool) {
        let Some(entry) = self.services.get_mut(service_name) else {
            return;
        };
        let service_binder = entry.binder;
        entry.has_clients = has_clients;

        if let Some(cbs) = self.client_callbacks.get(service_name).cloned() {
            for cb in cbs {
                self.binder.notify_clients(cb, service_binder, has_clients);
            }
        }
    }

    fn dispatch_registration_callbacks(
        &mut self,
        service_name: &str,
        binder: BinderHandle,
        allow_isolated: bool,
        callbacks: &[RegistrationCallback],
    ) {
        for cb in callbacks {
            if is_multiuser_uid_isolated(cb.ctx.uid) && !allow_isolated {
                continue;
            }
            self.binder
                .notify_registration(cb.callback, service_name, binder);
        }
    }

    pub fn binder_died(&mut self, who: BinderHandle) {
        // 1. Remove dead services
        let dead_services: Vec<String> = self
            .services
            .iter()
            .filter_map(|(k, v)| if v.binder == who { Some(k.clone()) } else { None })
            .collect();
        for name in dead_services {
            if let Some(removed) = self.services.remove(&name) {
                self.binder.release(removed.binder);
            }
        }

        // 2. Remove dead registration callbacks
        let mut empty_reg = Vec::new();
        for (name, list) in &mut self.reg_callbacks {
            let mut i = 0;
            while i < list.len() {
                if list[i].callback == who {
                    let removed = list.swap_remove(i);
                    self.binder.release(removed.callback);
                } else {
                    i += 1;
                }
            }
            if list.is_empty() {
                empty_reg.push(name.clone());
            }
        }
        for name in empty_reg {
            self.reg_callbacks.remove(&name);
        }

        // 3. Remove dead client callbacks
        let mut empty_cli = Vec::new();
        for (name, list) in &mut self.client_callbacks {
            let mut i = 0;
            while i < list.len() {
                if list[i] == who {
                    let removed = list.swap_remove(i);
                    self.binder.release(removed);
                } else {
                    i += 1;
                }
            }
            if list.is_empty() {
                empty_cli.push(name.clone());
            }
        }
        for name in empty_cli {
            self.client_callbacks.remove(&name);
        }
    }

    pub fn get_service_debug_info(&mut self) -> SmResult<Vec<ServiceDebugInfo>> {
        let ctx = self.access.get_calling_context();
        if !self.access.can_list(&ctx) {
            return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
        }
        let mut out: Vec<ServiceDebugInfo> = self
            .services
            .iter()
            .map(|(name, svc)| ServiceDebugInfo {
                name: name.clone(),
                debug_pid: svc.ctx.debug_pid,
            })
            .collect();
        out.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    pub fn check_service_access(
        &mut self,
        caller_ctx: &CallingContext,
        name: &str,
        permission: &str,
    ) -> SmResult<bool> {
        if caller_ctx.sid.is_empty() || name.is_empty() || permission.is_empty() {
            return Err(SmError::new(
                ExceptionCode::Security,
                format!(
                    "Call to checkServiceAccess has incomplete arguments. the caller security context (sid): \"{}\", name: \"{}\", permission: \"{}\".",
                    caller_ctx.sid, name, permission
                ),
            ));
        }

        let direct_caller = self.access.get_calling_context();
        match self.check_service_access_impl(&direct_caller, name, permission) {
            Ok(true) => {}
            _ => {
                return Err(SmError::new(
                    ExceptionCode::Security,
                    "Caller is not allowed to delegate this check to servicemanager.",
                ));
            }
        }

        self.check_service_access_impl(caller_ctx, name, permission)
    }

    fn check_service_access_impl(
        &mut self,
        ctx: &CallingContext,
        name: &str,
        permission: &str,
    ) -> SmResult<bool> {
        match permission {
            "find" => {
                if self.can_find_service(ctx, name).is_err() {
                    return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
                }
            }
            "add" => {
                if self.can_add_service(ctx, name).is_err() {
                    return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
                }
            }
            "list" => {
                if !self.access.can_list(ctx) {
                    return Err(SmError::new(ExceptionCode::Security, "SELinux denied."));
                }
            }
            _ => {
                return Err(SmError::new(
                    ExceptionCode::IllegalArgument,
                    "Invalid permission",
                ));
            }
        }
        Ok(true)
    }

    fn can_add_service(&mut self, ctx: &CallingContext, name: &str) -> SmResult<()> {
        if !self.access.can_add(ctx, name) {
            return Err(SmError::new(
                ExceptionCode::Security,
                "SELinux denied for service.",
            ));
        }
        if !self.is_vendor {
            if let Some(accessor) = self.vintf.get_accessor_name(name) {
                if !self.access.can_add(ctx, &accessor) {
                    return Err(SmError::new(
                        ExceptionCode::Security,
                        "SELinux denied for the accessor of the service.",
                    ));
                }
            }
        }
        Ok(())
    }

    fn can_find_service(&mut self, ctx: &CallingContext, name: &str) -> SmResult<()> {
        if !self.access.can_find(ctx, name) {
            return Err(SmError::new(
                ExceptionCode::Security,
                "SELinux denied for service.",
            ));
        }
        if !self.is_vendor {
            if let Some(accessor) = self.vintf.get_accessor_name(name) {
                if !self.access.can_find(ctx, &accessor) {
                    return Err(SmError::new(
                        ExceptionCode::Security,
                        "SELinux denied for the accessor of the service.",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        let services: Vec<ServiceEntry> = self.services.drain().map(|(_, v)| v).collect();
        for s in services {
            self.binder.release(s.binder);
        }
        let regs: Vec<Vec<RegistrationCallback>> =
            self.reg_callbacks.drain().map(|(_, v)| v).collect();
        for list in regs {
            for r in list {
                self.binder.release(r.callback);
            }
        }
        let clis: Vec<Vec<BinderHandle>> = self.client_callbacks.drain().map(|(_, v)| v).collect();
        for list in clis {
            for c in list {
                self.binder.release(c);
            }
        }
    }
}

impl<A: AccessControl, B: BinderOps, V: VintfOps> Drop for ServiceManagerCore<A, B, V> {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    struct MockAccess {
        ctx: CallingContext,
        denied_find: HashSet<String>,
        denied_add: HashSet<String>,
        allow_list: bool,
        quiet_calls: usize,
    }

    impl MockAccess {
        fn new(pid: i32, uid: u32, sid: &str) -> Self {
            Self {
                ctx: CallingContext {
                    debug_pid: pid,
                    uid,
                    sid: sid.to_owned(),
                },
                denied_find: HashSet::new(),
                denied_add: HashSet::new(),
                allow_list: true,
                quiet_calls: 0,
            }
        }
    }

    impl AccessControl for MockAccess {
        fn get_calling_context(&self) -> CallingContext {
            self.ctx.clone()
        }
        fn can_find(&mut self, _ctx: &CallingContext, name: &str) -> bool {
            !self.denied_find.contains(name)
        }
        fn can_find_quiet(&mut self, _ctx: &CallingContext, name: &str) -> bool {
            self.quiet_calls += 1;
            !self.denied_find.contains(name)
        }
        fn can_add(&mut self, _ctx: &CallingContext, name: &str) -> bool {
            !self.denied_add.contains(name)
        }
        fn can_list(&mut self, _ctx: &CallingContext) -> bool {
            self.allow_list
        }
    }

    #[derive(Default)]
    struct MockBinder {
        refs: FastMap<BinderHandle, i32>,
        kernel_refcounts: FastMap<BinderHandle, isize>,
        vintf_required: HashSet<BinderHandle>,
        reg_events: Vec<(BinderHandle, String, BinderHandle)>,
        client_events: Vec<(BinderHandle, BinderHandle, bool)>,
        lazy_starts: Vec<String>,
    }

    impl BinderOps for MockBinder {
        fn retain(&mut self, h: BinderHandle) {
            *self.refs.entry(h).or_insert(0) += 1;
        }
        fn release(&mut self, h: BinderHandle) {
            let cnt = self.refs.entry(h).or_insert(0);
            *cnt -= 1;
        }
        fn is_remote(&self, _h: BinderHandle) -> bool {
            true
        }
        fn link_to_death(&mut self, _h: BinderHandle) -> bool {
            true
        }
        fn get_node_strong_ref_count(&self, h: BinderHandle) -> isize {
            *self.kernel_refcounts.get(&h).unwrap_or(&1)
        }
        fn requires_vintf_declaration(&self, h: BinderHandle) -> bool {
            self.vintf_required.contains(&h)
        }
        fn notify_registration(&mut self, cb: BinderHandle, name: &str, service: BinderHandle) {
            self.reg_events.push((cb, name.to_owned(), service));
        }
        fn notify_clients(&mut self, cb: BinderHandle, service: BinderHandle, has_clients: bool) {
            self.client_events.push((cb, service, has_clients));
        }
        fn try_start_lazy_service(&mut self, _ctx: &CallingContext, name: &str) {
            self.lazy_starts.push(name.to_owned());
        }
    }

    fn make_sm() -> ServiceManagerCore<MockAccess, MockBinder, NoopVintf> {
        ServiceManagerCore::new(
            MockAccess::new(100, 1000, "u:r:system_server:s0"),
            MockBinder::default(),
            NoopVintf,
            false,
        )
    }

    #[test]
    fn add_get_check_and_refcount_balance() {
        let mut sm = make_sm();
        let h = BinderHandle(1);
        sm.add_service("foo", h, false, DUMP_FLAG_PRIORITY_DEFAULT)
            .unwrap();
        assert_eq!(sm.get_service("foo").unwrap(), Some(h));
        assert_eq!(sm.check_service("foo").unwrap(), Some(h));
        // 1 retained in map + 2 returned to callers = 3
        assert_eq!(sm.binder_mut().refs.get(&h), Some(&3));

        // Caller releases its 2 handles, then clear releases the map handle.
        sm.binder_mut().release(h);
        sm.binder_mut().release(h);
        sm.clear();
        assert_eq!(sm.binder_mut().refs.get(&h), Some(&0));
    }

    #[test]
    fn app_uid_cannot_add_service() {
        let mut sm = make_sm();
        sm.access_mut().ctx.uid = 10_042;
        let err = sm
            .add_service("foo", BinderHandle(1), false, DUMP_FLAG_PRIORITY_DEFAULT)
            .unwrap_err();
        assert_eq!(err.code, ExceptionCode::Security);
    }

    #[test]
    fn isolated_uid_blocked_when_not_allow_isolated() {
        let mut sm = make_sm();
        sm.add_service("priv", BinderHandle(1), false, DUMP_FLAG_PRIORITY_DEFAULT)
            .unwrap();
        sm.add_service("pub", BinderHandle(2), true, DUMP_FLAG_PRIORITY_DEFAULT)
            .unwrap();

        sm.access_mut().ctx.uid = 99_001;
        assert_eq!(sm.get_service("priv").unwrap(), None);
        assert_eq!(sm.get_service("pub").unwrap(), Some(BinderHandle(2)));
    }

    #[test]
    fn list_services_yasvara_quiet_filter_for_apps() {
        let mut sm = make_sm();
        sm.add_service(
            "activity",
            BinderHandle(1),
            false,
            DUMP_FLAG_PRIORITY_DEFAULT,
        )
        .unwrap();
        sm.add_service(
            "yasvara_internal",
            BinderHandle(2),
            false,
            DUMP_FLAG_PRIORITY_DEFAULT,
        )
        .unwrap();
        sm.add_service(
            "secret_sys",
            BinderHandle(3),
            false,
            DUMP_FLAG_PRIORITY_DEFAULT,
        )
        .unwrap();

        // System UID sees all 3 without quiet filtering
        let sys_list = sm.list_services(DUMP_FLAG_PRIORITY_ALL).unwrap();
        assert_eq!(sys_list, vec!["activity", "secret_sys", "yasvara_internal"]);
        assert_eq!(sm.access_mut().quiet_calls, 0);

        // App UID filters out `yasvara_*` and denied services via can_find_quiet
        sm.access_mut().ctx.uid = 10_123;
        sm.access_mut().denied_find.insert("secret_sys".to_owned());
        let app_list = sm.list_services(DUMP_FLAG_PRIORITY_ALL).unwrap();
        assert_eq!(app_list, vec!["activity"]);
        assert!(sm.access_mut().quiet_calls >= 2);
    }

    #[test]
    fn lazy_hal_client_callback_and_try_unregister_lifecycle() {
        let mut sm = make_sm();
        let svc = BinderHandle(10);
        let cb = BinderHandle(20);
        sm.binder_mut().kernel_refcounts.insert(svc, 1);

        sm.add_service(
            "vendor.camera",
            svc,
            false,
            DUMP_FLAG_PRIORITY_DEFAULT | FLAG_IS_LAZY_SERVICE,
        )
        .unwrap();
        sm.register_client_callback("vendor.camera", svc, cb)
            .unwrap();
        assert!(sm.binder_mut().client_events.is_empty());

        // Client fetches service -> forces onClients(true) + sets guarantee_client
        assert_eq!(sm.get_service("vendor.camera").unwrap(), Some(svc));
        assert_eq!(sm.binder_mut().client_events, vec![(cb, svc, true)]);

        // Unregister must fail while guarantee_client is armed
        let err = sm.try_unregister_service("vendor.camera", svc).unwrap_err();
        assert_eq!(err.code, ExceptionCode::IllegalState);

        // First 5s timer tick clears guarantee_client and notifies onClients(false)
        // when kernel refcount is back to 1 (only servicemanager)
        sm.handle_client_callbacks();
        assert_eq!(
            sm.binder_mut().client_events,
            vec![(cb, svc, true), (cb, svc, false)]
        );

        // Now tryUnregisterService succeeds!
        sm.try_unregister_service("vendor.camera", svc).unwrap();
        assert_eq!(sm.service_count(), 0);
    }

    #[test]
    fn registration_notifications_and_binder_died_cleanup() {
        let mut sm = make_sm();
        let cb = BinderHandle(30);
        let svc = BinderHandle(40);

        sm.register_for_notifications("late.svc", cb).unwrap();
        assert!(sm.binder_mut().reg_events.is_empty());

        sm.add_service("late.svc", svc, false, DUMP_FLAG_PRIORITY_DEFAULT)
            .unwrap();
        assert_eq!(
            sm.binder_mut().reg_events,
            vec![(cb, "late.svc".to_owned(), svc)]
        );

        // Death of service removes it from registry
        sm.binder_died(svc);
        assert_eq!(sm.service_count(), 0);

        // Death of callback removes it cleanly
        sm.binder_died(cb);
        assert!(sm.reg_callbacks.is_empty());
    }

    #[test]
    fn get_service_triggers_lazy_start_check_service_does_not() {
        let mut sm = make_sm();
        assert_eq!(sm.check_service("missing.hal").unwrap(), None);
        assert!(sm.binder_mut().lazy_starts.is_empty());

        assert_eq!(sm.get_service("missing.hal").unwrap(), None);
        assert_eq!(sm.binder_mut().lazy_starts, vec!["missing.hal"]);
    }

    #[test]
    fn check_service_access_delegation() {
        let mut sm = make_sm();
        let target_caller = CallingContext {
            debug_pid: 500,
            uid: 10_001,
            sid: "u:r:untrusted_app:s0".to_owned(),
        };
        assert_eq!(
            sm.check_service_access(&target_caller, "activity", "find")
                .unwrap(),
            true
        );
        // Empty sid rejected
        let bad = CallingContext::default();
        assert_eq!(
            sm.check_service_access(&bad, "activity", "find")
                .unwrap_err()
                .code,
            ExceptionCode::Security
        );
    }
}
