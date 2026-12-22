// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SmHandle SmHandle;

typedef struct SmStatusOut {
    int32_t exception_code;
    char* message;
} SmStatusOut;

typedef void (*SmStringPushCb)(void* ctx, const char* ptr, size_t len);
typedef void (*SmDebugInfoPushCb)(void* ctx, const char* ptr, size_t len, int32_t pid);

// Implemented in Rust (`libservicemanager_rs`)
void sm_rs_free_string(char* p);
SmHandle* sm_rs_create(bool is_vendor);
void sm_rs_destroy(SmHandle* handle);
SmStatusOut sm_rs_get_service(SmHandle* handle, const char* name, bool start_if_not_found, uintptr_t* out_binder);
SmStatusOut sm_rs_get_service2(SmHandle* handle, const char* name, bool start_if_not_found, bool* out_is_accessor, uintptr_t* out_binder, bool* out_is_lazy);
SmStatusOut sm_rs_add_service(SmHandle* handle, const char* name, uintptr_t binder, bool allow_isolated, int32_t dump_priority);
SmStatusOut sm_rs_list_services(SmHandle* handle, int32_t dump_priority, void* ctx, SmStringPushCb push);
SmStatusOut sm_rs_register_for_notifications(SmHandle* handle, const char* name, uintptr_t callback);
SmStatusOut sm_rs_unregister_for_notifications(SmHandle* handle, const char* name, uintptr_t callback);
SmStatusOut sm_rs_is_declared(SmHandle* handle, const char* name, bool* out_declared);
SmStatusOut sm_rs_get_declared_instances(SmHandle* handle, const char* iface, void* ctx, SmStringPushCb push);
SmStatusOut sm_rs_updatable_via_apex(SmHandle* handle, const char* name, bool* out_has_value, void* ctx, SmStringPushCb push);
SmStatusOut sm_rs_get_updatable_names(SmHandle* handle, const char* apex_name, void* ctx, SmStringPushCb push);
SmStatusOut sm_rs_get_connection_info(SmHandle* handle, const char* name, bool* out_has_value, int32_t* out_port, void* ctx, SmStringPushCb push_ip);
SmStatusOut sm_rs_register_client_callback(SmHandle* handle, const char* name, uintptr_t service, uintptr_t cb);
SmStatusOut sm_rs_try_unregister_service(SmHandle* handle, const char* name, uintptr_t binder);
SmStatusOut sm_rs_get_service_debug_info(SmHandle* handle, void* ctx, SmDebugInfoPushCb push);
SmStatusOut sm_rs_check_service_access(SmHandle* handle, int32_t caller_pid, uint32_t caller_uid, const char* caller_sid, const char* name, const char* permission, bool* out_allowed);
void sm_rs_binder_died(SmHandle* handle, uintptr_t who);
void sm_rs_handle_client_callbacks(SmHandle* handle);
void sm_rs_clear(SmHandle* handle);

// Implemented in C++ (`binder_vintf_bridge.cpp`)
int sm_bridge_init_and_become_context_manager(const char* driver, bool is_vendor, int* out_binder_fd);
void sm_bridge_handle_polled_commands(void);
void sm_bridge_handle_client_callbacks(void);
void sm_bridge_set_ready_property(void);
void sm_bridge_get_calling_context(int32_t* out_pid, uint32_t* out_uid, const char** out_sid);
void sm_bridge_install_selinux_log_callback(bool is_vendor);
bool sm_bridge_set_quiet_selinux_log(bool quiet);

#ifdef __cplusplus
}
#endif
