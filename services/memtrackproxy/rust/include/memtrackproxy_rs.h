#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    MEMTRACK_PROXY_RS_OK = 0,
    MEMTRACK_PROXY_RS_ILLEGAL_ARGUMENT = 1,
    MEMTRACK_PROXY_RS_SECURITY = 2,
};

typedef struct MemtrackRecordC {
    int32_t flags;
    int32_t _pad;
    int64_t size_in_bytes;
} MemtrackRecordC;

void memtrack_proxy_rs_reset_state(void);

int32_t memtrack_proxy_rs_validate_get_memory(
        int32_t calling_pid, uint32_t calling_uid, int32_t req_pid, int32_t mtype);

int32_t memtrack_proxy_rs_validate_gpu_info(uint32_t calling_uid);

bool memtrack_proxy_rs_is_get_memory_supported(void);

bool memtrack_proxy_rs_check_default_impl(
        int32_t exception_code, const uint8_t* msg_ptr, size_t msg_len);

bool memtrack_proxy_rs_cache_get(
        int32_t pid, int32_t mtype, MemtrackRecordC* out_ptr, size_t max_len, size_t* out_count);

void memtrack_proxy_rs_cache_put(
        int32_t pid, int32_t mtype, const MemtrackRecordC* in_ptr, size_t len);

void memtrack_proxy_rs_sum_records(
        const int32_t* flags_ptr, const int64_t* sizes_ptr, size_t len,
        int64_t* out_total, int64_t* out_private, int64_t* out_shared);

#ifdef __cplusplus
}
#endif
