#ifndef SENSORSERVICE_RUST_BRIDGE_H_
#define SENSORSERVICE_RUST_BRIDGE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define SS_ALIGN16 alignas(16)
#define SS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define SS_ALIGN16 _Alignas(16)
#define SS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define SS_ALIGN16 __attribute__((aligned(16)))
#define SS_STATIC_ASSERT(cond, msg) typedef char ss_static_assert_##__LINE__[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SS_ALIGN16 SsEventC {
    int32_t sensor;
    int32_t sensor_type;
    int64_t timestamp;
    int8_t status;
    uint8_t flags;
    uint8_t _pad[6];
    float data[16];
    uint64_t u64_data[2];
} SsEventC;

SS_STATIC_ASSERT(sizeof(SsEventC) == 112, "SsEventC must be 112 bytes (104B fields + 8B align(16) tail pad)");
SS_STATIC_ASSERT(offsetof(SsEventC, sensor) == 0, "SsEventC.sensor offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, sensor_type) == 4, "SsEventC.sensor_type offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, timestamp) == 8, "SsEventC.timestamp offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, status) == 16, "SsEventC.status offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, flags) == 17, "SsEventC.flags offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, _pad) == 18, "SsEventC._pad offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, data) == 24, "SsEventC.data offset mismatch");
SS_STATIC_ASSERT(offsetof(SsEventC, u64_data) == 88, "SsEventC.u64_data offset mismatch");

#if defined(__cplusplus)
static_assert(alignof(SsEventC) == 16, "SsEventC must be 16-byte aligned");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(_Alignof(SsEventC) == 16, "SsEventC must be 16-byte aligned");
#endif

typedef struct SsSensorInfoC {
    int32_t handle;
    int32_t sensor_type;
    int32_t version;
    int32_t min_delay_us;
    int32_t max_delay_us;
    uint32_t fifo_reserved_event_count;
    uint32_t fifo_max_event_count;
    uint32_t flags;
    float max_range;
    float resolution;
    float power_ma;
    uint32_t _reserved;
    char name[64];
    char vendor[64];
    char string_type[64];
    char required_permission[64];
} SsSensorInfoC;

int32_t ss_bridge_init_hal(void);
int32_t ss_bridge_poll_events(SsEventC* out, size_t max_count);
int32_t ss_bridge_activate(int32_t handle, bool enabled);
int32_t ss_bridge_batch(int32_t handle, int64_t period_ns, int64_t latency_ns);
int32_t ss_bridge_flush(int32_t handle);
int32_t ss_bridge_set_operation_mode(uint32_t mode);
int32_t ss_bridge_inject_event(const SsEventC* event);
int32_t ss_bridge_start_binder_service(void);
int32_t ss_bridge_acquire_wakelock(void);
int32_t ss_bridge_release_wakelock(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SENSORSERVICE_RUST_BRIDGE_H_
