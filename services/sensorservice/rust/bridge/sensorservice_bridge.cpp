#define LOG_TAG "SensorServiceRustBridge"

#include "sensorservice_bridge.h"

#include <binder/IPCThreadState.h>
#include <binder/IServiceManager.h>
#include <binder/ProcessState.h>
#include <hardware/sensors.h>
#include <hardware_legacy/power.h>
#include <log/log.h>
#include <utils/Errors.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "AidlSensorHalWrapper.h"
#include "ISensorHalWrapper.h"
#include "SensorService.h"

namespace {

using android::AidlSensorHalWrapper;
using android::BAD_VALUE;
using android::ISensorHalWrapper;
using android::NO_INIT;
using android::OK;
using android::ProcessState;
using android::SensorService;
using android::sp;

constexpr const char* kWakeLockId = "SensorServiceRust";

class BridgeHalCallback final : public ISensorHalWrapper::SensorDeviceCallback {
public:
    void onDynamicSensorsConnected(const std::vector<sensor_t>& dynamicSensorsAdded) override {
        ALOGD("Dynamic sensors connected: %zu", dynamicSensorsAdded.size());
    }

    void onDynamicSensorsDisconnected(const std::vector<int32_t>& dynamicSensorHandlesRemoved) override {
        ALOGD("Dynamic sensors disconnected: %zu", dynamicSensorHandlesRemoved.size());
    }
};

std::mutex gHalMutex;
std::shared_ptr<ISensorHalWrapper> gHal;
BridgeHalCallback gHalCallback;

std::shared_ptr<ISensorHalWrapper> getHalSnapshot() {
    std::lock_guard<std::mutex> lock(gHalMutex);
    return gHal;
}

inline void sensorsEventToC(const sensors_event_t& src, SsEventC* dst) {
    dst->sensor = src.sensor;
    dst->sensor_type = src.type;
    dst->timestamp = src.timestamp;
    dst->status = src.acceleration.status;
    dst->flags = 0;
    std::memset(dst->_pad, 0, sizeof(dst->_pad));
    std::memcpy(dst->data, src.data, sizeof(dst->data));
    dst->u64_data[0] = src.u64.data[0];
    dst->u64_data[1] = src.u64.data[1];
}

inline void cToSensorsEvent(const SsEventC& src, sensors_event_t* dst) {
    std::memset(dst, 0, sizeof(*dst));
    dst->version = sizeof(sensors_event_t);
    dst->sensor = src.sensor;
    dst->type = src.sensor_type;
    dst->timestamp = src.timestamp;

    if (src.sensor_type == SENSOR_TYPE_STEP_COUNTER) {
        dst->u64.data[0] = src.u64_data[0];
        dst->u64.data[1] = src.u64_data[1];
    } else {
        std::memcpy(dst->data, src.data, sizeof(dst->data));
        dst->acceleration.status = src.status;
    }
}

}  // namespace

extern "C" {

int32_t ss_bridge_init_hal(void) {
    std::lock_guard<std::mutex> lock(gHalMutex);
    if (gHal != nullptr) {
        return OK;
    }

    auto hal = std::make_shared<AidlSensorHalWrapper>();
    if (!hal->connect(&gHalCallback)) {
        ALOGE("Failed to connect AidlSensorHalWrapper");
        return NO_INIT;
    }

    gHal = std::move(hal);
    ALOGI("AidlSensorHalWrapper initialized (FMQ=%d, poll=%d)",
          gHal->supportsMessageQueues() ? 1 : 0,
          gHal->supportsPolling() ? 1 : 0);
    return OK;
}

int32_t ss_bridge_poll_events(SsEventC* out, size_t max_count) {
    if (out == nullptr || max_count == 0) {
        return BAD_VALUE;
    }

    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }

    const size_t clamped = std::min<size_t>(
        max_count, static_cast<size_t>(std::numeric_limits<int32_t>::max()));
    constexpr size_t kStackPollCapacity = 64;
    sensors_event_t stack_raw[kStackPollCapacity];
    sensors_event_t* raw_ptr = stack_raw;
    if (clamped > kStackPollCapacity) {
        thread_local std::vector<sensors_event_t> tls_raw;
        if (tls_raw.size() < clamped) {
            tls_raw.resize(clamped);
        }
        raw_ptr = tls_raw.data();
    }

    ssize_t count = 0;
    if (hal->supportsMessageQueues()) {
        count = hal->pollFmq(raw_ptr, clamped);
    } else if (hal->supportsPolling()) {
        count = hal->poll(raw_ptr, clamped);
    } else {
        return android::INVALID_OPERATION;
    }

    if (count < 0) {
        return static_cast<int32_t>(count);
    }

    const size_t n = std::min<size_t>(static_cast<size_t>(count), clamped);
    for (size_t i = 0; i < n; ++i) {
        sensorsEventToC(raw_ptr[i], &out[i]);
    }
    return static_cast<int32_t>(n);
}

int32_t ss_bridge_activate(int32_t handle, bool enabled) {
    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }
    return static_cast<int32_t>(hal->activate(handle, enabled));
}

int32_t ss_bridge_batch(int32_t handle, int64_t period_ns, int64_t latency_ns) {
    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }
    return static_cast<int32_t>(hal->batch(handle, period_ns, latency_ns));
}

int32_t ss_bridge_flush(int32_t handle) {
    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }
    return static_cast<int32_t>(hal->flush(handle));
}

int32_t ss_bridge_set_operation_mode(uint32_t mode) {
    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }
    return static_cast<int32_t>(
        hal->setOperationMode(static_cast<SensorService::Mode>(mode)));
}

int32_t ss_bridge_inject_event(const SsEventC* event) {
    if (event == nullptr) {
        return BAD_VALUE;
    }
    auto hal = getHalSnapshot();
    if (hal == nullptr) {
        return NO_INIT;
    }

    sensors_event_t raw{};
    cToSensorsEvent(*event, &raw);
    return static_cast<int32_t>(hal->injectSensorData(&raw));
}

int32_t ss_bridge_start_binder_service(void) {
    sp<ProcessState> proc(ProcessState::self());
    if (proc == nullptr) {
        ALOGE("ProcessState::self() returned null");
        return NO_INIT;
    }

    SensorService::publishAndJoinThreadPool(/*allowIsolated=*/false);
    return OK;
}

int32_t ss_bridge_acquire_wakelock(void) {
    const int rc = acquire_wake_lock(PARTIAL_WAKE_LOCK, kWakeLockId);
    if (rc != 0) {
        return (errno != 0) ? -errno : android::UNKNOWN_ERROR;
    }
    return OK;
}

int32_t ss_bridge_release_wakelock(void) {
    const int rc = release_wake_lock(kWakeLockId);
    if (rc != 0) {
        return (errno != 0) ? -errno : android::UNKNOWN_ERROR;
    }
    return OK;
}

}  // extern "C"
