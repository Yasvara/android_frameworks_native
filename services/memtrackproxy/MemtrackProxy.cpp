/*
 * Copyright (C) 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "MemtrackProxy.h"
#include "memtrackproxy_rs.h"

#include <mutex>
#include <string.h>

#include <android-base/logging.h>
#include <android/binder_manager.h>
#include <private/android_filesystem_config.h>

namespace aidl {
namespace android {
namespace hardware {
namespace memtrack {

namespace {
// Kept out of MemtrackProxy class layout to preserve exact C++ ABI compatibility
// with prebuilt libandroid_servers.so (SharedRefBase::make<MemtrackProxy>()).
std::mutex sHalMutex;
} // namespace

std::shared_ptr<V1_aidl::IMemtrack> MemtrackProxy::MemtrackAidlInstance() {
    const auto instance = std::string() + V1_aidl::IMemtrack::descriptor + "/default";
    bool declared = AServiceManager_isDeclared(instance.c_str());
    if (!declared) {
        return nullptr;
    }
    ndk::SpAIBinder memtrack_binder =
            ndk::SpAIBinder(AServiceManager_waitForService(instance.c_str()));
    return V1_aidl::IMemtrack::fromBinder(memtrack_binder);
}

bool MemtrackProxy::CheckUid(uid_t calling_uid) {
    return memtrack_proxy_rs_validate_gpu_info(static_cast<uint32_t>(calling_uid)) ==
           MEMTRACK_PROXY_RS_OK;
}

bool MemtrackProxy::CheckPid(pid_t calling_pid, pid_t request_pid) {
    return calling_pid == request_pid;
}

MemtrackProxy::MemtrackProxy() : is_get_memory_supported_(true) {
    memtrack_proxy_rs_reset_state();
    std::lock_guard<std::mutex> lock(sHalMutex);
    memtrack_aidl_instance_ = MemtrackProxy::MemtrackAidlInstance();
}

ndk::ScopedAStatus MemtrackProxy::getMemory(int pid, MemtrackType type,
                                            std::vector<MemtrackRecord>* _aidl_return) {
    const int32_t rc = memtrack_proxy_rs_validate_get_memory(
            static_cast<int32_t>(AIBinder_getCallingPid()),
            static_cast<uint32_t>(AIBinder_getCallingUid()),
            static_cast<int32_t>(pid),
            static_cast<int32_t>(type));
    if (rc == MEMTRACK_PROXY_RS_ILLEGAL_ARGUMENT) {
        return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_ARGUMENT);
    }
    if (rc == MEMTRACK_PROXY_RS_SECURITY) {
        return ndk::ScopedAStatus::fromExceptionCodeWithMessage(
                EX_SECURITY,
                "Only AID_ROOT, AID_SYSTEM and AID_SHELL can request getMemory() for PIDs other "
                "than the calling PID");
    }

    _aidl_return->clear();

    std::shared_ptr<V1_aidl::IMemtrack> hal;
    {
        std::lock_guard<std::mutex> lock(sHalMutex);
        hal = memtrack_aidl_instance_;
    }

    if (!hal) {
        return ndk::ScopedAStatus::fromExceptionCodeWithMessage(
                EX_NULL_POINTER, "Memtrack HAL service not available");
    }

    if (!memtrack_proxy_rs_is_get_memory_supported()) {
        return ndk::ScopedAStatus::ok();
    }

    // Fast path: 5ms direct-mapped Rust CRC32C cache for bursty polling.
    MemtrackRecordC cached[16];
    size_t cached_count = 0;
    if (memtrack_proxy_rs_cache_get(
                static_cast<int32_t>(pid), static_cast<int32_t>(type),
                cached, 16, &cached_count)) {
        _aidl_return->reserve(cached_count);
        for (size_t i = 0; i < cached_count; ++i) {
            MemtrackRecord rec;
            rec.flags = cached[i].flags;
            rec.sizeInBytes = cached[i].size_in_bytes;
            _aidl_return->push_back(rec);
        }
        return ndk::ScopedAStatus::ok();
    }

    ndk::ScopedAStatus aidl_status = hal->getMemory(pid, type, _aidl_return);
    if (!aidl_status.isOk()) {
        const char* msg = aidl_status.getMessage();
        const size_t msg_len = msg ? strlen(msg) : 0;
        if (memtrack_proxy_rs_check_default_impl(
                    aidl_status.getExceptionCode(),
                    reinterpret_cast<const uint8_t*>(msg),
                    msg_len)) {
            return ndk::ScopedAStatus::ok();
        }
        return aidl_status;
    }

    if (_aidl_return->size() <= 16) {
        MemtrackRecordC to_cache[16];
        const size_t n = _aidl_return->size();
        for (size_t i = 0; i < n; ++i) {
            to_cache[i].flags = (*_aidl_return)[i].flags;
            to_cache[i]._pad = 0;
            to_cache[i].size_in_bytes = (*_aidl_return)[i].sizeInBytes;
        }
        memtrack_proxy_rs_cache_put(
                static_cast<int32_t>(pid), static_cast<int32_t>(type), to_cache, n);
    }

    return aidl_status;
}

ndk::ScopedAStatus MemtrackProxy::getGpuDeviceInfo(std::vector<DeviceInfo>* _aidl_return) {
    if (memtrack_proxy_rs_validate_gpu_info(static_cast<uint32_t>(AIBinder_getCallingUid())) !=
        MEMTRACK_PROXY_RS_OK) {
        return ndk::ScopedAStatus::fromExceptionCodeWithMessage(
                EX_SECURITY,
                "Only AID_ROOT, AID_SYSTEM and AID_SHELL can request getGpuDeviceInfo()");
    }

    _aidl_return->clear();

    std::shared_ptr<V1_aidl::IMemtrack> hal;
    {
        std::lock_guard<std::mutex> lock(sHalMutex);
        if (!memtrack_aidl_instance_) {
            memtrack_aidl_instance_ = MemtrackProxy::MemtrackAidlInstance();
        }
        hal = memtrack_aidl_instance_;
    }

    if (hal) {
        return hal->getGpuDeviceInfo(_aidl_return);
    }

    return ndk::ScopedAStatus::fromExceptionCodeWithMessage(
            EX_NULL_POINTER, "Memtrack HAL service not available");
}

} // namespace memtrack
} // namespace hardware
} // namespace android
} // namespace aidl
