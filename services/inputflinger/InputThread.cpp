/*
 * Copyright (C) 2020 The Android Open Source Project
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

#include "InputThread.h"

#include <functional>
#if defined(__ANDROID__)
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <sched.h>
#endif

#include <android-base/logging.h>
#if defined(__ANDROID__)
#include <android-base/properties.h>
#endif
#include <jni.h>
#include <processgroup/processgroup.h>

namespace android {

namespace {

bool applyInputEventProfile() {
    static constexpr pid_t CURRENT_THREAD = 0;
    return SetTaskProfiles(CURRENT_THREAD, {"InputPolicy"});
}

#if defined(__ANDROID__)
void applyRealtimeSchedulingAndAffinity(const std::string& threadName) {
    struct sched_param param = {};
    param.sched_priority = 4;
    if (sched_setscheduler(0, SCHED_FIFO, &param) != 0) {
        const int err = errno;
        LOG(WARNING) << "Failed to set SCHED_FIFO priority 4 for " << threadName
                     << " (errno=" << err << ": " << strerror(err)
                     << "); falling back to default scheduling";
    }

    // SM8735 Gold+ cores cpu3-4 (3.014 GHz): mask (1 << 3) | (1 << 4) = 0x18.
    constexpr unsigned long kDefaultGoldPlusCpuMask = (1UL << 3) | (1UL << 4);
    unsigned long cpuMask = kDefaultGoldPlusCpuMask;
    const std::string propVal =
            android::base::GetProperty("persist.vendor.thp.input_cpu_mask", "");
    if (!propVal.empty()) {
        char* endPtr = nullptr;
        errno = 0;
        const unsigned long parsed = std::strtoul(propVal.c_str(), &endPtr, 16);
        if (errno == 0 && endPtr != propVal.c_str() && *endPtr == '\0' && parsed != 0) {
            cpuMask = parsed;
        } else {
            LOG(WARNING) << "Invalid persist.vendor.thp.input_cpu_mask='" << propVal
                         << "'; using default 0x" << std::hex << kDefaultGoldPlusCpuMask
                         << std::dec;
        }
    }

    cpu_set_t cpuSet;
    CPU_ZERO(&cpuSet);
    const int maxBits = static_cast<int>(sizeof(cpuMask) * 8);
    for (int cpu = 0; cpu < CPU_SETSIZE && cpu < maxBits; ++cpu) {
        if ((cpuMask & (1UL << cpu)) != 0) {
            CPU_SET(cpu, &cpuSet);
        }
    }
    if (CPU_COUNT(&cpuSet) > 0) {
        if (sched_setaffinity(0, sizeof(cpuSet), &cpuSet) != 0) {
            const int err = errno;
            LOG(WARNING) << "Failed to pin " << threadName << " to CPU mask 0x" << std::hex
                         << cpuMask << std::dec << " (errno=" << err << ": " << strerror(err)
                         << "); continuing without affinity pinning";
        }
    }
}
#endif

class JvmAttacher {
public:
    JvmAttacher(JavaVM* vm, const std::string& name) : mVm(vm) {
        if (mVm == nullptr) {
            return;
        }
        JavaVMAttachArgs args{
                .version = JNI_VERSION_1_6,
                .name = name.c_str(),
                .group = nullptr,
        };
        JNIEnv* env;
        if (mVm->AttachCurrentThread(&env, &args) != JNI_OK) {
            LOG(FATAL) << "Cannot attach thread " << name << " to Java VM.";
        }
    }

    ~JvmAttacher() {
        if (mVm != nullptr && mVm->DetachCurrentThread() != JNI_OK) {
            LOG(FATAL) << "Cannot detach thread from Java VM.";
        }
    }

private:
    JavaVM* mVm = nullptr;
};

} // namespace

InputThread::InputThread(std::string name, std::function<void()> loop, std::function<void()> wake,
                         bool isInCriticalPath, JavaVM* vm)
      : mThreadWake(wake) {
    std::thread loopThread{[this, name, isInCriticalPath, loop, vm] {
        if (isInCriticalPath) {
            const bool applied = applyInputEventProfile();
            LOG_IF(ERROR, !applied) << "Couldn't apply input policy profile for " << name;
#if defined(__ANDROID__)
            applyRealtimeSchedulingAndAffinity(name);
#endif
        }

        JvmAttacher jvmAttacher(vm, name);

        while (!mStopThread) {
            loop();
        }
    }};
    mThread = std::move(loopThread);
}

InputThread::~InputThread() {
    mStopThread = true;
    if (mThreadWake) {
        mThreadWake();
    }
    mThread.join();
}

bool InputThread::isCallingThread() {
    return std::this_thread::get_id() == mThread.get_id();
}

} // namespace android
