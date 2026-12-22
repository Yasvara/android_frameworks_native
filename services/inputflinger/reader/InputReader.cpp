/*
 * Copyright (C) 2010 The Android Open Source Project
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

#include "Macros.h"

#include "InputReader.h"

#include <android-base/logging.h>
#include <android-base/result.h>
#include <android-base/stringprintf.h>
#include <com_android_input_flags.h>
#if defined(__ANDROID__)
#include <aidl/vendor/yasvara/touch/TouchShmChannel.h>
#include <android-base/properties.h>
#include <android/binder_ibinder.h>
#include <android/binder_manager.h>
#include <gui/SurfaceComposerClient.h>
#include <inputflinger_bootstrap.rs.h>
#include <sys/mman.h>
#include <ui/Transform.h>
#include <algorithm>
#include <array>
#include <cerrno>
#endif
#include <android/gui/WindowInfosUpdate.h>
#include <input/DisplayTopologyGraph.h>
#include <input/Input.h>
#include <input/Keyboard.h>
#include <input/PrintTools.h>
#include <input/VirtualKeyMap.h>
#include <inttypes.h>
#include <jni.h>
#include <limits.h>
#include <log/log.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>
#include <utils/Errors.h>
#include <utils/StrongPointer.h>

#include <mutex>
#include <string>

#include "InputDevice.h"
#include "InputTracingPerfettoBackend.h"
#include "InputTracingThreadedBackend.h"
#include "NotifyArgs.h"
#include "include/gestures.h"

using android::base::StringPrintf;

namespace input_flags = com::android::input::flags;

namespace android {

namespace {

/**
 * Determines if the identifiers passed are a sub-devices. Sub-devices are physical devices
 * that expose multiple input device paths such a keyboard that also has a touchpad input.
 * These are separate devices with unique descriptors in EventHub, but InputReader should
 * create a single InputDevice for them.
 * Sub-devices are detected by the following criteria:
 * 1. The vendor, product, bus, version, and unique id match
 * 2. The location matches. The location is used to distinguish a single device with multiple
 *    inputs versus the same device plugged into multiple ports.
 */

bool isSubDevice(const InputDeviceIdentifier& identifier1,
                 const InputDeviceIdentifier& identifier2) {
    return (identifier1.vendor == identifier2.vendor &&
            identifier1.product == identifier2.product && identifier1.bus == identifier2.bus &&
            identifier1.version == identifier2.version &&
            identifier1.uniqueId == identifier2.uniqueId &&
            identifier1.location == identifier2.location);
}

/**
 * Determines if the device classes passed for two devices represent incompatible combinations
 * that should not be merged into into a single InputDevice.
 */

bool isCompatibleSubDevice(ftl::Flags<InputDeviceClass> classes1,
                           ftl::Flags<InputDeviceClass> classes2) {
    const ftl::Flags<InputDeviceClass> pointerFlags =
            ftl::Flags<InputDeviceClass>{InputDeviceClass::TOUCH, InputDeviceClass::TOUCH_MT,
                                         InputDeviceClass::CURSOR, InputDeviceClass::TOUCHPAD};

    // Do not merge devices that both have any type of pointer event.
    if (classes1.any(pointerFlags) && classes2.any(pointerFlags)) return false;

    // Safe to merge
    return true;
}

bool isStylusPointerGestureStart(const NotifyMotionArgs& motionArgs) {
    const auto actionMasked = MotionEvent::getActionMasked(motionArgs.action);
    if (actionMasked != AMOTION_EVENT_ACTION_HOVER_ENTER &&
        actionMasked != AMOTION_EVENT_ACTION_DOWN &&
        actionMasked != AMOTION_EVENT_ACTION_POINTER_DOWN) {
        return false;
    }
    const auto actionIndex = MotionEvent::getActionIndex(motionArgs.action);
    return isStylusToolType(motionArgs.pointerProperties[actionIndex].toolType);
}

bool isNewGestureStart(const NotifyMotionArgs& motion) {
    return motion.action == AMOTION_EVENT_ACTION_DOWN ||
            motion.action == AMOTION_EVENT_ACTION_HOVER_ENTER;
}

bool isNewGestureStart(const NotifyKeyArgs& key) {
    return key.action == AKEY_EVENT_ACTION_DOWN;
}

// Return the event's device ID if it marks the start of a new gesture.
std::optional<DeviceId> getDeviceIdOfNewGesture(const NotifyArgs& args) {
    if (const auto* motion = std::get_if<NotifyMotionArgs>(&args); motion != nullptr) {
        return isNewGestureStart(*motion) ? std::make_optional(motion->deviceId) : std::nullopt;
    }
    if (const auto* key = std::get_if<NotifyKeyArgs>(&args); key != nullptr) {
        return isNewGestureStart(*key) ? std::make_optional(key->deviceId) : std::nullopt;
    }
    return std::nullopt;
}

#if defined(__ANDROID__)
constexpr const char* kThpShmServiceName = "vendor.yasvara.touch.ITouchShm/default";
constexpr const char* kThpBackendProp = "persist.vendor.thp.backend";
constexpr const char* kThpBackendOss = "oss";
constexpr const char* kShmSuppressedDeviceName = "NVTCapacitiveTouchScreen";

constexpr nsecs_t kShmInitialBackoffNs = 250'000'000LL;
constexpr nsecs_t kShmMaxBackoffNs = 4'000'000'000LL;
constexpr size_t kShmDrainBatchSize = 64;

constexpr uint8_t kThpShmActionDown = 1u;
constexpr uint8_t kThpShmActionMove = 2u;
constexpr uint8_t kThpShmActionUp = 3u;
constexpr uint8_t kThpShmActionCancel = 4u;
constexpr uint8_t kThpShmToolPalm = 1u;

AIBinder_Class* getShmClientTokenClass() {
    static AIBinder_Class* sClass = AIBinder_Class_define(
            "vendor.yasvara.touch.InputReaderClientToken",
            [](void* args) -> void* { return args; },
            [](void* /*userData*/) {},
            [](AIBinder* /*binder*/, transaction_code_t /*code*/, const AParcel* /*in*/,
               AParcel* /*out*/) -> binder_status_t { return STATUS_UNKNOWN_TRANSACTION; });
    return sClass;
}

PointerCoords makeShmPointerCoords(const ShmTouchPointOut& pt) {
    PointerCoords coords;
    coords.clear();
    coords.setAxisValue(AMOTION_EVENT_AXIS_X, pt.x);
    coords.setAxisValue(AMOTION_EVENT_AXIS_Y, pt.y);
    const float pressure = pt.pressure > 0
            ? std::clamp(static_cast<float>(pt.pressure) / 255.0f, 0.0f, 1.0f)
            : 1.0f;
    coords.setAxisValue(AMOTION_EVENT_AXIS_PRESSURE, pressure);
    coords.setAxisValue(AMOTION_EVENT_AXIS_TOUCH_MAJOR, static_cast<float>(pt.major));
    coords.setAxisValue(AMOTION_EVENT_AXIS_TOUCH_MINOR, static_cast<float>(pt.minor));
    coords.setAxisValue(AMOTION_EVENT_AXIS_SIZE, 0.0f);
    return coords;
}

PointerProperties makeShmPointerProperties(const ShmTouchPointOut& pt) {
    PointerProperties props;
    props.clear();
    props.id = static_cast<int32_t>(pt.slot);
    props.toolType = (pt.tool_type == kThpShmToolPalm) ? ToolType::PALM : ToolType::FINGER;
    return props;
}
#endif

} // namespace

// --- InputReader ---

InputReader::InputReader(std::shared_ptr<EventHubInterface> eventHub,
                         const sp<InputReaderPolicyInterface>& policy,
                         InputListenerInterface& listener, JavaVM* vm,
                         std::shared_ptr<input_trace::InputTracingBackendInterface> tracingBackend)
      : mContext(this),
        mVm(vm),
        mEventHub(eventHub),
        mPolicy(policy),
        mNextListener(listener),
        mKeyboardClassifier(std::make_unique<KeyboardClassifier>()),
        mGlobalMetaState(AMETA_NONE),
        mLedMetaState(AMETA_NONE),
        mGeneration(1),
        mNextInputDeviceId(END_RESERVED_ID),
        mDisableVirtualKeysTimeout(LLONG_MIN),
        mNextTimeout(LLONG_MAX),
        mConfigurationChangesToRefresh(0),
        mWindowListener(sp<ReaderWindowListener>::make(*this)) {
    if (com::android::input::flags::low_level_tracing() && tracingBackend != nullptr) {
        mTracer = std::make_shared<InputReaderTracer>(tracingBackend);
        mEventHub->setTracer(mTracer);
    }
    refreshConfigurationLocked(/*changes=*/{});
    updateGlobalMetaStateLocked();
}

InputReader::~InputReader() {
#if defined(__ANDROID__)
    std::scoped_lock _l(mLock);
    detachShmLocked(/*binderDied=*/false);
#endif
}

status_t InputReader::start() {
    if (mThread) {
        return ALREADY_EXISTS;
    }
    mThread = std::make_unique<InputThread>(
            "InputReader", [this]() { loopOnce(); }, [this]() { mEventHub->wake(); },
            /*isInCriticalPath=*/true, mVm);

    mWindowListener->mStopped = false;
#if defined(__ANDROID__)
    android::base::Result<gui::WindowInfosUpdate> result =
            SurfaceComposerClient::getDefault()->addWindowInfosListener(mWindowListener);
    LOG_IF(FATAL, !result.has_value()) << "Can't listen for window info. Input will not work";
    onWindowInfosChanged(*result);
#endif
    return OK;
}

status_t InputReader::stop() {
    if (mThread && mThread->isCallingThread()) {
        ALOGE("InputReader cannot be stopped from its own thread!");
        return INVALID_OPERATION;
    }
    mWindowListener->mStopped = true;
#if defined(__ANDROID__)
    SurfaceComposerClient::getDefault()->removeWindowInfosListener(mWindowListener);
#endif
    mThread.reset();
#if defined(__ANDROID__)
    {
        std::scoped_lock _l(mLock);
        detachShmLocked(/*binderDied=*/false);
    }
#endif
    return OK;
}

void InputReader::loopOnce() {
    int32_t oldGeneration;
    int32_t timeoutMillis;
    // Copy some state so that we can access it outside the lock later.
    bool inputDevicesChanged = false;
    std::vector<InputDeviceInfo> inputDevices;
    std::list<NotifyArgs> notifyArgs;
    { // acquire lock
        std::scoped_lock _l(mLock);

        oldGeneration = mGeneration;
        timeoutMillis = -1;

        auto changes = mConfigurationChangesToRefresh;
        if (changes.any()) {
            mConfigurationChangesToRefresh.clear();
            timeoutMillis = 0;
            refreshConfigurationLocked(changes);
        } else if (mNextTimeout != LLONG_MAX) {
            nsecs_t now = systemTime(SYSTEM_TIME_MONOTONIC);
            timeoutMillis = toMillisecondTimeoutDelay(now, mNextTimeout);
        }

#if defined(__ANDROID__)
        const nsecs_t preSleepNow = systemTime(SYSTEM_TIME_MONOTONIC);
        if (!mShmActive.load(std::memory_order_acquire)) {
            maybeAttachShmLocked(preSleepNow);
            if (!mShmActive.load(std::memory_order_acquire) && mShmNextAttachAttemptTime > 0) {
                const int32_t retryTimeout =
                        toMillisecondTimeoutDelay(preSleepNow, mShmNextAttachAttemptTime);
                if (timeoutMillis < 0 || retryTimeout < timeoutMillis) {
                    timeoutMillis = retryTimeout;
                }
            }
        }
        if (mShmActive.load(std::memory_order_acquire) && mShmRingPtr != nullptr) {
            const bool safeToSleep = thp_shm_set_sleeping(mShmRingPtr, true);
            if (!safeToSleep) {
                timeoutMillis = 0;
            }
        }
#endif
    } // release lock

    std::vector<RawEvent> events = mEventHub->getEvents(timeoutMillis);

    { // acquire lock
        std::scoped_lock _l(mLock);
        mReaderIsAliveCondition.notify_all();

#if defined(__ANDROID__)
        if (mShmRingPtr != nullptr) {
            thp_shm_set_sleeping(mShmRingPtr, false);
        }
        const bool shmError = mEventHub->consumeShmErrorFlag();
        const bool shmReady = mEventHub->consumeShmReadyFlag();
        const bool binderDied = mShmBinderDied.exchange(false, std::memory_order_acq_rel);
        if (mShmActive.load(std::memory_order_acquire)) {
            const nsecs_t shmNow = systemTime(SYSTEM_TIME_MONOTONIC);
            if (shmError || binderDied) {
                handleShmDisconnectLocked(shmNow, binderDied);
            } else if (shmReady || mShmRingPtr != nullptr) {
                drainShmEventsLocked(shmNow);
            }
        } else if (binderDied) {
            detachShmLocked(/*binderDied=*/true);
        }
#endif

        if (!events.empty()) {
            mPendingArgs += processEventsLocked(events.data(), events.size());
        }

        if (mNextTimeout != LLONG_MAX) {
            nsecs_t now = systemTime(SYSTEM_TIME_MONOTONIC);
            if (now >= mNextTimeout) {
                ALOGD_IF(debugRawEvents(), "Timeout expired, latency=%0.3fms",
                         (now - mNextTimeout) * 0.000001f);
                mNextTimeout = LLONG_MAX;
                mPendingArgs += timeoutExpiredLocked(now);
            }
        }

        if (oldGeneration != mGeneration) {
            // Reset global meta state because it depends on connected input devices.
            updateGlobalMetaStateLocked();

            inputDevicesChanged = true;
            inputDevices = getInputDevicesLocked();
            mPendingArgs.emplace_back(
                    NotifyInputDevicesChangedArgs{mContext.getNextId(), inputDevices});
        }

        std::swap(notifyArgs, mPendingArgs);

        // Keep track of the last used device
        for (const NotifyArgs& args : notifyArgs) {
            mLastUsedDeviceId = getDeviceIdOfNewGesture(args).value_or(mLastUsedDeviceId);
        }
    } // release lock

    // Flush queued events out to the listener.
    // This must happen outside of the lock because the listener could potentially call
    // back into the InputReader's methods, such as getScanCodeState, or become blocked
    // on another thread similarly waiting to acquire the InputReader lock thereby
    // resulting in a deadlock.  This situation is actually quite plausible because the
    // listener is actually the input dispatcher, which calls into the window manager,
    // which occasionally calls into the input reader.
    for (const NotifyArgs& args : notifyArgs) {
        if (input_flags::stop_sending_device_reset() &&
            std::get_if<NotifyDeviceResetArgs>(&args) != nullptr) {
            continue;
        }
        mNextListener.notify(args);
    }

    // Notify the policy that input devices have changed.
    // This must be done after flushing events down the listener chain to ensure that the rest of
    // the listeners are synchronized with the changes before the policy reacts to them.
    if (inputDevicesChanged) {
        mPolicy->notifyInputDevicesChanged(inputDevices);
    }

    // Notify the policy of the start of every new stylus gesture.
    for (const auto& args : notifyArgs) {
        const auto* motionArgs = std::get_if<NotifyMotionArgs>(&args);
        if (motionArgs != nullptr && isStylusPointerGestureStart(*motionArgs)) {
            mPolicy->notifyStylusGestureStarted(motionArgs->deviceId, motionArgs->eventTime);
        }
    }
}

std::list<NotifyArgs> InputReader::processEventsLocked(const RawEvent* rawEvents, size_t count) {
    std::list<NotifyArgs> out;
    for (const RawEvent* rawEvent = rawEvents; count;) {
        int32_t type = rawEvent->type;
        size_t batchSize = 1;
        if (type < EventHubInterface::FIRST_SYNTHETIC_EVENT) {
            RawDeviceId deviceId = rawEvent->deviceId;
            while (batchSize < count) {
                if (rawEvent[batchSize].type >= EventHubInterface::FIRST_SYNTHETIC_EVENT ||
                    rawEvent[batchSize].deviceId != deviceId) {
                    break;
                }
                batchSize += 1;
            }
            ALOGD_IF(debugRawEvents(), "BatchSize: %zu Count: %zu", batchSize, count);
            out += processEventsForDeviceLocked(deviceId, rawEvent, batchSize);
        } else {
            switch (rawEvent->type) {
                case EventHubInterface::DEVICE_ADDED:
                    addDeviceLocked(rawEvent->when, rawEvent->deviceId);
                    break;
                case EventHubInterface::DEVICE_REMOVED:
                    removeDeviceLocked(rawEvent->when, rawEvent->deviceId);
                    break;
                default:
                    ALOG_ASSERT(false); // can't happen
                    break;
            }
        }
        count -= batchSize;
        rawEvent += batchSize;
    }
    return out;
}

void InputReader::addDeviceLocked(nsecs_t when, RawDeviceId eventHubId) {
    if (mDevices.find(eventHubId) != mDevices.end()) {
        ALOGW("Ignoring spurious device added event for eventHubId %d.", eventHubId);
        return;
    }

    InputDeviceIdentifier identifier = mEventHub->getDeviceIdentifier(eventHubId);
    ftl::Flags<InputDeviceClass> classes = mEventHub->getDeviceClasses(eventHubId);
    std::shared_ptr<InputDevice> device = createDeviceLocked(when, eventHubId, identifier, classes);

    mPendingArgs += device->configure(when, mConfig, /*changes=*/{});
    mPendingArgs += device->reset(when);

    if (device->isIgnored()) {
        ALOGI("Device added: id=%d, eventHubId=%d, name='%s', descriptor='%s' "
              "(ignored non-input device)",
              device->getId(), eventHubId, identifier.name.c_str(), identifier.descriptor.c_str());
    } else {
        ALOGI("Device added: id=%d, eventHubId=%d, name='%s', descriptor='%s',sources=%s",
              device->getId(), eventHubId, identifier.name.c_str(), identifier.descriptor.c_str(),
              inputEventSourceToString(device->getSources()).c_str());
    }

    mDevices.emplace(eventHubId, device);
    // Add device to device to EventHub ids map.
    const auto mapIt = mDeviceToEventHubIdsMap.find(device);
    if (mapIt == mDeviceToEventHubIdsMap.end()) {
        std::vector<RawDeviceId> ids = {eventHubId};
        mDeviceToEventHubIdsMap.emplace(device, ids);
    } else {
        mapIt->second.push_back(eventHubId);
    }
    bumpGenerationLocked();

    if (device->getClasses().test(InputDeviceClass::EXTERNAL_STYLUS)) {
        notifyExternalStylusPresenceChangedLocked();
    }

    // Sensor input device is noisy, to save power disable it by default.
    // Input device is classified as SENSOR when any sub device is a SENSOR device, check Eventhub
    // device class to disable SENSOR sub device only.
    if (mEventHub->getDeviceClasses(eventHubId).test(InputDeviceClass::SENSOR)) {
        mEventHub->disableDevice(eventHubId);
    }

#if defined(__ANDROID__)
    if (identifier.name.find(kShmSuppressedDeviceName) != std::string::npos) {
        if (std::find(mShmSuppressedEventHubIds.begin(), mShmSuppressedEventHubIds.end(),
                      eventHubId) == mShmSuppressedEventHubIds.end()) {
            mShmSuppressedEventHubIds.push_back(eventHubId);
        }
        mShmTouchDeviceId = device->getId();
    }
#endif
}

void InputReader::removeDeviceLocked(nsecs_t when, RawDeviceId eventHubId) {
#if defined(__ANDROID__)
    std::erase(mShmSuppressedEventHubIds, eventHubId);
#endif
    auto deviceIt = mDevices.find(eventHubId);
    if (deviceIt == mDevices.end()) {
        ALOGW("Ignoring spurious device removed event for eventHubId %d.", eventHubId);
        return;
    }

    std::shared_ptr<InputDevice> device = std::move(deviceIt->second);
    mDevices.erase(deviceIt);
    // Erase device from device to EventHub ids map.
    auto mapIt = mDeviceToEventHubIdsMap.find(device);
    if (mapIt != mDeviceToEventHubIdsMap.end()) {
        std::vector<RawDeviceId>& eventHubIds = mapIt->second;
        std::erase_if(eventHubIds, [eventHubId](RawDeviceId eId) { return eId == eventHubId; });
        if (eventHubIds.size() == 0) {
            mDeviceToEventHubIdsMap.erase(mapIt);
        }
    }
    bumpGenerationLocked();

    if (device->isIgnored()) {
        ALOGI("Device removed: id=%d, eventHubId=%d, name='%s', descriptor='%s' "
              "(ignored non-input device)",
              device->getId(), eventHubId, device->getName().c_str(),
              device->getDescriptor().c_str());
    } else {
        ALOGI("Device removed: id=%d, eventHubId=%d, name='%s', descriptor='%s', sources=%s",
              device->getId(), eventHubId, device->getName().c_str(),
              device->getDescriptor().c_str(),
              inputEventSourceToString(device->getSources()).c_str());
    }

    device->removeEventHubDevice(eventHubId);

    if (device->getClasses().test(InputDeviceClass::EXTERNAL_STYLUS)) {
        notifyExternalStylusPresenceChangedLocked();
    }

    if (device->hasEventHubDevices()) {
        mPendingArgs += device->configure(when, mConfig, /*changes=*/{});
    }
    mPendingArgs += device->reset(when);
}

std::shared_ptr<InputDevice> InputReader::createDeviceLocked(
        nsecs_t when, RawDeviceId eventHubId, const InputDeviceIdentifier& identifier,
        ftl::Flags<InputDeviceClass> classes) {
    auto deviceIt =
            std::find_if(mDevices.begin(), mDevices.end(), [identifier, classes](auto& devicePair) {
                const InputDeviceIdentifier identifier2 =
                        devicePair.second->getDeviceInfo().getIdentifier();
                const ftl::Flags<InputDeviceClass> classes2 = devicePair.second->getClasses();
                return isSubDevice(identifier, identifier2) &&
                        isCompatibleSubDevice(classes, classes2);
            });

    std::shared_ptr<InputDevice> device;
    if (deviceIt != mDevices.end()) {
        device = deviceIt->second;
    } else {
        DeviceId deviceId = (eventHubId < END_RESERVED_ID) ? eventHubId : nextInputDeviceIdLocked();
        device = std::make_shared<InputDevice>(&mContext, deviceId, bumpGenerationLocked(),
                                               identifier);
    }
    mPendingArgs += device->addEventHubDevice(when, eventHubId, mConfig);
    return device;
}

std::list<NotifyArgs> InputReader::processEventsForDeviceLocked(RawDeviceId eventHubId,
                                                                const RawEvent* rawEvents,
                                                                size_t count) {
#if defined(__ANDROID__)
    if (mShmActive.load(std::memory_order_acquire) &&
        std::find(mShmSuppressedEventHubIds.begin(), mShmSuppressedEventHubIds.end(), eventHubId) !=
                mShmSuppressedEventHubIds.end()) {
        return {};
    }
#endif
    auto deviceIt = mDevices.find(eventHubId);
    if (deviceIt == mDevices.end()) {
        ALOGW("Discarding event for unknown eventHubId %d.", eventHubId);
        return {};
    }

    std::shared_ptr<InputDevice>& device = deviceIt->second;
    if (device->isIgnored()) {
        // ALOGD("Discarding event for ignored deviceId %d.", deviceId);
        return {};
    }

    return device->process(rawEvents, count);
}

InputDevice* InputReader::findInputDeviceLocked(DeviceId deviceId) const {
    auto deviceIt =
            std::find_if(mDevices.begin(), mDevices.end(), [deviceId](const auto& devicePair) {
                return devicePair.second->getId() == deviceId;
            });
    if (deviceIt != mDevices.end()) {
        return deviceIt->second.get();
    }
    return nullptr;
}

std::list<NotifyArgs> InputReader::timeoutExpiredLocked(nsecs_t when) {
    std::list<NotifyArgs> out;
    for (auto& devicePair : mDevices) {
        std::shared_ptr<InputDevice>& device = devicePair.second;
        if (!device->isIgnored()) {
            out += device->timeoutExpired(when);
        }
    }
    return out;
}

DeviceId InputReader::nextInputDeviceIdLocked() {
    return ++mNextInputDeviceId;
}

void InputReader::refreshConfigurationLocked(ConfigurationChanges changes) {
    mPolicy->getReaderConfiguration(&mConfig);
    mEventHub->setExcludedDevices(mConfig.excludedDeviceNames);

    using Change = InputReaderConfiguration::Change;
    if (!changes.any()) return;

    ALOGI("Reconfiguring input devices, changes=%s", changes.string().c_str());
    nsecs_t now = systemTime(SYSTEM_TIME_MONOTONIC);

    if (input_flags::only_reconfigure_merged_devices_once()) {
        for (auto& [device, rawIds] : mDeviceToEventHubIdsMap) {
            mPendingArgs += device->configure(now, mConfig, changes);
        }
    } else {
        for (auto& devicePair : mDevices) {
            std::shared_ptr<InputDevice>& device = devicePair.second;
            mPendingArgs += device->configure(now, mConfig, changes);
        }
    }

    if (changes.test(Change::POINTER_CAPTURE)) {
        if (mCurrentPointerCaptureRequest == mConfig.pointerCaptureRequest) {
            ALOGV("Skipping notifying pointer capture changes: "
                  "There was no change in the pointer capture state.");
        } else {
            mCurrentPointerCaptureRequest = mConfig.pointerCaptureRequest;
            mPendingArgs.emplace_back(
                    NotifyPointerCaptureChangedArgs{mContext.getNextId(), now,
                                                    mCurrentPointerCaptureRequest});
        }
    }
}

void InputReader::updateGlobalMetaStateLocked() {
    mGlobalMetaState = 0;

    for (auto& devicePair : mDevices) {
        std::shared_ptr<InputDevice>& device = devicePair.second;
        mGlobalMetaState |= device->getMetaState();
    }
}

int32_t InputReader::getGlobalMetaStateLocked() {
    return mGlobalMetaState;
}

void InputReader::updateLedMetaStateLocked(int32_t metaState) {
    mLedMetaState = metaState;
    for (auto& devicePair : mDevices) {
        std::shared_ptr<InputDevice>& device = devicePair.second;
        device->updateLedState(false);
    }
}

int32_t InputReader::getLedMetaStateLocked() {
    return mLedMetaState;
}

void InputReader::notifyExternalStylusPresenceChangedLocked() {
    refreshConfigurationLocked(InputReaderConfiguration::Change::EXTERNAL_STYLUS_PRESENCE);
}

void InputReader::getExternalStylusDevicesLocked(std::vector<InputDeviceInfo>& outDevices) {
    for (auto& devicePair : mDevices) {
        std::shared_ptr<InputDevice>& device = devicePair.second;
        if (device->getClasses().test(InputDeviceClass::EXTERNAL_STYLUS) && !device->isIgnored()) {
            outDevices.push_back(device->getDeviceInfo());
        }
    }
}

std::list<NotifyArgs> InputReader::dispatchExternalStylusStateLocked(const StylusState& state) {
    std::list<NotifyArgs> out;
    for (auto& devicePair : mDevices) {
        std::shared_ptr<InputDevice>& device = devicePair.second;
        out += device->updateExternalStylusState(state);
    }
    return out;
}

void InputReader::disableVirtualKeysUntilLocked(nsecs_t time) {
    mDisableVirtualKeysTimeout = time;
}

bool InputReader::shouldDropVirtualKeyLocked(nsecs_t now, int32_t keyCode, int32_t scanCode) {
    if (now < mDisableVirtualKeysTimeout) {
        ALOGI("Dropping virtual key from device because virtual keys are "
              "temporarily disabled for the next %0.3fms.  keyCode=%d, scanCode=%d",
              (mDisableVirtualKeysTimeout - now) * 0.000001, keyCode, scanCode);
        return true;
    } else {
        return false;
    }
}

void InputReader::requestTimeoutAtTimeLocked(nsecs_t when) {
    if (when < mNextTimeout) {
        mNextTimeout = when;
        mEventHub->wake();
    }
}

int32_t InputReader::bumpGenerationLocked() {
    return ++mGeneration;
}

std::vector<InputDeviceInfo> InputReader::getInputDevices() const {
    std::scoped_lock _l(mLock);
    return getInputDevicesLocked();
}

std::vector<InputDeviceInfo> InputReader::getInputDevicesLocked() const {
    std::vector<InputDeviceInfo> outInputDevices;
    outInputDevices.reserve(mDeviceToEventHubIdsMap.size());

    for (const auto& [device, eventHubIds] : mDeviceToEventHubIdsMap) {
        if (!device->isIgnored()) {
            outInputDevices.push_back(device->getDeviceInfo());
        }
    }
    return outInputDevices;
}

int32_t InputReader::getKeyCodeState(DeviceId deviceId, uint32_t sourceMask, int32_t keyCode) {
    std::scoped_lock _l(mLock);

    return getStateLocked(deviceId, sourceMask, keyCode, &InputDevice::getKeyCodeState);
}

int32_t InputReader::getScanCodeState(DeviceId deviceId, uint32_t sourceMask, int32_t scanCode) {
    std::scoped_lock _l(mLock);

    return getStateLocked(deviceId, sourceMask, scanCode, &InputDevice::getScanCodeState);
}

int32_t InputReader::getSwitchState(DeviceId deviceId, uint32_t sourceMask, int32_t switchCode) {
    std::scoped_lock _l(mLock);

    return getStateLocked(deviceId, sourceMask, switchCode, &InputDevice::getSwitchState);
}

int32_t InputReader::getStateLocked(DeviceId deviceId, uint32_t sourceMask, int32_t code,
                                    GetStateFunc getStateFunc) {
    int32_t result = AKEY_STATE_UNKNOWN;
    if (deviceId >= 0) {
        InputDevice* device = findInputDeviceLocked(deviceId);
        if (device && !device->isIgnored() && sourcesMatchMask(device->getSources(), sourceMask)) {
            result = (device->*getStateFunc)(sourceMask, code);
        }
    } else {
        for (auto& devicePair : mDevices) {
            std::shared_ptr<InputDevice>& device = devicePair.second;
            if (!device->isIgnored() && sourcesMatchMask(device->getSources(), sourceMask)) {
                // If any device reports AKEY_STATE_DOWN or AKEY_STATE_VIRTUAL, return that
                // value.  Otherwise, return AKEY_STATE_UP as long as one device reports it.
                int32_t currentResult = (device.get()->*getStateFunc)(sourceMask, code);
                if (currentResult >= AKEY_STATE_DOWN) {
                    return currentResult;
                } else if (currentResult == AKEY_STATE_UP) {
                    result = currentResult;
                }
            }
        }
    }
    return result;
}

void InputReader::toggleCapsLockState(DeviceId deviceId) {
    std::scoped_lock _l(mLock);
    if (mKeyboardClassifier->getKeyboardType(deviceId) == KeyboardType::ALPHABETIC) {
        updateLedMetaStateLocked(mLedMetaState ^ AMETA_CAPS_LOCK_ON);
    }
}

void InputReader::resetLockedModifierState() {
    std::scoped_lock _l(mLock);
    updateLedMetaStateLocked(0);
}

bool InputReader::hasKeys(DeviceId deviceId, uint32_t sourceMask,
                          const std::vector<int32_t>& keyCodes, uint8_t* outFlags) {
    std::scoped_lock _l(mLock);

    memset(outFlags, 0, keyCodes.size());
    return markSupportedKeyCodesLocked(deviceId, sourceMask, keyCodes, outFlags);
}

std::bitset<32> InputReader::getSupportedButtons(DeviceId deviceId, uint32_t sourceMask) const {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (!device || device->isIgnored() || !sourcesMatchMask(device->getSources(), sourceMask)) {
        return {};
    }
    return device->getSupportedButtons(sourceMask);
}

bool InputReader::markSupportedKeyCodesLocked(DeviceId deviceId, uint32_t sourceMask,
                                              const std::vector<int32_t>& keyCodes,
                                              uint8_t* outFlags) {
    bool result = false;
    if (deviceId >= 0) {
        InputDevice* device = findInputDeviceLocked(deviceId);
        if (device && !device->isIgnored() && sourcesMatchMask(device->getSources(), sourceMask)) {
            result = device->markSupportedKeyCodes(sourceMask, keyCodes, outFlags);
        }
    } else {
        for (auto& devicePair : mDevices) {
            std::shared_ptr<InputDevice>& device = devicePair.second;
            if (!device->isIgnored() && sourcesMatchMask(device->getSources(), sourceMask)) {
                result |= device->markSupportedKeyCodes(sourceMask, keyCodes, outFlags);
            }
        }
    }
    return result;
}

int32_t InputReader::getKeyCodeForKeyLocation(DeviceId deviceId, int32_t locationKeyCode) const {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device == nullptr) {
        ALOGW("Failed to get key code for key location: Input device with id %d not found",
              deviceId);
        return AKEYCODE_UNKNOWN;
    }
    return device->getKeyCodeForKeyLocation(locationKeyCode);
}

void InputReader::requestRefreshConfiguration(ConfigurationChanges changes) {
    std::scoped_lock _l(mLock);

    if (changes.any()) {
        bool needWake = !mConfigurationChangesToRefresh.any();
        mConfigurationChangesToRefresh |= changes;

        if (needWake) {
            mEventHub->wake();
        }
    }
}

void InputReader::vibrate(DeviceId deviceId, const VibrationSequence& sequence, ssize_t repeat,
                          int32_t token) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        mPendingArgs += device->vibrate(sequence, repeat, token);
    }
}

void InputReader::cancelVibrate(DeviceId deviceId, int32_t token) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        mPendingArgs += device->cancelVibrate(token);
    }
}

bool InputReader::isVibrating(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->isVibrating();
    }
    return false;
}

std::vector<int32_t> InputReader::getVibratorIds(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->getVibratorIds();
    }
    return {};
}

void InputReader::disableSensor(DeviceId deviceId, InputDeviceSensorType sensorType) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        device->disableSensor(sensorType);
    }
}

bool InputReader::enableSensor(DeviceId deviceId, InputDeviceSensorType sensorType,
                               std::chrono::microseconds samplingPeriod,
                               std::chrono::microseconds maxBatchReportLatency) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->enableSensor(sensorType, samplingPeriod, maxBatchReportLatency);
    }
    return false;
}

void InputReader::flushSensor(DeviceId deviceId, InputDeviceSensorType sensorType) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        device->flushSensor(sensorType);
    }
}

std::optional<int32_t> InputReader::getBatteryCapacity(DeviceId deviceId) {
    std::optional<int32_t> eventHubId;
    {
        // Do not query the battery state while holding the lock. For some peripheral devices,
        // reading battery state can be broken and take 5+ seconds. Holding the lock in this case
        // would block all other event processing during this time. For now, we assume this
        // call never happens on the InputReader thread and get the battery state outside the
        // lock to prevent event processing from being blocked by this call.
        std::scoped_lock _l(mLock);
        InputDevice* device = findInputDeviceLocked(deviceId);
        if (!device) return {};
        eventHubId = device->getBatteryEventHubId();
    } // release lock

    if (!eventHubId) return {};
    const auto batteryIds = mEventHub->getRawBatteryIds(*eventHubId);
    if (batteryIds.empty()) {
        ALOGW("%s: There are no battery ids for EventHub device %d", __func__, *eventHubId);
        return {};
    }
    return mEventHub->getBatteryCapacity(*eventHubId, batteryIds.front());
}

std::optional<int32_t> InputReader::getBatteryStatus(DeviceId deviceId) {
    std::optional<int32_t> eventHubId;
    {
        // Do not query the battery state while holding the lock. For some peripheral devices,
        // reading battery state can be broken and take 5+ seconds. Holding the lock in this case
        // would block all other event processing during this time. For now, we assume this
        // call never happens on the InputReader thread and get the battery state outside the
        // lock to prevent event processing from being blocked by this call.
        std::scoped_lock _l(mLock);
        InputDevice* device = findInputDeviceLocked(deviceId);
        if (!device) return {};
        eventHubId = device->getBatteryEventHubId();
    } // release lock

    if (!eventHubId) return {};
    const auto batteryIds = mEventHub->getRawBatteryIds(*eventHubId);
    if (batteryIds.empty()) {
        ALOGW("%s: There are no battery ids for EventHub device %d", __func__, *eventHubId);
        return {};
    }
    return mEventHub->getBatteryStatus(*eventHubId, batteryIds.front());
}

std::optional<std::string> InputReader::getBatteryDevicePath(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (!device) return {};

    std::optional<int32_t> eventHubId = device->getBatteryEventHubId();
    if (!eventHubId) return {};
    const auto batteryIds = mEventHub->getRawBatteryIds(*eventHubId);
    if (batteryIds.empty()) {
        ALOGW("%s: There are no battery ids for EventHub device %d", __func__, *eventHubId);
        return {};
    }
    const auto batteryInfo = mEventHub->getRawBatteryInfo(*eventHubId, batteryIds.front());
    if (!batteryInfo) {
        ALOGW("%s: Failed to get RawBatteryInfo for battery %d of EventHub device %d", __func__,
              batteryIds.front(), *eventHubId);
        return {};
    }
    return batteryInfo->path;
}

std::vector<InputDeviceLightInfo> InputReader::getLights(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device == nullptr) {
        return {};
    }

    return device->getDeviceInfo().getLights();
}

std::vector<InputDeviceSensorInfo> InputReader::getSensors(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device == nullptr) {
        return {};
    }

    return device->getDeviceInfo().getSensors();
}

std::optional<HardwareProperties> InputReader::getTouchpadHardwareProperties(DeviceId deviceId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);

    if (device == nullptr) {
        return {};
    }

    return device->getTouchpadHardwareProperties();
}

bool InputReader::setLightColor(DeviceId deviceId, int32_t lightId, int32_t color) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->setLightColor(lightId, color);
    }
    return false;
}

bool InputReader::setLightPlayerId(DeviceId deviceId, int32_t lightId, int32_t playerId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->setLightPlayerId(lightId, playerId);
    }
    return false;
}

std::optional<int32_t> InputReader::getLightColor(DeviceId deviceId, int32_t lightId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->getLightColor(lightId);
    }
    return std::nullopt;
}

std::optional<int32_t> InputReader::getLightPlayerId(DeviceId deviceId, int32_t lightId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->getLightPlayerId(lightId);
    }
    return std::nullopt;
}

std::optional<std::string> InputReader::getBluetoothAddress(DeviceId deviceId) const {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->getBluetoothAddress();
    }
    return std::nullopt;
}

std::optional<std::string> InputReader::getPhysicalLocationPath(DeviceId deviceId) const {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->getLocation();
    }
    return std::nullopt;
}

bool InputReader::canDispatchToDisplay(DeviceId deviceId, ui::LogicalDisplayId displayId) {
    std::scoped_lock _l(mLock);

    InputDevice* device = findInputDeviceLocked(deviceId);
    if (!device) {
        ALOGW("Ignoring invalid device id %" PRId32 ".", deviceId);
        return false;
    }

    if (!device->isEnabled()) {
        ALOGW("Ignoring disabled device %s", device->getName().c_str());
        return false;
    }

    std::optional<ui::LogicalDisplayId> associatedDisplayId = device->getAssociatedDisplayId();
    // No associated display. By default, can dispatch to all displays.
    if (!associatedDisplayId || !associatedDisplayId->isValid()) {
        return true;
    }

    return *associatedDisplayId == displayId;
}

std::filesystem::path InputReader::getSysfsRootPath(DeviceId deviceId) const {
    std::scoped_lock _l(mLock);

    const InputDevice* device = findInputDeviceLocked(deviceId);
    if (!device) {
        return {};
    }
    return device->getSysfsRootPath();
}

void InputReader::sysfsNodeChanged(const std::string& sysfsNodePath) {
    mEventHub->sysfsNodeChanged(sysfsNodePath);
    mEventHub->wake();
}

DeviceId InputReader::getLastUsedInputDeviceId() {
    std::scoped_lock _l(mLock);
    return mLastUsedDeviceId;
}

void InputReader::notifyMouseCursorFadedOnTyping() {
    std::scoped_lock _l(mLock);
    // disable touchpad taps when cursor has faded due to typing
    mPreventingTouchpadTaps = true;
}

void InputReader::setInputMethodConnectionIsActive(bool isActive) {
    if (mTracer) {
        mTracer->setImeConnectionActive(isActive);
    }
}

bool InputReader::setKernelWakeEnabled(DeviceId deviceId, bool enabled) {
    std::scoped_lock _l(mLock);
    InputDevice* device = findInputDeviceLocked(deviceId);
    if (device) {
        return device->setKernelWakeEnabled(enabled);
    }
    return false;
}

std::optional<int64_t> InputReader::getKernelWakeupEventCount(DeviceId deviceId) const {
    if (!com::android::input::flags::enable_read_input_device_wakeup_event_count()) {
        return std::nullopt;
    }
    std::scoped_lock _l(mLock);
    for (const auto& [eventHubId, device] : mDevices) {
        if (device->getId() == deviceId) {
            return mEventHub->getKernelWakeupEventCount(eventHubId);
        }
    }
    return std::nullopt;
}

void InputReader::onWindowInfosChanged(const gui::WindowInfosUpdate& update) {
    if (mTracer) {
        mTracer->onWindowInfosChanged(update);
    }

    std::scoped_lock _l(mLock);
    mPendingArgs.emplace_back(NotifyWindowInfosArgs{mContext.getNextId(), update});
    mEventHub->wake();
}

void InputReader::onDisplayTopologyChanged(DisplayTopologyGraph&& topology) {
    std::scoped_lock _l(mLock);
    mPendingArgs.emplace_back(NotifyDisplayTopologyArgs{mContext.getNextId(),
                                                        systemTime(SYSTEM_TIME_MONOTONIC),
                                                        std::move(topology)});
    mEventHub->wake();
}
void InputReader::dump(std::string& dump) {
    std::scoped_lock _l(mLock);
    dumpLocked(dump);
}

void InputReader::dumpLocked(std::string& dump) {
    mEventHub->dump(dump);
    dump += "\n";

    dump += StringPrintf("Input Reader State (Nums of device: %zu):\n",
                         mDeviceToEventHubIdsMap.size());

    for (const auto& devicePair : mDeviceToEventHubIdsMap) {
        const std::shared_ptr<InputDevice>& device = devicePair.first;
        std::string eventHubDevStr = INDENT "EventHub Devices: [ ";
        for (const auto& eId : devicePair.second) {
            eventHubDevStr += StringPrintf("%d ", eId);
        }
        eventHubDevStr += "] \n";
        device->dump(dump, eventHubDevStr);
    }

    dump += StringPrintf(INDENT "NextTimeout: %" PRId64 "\n", mNextTimeout);
    dump += INDENT "Configuration:\n";
    dump += INDENT2 "ExcludedDeviceNames: [";
    for (size_t i = 0; i < mConfig.excludedDeviceNames.size(); i++) {
        if (i != 0) {
            dump += ", ";
        }
        dump += mConfig.excludedDeviceNames[i];
    }
    dump += "]\n";
    dump += StringPrintf(INDENT2 "VirtualKeyQuietTime: %0.1fms\n",
                         mConfig.virtualKeyQuietTime * 0.000001f);

    dump += StringPrintf(INDENT2 "WheelVelocityControlParameters: "
                                 "scale=%0.3f, lowThreshold=%0.3f, highThreshold=%0.3f, "
                                 "acceleration=%0.3f\n",
                         mConfig.wheelVelocityControlParameters.scale,
                         mConfig.wheelVelocityControlParameters.lowThreshold,
                         mConfig.wheelVelocityControlParameters.highThreshold,
                         mConfig.wheelVelocityControlParameters.acceleration);

    dump += INDENT2 "PointerGesture:\n";
    dump += INDENT3 "Enabled: " + constToString(mConfig.pointerGesturesEnabled) + "\n";

    dump += INDENT3 "Viewports:\n";
    mConfig.dump(dump);
}

void InputReader::monitor() {
    // Acquire and release the lock to ensure that the reader has not deadlocked.
    std::unique_lock<std::mutex> lock(mLock);
    mEventHub->wake();
    mReaderIsAliveCondition.wait(lock);
    // Check the EventHub
    mEventHub->monitor();
}

// --- InputReader::ContextImpl ---

InputReader::ContextImpl::ContextImpl(InputReader* reader)
      : mReader(reader), mIdGenerator(IdGenerator::Source::INPUT_READER) {}

std::string InputReader::ContextImpl::dump() {
    std::string dump;
    mReader->dumpLocked(dump);
    return dump;
}

void InputReader::ContextImpl::updateGlobalMetaState() {
    // lock is already held by the input loop
    mReader->updateGlobalMetaStateLocked();
}

int32_t InputReader::ContextImpl::getGlobalMetaState() {
    // lock is already held by the input loop
    return mReader->getGlobalMetaStateLocked();
}

void InputReader::ContextImpl::updateLedMetaState(int32_t metaState) {
    // lock is already held by the input loop
    mReader->updateLedMetaStateLocked(metaState);
}

int32_t InputReader::ContextImpl::getLedMetaState() {
    // lock is already held by the input loop
    return mReader->getLedMetaStateLocked();
}

void InputReader::ContextImpl::setPreventingTouchpadTaps(bool prevent) {
    // lock is already held by the input loop
    mReader->mPreventingTouchpadTaps = prevent;
}

bool InputReader::ContextImpl::isPreventingTouchpadTaps() {
    // lock is already held by the input loop
    return mReader->mPreventingTouchpadTaps;
}

void InputReader::ContextImpl::setLastKeyDownTimestamp(nsecs_t when) {
    mReader->mLastKeyDownTimestamp = when;
}

nsecs_t InputReader::ContextImpl::getLastKeyDownTimestamp() {
    return mReader->mLastKeyDownTimestamp;
}

int32_t InputReader::ContextImpl::getSwitchState(int32_t switchCode) const {
    return mReader->getStateLocked(/*deviceId=*/-1, AINPUT_SOURCE_ANY, switchCode,
                                   &InputDevice::getSwitchState);
}

void InputReader::ContextImpl::disableVirtualKeysUntil(nsecs_t time) {
    // lock is already held by the input loop
    mReader->disableVirtualKeysUntilLocked(time);
}

bool InputReader::ContextImpl::shouldDropVirtualKey(nsecs_t now, int32_t keyCode,
                                                    int32_t scanCode) {
    // lock is already held by the input loop
    return mReader->shouldDropVirtualKeyLocked(now, keyCode, scanCode);
}

void InputReader::ContextImpl::requestTimeoutAtTime(nsecs_t when) {
    // lock is already held by the input loop
    mReader->requestTimeoutAtTimeLocked(when);
}

int32_t InputReader::ContextImpl::bumpGeneration() {
    // lock is already held by the input loop
    return mReader->bumpGenerationLocked();
}

void InputReader::ContextImpl::getExternalStylusDevices(std::vector<InputDeviceInfo>& outDevices) {
    // lock is already held by whatever called refreshConfigurationLocked
    mReader->getExternalStylusDevicesLocked(outDevices);
}

std::list<NotifyArgs> InputReader::ContextImpl::dispatchExternalStylusState(
        const StylusState& state) {
    return mReader->dispatchExternalStylusStateLocked(state);
}

InputReaderPolicyInterface* InputReader::ContextImpl::getPolicy() {
    return mReader->mPolicy.get();
}

EventHubInterface* InputReader::ContextImpl::getEventHub() {
    return mReader->mEventHub.get();
}

int32_t InputReader::ContextImpl::getNextId() const {
    return mIdGenerator.nextId();
}

KeyboardClassifier& InputReader::ContextImpl::getKeyboardClassifier() {
    return *mReader->mKeyboardClassifier;
}

#if defined(__ANDROID__)
void InputReader::onShmBinderDied(void* cookie) {
    auto* holder = static_cast<std::shared_ptr<ShmDeathCookie>*>(cookie);
    if (holder == nullptr || *holder == nullptr) {
        return;
    }
    ShmDeathCookie& state = **holder;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.reader != nullptr) {
        state.reader->mShmBinderDied.store(true, std::memory_order_release);
        state.reader->mEventHub->wake();
    }
}

void InputReader::onShmBinderUnlinked(void* cookie) {
    delete static_cast<std::shared_ptr<ShmDeathCookie>*>(cookie);
}

void InputReader::maybeAttachShmLocked(nsecs_t now) {
    if (mShmActive.load(std::memory_order_acquire)) {
        return;
    }
    if (mShmNextAttachAttemptTime > now) {
        return;
    }

    const std::string backend = android::base::GetProperty(kThpBackendProp, "");
    if (backend != kThpBackendOss) {
        mShmNextAttachAttemptTime = 0;
        return;
    }

    auto scheduleRetry = [this, now]() REQUIRES(mLock) {
        mShmNextAttachAttemptTime = now + mShmAttachBackoffNs;
        mShmAttachBackoffNs = std::min(mShmAttachBackoffNs * 2, kShmMaxBackoffNs);
    };

    ndk::SpAIBinder binder(AServiceManager_checkService(kThpShmServiceName));
    if (binder.get() == nullptr) {
        scheduleRetry();
        return;
    }

    std::shared_ptr<aidl::vendor::yasvara::touch::ITouchShm> service =
            aidl::vendor::yasvara::touch::ITouchShm::fromBinder(binder);
    if (service == nullptr) {
        ALOGW("THP SHM: failed to wrap ITouchShm binder");
        scheduleRetry();
        return;
    }

    ndk::SpAIBinder clientToken(AIBinder_new(getShmClientTokenClass(), nullptr));
    if (clientToken.get() == nullptr) {
        ALOGW("THP SHM: failed to allocate local client token binder");
        scheduleRetry();
        return;
    }

    aidl::vendor::yasvara::touch::TouchShmChannel channel;
    const ndk::ScopedAStatus status = service->attachConsumer(/*touchId=*/0, clientToken, &channel);
    if (!status.isOk()) {
        ALOGW("THP SHM: attachConsumer failed: %s", status.getDescription().c_str());
        scheduleRetry();
        return;
    }

    const int ringFd = channel.ringMemfd.get();
    const int notifyFd = channel.notifyEventfd.get();
    if (ringFd < 0 || notifyFd < 0 || channel.ringSizeBytes <= 0) {
        ALOGW("THP SHM: invalid channel metadata (ringFd=%d, notifyFd=%d, bytes=%d)", ringFd,
              notifyFd, channel.ringSizeBytes);
        (void)service->detachConsumer(/*touchId=*/0, clientToken);
        scheduleRetry();
        return;
    }

    const size_t ringSize = static_cast<size_t>(channel.ringSizeBytes);
    void* mapped = ::mmap(nullptr, ringSize, PROT_READ | PROT_WRITE, MAP_SHARED, ringFd, 0);
    if (mapped == MAP_FAILED) {
        ALOGW("THP SHM: mmap(%zu) failed: errno=%d", ringSize, errno);
        (void)service->detachConsumer(/*touchId=*/0, clientToken);
        scheduleRetry();
        return;
    }

    auto* ringPtr = static_cast<uint8_t*>(mapped);
    if (!thp_shm_is_valid(ringPtr)) {
        ALOGW("THP SHM: mapped ring failed ABI validation");
        ::munmap(mapped, ringSize);
        (void)service->detachConsumer(/*touchId=*/0, clientToken);
        scheduleRetry();
        return;
    }

    if (mEventHub->registerShmEventFd(notifyFd) != OK) {
        ALOGW("THP SHM: failed to register notifyEventfd %d with EventHub", notifyFd);
        ::munmap(mapped, ringSize);
        (void)service->detachConsumer(/*touchId=*/0, clientToken);
        scheduleRetry();
        return;
    }

    ndk::ScopedAIBinder_DeathRecipient deathRecipient(
            AIBinder_DeathRecipient_new(&InputReader::onShmBinderDied));
    AIBinder_DeathRecipient_setOnUnlinked(deathRecipient.get(), &InputReader::onShmBinderUnlinked);
    auto deathCookie = std::make_shared<ShmDeathCookie>(this);
    auto* rawCookie = new std::shared_ptr<ShmDeathCookie>(deathCookie);
    const binder_status_t linkStatus =
            AIBinder_linkToDeath(binder.get(), deathRecipient.get(), rawCookie);
    if (linkStatus != STATUS_OK) {
        ALOGW("THP SHM: AIBinder_linkToDeath failed (status=%d)", linkStatus);
        delete rawCookie;
        rawCookie = nullptr;
        deathCookie.reset();
    }

    mShmService = std::move(service);
    mShmClientToken = std::move(clientToken);
    mShmDeathRecipient = std::move(deathRecipient);
    mShmDeathCookie = std::move(deathCookie);
    mShmDeathRawCookie = rawCookie;
    mShmRingMemfd = std::move(channel.ringMemfd);
    mShmNotifyEventfd = std::move(channel.notifyEventfd);
    mShmRingPtr = ringPtr;
    mShmRingSizeBytes = ringSize;
    mShmMaxX = channel.maxX;
    mShmMaxY = channel.maxY;
    mShmAttachBackoffNs = kShmInitialBackoffNs;
    mShmNextAttachAttemptTime = 0;
    mShmBinderDied.store(false, std::memory_order_release);
    mShmActive.store(true, std::memory_order_release);

    ALOGI("THP SHM: attached (bytes=%zu, max=%dx%d, rate=%dHz, gen=%d)", mShmRingSizeBytes,
          mShmMaxX, mShmMaxY, channel.targetRateHz, channel.generation);
}

void InputReader::detachShmLocked(bool binderDied) {
    mShmActive.store(false, std::memory_order_release);

    if (mShmDeathCookie != nullptr) {
        std::lock_guard<std::mutex> cookieLock(mShmDeathCookie->mutex);
        mShmDeathCookie->reader = nullptr;
    }

    if (mShmNotifyEventfd.get() >= 0) {
        mEventHub->unregisterShmEventFd(mShmNotifyEventfd.get());
    }

    if (mShmService != nullptr) {
        if (mShmDeathRecipient.get() != nullptr && mShmDeathRawCookie != nullptr) {
            AIBinder_unlinkToDeath(mShmService->asBinder().get(), mShmDeathRecipient.get(),
                                   mShmDeathRawCookie);
        }
        if (!binderDied && mShmClientToken.get() != nullptr) {
            (void)mShmService->detachConsumer(/*touchId=*/0, mShmClientToken);
        }
    }

    if (mShmRingPtr != nullptr && mShmRingSizeBytes > 0) {
        thp_shm_set_sleeping(mShmRingPtr, false);
        ::munmap(mShmRingPtr, mShmRingSizeBytes);
    }

    mShmRingPtr = nullptr;
    mShmRingSizeBytes = 0;
    mShmMaxX = 0;
    mShmMaxY = 0;
    mShmRingMemfd.set(-1);
    mShmNotifyEventfd.set(-1);
    mShmDeathRawCookie = nullptr;
    mShmDeathCookie.reset();
    mShmDeathRecipient.set(nullptr);
    mShmClientToken.set(nullptr);
    mShmService.reset();
    mShmActivePointers.clear();
    mShmDownTime = 0;
}

void InputReader::handleShmDisconnectLocked(nsecs_t now, bool binderDied) {
    ALOGW("THP SHM: disconnecting (binderDied=%d); falling back to evdev", binderDied ? 1 : 0);

    if (!mShmActivePointers.empty()) {
        const std::optional<DisplayViewport> viewport =
                mConfig.getDisplayViewportByType(ViewportType::INTERNAL);
        const ui::LogicalDisplayId displayId =
                viewport ? viewport->displayId : ui::LogicalDisplayId::DEFAULT;
        emitShmMotionLocked(now, now, AMOTION_EVENT_ACTION_CANCEL, /*policyFlags=*/{}, displayId,
                            1.0f, 1.0f);
    }

    detachShmLocked(binderDied);
    mShmNextAttachAttemptTime = now + mShmAttachBackoffNs;
    mShmAttachBackoffNs = std::min(mShmAttachBackoffNs * 2, kShmMaxBackoffNs);
}

void InputReader::emitShmMotionLocked(nsecs_t eventTime, nsecs_t readTime, int32_t action,
                                      ftl::Flags<PolicyFlag> policyFlags,
                                      ui::LogicalDisplayId displayId, float xPrecision,
                                      float yPrecision) {
    if (mShmActivePointers.empty()) {
        return;
    }

    std::vector<PointerProperties> props;
    std::vector<PointerCoords> coords;
    props.reserve(mShmActivePointers.size());
    coords.reserve(mShmActivePointers.size());
    for (const auto& [pointerId, state] : mShmActivePointers) {
        (void)pointerId;
        props.push_back(state.properties);
        coords.push_back(state.coords);
    }

    mPendingArgs.emplace_back(NotifyMotionArgs{
            mContext.getNextId(),
            eventTime,
            readTime,
            mShmTouchDeviceId,
            AINPUT_SOURCE_TOUCHSCREEN,
            displayId,
            policyFlags,
            action,
            /*actionButton=*/0,
            /*flags=*/{},
            mGlobalMetaState,
            /*buttonState=*/0,
            MotionClassification::NONE,
            static_cast<uint32_t>(props.size()),
            props.data(),
            coords.data(),
            xPrecision,
            yPrecision,
            AMOTION_EVENT_INVALID_CURSOR_POSITION,
            AMOTION_EVENT_INVALID_CURSOR_POSITION,
            mShmDownTime,
            /*videoFrames=*/{},
    });
}

void InputReader::drainShmEventsLocked(nsecs_t now) {
    if (mShmRingPtr == nullptr) {
        return;
    }

    thp_shm_update_heartbeat(mShmRingPtr, static_cast<uint64_t>(now));

    const std::optional<DisplayViewport> viewport =
            mConfig.getDisplayViewportByType(ViewportType::INTERNAL);
    ui::LogicalDisplayId displayId = ui::LogicalDisplayId::DEFAULT;
    ShmAffineTransform tf{
            .a = 1.0f,
            .b = 0.0f,
            .tx = 0.0f,
            .c = 0.0f,
            .d = 1.0f,
            .ty = 0.0f,
            .min_x = 0.0f,
            .max_x = 1279.0f,
            .min_y = 0.0f,
            .max_y = 2771.0f,
    };
    float xPrecision = 1.0f;
    float yPrecision = 1.0f;

    if (viewport && viewport->deviceWidth > 0 && viewport->deviceHeight > 0) {
        displayId = viewport->displayId;
        constexpr auto isRotated = [](const ui::Transform::RotationFlags& rot) {
            return rot == ui::Transform::ROT_90 || rot == ui::Transform::ROT_270;
        };
        const auto viewportRotation = ui::Transform::toRotationFlags(-viewport->orientation);
        const int32_t rawW = mShmMaxX > 0 ? (mShmMaxX + 1) : viewport->deviceWidth;
        const int32_t rawH = mShmMaxY > 0 ? (mShmMaxY + 1) : viewport->deviceHeight;
        const ui::Size rotatedRawSize =
                isRotated(viewportRotation) ? ui::Size{rawH, rawW} : ui::Size{rawW, rawH};
        const auto rotateInRaw = ui::Transform(viewportRotation, rotatedRawSize.width - 1,
                                               rotatedRawSize.height - 1);
        ui::Transform scaleRawToDisplay;
        const float xScale = static_cast<float>(viewport->deviceWidth) / rotatedRawSize.width;
        const float yScale = static_cast<float>(viewport->deviceHeight) / rotatedRawSize.height;
        scaleRawToDisplay.set(xScale, 0.0f, 0.0f, yScale);
        const auto undoRotateInDisplay =
                ui::Transform(viewportRotation, viewport->deviceWidth, viewport->deviceHeight)
                        .inverse();
        const ui::Transform rawToDisplay = undoRotateInDisplay * (scaleRawToDisplay * rotateInRaw);

        const float displayW = static_cast<float>(
                isRotated(viewportRotation) ? viewport->deviceHeight : viewport->deviceWidth);
        const float displayH = static_cast<float>(
                isRotated(viewportRotation) ? viewport->deviceWidth : viewport->deviceHeight);
        tf = ShmAffineTransform{
                .a = rawToDisplay[0][0],
                .b = rawToDisplay[1][0],
                .tx = rawToDisplay[2][0],
                .c = rawToDisplay[0][1],
                .d = rawToDisplay[1][1],
                .ty = rawToDisplay[2][1],
                .min_x = 0.0f,
                .max_x = std::max(0.0f, displayW - 1.0f),
                .min_y = 0.0f,
                .max_y = std::max(0.0f, displayH - 1.0f),
        };
        const float orientedScaleX = rawToDisplay.getScaleX();
        const float orientedScaleY = rawToDisplay.getScaleY();
        if (orientedScaleX > 0.0f) {
            xPrecision = 1.0f / orientedScaleX;
        }
        if (orientedScaleY > 0.0f) {
            yPrecision = 1.0f / orientedScaleY;
        }
    }

    auto findPointerIndex = [this](int32_t targetId) REQUIRES(mLock) -> int32_t {
        int32_t idx = 0;
        for (const auto& [pointerId, state] : mShmActivePointers) {
            (void)state;
            if (pointerId == targetId) {
                return idx;
            }
            ++idx;
        }
        return -1;
    };

    auto isPureMoveFrame = [this](const ShmTouchFrameOut& fr) REQUIRES(mLock) -> bool {
        const size_t cnt = std::min<size_t>(fr.count, fr.points.size());
        if (cnt == 0) {
            return false;
        }
        for (size_t i = 0; i < cnt; ++i) {
            if (fr.points[i].action != kThpShmActionMove) {
                return false;
            }
            if (mShmActivePointers.find(static_cast<int32_t>(fr.points[i].slot)) ==
                mShmActivePointers.end()) {
                return false;
            }
        }
        return true;
    };

    std::array<ShmTouchFrameOut, kShmDrainBatchSize> batch{};
    for (;;) {
        const size_t nFrames = thp_shm_drain_batch(
                mShmRingPtr, tf, rust::Slice<ShmTouchFrameOut>(batch.data(), batch.size()));
        if (nFrames == 0) {
            break;
        }

        bool pendingMoveDirty = false;
        for (size_t f = 0; f < nFrames; ++f) {
            const ShmTouchFrameOut& frame = batch[f];
            const nsecs_t eventTime =
                    frame.ts_ns > 0 ? static_cast<nsecs_t>(frame.ts_ns) : now;
            const size_t ptCount = std::min<size_t>(frame.count, frame.points.size());

            bool hasCancel = false;
            for (size_t p = 0; p < ptCount; ++p) {
                if (frame.points[p].action == kThpShmActionCancel) {
                    hasCancel = true;
                    break;
                }
            }
            if (hasCancel) {
                if (!mShmActivePointers.empty()) {
                    emitShmMotionLocked(eventTime, now, AMOTION_EVENT_ACTION_CANCEL,
                                        /*policyFlags=*/{}, displayId, xPrecision, yPrecision);
                    mShmActivePointers.clear();
                    mShmDownTime = 0;
                    pendingMoveDirty = false;
                }
                continue;
            }

            // 1. Process UP transitions first.
            for (size_t p = 0; p < ptCount; ++p) {
                const ShmTouchPointOut& pt = frame.points[p];
                if (pt.action != kThpShmActionUp) {
                    continue;
                }
                const int32_t pointerId = static_cast<int32_t>(pt.slot);
                auto it = mShmActivePointers.find(pointerId);
                if (it == mShmActivePointers.end()) {
                    continue;
                }
                it->second.properties = makeShmPointerProperties(pt);
                it->second.coords = makeShmPointerCoords(pt);

                if (mShmActivePointers.size() == 1) {
                    emitShmMotionLocked(eventTime, now, AMOTION_EVENT_ACTION_UP,
                                        /*policyFlags=*/{}, displayId, xPrecision, yPrecision);
                    mShmActivePointers.erase(it);
                    mShmDownTime = 0;
                } else {
                    const int32_t pointerIdx = findPointerIndex(pointerId);
                    const int32_t action = AMOTION_EVENT_ACTION_POINTER_UP |
                            (pointerIdx << AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
                    emitShmMotionLocked(eventTime, now, action, /*policyFlags=*/{}, displayId,
                                        xPrecision, yPrecision);
                    mShmActivePointers.erase(it);
                }
                pendingMoveDirty = false;
            }

            // 2. Process MOVE updates for already-active pointers.
            bool anyMove = false;
            bool anyCoordChanged = false;
            for (size_t p = 0; p < ptCount; ++p) {
                const ShmTouchPointOut& pt = frame.points[p];
                if (pt.action != kThpShmActionMove) {
                    continue;
                }
                const int32_t pointerId = static_cast<int32_t>(pt.slot);
                auto it = mShmActivePointers.find(pointerId);
                if (it != mShmActivePointers.end()) {
                    const float prevX = it->second.coords.getX();
                    const float prevY = it->second.coords.getY();
                    it->second.properties = makeShmPointerProperties(pt);
                    it->second.coords = makeShmPointerCoords(pt);
                    if (it->second.coords.getX() != prevX ||
                        it->second.coords.getY() != prevY) {
                        anyCoordChanged = true;
                    }
                    anyMove = true;
                }
            }
            if (anyMove && anyCoordChanged) {
                pendingMoveDirty = true;
            }

            // 3. Process DOWN transitions (and unseen MOVE contacts to preserve gesture integrity).
            for (size_t p = 0; p < ptCount; ++p) {
                const ShmTouchPointOut& pt = frame.points[p];
                if (pt.action != kThpShmActionDown && pt.action != kThpShmActionMove) {
                    continue;
                }
                const int32_t pointerId = static_cast<int32_t>(pt.slot);
                if (mShmActivePointers.find(pointerId) != mShmActivePointers.end()) {
                    continue;
                }
                mShmActivePointers.emplace(pointerId,
                                           ShmPointerState{
                                                   .properties = makeShmPointerProperties(pt),
                                                   .coords = makeShmPointerCoords(pt),
                                           });
                if (mShmActivePointers.size() == 1) {
                    mShmDownTime = eventTime;
                    // Match TouchInputMapper for internal touchscreens (IsExternal == false):
                    // do not set PolicyFlag::WAKE, otherwise incidental touches during screen-off
                    // trigger WAKE_REASON_WAKE_MOTION and wake back into the lockscreen.
                    emitShmMotionLocked(eventTime, now, AMOTION_EVENT_ACTION_DOWN,
                                        /*policyFlags=*/{}, displayId, xPrecision, yPrecision);
                } else {
                    const int32_t pointerIdx = findPointerIndex(pointerId);
                    const int32_t action = AMOTION_EVENT_ACTION_POINTER_DOWN |
                            (pointerIdx << AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
                    emitShmMotionLocked(eventTime, now, action, /*policyFlags=*/{}, displayId,
                                        xPrecision, yPrecision);
                }
                pendingMoveDirty = false;
            }

            // 4. Emit batched MOVE for all active pointers only when coordinates actually moved,
            // and coalesce superseded pure-MOVE frames when a 16K burst backs up > 4 frames.
            const bool coalesceMove =
                    (nFrames > 4) && (f + 1 < nFrames) && isPureMoveFrame(batch[f + 1]);
            if (pendingMoveDirty && !mShmActivePointers.empty() && !coalesceMove) {
                emitShmMotionLocked(eventTime, now, AMOTION_EVENT_ACTION_MOVE, /*policyFlags=*/{},
                                    displayId, xPrecision, yPrecision);
                pendingMoveDirty = false;
            }
        }

        if (nFrames < batch.size()) {
            break;
        }
    }
}
#endif

} // namespace android
