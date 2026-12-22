/*
 * Copyright 2024 The Android Open Source Project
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

#include "JankTracker.h"

#include <android/gui/IJankListener.h>
#include "BackgroundExecutor.h"

namespace android {

namespace {

constexpr size_t kJankDataBatchSize = 50;

SfJankDataPod toPod(const gui::JankData& d) {
    return SfJankDataPod{
            .frame_vsync_id = d.frameVsyncId,
            .jank_type_legacy = d.jankTypeLegacy,
            .jank_type = d.jankType,
            .frame_interval_ns = d.frameIntervalNs,
            .scheduled_app_frame_time_ns = d.scheduledAppFrameTimeNs,
            .actual_app_frame_time_ns = d.actualAppFrameTimeNs,
            .present_delay_ns = d.presentDelayNs,
            .actual_present_delta_ns = d.actualPresentDeltaNs,
            .jank_score = d.jankScore,
            .desired_present_time_ns = d.desiredPresentTimeNs,
            .present_time_ns = d.presentTimeNs,
    };
}

gui::JankData fromPod(const SfJankDataPod& p) {
    gui::JankData d;
    d.frameVsyncId = p.frame_vsync_id;
    d.jankTypeLegacy = p.jank_type_legacy;
    d.jankType = p.jank_type;
    d.frameIntervalNs = p.frame_interval_ns;
    d.scheduledAppFrameTimeNs = p.scheduled_app_frame_time_ns;
    d.actualAppFrameTimeNs = p.actual_app_frame_time_ns;
    d.presentDelayNs = p.present_delay_ns;
    d.actualPresentDeltaNs = p.actual_present_delta_ns;
    d.jankScore = p.jank_score;
    d.desiredPresentTimeNs = p.desired_present_time_ns;
    d.presentTimeNs = p.present_time_ns;
    return d;
}

} // anonymous namespace

std::atomic<size_t> JankTracker::sListenerCount(0);
std::atomic<bool> JankTracker::sCollectAllJankDataForTesting(false);

JankTracker::JankTracker() : mJankBatcher(sf_rs_jank_batcher_new(kJankDataBatchSize)) {}

JankTracker::~JankTracker() {
    sf_rs_jank_batcher_free(mJankBatcher);
}

void JankTracker::addJankListener(int32_t layerId, sp<IBinder> listener) {
    // Increment right away, so that if an onJankData call comes in before the background thread has
    // added this listener, it will not drop the data.
    sListenerCount++;

    BackgroundExecutor::getLowPriorityInstance().sendCallbacks(
            {[layerId, listener = std::move(listener)]() {
                JankTracker& tracker = getInstance();
                const std::lock_guard<std::mutex> _l(tracker.mLock);
                tracker.addJankListenerLocked(layerId, listener);
            }});
}

void JankTracker::flushJankData(int32_t layerId) {
    BackgroundExecutor::getLowPriorityInstance().sendCallbacks(
            {[layerId]() { getInstance().doFlushJankData(layerId); }});
}

void JankTracker::removeJankListener(int32_t layerId, sp<IBinder> listener, int64_t afterVsync) {
    BackgroundExecutor::getLowPriorityInstance().sendCallbacks(
            {[layerId, listener = std::move(listener), afterVsync]() {
                JankTracker& tracker = getInstance();
                const std::lock_guard<std::mutex> _l(tracker.mLock);
                tracker.markJankListenerForRemovalLocked(layerId, listener, afterVsync);
            }});
}

bool JankTracker::isCollectingJankData(int32_t layerId) {
    if (sCollectAllJankDataForTesting) {
        return true;
    }

    if (sListenerCount == 0) {
        return false;
    }

    JankTracker& tracker = getInstance();
    if (tracker.mLock.try_lock()) {
        bool hasListener = tracker.mJankListeners.contains(layerId);
        tracker.mLock.unlock();
        return hasListener;
    }

    return true;
}

void JankTracker::onJankData(int32_t layerId, gui::JankData data) {
    if (sListenerCount == 0) {
        return;
    }

    BackgroundExecutor::getLowPriorityInstance().sendCallbacks(
            {[layerId, data = std::move(data)]() {
                JankTracker& tracker = getInstance();

                tracker.mLock.lock();
                bool hasListeners = tracker.mJankListeners.count(layerId) > 0;
                tracker.mLock.unlock();

                if (!hasListeners && !sCollectAllJankDataForTesting) {
                    return;
                }

                const bool allowFlush = !sCollectAllJankDataForTesting;
                const SfJankDataPod pod = toPod(data);
                SfJankDataPod drained[kJankDataBatchSize];
                int64_t maxVsync = 0;
                size_t flushedCount = 0;

                {
                    const std::lock_guard<std::mutex> _l(tracker.mJankDataLock);
                    flushedCount = sf_rs_jank_batcher_push(tracker.mJankBatcher, layerId, &pod,
                                                           allowFlush, drained, kJankDataBatchSize,
                                                           &maxVsync);
                }

                if (flushedCount > 0) {
                    std::vector<gui::JankData> batch;
                    batch.reserve(flushedCount);
                    for (size_t i = 0; i < flushedCount; ++i) {
                        batch.emplace_back(fromPod(drained[i]));
                    }
                    tracker.dispatchJankData(layerId, std::move(batch), maxVsync);
                }
            }});
}

void JankTracker::addJankListenerLocked(int32_t layerId, sp<IBinder> listener) {
    auto range = mJankListeners.equal_range(layerId);
    for (auto it = range.first; it != range.second; it++) {
        if (it->second.mListener == listener) {
            // Undo the duplicate increment in addJankListener.
            sListenerCount--;
            return;
        }
    }

    mJankListeners.emplace(layerId, std::move(listener));
}

void JankTracker::doFlushJankData(int32_t layerId) {
    std::vector<gui::JankData> jankData;
    int64_t maxVsync = transferAvailableJankData(layerId, jankData);
    dispatchJankData(layerId, std::move(jankData), maxVsync);
}

void JankTracker::dispatchJankData(int32_t layerId, std::vector<gui::JankData>&& jankData,
                                   int64_t maxVsync) {
    std::vector<sp<IBinder>> toSend;

    mLock.lock();
    auto range = mJankListeners.equal_range(layerId);
    for (auto it = range.first; it != range.second;) {
        if (!jankData.empty()) {
            toSend.emplace_back(it->second.mListener);
        }

        int64_t removeAfter = it->second.mRemoveAfter;
        if (removeAfter != -1 && removeAfter <= maxVsync) {
            it = mJankListeners.erase(it);
            sListenerCount--;
        } else {
            it++;
        }
    }
    mLock.unlock();

    for (const auto& listener : toSend) {
        binder::Status status = interface_cast<gui::IJankListener>(listener)->onJankData(jankData);
        if (status.exceptionCode() == binder::Status::EX_NULL_POINTER) {
            // Remove any listeners, where the App side has gone away, without
            // deregistering.
            dropJankListener(layerId, listener);
        }
    }
}

void JankTracker::markJankListenerForRemovalLocked(int32_t layerId, sp<IBinder> listener,
                                                   int64_t afterVsync) {
    auto range = mJankListeners.equal_range(layerId);
    for (auto it = range.first; it != range.second; it++) {
        if (it->second.mListener == listener) {
            it->second.mRemoveAfter = std::max(static_cast<int64_t>(0), afterVsync);
            return;
        }
    }
}

int64_t JankTracker::transferAvailableJankData(int32_t layerId,
                                               std::vector<gui::JankData>& outJankData) {
    const std::lock_guard<std::mutex> _l(mJankDataLock);
    const size_t pending = sf_rs_jank_batcher_pending_len(mJankBatcher, layerId);
    if (pending == 0) {
        return 0;
    }

    int64_t maxVsync = 0;
    if (pending <= kJankDataBatchSize) {
        SfJankDataPod buf[kJankDataBatchSize];
        const size_t n = sf_rs_jank_batcher_drain(mJankBatcher, layerId, buf, pending, &maxVsync);
        outJankData.reserve(outJankData.size() + n);
        for (size_t i = 0; i < n; ++i) {
            outJankData.emplace_back(fromPod(buf[i]));
        }
    } else {
        std::vector<SfJankDataPod> buf(pending);
        const size_t n =
                sf_rs_jank_batcher_drain(mJankBatcher, layerId, buf.data(), pending, &maxVsync);
        outJankData.reserve(outJankData.size() + n);
        for (size_t i = 0; i < n; ++i) {
            outJankData.emplace_back(fromPod(buf[i]));
        }
    }
    return maxVsync;
}

void JankTracker::dropJankListener(int32_t layerId, sp<IBinder> listener) {
    const std::lock_guard<std::mutex> _l(mLock);
    auto range = mJankListeners.equal_range(layerId);
    for (auto it = range.first; it != range.second; it++) {
        if (it->second.mListener == listener) {
            mJankListeners.erase(it);
            sListenerCount--;
            return;
        }
    }
}

void JankTracker::clearAndStartCollectingAllJankDataForTesting() {
    BackgroundExecutor::getLowPriorityInstance().flushQueue();

    // Clear all past tracked jank data.
    JankTracker& tracker = getInstance();
    const std::lock_guard<std::mutex> _l(tracker.mJankDataLock);
    sf_rs_jank_batcher_clear(tracker.mJankBatcher);

    // Pretend there's at least one listener.
    sListenerCount++;
    sCollectAllJankDataForTesting = true;
}

std::vector<gui::JankData> JankTracker::getCollectedJankDataForTesting(int32_t layerId) {
    JankTracker& tracker = getInstance();
    const std::lock_guard<std::mutex> _l(tracker.mJankDataLock);

    std::vector<gui::JankData> result;
    const size_t pending = sf_rs_jank_batcher_pending_len(tracker.mJankBatcher, layerId);
    if (pending > 0) {
        std::vector<SfJankDataPod> buf(pending);
        int64_t maxVsync = 0;
        const size_t n = sf_rs_jank_batcher_drain(tracker.mJankBatcher, layerId, buf.data(),
                                                  pending, &maxVsync);
        result.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            result.emplace_back(fromPod(buf[i]));
            sf_rs_jank_batcher_push(tracker.mJankBatcher, layerId, &buf[i], false, nullptr, 0,
                                    nullptr);
        }
    }

    return result;
}

void JankTracker::clearAndStopCollectingAllJankDataForTesting() {
    // Undo startCollectingAllJankDataForTesting.
    sListenerCount--;
    sCollectAllJankDataForTesting = false;

    // Clear all tracked jank data.
    JankTracker& tracker = getInstance();
    const std::lock_guard<std::mutex> _l(tracker.mJankDataLock);
    sf_rs_jank_batcher_clear(tracker.mJankBatcher);
}

void JankTracker::resetForTesting() {
    BackgroundExecutor::getLowPriorityInstance().flushQueue();

    sCollectAllJankDataForTesting = false;

    JankTracker& tracker = getInstance();
    {
        const std::lock_guard<std::mutex> _l(tracker.mLock);
        tracker.mJankListeners.clear();
        sListenerCount = 0;
    }
    {
        const std::lock_guard<std::mutex> _l(tracker.mJankDataLock);
        sf_rs_jank_batcher_clear(tracker.mJankBatcher);
    }
}

} // namespace android
