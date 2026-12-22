/*
 * Copyright 2025 The Android Open Source Project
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

#pragma once

#include <gui/BufferQueue.h>
#include <surfaceflinger_rs.h>
#include <ui/GraphicBuffer.h>

#include <cstdint>

namespace android {

/**
 * Maps GraphicBuffer ids to HWC slots.
 * Backed by a flat Rust + NEON128 `SfHwcSlotCache` (replaces LruCache + OnEntryRemoved).
 *
 * Not threadsafe.
 */
class HwcSlotTracker {
public:
    explicit HwcSlotTracker(uint32_t maxCapacity = BufferQueue::NUM_BUFFER_SLOTS);
    virtual ~HwcSlotTracker();

    HwcSlotTracker(const HwcSlotTracker&) = delete;
    HwcSlotTracker& operator=(const HwcSlotTracker&) = delete;

    struct Slot {
        bool requiresRefresh;
        uint32_t slot;
    };

    Slot getSlot(const sp<GraphicBuffer>& buffer);
    void remove(const sp<GraphicBuffer>& buffer);

private:
    SfHwcSlotCache* mSlotCache = nullptr;
};

} // namespace android
