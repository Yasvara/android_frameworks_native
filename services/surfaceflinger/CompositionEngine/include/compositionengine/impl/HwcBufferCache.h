/*
 * Copyright (C) 2017 The Android Open Source Project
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

#include <array>
#include <cstdint>

// TODO(b/129481165): remove the #pragma below and fix conversion issues
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wextra"

#include <gui/BufferQueue.h>

// TODO(b/129481165): remove the #pragma below and fix conversion issues
#pragma clang diagnostic pop // ignored "-Wconversion -Wextra"

#include <surfaceflinger_rs.h>
#include <utils/StrongPointer.h>

namespace android {

class GraphicBuffer;

namespace compositionengine::impl {

// The buffer cache returns both a slot and the buffer that should be sent to HWC. In cases
// where the buffer is already cached, the buffer is a nullptr and will not be sent to HWC as
// an optimization.
struct HwcSlotAndBuffer {
    uint32_t slot;
    sp<GraphicBuffer> buffer;
};

// Manages the slot assignments for buffers stored in Composer HAL's cache.
// Backed by a flat Rust + NEON128 `SfHwcSlotCache` (0 heap-node pointer chasing).
class HwcBufferCache {
private:
    static const constexpr size_t kMaxLayerBufferCount = BufferQueue::NUM_BUFFER_SLOTS;

public:
    // public for testing
    // Override buffers don't use the normal cache slots because we don't want them to evict client
    // buffers from the cache. We add an extra slot at the end for the override buffers.
    static const constexpr size_t kOverrideBufferSlot = kMaxLayerBufferCount;

    HwcBufferCache();
    ~HwcBufferCache();

    HwcBufferCache(const HwcBufferCache&) = delete;
    HwcBufferCache& operator=(const HwcBufferCache&) = delete;

    // Given a buffer, return the HWC cache slot and buffer to send to HWC.
    HwcSlotAndBuffer getHwcSlotAndBuffer(const sp<GraphicBuffer>& buffer);

    // Given a buffer, return the override HWC cache slot and buffer to send to HWC.
    HwcSlotAndBuffer getOverrideHwcSlotAndBuffer(const sp<GraphicBuffer>& buffer);

    // When a client process discards a buffer, it needs to be purged from the HWC cache.
    // Returns the slot number of the buffer, or UINT32_MAX if it wasn't found in the cache.
    uint32_t uncache(uint64_t graphicBufferId);

private:
    SfHwcSlotCache* mSlotCache = nullptr;
    std::array<sp<GraphicBuffer>, kMaxLayerBufferCount> mBuffers;
    sp<GraphicBuffer> mLastOverrideBuffer;
};

} // namespace compositionengine::impl
} // namespace android
