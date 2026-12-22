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

#include <compositionengine/impl/HwcBufferCache.h>

#include <gui/BufferQueue.h>
#include <ui/GraphicBuffer.h>

namespace android::compositionengine::impl {

HwcBufferCache::HwcBufferCache() : mSlotCache(sf_rs_hwc_slot_cache_new(kMaxLayerBufferCount)) {}

HwcBufferCache::~HwcBufferCache() {
    sf_rs_hwc_slot_cache_free(mSlotCache);
}

HwcSlotAndBuffer HwcBufferCache::getHwcSlotAndBuffer(const sp<GraphicBuffer>& buffer) {
    const SfHwcSlotResult res = sf_rs_hwc_slot_cache_get_or_insert(mSlotCache, buffer->getId());
    if (!res.requires_refresh) {
        return {res.slot, nullptr};
    }
    if (res.slot < kMaxLayerBufferCount) {
        mBuffers[res.slot] = buffer;
    }
    return {res.slot, buffer};
}

HwcSlotAndBuffer HwcBufferCache::getOverrideHwcSlotAndBuffer(const sp<GraphicBuffer>& buffer) {
    if (buffer == mLastOverrideBuffer) {
        return {kOverrideBufferSlot, nullptr};
    }
    mLastOverrideBuffer = buffer;
    return {kOverrideBufferSlot, buffer};
}

uint32_t HwcBufferCache::uncache(uint64_t bufferId) {
    const uint32_t slot = sf_rs_hwc_slot_cache_remove(mSlotCache, bufferId);
    if (slot != UINT32_MAX) {
        if (slot < kMaxLayerBufferCount) {
            mBuffers[slot] = nullptr;
        }
        return slot;
    }
    if (mLastOverrideBuffer && bufferId == mLastOverrideBuffer->getId()) {
        mLastOverrideBuffer = nullptr;
        return kOverrideBufferSlot;
    }
    return UINT32_MAX;
}

} // namespace android::compositionengine::impl
