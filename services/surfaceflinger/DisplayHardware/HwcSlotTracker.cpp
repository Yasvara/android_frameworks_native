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

#include <ui/GraphicBuffer.h>

#include <cstdint>

#include "HwcSlotTracker.h"

namespace android {

HwcSlotTracker::HwcSlotTracker(uint32_t maxCapacity)
      : mSlotCache(sf_rs_hwc_slot_cache_new(maxCapacity)) {}

HwcSlotTracker::~HwcSlotTracker() {
    sf_rs_hwc_slot_cache_free(mSlotCache);
}

HwcSlotTracker::Slot HwcSlotTracker::getSlot(const sp<GraphicBuffer>& buffer) {
    const SfHwcSlotResult res = sf_rs_hwc_slot_cache_get_or_insert(mSlotCache, buffer->getId());
    return {res.requires_refresh, res.slot};
}

void HwcSlotTracker::remove(const sp<GraphicBuffer>& buffer) {
    sf_rs_hwc_slot_cache_remove(mSlotCache, buffer->getId());
}

} // namespace android
