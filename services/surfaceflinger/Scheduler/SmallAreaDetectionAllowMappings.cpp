/*
 * Copyright 2023 The Android Open Source Project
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
#include <sys/types.h>

#include "SmallAreaDetectionAllowMappings.h"

namespace android::scheduler {
SmallAreaDetectionAllowMappings::SmallAreaDetectionAllowMappings()
      : mMap(sf_rs_uid_f32_map_new()) {}
SmallAreaDetectionAllowMappings::~SmallAreaDetectionAllowMappings() = default;

void SmallAreaDetectionAllowMappings::update(
        std::vector<std::pair<int32_t, float>>& appIdThresholdMappings) {
    std::lock_guard lock(mLock);
    std::vector<SfUidFloatEntry> flat;
    flat.reserve(appIdThresholdMappings.size());
    for (const auto& [appId, threshold] : appIdThresholdMappings) {
        flat.push_back(SfUidFloatEntry{static_cast<uint32_t>(appId), threshold});
    }
    sf_rs_uid_f32_map_replace_if_valid(mMap.get(), flat.data(), flat.size(), 0.0f, 1.0f);
}

void SmallAreaDetectionAllowMappings::setThresholdForAppId(int32_t appId, float threshold) {
    if (!isValidThreshold(threshold)) return;

    std::lock_guard lock(mLock);
    sf_rs_uid_f32_map_insert_if_absent(mMap.get(), static_cast<uint32_t>(appId), threshold);
}

std::optional<float> SmallAreaDetectionAllowMappings::getThresholdForAppId(int32_t appId) {
    std::lock_guard lock(mLock);
    float threshold = 0.f;
    if (sf_rs_uid_f32_map_get(mMap.get(), static_cast<uint32_t>(appId), &threshold)) {
        return threshold;
    }
    return std::nullopt;
}
} // namespace android::scheduler
