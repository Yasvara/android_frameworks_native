/*
 * Copyright 2022 The Android Open Source Project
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

#include "FrameRateOverrideMappings.h"
#include <common/FlagManager.h>

namespace android::scheduler {
using FrameRateOverride = DisplayEventReceiver::Event::FrameRateOverride;

FrameRateOverrideMappings::FrameRateOverrideMappings() : mMappings(sf_rs_rate_mappings_new()) {}
FrameRateOverrideMappings::~FrameRateOverrideMappings() = default;

size_t FrameRateOverrideMappings::maxOverridesCount() const {
    return sf_rs_rate_mappings_max_count(mMappings.get());
}

std::optional<Fps> FrameRateOverrideMappings::getFrameRateOverrideForUid(
        uid_t uid, bool supportsFrameRateOverrideByContent) const {
    std::lock_guard lock(mFrameRateOverridesLock);
    float hz = 0.f;
    if (sf_rs_rate_mappings_get(mMappings.get(), static_cast<uint32_t>(uid),
                                supportsFrameRateOverrideByContent, &hz)) {
        return Fps::fromValue(hz);
    }
    return std::nullopt;
}

std::vector<FrameRateOverride> FrameRateOverrideMappings::getAllFrameRateOverrides(
        bool supportsFrameRateOverrideByContent) {
    std::lock_guard lock(mFrameRateOverridesLock);

    const size_t maxCount = maxOverridesCount() * 2;
    std::vector<SfUidFloatEntry> tmp(maxCount);
    const size_t count = sf_rs_rate_mappings_export_all(
            mMappings.get(), supportsFrameRateOverrideByContent, tmp.data(), tmp.size());
    std::vector<FrameRateOverride> overrides;
    overrides.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        overrides.emplace_back(FrameRateOverride{static_cast<uid_t>(tmp[i].uid), tmp[i].value});
    }
    return overrides;
}

void FrameRateOverrideMappings::dump(utils::Dumper& dumper) const {
    using namespace std::string_view_literals;

    std::lock_guard lock(mFrameRateOverridesLock);

    const bool hasOverrides = maxOverridesCount() > 0;
    dumper.dump("FrameRateOverrides"sv, hasOverrides ? ""sv : "none"sv);

    if (!hasOverrides) return;

    dumpTable(dumper, "setFrameRate"sv, /*backdoor=*/false);
    dumpTable(dumper, "Backdoor"sv, /*backdoor=*/true);
}

void FrameRateOverrideMappings::dumpTable(utils::Dumper& dumper, std::string_view name,
                                          bool backdoor) const {
    const size_t cap = maxOverridesCount();
    if (cap == 0) return;
    std::vector<SfUidFloatEntry> tmp(cap);
    const size_t count =
            sf_rs_rate_mappings_export_table(mMappings.get(), backdoor, tmp.data(), tmp.size());
    if (count == 0) return;

    utils::Dumper::Indent indent(dumper);
    dumper.dump(name);
    {
        utils::Dumper::Indent indent(dumper);
        for (size_t i = 0; i < count; ++i) {
            using namespace std::string_view_literals;
            dumper.dump("(uid, frameRate)"sv, static_cast<uid_t>(tmp[i].uid),
                        Fps::fromValue(tmp[i].value));
        }
    }
}

bool FrameRateOverrideMappings::updateFrameRateOverridesByContent(
        const UidToFrameRateOverride& frameRateOverrides) {
    std::lock_guard lock(mFrameRateOverridesLock);
    std::vector<SfUidFloatEntry> flat;
    flat.reserve(frameRateOverrides.size());
    for (const auto& [uid, fps] : frameRateOverrides) {
        flat.push_back(SfUidFloatEntry{static_cast<uint32_t>(uid), fps.getValue()});
    }
    return sf_rs_rate_mappings_update_content(mMappings.get(), flat.data(), flat.size());
}

void FrameRateOverrideMappings::setPreferredRefreshRateForUid(FrameRateOverride frameRateOverride) {
    std::lock_guard lock(mFrameRateOverridesLock);
    sf_rs_rate_mappings_set_backdoor(mMappings.get(), static_cast<uint32_t>(frameRateOverride.uid),
                                     frameRateOverride.frameRateHz);
}
} // namespace android::scheduler
