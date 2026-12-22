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

#pragma once

#include <android-base/thread_annotations.h>
#include <gui/DisplayEventReceiver.h>
#include <scheduler/Fps.h>
#include <sys/types.h>
#include <map>
#include <memory>
#include <optional>
#include <surfaceflinger_rs.h>

#include "Utils/Dumper.h"

namespace android::scheduler {

class FrameRateOverrideMappings {
    using FrameRateOverride = DisplayEventReceiver::Event::FrameRateOverride;
    using UidToFrameRateOverride = std::map<uid_t, Fps>;

public:
    FrameRateOverrideMappings();
    ~FrameRateOverrideMappings();
    FrameRateOverrideMappings(const FrameRateOverrideMappings&) = delete;
    FrameRateOverrideMappings& operator=(const FrameRateOverrideMappings&) = delete;

    std::optional<Fps> getFrameRateOverrideForUid(uid_t uid,
                                                  bool supportsFrameRateOverrideByContent) const
            EXCLUDES(mFrameRateOverridesLock);
    std::vector<FrameRateOverride> getAllFrameRateOverrides(bool supportsFrameRateOverrideByContent)
            EXCLUDES(mFrameRateOverridesLock);
    bool updateFrameRateOverridesByContent(const UidToFrameRateOverride& frameRateOverrides)
            EXCLUDES(mFrameRateOverridesLock);
    void setPreferredRefreshRateForUid(FrameRateOverride frameRateOverride)
            EXCLUDES(mFrameRateOverridesLock);

    void dump(utils::Dumper&) const;

private:
    size_t maxOverridesCount() const REQUIRES(mFrameRateOverridesLock);
    void dumpTable(utils::Dumper&, std::string_view name, bool backdoor) const
            REQUIRES(mFrameRateOverridesLock);

    // The frame rate override lists need their own mutex as they are being read
    // by SurfaceFlinger, Scheduler and EventThread (as a callback) to prevent deadlocks
    mutable std::mutex mFrameRateOverridesLock;

    struct RustDeleter {
        void operator()(SfRateMappings* ptr) const { sf_rs_rate_mappings_free(ptr); }
    };
    std::unique_ptr<SfRateMappings, RustDeleter> mMappings GUARDED_BY(mFrameRateOverridesLock);
};

} // namespace android::scheduler
