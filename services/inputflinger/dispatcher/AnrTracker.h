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

#pragma once

#include <binder/IBinder.h>
#include <utils/Timers.h>
#include <cstdint>
#include <vector>

struct InputFlingerAnrTable;

namespace android::inputdispatcher {

/**
 * Keeps track of the times when each connection is going to ANR.
 * Provides the ability to quickly find the connection that is going to cause ANR next.
 */
class AnrTracker {
public:
    AnrTracker();
    ~AnrTracker();
    AnrTracker(const AnrTracker&) = delete;
    AnrTracker& operator=(const AnrTracker&) = delete;
    AnrTracker(AnrTracker&& other) noexcept;
    AnrTracker& operator=(AnrTracker&& other) noexcept;

    void insert(nsecs_t timeoutTime, nsecs_t preAnrTime, sp<IBinder> token);
    void erase(nsecs_t timeoutTime, const sp<IBinder>& token);
    void eraseToken(const sp<IBinder>& token);
    void clear();

    bool empty() const;
    // If empty() is false, return the time at which the next connection should cause an ANR
    // If empty() is true, return LLONG_MAX
    nsecs_t firstTimeout() const;
    // Return the token of the next connection that should cause an ANR.
    // Do not call this unless empty() is false, you will encounter undefined behaviour.
    const sp<IBinder>& firstToken() const;
    /**
     * Return the timeout of the next entry that will be returned by {@link popNextPreAnr}.
     * If there are no more entries to check, return LLONG_MAX.
     */
    nsecs_t firstPreAnrTimeout() const;

    /**
     * Return the token of the next entry whose timeout is within the pre-ANR window.
     *
     * Returns nullptr if there are no entries.
     */
    sp<IBinder> popNextPreAnr();

private:
    struct TokenRef {
        uintptr_t raw;
        sp<IBinder> strong;
        uint32_t anrCount;
        uint32_t preCount;
    };

    // Flat SoA NEON128 Rust table (zero per-event heap alloc/free).
    InputFlingerAnrTable* mTable;
    // Small flat ref-table keeping active connection sp<IBinder> alive (typically 1-4 entries).
    std::vector<TokenRef> mTokenRefs;
};

} // namespace android::inputdispatcher
