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

#include "AnrTracker.h"

#include <inputflinger_hotpath_rs.h>
#include <utility>

namespace android::inputdispatcher {

AnrTracker::AnrTracker() : mTable(inputflinger_rs_anr_new()) {
    mTokenRefs.reserve(8);
}

AnrTracker::~AnrTracker() {
    inputflinger_rs_anr_free(mTable);
}

AnrTracker::AnrTracker(AnrTracker&& other) noexcept
      : mTable(std::exchange(other.mTable, nullptr)), mTokenRefs(std::move(other.mTokenRefs)) {}

AnrTracker& AnrTracker::operator=(AnrTracker&& other) noexcept {
    if (this != &other) {
        inputflinger_rs_anr_free(mTable);
        mTable = std::exchange(other.mTable, nullptr);
        mTokenRefs = std::move(other.mTokenRefs);
    }
    return *this;
}

void AnrTracker::insert(nsecs_t timeoutTime, nsecs_t preAnrTime, sp<IBinder> token) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(token.get());
    bool found = false;
    for (TokenRef& ref : mTokenRefs) {
        if (ref.raw == raw) {
            ref.anrCount += 1;
            ref.preCount += 1;
            found = true;
            break;
        }
    }
    if (!found) {
        mTokenRefs.push_back(
                TokenRef{.raw = raw, .strong = std::move(token), .anrCount = 1, .preCount = 1});
    }
    inputflinger_rs_anr_insert(mTable, timeoutTime, preAnrTime, raw);
}

void AnrTracker::erase(nsecs_t timeoutTime, const sp<IBinder>& token) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(token.get());
    if (!inputflinger_rs_anr_erase(mTable, timeoutTime, raw)) {
        return;
    }
    for (size_t i = 0; i < mTokenRefs.size(); ++i) {
        if (mTokenRefs[i].raw == raw) {
            if (mTokenRefs[i].anrCount > 0) mTokenRefs[i].anrCount -= 1;
            if (mTokenRefs[i].preCount > 0) mTokenRefs[i].preCount -= 1;
            if (mTokenRefs[i].anrCount == 0 && mTokenRefs[i].preCount == 0) {
                mTokenRefs[i] = std::move(mTokenRefs.back());
                mTokenRefs.pop_back();
            }
            return;
        }
    }
}

void AnrTracker::eraseToken(const sp<IBinder>& token) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(token.get());
    if (inputflinger_rs_anr_erase_token(mTable, raw) == 0) {
        return;
    }
    for (size_t i = 0; i < mTokenRefs.size(); ++i) {
        if (mTokenRefs[i].raw == raw) {
            mTokenRefs[i] = std::move(mTokenRefs.back());
            mTokenRefs.pop_back();
            return;
        }
    }
}

bool AnrTracker::empty() const {
    return inputflinger_rs_anr_empty(mTable);
}

nsecs_t AnrTracker::firstTimeout() const {
    return inputflinger_rs_anr_first_timeout(mTable);
}

const sp<IBinder>& AnrTracker::firstToken() const {
    const uintptr_t raw = inputflinger_rs_anr_first_token(mTable);
    for (const TokenRef& ref : mTokenRefs) {
        if (ref.raw == raw) {
            return ref.strong;
        }
    }
    static const sp<IBinder> kNullToken;
    return kNullToken;
}

void AnrTracker::clear() {
    inputflinger_rs_anr_clear(mTable);
    mTokenRefs.clear();
}

nsecs_t AnrTracker::firstPreAnrTimeout() const {
    return inputflinger_rs_anr_first_pre_anr_timeout(mTable);
}

sp<IBinder> AnrTracker::popNextPreAnr() {
    const uintptr_t raw = inputflinger_rs_anr_pop_next_pre_anr(mTable);
    if (raw == 0) {
        return nullptr;
    }
    for (size_t i = 0; i < mTokenRefs.size(); ++i) {
        if (mTokenRefs[i].raw == raw) {
            sp<IBinder> res = mTokenRefs[i].strong;
            mTokenRefs[i].preCount = 0;
            if (mTokenRefs[i].anrCount == 0) {
                mTokenRefs[i] = std::move(mTokenRefs.back());
                mTokenRefs.pop_back();
            }
            return res;
        }
    }
    return nullptr;
}

} // namespace android::inputdispatcher
