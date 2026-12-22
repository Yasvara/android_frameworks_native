/*
 * Copyright (C) 2011 The Android Open Source Project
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

#ifndef ANDROID_FUSION_H
#define ANDROID_FUSION_H

#include <utils/Errors.h>

#include "quat.h"
#include "mat.h"
#include "vec.h"

struct SsRustFusion;

namespace android {

typedef mat<float, 3, 4> mat34_t;

enum FUSION_MODE {
    FUSION_9AXIS, // use accel gyro mag
    FUSION_NOMAG, // use accel gyro (game rotation, gravity)
    FUSION_NOGYRO, // use accel mag (geomag rotation)
    NUM_FUSION_MODE
};

class Fusion {
    SsRustFusion* mRustFusion;

public:
    Fusion();
    ~Fusion();
    Fusion(const Fusion&) = delete;
    Fusion& operator=(const Fusion&) = delete;

    void init(int mode = FUSION_9AXIS);
    void handleGyro(const vec3_t& w, float dT);
    status_t handleAcc(const vec3_t& a, float dT);
    status_t handleMag(const vec3_t& m);
    vec4_t getAttitude() const;
    vec3_t getBias() const;
    mat33_t getRotationMatrix() const;
    bool hasEstimate() const;
};

}; // namespace android

#endif // ANDROID_FUSION_H
