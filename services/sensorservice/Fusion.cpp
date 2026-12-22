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

#include "Fusion.h"
#include "sensorservice_fusion_rs.h"

namespace android {

Fusion::Fusion() : mRustFusion(ss_rs_fusion_new(FUSION_9AXIS)) {}

Fusion::~Fusion() {
    if (mRustFusion != nullptr) {
        ss_rs_fusion_free(mRustFusion);
        mRustFusion = nullptr;
    }
}

void Fusion::init(int mode) {
    if (mRustFusion != nullptr) {
        ss_rs_fusion_init(mRustFusion, mode);
    }
}

bool Fusion::hasEstimate() const {
    return (mRustFusion != nullptr) && ss_rs_fusion_has_estimate(mRustFusion);
}

void Fusion::handleGyro(const vec3_t& w, float dT) {
    if (mRustFusion != nullptr) {
        ss_rs_fusion_handle_gyro(mRustFusion, w.x, w.y, w.z, dT);
    }
}

status_t Fusion::handleAcc(const vec3_t& a, float dT) {
    if (mRustFusion == nullptr) {
        return BAD_VALUE;
    }
    return static_cast<status_t>(ss_rs_fusion_handle_acc(mRustFusion, a.x, a.y, a.z, dT));
}

status_t Fusion::handleMag(const vec3_t& m) {
    if (mRustFusion == nullptr) {
        return BAD_VALUE;
    }
    return static_cast<status_t>(ss_rs_fusion_handle_mag(mRustFusion, m.x, m.y, m.z));
}

vec4_t Fusion::getAttitude() const {
    float q[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (mRustFusion != nullptr) {
        ss_rs_fusion_get_attitude(mRustFusion, q);
    }
    vec4_t out;
    out.x = q[0];
    out.y = q[1];
    out.z = q[2];
    out.w = q[3];
    return out;
}

vec3_t Fusion::getBias() const {
    float b[3] = {0.0f, 0.0f, 0.0f};
    if (mRustFusion != nullptr) {
        ss_rs_fusion_get_bias(mRustFusion, b);
    }
    vec3_t out;
    out.x = b[0];
    out.y = b[1];
    out.z = b[2];
    return out;
}

mat33_t Fusion::getRotationMatrix() const {
    float m[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    if (mRustFusion != nullptr) {
        ss_rs_fusion_get_rotation_matrix(mRustFusion, m);
    }
    mat33_t R;
    for (size_t col = 0; col < 3; ++col) {
        for (size_t row = 0; row < 3; ++row) {
            R[col][row] = m[col * 3 + row];
        }
    }
    return R;
}

}; // namespace android
