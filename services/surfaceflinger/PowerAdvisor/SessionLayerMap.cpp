/*
 * Copyright 2024 The Android Open Source Project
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

#include "SessionLayerMap.h"

namespace android::adpf {

void SessionLayerMap::notifySessionsDied(const std::vector<int32_t>& sessions) {
    if (!sessions.empty()) {
        sf_rs_session_layer_map_notify_sessions_died(mMap, sessions.data(), sessions.size());
    }
}

void SessionLayerMap::notifyLayersDied(const std::vector<int32_t>& layers) {
    if (!layers.empty()) {
        sf_rs_session_layer_map_notify_layers_died(mMap, layers.data(), layers.size());
    }
}

bool SessionLayerMap::bindSessionIDToLayers(const int32_t sessionId,
                                            std::vector<int32_t> layerIds) {
    return sf_rs_session_layer_map_bind(mMap, sessionId, layerIds.data(), layerIds.size());
}

std::vector<int32_t> SessionLayerMap::getAssociatedSessions(const int32_t layerId) const {
    const size_t len = sf_rs_session_layer_map_get_sessions_len(mMap, layerId);
    if (len == 0) {
        return {};
    }
    std::vector<int32_t> out(len);
    const size_t copied = sf_rs_session_layer_map_get_sessions(mMap, layerId, out.data(), len);
    out.resize(copied);
    return out;
}

bool SessionLayerMap::isLayerRelevant(const int32_t layerId) const {
    return sf_rs_session_layer_map_is_layer_relevant(mMap, layerId);
}

std::vector<int32_t> SessionLayerMap::extractUpdatedLayers() {
    const size_t len = sf_rs_session_layer_map_updated_layers_len(mMap);
    if (len == 0) {
        return {};
    }
    std::vector<int32_t> out(len);
    const size_t drained = sf_rs_session_layer_map_drain_updated_layers(mMap, out.data(), len);
    out.resize(drained);
    return out;
}

bool SessionLayerMap::isIdle() const {
    return sf_rs_session_layer_map_is_idle(mMap);
}

} // namespace android::adpf
