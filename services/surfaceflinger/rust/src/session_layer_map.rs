//! Flat NEON128-accelerated bi-directional Session <-> Layer map for PowerAdvisor ADPF
//! (strictly baseline AArch64 NEON128 `vceqq_s32`, 0 SVE/SVE2).
//!
//! Replaces `std::unordered_map<int32_t, std::vector<int32_t>>` in `PowerAdvisor/SessionLayerMap`
//! with contiguous flat key arrays searched via 8-wide NEON128 `neon_find_i32`.

use crate::simd::neon_find_i32;

/// Contiguous flat table mapping `i32` keys to `Vec<i32>` value lists with NEON128 key lookup.
#[derive(Default)]
struct FlatI32MultiMap {
    keys: Vec<i32>,
    vals: Vec<Vec<i32>>,
}

impl FlatI32MultiMap {
    #[inline]
    fn find_idx(&self, key: i32) -> Option<usize> {
        neon_find_i32(&self.keys, key)
    }

    #[inline]
    fn get(&self, key: i32) -> Option<&[i32]> {
        self.find_idx(key).map(|idx| self.vals[idx].as_slice())
    }

    #[inline]
    fn get_mut_or_insert(&mut self, key: i32) -> &mut Vec<i32> {
        if let Some(idx) = self.find_idx(key) {
            &mut self.vals[idx]
        } else {
            self.keys.push(key);
            self.vals.push(Vec::new());
            let last = self.vals.len() - 1;
            &mut self.vals[last]
        }
    }

    #[inline]
    fn remove_key(&mut self, key: i32) -> Option<Vec<i32>> {
        let idx = self.find_idx(key)?;
        self.keys.swap_remove(idx);
        Some(self.vals.swap_remove(idx))
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Bi-directional ADPF session <-> SurfaceFlinger layer mapping.
#[derive(Default)]
pub struct SfSessionLayerMap {
    session_to_layers: FlatI32MultiMap,
    layer_to_sessions: FlatI32MultiMap,
    updated_layers: Vec<i32>,
}

impl SfSessionLayerMap {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn push_updated_layer(&mut self, layer_id: i32) {
        if neon_find_i32(&self.updated_layers, layer_id).is_none() {
            self.updated_layers.push(layer_id);
        }
    }

    fn unbind_session_from_layer(&mut self, layer_id: i32, session_id: i32) {
        let Some(idx) = self.layer_to_sessions.find_idx(layer_id) else {
            return;
        };
        let sessions = &mut self.layer_to_sessions.vals[idx];
        let mut removed = false;
        while let Some(pos) = neon_find_i32(sessions, session_id) {
            sessions.swap_remove(pos);
            removed = true;
        }
        let became_empty = sessions.is_empty();
        if became_empty {
            self.layer_to_sessions.keys.swap_remove(idx);
            self.layer_to_sessions.vals.swap_remove(idx);
        }
        if removed {
            self.push_updated_layer(layer_id);
        }
    }

    fn unbind_layer_from_session(&mut self, layer_id: i32, session_id: i32) {
        let Some(idx) = self.session_to_layers.find_idx(session_id) else {
            return;
        };
        let layers = &mut self.session_to_layers.vals[idx];
        while let Some(pos) = neon_find_i32(layers, layer_id) {
            layers.remove(pos);
        }
        if layers.is_empty() {
            self.session_to_layers.keys.swap_remove(idx);
            self.session_to_layers.vals.swap_remove(idx);
        }
    }

    pub fn notify_sessions_died(&mut self, sessions: &[i32]) {
        for &session_id in sessions {
            if let Some(layers) = self.session_to_layers.remove_key(session_id) {
                for layer_id in layers {
                    self.unbind_session_from_layer(layer_id, session_id);
                }
            }
        }
    }

    pub fn notify_layers_died(&mut self, layers: &[i32]) {
        for &layer_id in layers {
            if let Some(sessions) = self.layer_to_sessions.remove_key(layer_id) {
                for session_id in sessions {
                    self.unbind_layer_from_session(layer_id, session_id);
                }
                while let Some(pos) = neon_find_i32(&self.updated_layers, layer_id) {
                    self.updated_layers.swap_remove(pos);
                }
            }
        }
    }

    pub fn bind_session_to_layers(&mut self, session_id: i32, layer_ids: &[i32]) -> bool {
        if layer_ids.is_empty() {
            self.notify_sessions_died(&[session_id]);
            return false;
        }

        let mut sorted: Vec<i32> = layer_ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        if let Some(existing) = self.session_to_layers.get(session_id) {
            if existing == sorted.as_slice() {
                return true;
            }
        }

        let old_layers: Vec<i32> = self
            .session_to_layers
            .get(session_id)
            .map(|s| s.to_vec())
            .unwrap_or_default();

        for &old_layer in &old_layers {
            if neon_find_i32(&sorted, old_layer).is_none() {
                self.unbind_session_from_layer(old_layer, session_id);
            }
        }

        for &new_layer in &sorted {
            if neon_find_i32(&old_layers, new_layer).is_none() {
                let sessions = self.layer_to_sessions.get_mut_or_insert(new_layer);
                if neon_find_i32(sessions, session_id).is_none() {
                    sessions.push(session_id);
                }
                self.push_updated_layer(new_layer);
            }
        }

        let slot = self.session_to_layers.get_mut_or_insert(session_id);
        *slot = sorted;
        true
    }

    #[inline]
    pub fn get_associated_sessions(&self, layer_id: i32) -> &[i32] {
        self.layer_to_sessions.get(layer_id).unwrap_or(&[])
    }

    #[inline]
    pub fn is_layer_relevant(&self, layer_id: i32) -> bool {
        self.layer_to_sessions.find_idx(layer_id).is_some()
    }

    #[inline]
    pub fn updated_layers_len(&self) -> usize {
        self.updated_layers.len()
    }

    #[inline]
    pub fn drain_updated_layers(&mut self, out: &mut [i32]) -> usize {
        let count = self.updated_layers.len().min(out.len());
        out[..count].copy_from_slice(&self.updated_layers[..count]);
        self.updated_layers.clear();
        count
    }

    #[inline]
    pub fn is_idle(&self) -> bool {
        self.layer_to_sessions.is_empty()
            && self.updated_layers.is_empty()
            && self.session_to_layers.is_empty()
    }
}
