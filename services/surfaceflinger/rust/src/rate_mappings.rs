//! Flat SoA u32->f32 lookup tables for SurfaceFlinger Scheduler
//! (`FrameRateOverrideMappings` and `SmallAreaDetectionAllowMappings`).
//! Baseline AArch64 NEON linear scan (<= 32) + HW CRC32C open-addressed index (> 32), 0 SVE/SVE2.

use crate::simd;

const LINEAR_SCAN_THRESHOLD: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfUidFloatEntry {
    pub uid: u32,
    pub value: f32,
}

const _: () = assert!(core::mem::size_of::<SfUidFloatEntry>() == 8);

/// Matches `android::isApproxEqual(Fps, Fps)` in `scheduler/Fps.h:109-115`.
#[inline]
pub fn fps_approx_equal(lhs: f32, rhs: f32) -> bool {
    (lhs.is_infinite() && rhs.is_infinite()) || (lhs - rhs).abs() < 0.01_f32
}

/// Open-addressed index table storing `idx + 1` (`0` = empty), active only when `len > 32`.
struct UidIndexTable {
    slots: Vec<u32>,
}

impl UidIndexTable {
    fn new() -> Self {
        Self { slots: Vec::new() }
    }

    fn rebuild(&mut self, keys: &[u32]) {
        if keys.len() <= LINEAR_SCAN_THRESHOLD {
            self.slots.clear();
            return;
        }
        let cap = (keys.len() * 2).next_power_of_two().max(64);
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, &k) in keys.iter().enumerate() {
            let mut pos = (simd::hw_hash_u32(k) as usize) & mask;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.slots[pos] = (idx as u32) + 1;
        }
    }

    #[inline]
    fn find(&self, keys: &[u32], key: u32) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (simd::hw_hash_u32(key) as usize) & mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if keys[idx] == key {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Compact SoA `u32 -> f32` map with zero per-node heap allocations.
pub struct SfUidFloatMap {
    keys: Vec<u32>,
    values: Vec<f32>,
    index: UidIndexTable,
}

impl Default for SfUidFloatMap {
    fn default() -> Self {
        Self::new()
    }
}

impl SfUidFloatMap {
    pub fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            index: UidIndexTable::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    fn find_idx(&self, key: u32) -> Option<usize> {
        if self.keys.len() <= LINEAR_SCAN_THRESHOLD {
            simd::neon_find_u32(&self.keys, key)
        } else {
            self.index.find(&self.keys, key)
        }
    }

    #[inline]
    pub fn get(&self, key: u32) -> Option<f32> {
        self.find_idx(key).map(|i| self.values[i])
    }

    /// Upsert (used by backdoor overrides).
    pub fn set(&mut self, key: u32, value: f32) {
        if let Some(i) = self.find_idx(key) {
            self.values[i] = value;
            return;
        }
        self.keys.push(key);
        self.values.push(value);
        if self.keys.len() > LINEAR_SCAN_THRESHOLD {
            self.index.rebuild(&self.keys);
        }
    }

    /// Preserves `std::unordered_map::emplace` semantics (does NOT overwrite existing key).
    pub fn insert_if_absent(&mut self, key: u32, value: f32) {
        if self.find_idx(key).is_some() {
            return;
        }
        self.keys.push(key);
        self.values.push(value);
        if self.keys.len() > LINEAR_SCAN_THRESHOLD {
            self.index.rebuild(&self.keys);
        }
    }

    pub fn remove(&mut self, key: u32) -> bool {
        if let Some(i) = self.find_idx(key) {
            self.keys.swap_remove(i);
            self.values.swap_remove(i);
            if self.keys.len() > LINEAR_SCAN_THRESHOLD || !self.index.slots.is_empty() {
                self.index.rebuild(&self.keys);
            }
            return true;
        }
        false
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.index.slots.clear();
    }

    /// Replaces contents with entries where `min_val <= value && value <= max_val` (rejects NaN).
    /// First entry wins on duplicate keys, matching `std::unordered_map::emplace`.
    pub fn replace_if_valid(&mut self, entries: &[SfUidFloatEntry], min_val: f32, max_val: f32) {
        self.clear();
        for e in entries {
            if e.value >= min_val && e.value <= max_val && self.find_idx(e.uid).is_none() {
                self.keys.push(e.uid);
                self.values.push(e.value);
                if self.keys.len() > LINEAR_SCAN_THRESHOLD {
                    self.index.rebuild(&self.keys);
                }
            }
        }
    }

    /// Replaces contents from a pre-sorted `(uid, hz)` slice (from `std::map<uid_t, Fps>`).
    /// Returns `true` if size or any entry differs under `fps_approx_equal`.
    pub fn replace_sorted_if_changed(&mut self, entries: &[SfUidFloatEntry]) -> bool {
        let same = self.keys.len() == entries.len()
            && self
                .keys
                .iter()
                .zip(self.values.iter())
                .zip(entries.iter())
                .all(|((&k, &v), e)| k == e.uid && fps_approx_equal(v, e.value));
        if same {
            return false;
        }
        self.keys.clear();
        self.values.clear();
        self.keys.reserve(entries.len());
        self.values.reserve(entries.len());
        for e in entries {
            self.keys.push(e.uid);
            self.values.push(e.value);
        }
        self.index.rebuild(&self.keys);
        true
    }

    pub fn export(&self, out: &mut [SfUidFloatEntry]) -> usize {
        let n = self.keys.len().min(out.len());
        for (dst, (&uid, &value)) in out[..n]
            .iter_mut()
            .zip(self.keys[..n].iter().zip(self.values[..n].iter()))
        {
            *dst = SfUidFloatEntry { uid, value };
        }
        n
    }
}

pub struct SfRateMappings {
    content: SfUidFloatMap,
    backdoor: SfUidFloatMap,
}

impl Default for SfRateMappings {
    fn default() -> Self {
        Self::new()
    }
}

impl SfRateMappings {
    pub fn new() -> Self {
        Self {
            content: SfUidFloatMap::new(),
            backdoor: SfUidFloatMap::new(),
        }
    }

    #[inline]
    pub fn get(&self, uid: u32, supports_by_content: bool) -> Option<f32> {
        if let Some(hz) = self.backdoor.get(uid) {
            return Some(hz);
        }
        if !supports_by_content {
            return None;
        }
        self.content.get(uid)
    }

    #[inline]
    pub fn max_count(&self) -> usize {
        self.content.len().max(self.backdoor.len())
    }

    pub fn export_all(&self, supports_by_content: bool, out: &mut [SfUidFloatEntry]) -> usize {
        let mut written = self.backdoor.export(out);
        if !supports_by_content || written >= out.len() {
            return written;
        }
        for (&uid, &value) in self.content.keys.iter().zip(self.content.values.iter()) {
            if written >= out.len() {
                break;
            }
            if self.backdoor.find_idx(uid).is_none() {
                out[written] = SfUidFloatEntry { uid, value };
                written += 1;
            }
        }
        written
    }

    pub fn export_table(&self, backdoor: bool, out: &mut [SfUidFloatEntry]) -> usize {
        if backdoor {
            self.backdoor.export(out)
        } else {
            self.content.export(out)
        }
    }

    pub fn update_content(&mut self, entries: &[SfUidFloatEntry]) -> bool {
        self.content.replace_sorted_if_changed(entries)
    }

    pub fn set_backdoor(&mut self, uid: u32, hz: f32) {
        if hz != 0.0_f32 {
            self.backdoor.set(uid, hz);
        } else {
            self.backdoor.remove(uid);
        }
    }
}
