//! Single-lookup JankData batcher with NEON linear scan (<=32 layers) and HW CRC32C table (>32).

use crate::simd;

/// Matches `kJankDataBatchSize = 50` in `JankTracker.cpp`.
pub const DEFAULT_JANK_BATCH_SIZE: usize = 50;
const LINEAR_SCAN_THRESHOLD: usize = 32;

/// Exact 80-byte POD mirror of all 11 fields in `android::gui::JankData`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfJankDataPod {
    pub frame_vsync_id: i64,
    pub jank_type_legacy: i32,
    pub jank_type: i32,
    pub frame_interval_ns: i64,
    pub scheduled_app_frame_time_ns: i64,
    pub actual_app_frame_time_ns: i64,
    pub present_delay_ns: i64,
    pub actual_present_delta_ns: i64,
    pub jank_score: f64,
    pub desired_present_time_ns: i64,
    pub present_time_ns: i64,
}

const _: () = assert!(core::mem::size_of::<SfJankDataPod>() == 80);

struct LayerBucket {
    items: Vec<SfJankDataPod>,
    max_vsync: i64,
}

impl LayerBucket {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            max_vsync: 0,
        }
    }
}

/// Open-addressed hash index used only when active tracked layers exceed `LINEAR_SCAN_THRESHOLD`.
struct LayerIndexTable {
    /// Stores `bucket_idx + 1` (0 = empty slot).
    slots: Vec<u32>,
}

impl LayerIndexTable {
    fn new() -> Self {
        Self { slots: Vec::new() }
    }

    fn rebuild(&mut self, layer_ids: &[i32]) {
        if layer_ids.len() <= LINEAR_SCAN_THRESHOLD {
            self.slots.clear();
            return;
        }
        let cap = (layer_ids.len() * 2).next_power_of_two().max(64);
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, &lid) in layer_ids.iter().enumerate() {
            let mut pos = (simd::hw_hash_layer_id(lid) as usize) & mask;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.slots[pos] = (idx as u32) + 1;
        }
    }

    #[inline]
    fn find(&self, layer_ids: &[i32], layer_id: i32) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (simd::hw_hash_layer_id(layer_id) as usize) & mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if layer_ids[idx] == layer_id {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }
}

pub struct SfJankBatcher {
    batch_size: usize,
    layer_ids: Vec<i32>,
    buckets: Vec<LayerBucket>,
    index: LayerIndexTable,
}

impl SfJankBatcher {
    pub fn new(batch_size: usize) -> Self {
        Self {
            batch_size: if batch_size == 0 {
                DEFAULT_JANK_BATCH_SIZE
            } else {
                batch_size
            },
            layer_ids: Vec::with_capacity(16),
            buckets: Vec::with_capacity(16),
            index: LayerIndexTable::new(),
        }
    }

    #[inline]
    fn find_layer(&self, layer_id: i32) -> Option<usize> {
        if self.layer_ids.len() <= LINEAR_SCAN_THRESHOLD {
            simd::neon_find_i32(&self.layer_ids, layer_id)
        } else {
            self.index.find(&self.layer_ids, layer_id)
        }
    }

    /// Appends one `SfJankDataPod` for `layer_id`.
    /// If `allow_flush` is true and the bucket reaches `batch_size`, drains immediately into `out`
    /// and returns `(drained_count, max_vsync)`. Otherwise returns `(0, 0)`.
    pub fn push(
        &mut self,
        layer_id: i32,
        data: SfJankDataPod,
        allow_flush: bool,
        out: &mut [SfJankDataPod],
    ) -> (usize, i64) {
        let idx = match self.find_layer(layer_id) {
            Some(i) => i,
            None => {
                let new_idx = self.layer_ids.len();
                self.layer_ids.push(layer_id);
                self.buckets.push(LayerBucket::new(self.batch_size.min(64)));
                if self.layer_ids.len() > LINEAR_SCAN_THRESHOLD {
                    self.index.rebuild(&self.layer_ids);
                }
                new_idx
            }
        };

        let bucket = &mut self.buckets[idx];
        if data.frame_vsync_id > bucket.max_vsync {
            bucket.max_vsync = data.frame_vsync_id;
        }
        bucket.items.push(data);

        if allow_flush && bucket.items.len() >= self.batch_size {
            return self.drain_at(idx, out);
        }
        (0, 0)
    }

    #[inline]
    pub fn pending_len(&self, layer_id: i32) -> usize {
        self.find_layer(layer_id)
            .map_or(0, |idx| self.buckets[idx].items.len())
    }

    /// Drains all (or up to `out.len()`) buffered items for `layer_id`, returning `(count, max_vsync)`.
    pub fn drain_layer(&mut self, layer_id: i32, out: &mut [SfJankDataPod]) -> (usize, i64) {
        match self.find_layer(layer_id) {
            Some(idx) => self.drain_at(idx, out),
            None => (0, 0),
        }
    }

    fn drain_at(&mut self, idx: usize, out: &mut [SfJankDataPod]) -> (usize, i64) {
        let bucket = &mut self.buckets[idx];
        let total = bucket.items.len();
        if total == 0 || out.is_empty() {
            return (0, 0);
        }

        let copy_len = total.min(out.len());
        out[..copy_len].copy_from_slice(&bucket.items[..copy_len]);

        let max_vsync = if copy_len == total {
            let mv = bucket.max_vsync;
            bucket.items.clear();
            bucket.max_vsync = 0;
            // Remove empty layer slot via O(1) swap_remove to keep layer_ids compact.
            self.layer_ids.swap_remove(idx);
            self.buckets.swap_remove(idx);
            if self.layer_ids.len() > LINEAR_SCAN_THRESHOLD || !self.index.slots.is_empty() {
                self.index.rebuild(&self.layer_ids);
            }
            mv
        } else {
            let mut mv = 0i64;
            for item in &out[..copy_len] {
                if item.frame_vsync_id > mv {
                    mv = item.frame_vsync_id;
                }
            }
            bucket.items.drain(..copy_len);
            let mut rem_mv = 0i64;
            for item in &bucket.items {
                if item.frame_vsync_id > rem_mv {
                    rem_mv = item.frame_vsync_id;
                }
            }
            bucket.max_vsync = rem_mv;
            mv
        };

        (copy_len, max_vsync)
    }

    pub fn clear(&mut self) {
        self.layer_ids.clear();
        self.buckets.clear();
        self.index.slots.clear();
    }
}
