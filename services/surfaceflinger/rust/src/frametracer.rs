//! O(1) swap-remove pending fence storage for FrameTracer.

/// 60-second deadline matching `FrameTracer::kFenceSignallingDeadline`.
pub const K_FENCE_SIGNALLING_DEADLINE_NS: i64 = 60_000_000_000;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SfPendingFenceEntry {
    pub frame_number: u64,
    pub start_time_ns: i64,
    pub fence_type: i32,
    pub fence_slot_idx: u32,
}

#[derive(Default)]
pub struct SfPendingFenceRing {
    entries: Vec<SfPendingFenceEntry>,
}

impl SfPendingFenceRing {
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<SfPendingFenceEntry> {
        self.entries.get(idx).copied()
    }

    #[inline]
    pub fn push(&mut self, entry: SfPendingFenceEntry) {
        self.entries.push(entry);
    }

    /// Removes `idx` in O(1) by swapping the tail entry into `idx`, returning the freed C++ slot.
    #[inline]
    pub fn swap_remove(&mut self, idx: usize) -> Option<u32> {
        if idx >= self.entries.len() {
            return None;
        }
        let removed = self.entries.swap_remove(idx);
        Some(removed.fence_slot_idx)
    }

    /// Returns whether a signaled fence falls within `[start_time_ns, start_time_ns + deadline_ns]`.
    #[inline]
    pub const fn should_emit(signal_time_ns: i64, start_time_ns: i64, deadline_ns: i64) -> bool {
        signal_time_ns >= start_time_ns
            && signal_time_ns <= start_time_ns.saturating_add(deadline_ns)
    }
}
