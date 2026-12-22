//! O(1) direct-mapped TokenManager prediction ring and pure jank math
//! for SurfaceFlinger FrameTimeline (baseline AArch64, 0 SVE/SVE2).

/// Exact expiry window matching `impl::TokenManager::kMaxTokens`.
pub const K_MAX_TOKENS: usize = 500;
/// Power-of-two backing ring size so indexing uses `& (RING_CAP - 1)` instead of `% 500`.
const RING_CAP: usize = 512;
const RING_MASK: usize = RING_CAP - 1;

/// Matches `TimelineItem` (`FrameTimeline.h:100-110`): 4x `i64` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfTimelineItemPod {
    pub start_time: i64,
    pub end_time: i64,
    pub present_time: i64,
    pub desired_present_time: i64,
}

#[derive(Clone, Copy, Default)]
struct TokenSlot {
    token: i64,
    item: SfTimelineItemPod,
}

/// Fixed-capacity O(1) ring buffer with exact `K_MAX_TOKENS` (500) eviction semantics.
pub struct SfTokenRing {
    slots: Box<[TokenSlot; RING_CAP]>,
    next_token: i64,
}

impl Default for SfTokenRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SfTokenRing {
    #[inline]
    pub fn new() -> Self {
        Self {
            slots: Box::new(
                [TokenSlot {
                    token: -1,
                    item: SfTimelineItemPod {
                        start_time: 0,
                        end_time: 0,
                        present_time: 0,
                        desired_present_time: 0,
                    },
                }; RING_CAP],
            ),
            next_token: 0,
        }
    }

    /// Assigns the next monotonic token and stores `item` in O(1).
    #[inline]
    pub fn generate(&mut self, item: SfTimelineItemPod) -> i64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1);
        let idx = (token as usize) & RING_MASK;
        self.slots[idx] = TokenSlot { token, item };
        token
    }

    /// Returns stored predictions for `token` in O(1) if present and unexpired.
    #[inline]
    pub fn get(&self, token: i64) -> Option<SfTimelineItemPod> {
        if token < 0 || token >= self.next_token {
            return None;
        }
        if (self.next_token - token) > (K_MAX_TOKENS as i64) {
            return None;
        }
        let slot = self.slots[(token as usize) & RING_MASK];
        if slot.token == token {
            Some(slot.item)
        } else {
            None
        }
    }
}

/// Matches `calculateDisplayPresentJitter` (`FrameTimeline.cpp:400-405`).
#[inline]
pub const fn calc_display_present_jitter(present_delay: i64, refresh_period_ns: i64) -> i64 {
    if refresh_period_ns > 0 {
        present_delay.wrapping_abs() % refresh_period_ns
    } else {
        0
    }
}

/// Matches `delayMatchVsyncCadence` (`FrameTimeline.cpp:407-417`).
#[inline]
pub const fn delay_match_vsync_cadence(
    present_delay: i64,
    refresh_period_ns: i64,
    present_threshold_ns: i64,
    threshold_anim_period_ns: i64,
) -> bool {
    if present_delay > threshold_anim_period_ns {
        return true;
    }
    let delta = calc_display_present_jitter(present_delay, refresh_period_ns);
    delta < present_threshold_ns || delta >= refresh_period_ns - present_threshold_ns
}
