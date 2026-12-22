//! RefreshRateSelector pure-math scoring kernel (baseline AArch64 NEON, 0 SVE/SVE2).

pub const MARGIN_FOR_PERIOD_CALCULATION_NS: i64 = 800_000; // 800us
pub const FPS_APPROX_TOLERANCE: f32 = 0.01;
pub const DIVISOR_THRESHOLD: f32 = 0.0009;
pub const FRACTIONAL_COEF: f32 = 1000.0 / 1001.0;
pub const K_SCORE_FOR_FRACTIONAL_PAIRS: f32 = 0.8;
pub const K_MIN_MULTIPLIER: f32 = 0.75;
pub const K_SEAMED_SWITCH_PENALTY: f32 = 0.95;
pub const K_NON_EXACT_MATCHING_PENALTY: f32 = 0.95;
pub const MAX_FRAMES_TO_FIT: i32 = 10;

const FAVORS_AT_LEAST_60: [f32; 5] = [23.976, 25.0, 29.97, 50.0, 59.94];

// LayerVoteType discriminants (RefreshRateSelector.h:149-164)
pub const VOTE_NO_VOTE: i32 = 0;
pub const VOTE_MIN: i32 = 1;
pub const VOTE_MAX: i32 = 2;
pub const VOTE_HEURISTIC: i32 = 3;
pub const VOTE_EXPLICIT_DEFAULT: i32 = 4;
pub const VOTE_EXPLICIT_EXACT_OR_MULTIPLE: i32 = 5;
pub const VOTE_EXPLICIT_EXACT: i32 = 6;
pub const VOTE_EXPLICIT_GTE: i32 = 7;
pub const VOTE_EXPLICIT_CATEGORY: i32 = 8;

// FrameRateCategory discriminants (scheduler/Fps.h:86-95)
pub const CAT_LOW: i32 = 2;
pub const CAT_NORMAL: i32 = 3;
pub const CAT_HIGH: i32 = 5;

// Seamlessness discriminants (scheduler/Seamlessness.h:26-37)
pub const SEAMLESS_ONLY: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfLayerScoreParams {
    pub desired_fps: f32,
    pub desired_period_ns: i64,
    pub weight: f32,
    pub vote: i32,
    pub frame_rate_category: i32,
    pub seamlessness: i32,
    pub focused: u8,
    pub supports_override: u8,
    pub _pad: [u8; 2],
}

#[inline]
pub fn approx_equal(lhs: f32, rhs: f32) -> bool {
    (lhs.is_infinite() && rhs.is_infinite()) || (lhs - rhs).abs() < FPS_APPROX_TOLERANCE
}

#[inline]
pub fn approx_less(lhs: f32, rhs: f32) -> bool {
    lhs < rhs && !approx_equal(lhs, rhs)
}

#[inline]
pub fn approx_greater_or_equal(lhs: f32, rhs: f32) -> bool {
    !approx_less(lhs, rhs)
}

#[inline]
fn fps_range_includes(min_fps: f32, max_fps: f32, fps: f32) -> bool {
    approx_greater_or_equal(fps, min_fps) && !approx_less(max_fps, fps)
}

/// Exact parity with `RefreshRateSelector::calculateDistanceScoreLocked`.
#[inline]
pub fn distance_score(reference_fps: f32, refresh_fps: f32) -> f32 {
    let ratio = if approx_greater_or_equal(reference_fps, refresh_fps) {
        refresh_fps / reference_fps
    } else {
        reference_fps / refresh_fps
    };
    ratio * ratio
}

/// Scalar batch distance score oracle.
pub fn distance_scores_batch_scalar(reference_fps: f32, refresh_fps: &[f32], out_scores: &mut [f32]) {
    let n = refresh_fps.len().min(out_scores.len());
    let mut i = 0;
    while i < n {
        out_scores[i] = distance_score(reference_fps, refresh_fps[i]);
        i += 1;
    }
}

/// Baseline AArch64 NEON batch distance score (exact IEEE-754 `vdivq_f32`, 0 SVE/SVE2).
pub fn distance_scores_batch(reference_fps: f32, refresh_fps: &[f32], out_scores: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon guaranteed by cfg.
        unsafe { distance_scores_batch_neon_aarch64(reference_fps, refresh_fps, out_scores) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        distance_scores_batch_scalar(reference_fps, refresh_fps, out_scores);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn distance_scores_batch_neon_aarch64(
    reference_fps: f32,
    refresh_fps: &[f32],
    out_scores: &mut [f32],
) {
    use core::arch::aarch64::{
        vabsq_f32, vbslq_f32, vcltq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32,
        vorrq_u32, vst1q_f32, vsubq_f32,
    };

    let n = refresh_fps.len().min(out_scores.len());
    let in_ptr = refresh_fps.as_ptr();
    let out_ptr = out_scores.as_mut_ptr();

    // SAFETY: All NEON loads/stores stay strictly within [0, n).
    unsafe {
        let vref = vdupq_n_f32(reference_fps);
        let vtol = vdupq_n_f32(FPS_APPROX_TOLERANCE);
        let mut i = 0;
        while i + 4 <= n {
            let vcur = vld1q_f32(in_ptr.add(i));
            // approx_greater_or_equal(ref, cur) = !(ref < cur && |ref - cur| >= 0.01)
            // = (ref >= cur) || (|ref - cur| < 0.01)
            let ref_lt_cur = vcltq_f32(vref, vcur);
            let diff = vabsq_f32(vsubq_f32(vref, vcur));
            let is_approx_eq = vcltq_f32(diff, vtol);
            let not_ref_lt_cur = vcltq_f32(vcur, vref); // cur < ref
            // If (ref < cur) && !approx_eq => ratio = ref / cur; else cur / ref.
            let ratio_a = vdivq_f32(vcur, vref);
            let ratio_b = vdivq_f32(vref, vcur);
            let use_a = vorrq_u32(not_ref_lt_cur, is_approx_eq);
            // When ref == cur, both ratio_a and ratio_b are 1.0, and is_approx_eq is true.
            let _ = ref_lt_cur;
            let ratio = vbslq_f32(use_a, ratio_a, ratio_b);
            let score = vmulq_f32(ratio, ratio);
            vst1q_f32(out_ptr.add(i), score);
            i += 4;
        }
        while i < n {
            *out_ptr.add(i) = distance_score(reference_fps, *in_ptr.add(i));
            i += 1;
        }
    }
}

/// Exact parity with `RefreshRateSelector::getFrameRateDivisor`.
#[inline]
pub fn frame_rate_divisor(display_fps: f32, layer_fps: f32) -> i32 {
    let num_periods = display_fps / layer_fps;
    let rounded = num_periods.round();
    if (num_periods - rounded).abs() > DIVISOR_THRESHOLD {
        0
    } else {
        rounded as i32
    }
}

/// Exact parity with `RefreshRateSelector::isFractionalPairOrMultiple`.
#[inline]
pub fn is_fractional_pair_or_multiple(a_fps: f32, b_fps: f32) -> bool {
    let (smaller, bigger) = if b_fps < a_fps {
        (b_fps, a_fps)
    } else {
        (a_fps, b_fps)
    };
    let multiplier = (bigger / smaller).round();
    approx_equal(bigger, smaller * multiplier / FRACTIONAL_COEF)
        || approx_equal(bigger, smaller * multiplier * FRACTIONAL_COEF)
}

#[inline]
fn get_display_frames(layer_period_ns: i64, display_period_ns: i64) -> (i64, i64) {
    let mut quot = layer_period_ns / display_period_ns;
    let mut rem = layer_period_ns % display_period_ns;
    if (-MARGIN_FOR_PERIOD_CALCULATION_NS..=MARGIN_FOR_PERIOD_CALCULATION_NS).contains(&rem) {
        rem = 0;
    } else if rem > display_period_ns - MARGIN_FOR_PERIOD_CALCULATION_NS {
        quot += 1;
        rem = 0;
    }
    (quot, rem)
}

fn non_exact_default_layer_score(display_period_ns: i64, layer_period_ns: i64) -> f32 {
    let mut display_frames_quotient: i64 = 0;
    let mut display_frames_remainder: i64 = 0;
    let mut actual_period_ns = display_period_ns;
    if display_period_ns < layer_period_ns {
        let mut mul: i64 = 2;
        while display_period_ns * mul < layer_period_ns {
            let (q, r) = get_display_frames(layer_period_ns, display_period_ns * mul);
            display_frames_quotient = q;
            display_frames_remainder = r;
            if display_frames_remainder == 0 {
                actual_period_ns = display_period_ns * mul;
                break;
            }
            mul += 1;
        }
        if display_frames_remainder != 0 {
            actual_period_ns = display_period_ns * (display_frames_quotient + 1);
        }
    }
    ((layer_period_ns as f32) / (actual_period_ns as f32)).min(1.0)
}

fn favors_at_least_60(fps: f32) -> bool {
    FAVORS_AT_LEAST_60.iter().any(|&v| approx_equal(v, fps))
}

fn non_exact_layer_score(
    layer: &SfLayerScoreParams,
    refresh_fps: f32,
    refresh_period_ns: i64,
    max_app_request_fps: f32,
) -> f32 {
    match layer.vote {
        VOTE_EXPLICIT_DEFAULT => {
            if approx_greater_or_equal(refresh_fps, layer.desired_fps) {
                non_exact_default_layer_score(refresh_period_ns, layer.desired_period_ns)
            } else {
                distance_score(layer.desired_fps, refresh_fps)
            }
        }
        VOTE_EXPLICIT_GTE => {
            if approx_greater_or_equal(refresh_fps, layer.desired_fps) {
                distance_score(max_app_request_fps, refresh_fps)
            } else {
                distance_score(layer.desired_fps, refresh_fps)
            }
        }
        VOTE_EXPLICIT_EXACT_OR_MULTIPLE | VOTE_HEURISTIC => {
            if approx_less(refresh_fps, 60.0) && favors_at_least_60(layer.desired_fps) {
                return 0.0;
            }
            if is_fractional_pair_or_multiple(refresh_fps, layer.desired_fps) {
                return K_SCORE_FOR_FRACTIONAL_PAIRS;
            }
            let (quot, rem) = get_display_frames(layer.desired_period_ns, refresh_period_ns);
            if rem == 0 {
                return 1.0;
            }
            let mut layer_frames: i32 = 2;
            let mut total_display_frames = quot;
            while layer_frames <= MAX_FRAMES_TO_FIT {
                let (q, r) =
                    get_display_frames(layer.desired_period_ns * (layer_frames as i64), refresh_period_ns);
                total_display_frames = q;
                if r == 0 {
                    break;
                }
                layer_frames += 1;
            }
            let score = if layer_frames > MAX_FRAMES_TO_FIT {
                let ratio = (layer.desired_period_ns as f32) / (refresh_period_ns as f32);
                let frac = ratio - ratio.floor();
                1.0 - frac.min(1.0 - frac)
            } else {
                1.0 - (1.0 / (total_display_frames as f32))
            };
            let penalty = if approx_less(refresh_fps, layer.desired_fps) {
                K_MIN_MULTIPLIER
            } else {
                1.0
            };
            score * penalty
        }
        _ => 0.0,
    }
}

/// Exact parity with `RefreshRateSelector::calculateLayerScoreLocked`.
pub fn calculate_layer_score(
    layer: &SfLayerScoreParams,
    refresh_fps: f32,
    refresh_period_ns: i64,
    max_app_request_fps: f32,
    is_seamless_switch: bool,
) -> f32 {
    let seamless_penalty = if !is_seamless_switch && layer.seamlessness == SEAMLESS_ONLY {
        K_SEAMED_SWITCH_PENALTY
    } else {
        1.0
    };

    if layer.vote == VOTE_EXPLICIT_CATEGORY {
        let (min_fps, max_fps) = match layer.frame_rate_category {
            CAT_HIGH => (90.0_f32, 120.0_f32),
            CAT_NORMAL => (60.0_f32, 120.0_f32),
            CAT_LOW => (48.0_f32, 120.0_f32),
            _ => return 0.0,
        };
        if fps_range_includes(min_fps, max_fps, refresh_fps) {
            return seamless_penalty;
        }
        let target = if approx_less(refresh_fps, min_fps) {
            min_fps
        } else {
            max_fps
        };
        return distance_score(target, refresh_fps) * seamless_penalty;
    }

    if layer.vote == VOTE_MAX {
        return distance_score(max_app_request_fps, refresh_fps) * seamless_penalty;
    }

    if layer.vote == VOTE_EXPLICIT_EXACT {
        if approx_equal(layer.desired_fps, refresh_fps) {
            return seamless_penalty;
        }
        if is_fractional_pair_or_multiple(layer.desired_fps, refresh_fps) {
            return K_SCORE_FOR_FRACTIONAL_PAIRS * seamless_penalty;
        }
        return distance_score(layer.desired_fps, refresh_fps) * seamless_penalty;
    }

    let divisor = frame_rate_divisor(refresh_fps, layer.desired_fps);
    if divisor > 0
        && (layer.vote == VOTE_EXPLICIT_DEFAULT
            || layer.vote == VOTE_EXPLICIT_EXACT_OR_MULTIPLE
            || layer.vote == VOTE_HEURISTIC
            || layer.vote == VOTE_EXPLICIT_GTE)
    {
        return seamless_penalty;
    }

    non_exact_layer_score(layer, refresh_fps, refresh_period_ns, max_app_request_fps)
        * K_NON_EXACT_MATCHING_PENALTY
        * seamless_penalty
}
