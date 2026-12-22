//! VSyncPredictor linear regression and HW vsync stability stddev kernels.
//! Strictly baseline AArch64 NEON (`i64x2` / `f64x2`, 0 SVE/SVE2).

pub const VSYNC_REGRESSION_OK: u8 = 0;
pub const VSYNC_REGRESSION_BOTTOM_ZERO: u8 = 1;
pub const VSYNC_REGRESSION_OUTLIER: u8 = 2;
pub const VSYNC_REGRESSION_INVALID: u8 = 3;

const K_SCALING_FACTOR: i64 = 1000;
const K_MAX_PERCENT: u128 = 100;
const STACK_CAP: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfVsyncRegressionResult {
    pub slope: i64,
    pub intercept: i64,
    pub status: u8,
    pub _pad: [u8; 7],
}

const _: () = assert!(core::mem::size_of::<SfVsyncRegressionResult>() == 24);

#[inline]
fn center_slice_i64(values: &mut [i64], mean: i64) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon guaranteed by cfg.
        unsafe { center_slice_i64_neon(values, mean) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        for v in values.iter_mut() {
            *v = v.wrapping_sub(mean);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn center_slice_i64_neon(values: &mut [i64], mean: i64) {
    use core::arch::aarch64::{vdupq_n_s64, vld1q_s64, vst1q_s64, vsubq_s64};

    let n = values.len();
    let ptr = values.as_mut_ptr();
    // SAFETY: Pointer offsets remain strictly within [0, n).
    unsafe {
        let vmean = vdupq_n_s64(mean);
        let mut i = 0;
        while i + 2 <= n {
            let v = vld1q_s64(ptr.add(i));
            vst1q_s64(ptr.add(i), vsubq_s64(v, vmean));
            i += 2;
        }
        while i < n {
            let p = ptr.add(i);
            *p = (*p).wrapping_sub(mean);
            i += 1;
        }
    }
}

fn run_regression_buffers(
    ts_buf: &mut [i64],
    ord_buf: &mut [i64],
    mean_ts_sum: i64,
    mean_ord_sum: i64,
    ideal_period: i64,
    outlier_tolerance_percent: u64,
) -> SfVsyncRegressionResult {
    let n = ts_buf.len() as i64;
    if n <= 1 || ideal_period <= 0 {
        return SfVsyncRegressionResult {
            slope: ideal_period,
            intercept: 0,
            status: VSYNC_REGRESSION_INVALID,
            _pad: [0; 7],
        };
    }

    let mean_ts = mean_ts_sum / n;
    let mean_ord = mean_ord_sum / n;

    center_slice_i64(ts_buf, mean_ts);
    center_slice_i64(ord_buf, mean_ord);

    // ARMv8.0 NEON has no 64x64->64 lane multiply (`vmulq_s64`), so keep bit-exact scalar dot.
    let mut top: i64 = 0;
    let mut bottom: i64 = 0;
    for (&y, &x) in ts_buf.iter().zip(ord_buf.iter()) {
        top = top.wrapping_add(y.wrapping_mul(x));
        bottom = bottom.wrapping_add(x.wrapping_mul(x));
    }

    if bottom == 0 {
        return SfVsyncRegressionResult {
            slope: ideal_period,
            intercept: 0,
            status: VSYNC_REGRESSION_BOTTOM_ZERO,
            _pad: [0; 7],
        };
    }

    let anticipated_period = top.wrapping_mul(K_SCALING_FACTOR) / bottom;
    let intercept = mean_ts.wrapping_sub(anticipated_period.wrapping_mul(mean_ord) / K_SCALING_FACTOR);

    let diff = (anticipated_period as i128 - ideal_period as i128).unsigned_abs();
    let percent = diff * K_MAX_PERCENT / (ideal_period as u128);
    if percent >= outlier_tolerance_percent as u128 {
        return SfVsyncRegressionResult {
            slope: ideal_period,
            intercept: 0,
            status: VSYNC_REGRESSION_OUTLIER,
            _pad: [0; 7],
        };
    }

    SfVsyncRegressionResult {
        slope: anticipated_period,
        intercept,
        status: VSYNC_REGRESSION_OK,
        _pad: [0; 7],
    }
}

/// Exact parity with `VSyncPredictor::updateRegressionModel` (`VSyncPredictor.cpp:307-377`).
pub fn vsync_linear_regression(
    timestamps: &[i64],
    current_timestamp: i64,
    oldest_ts: i64,
    ideal_period: i64,
    predictor_threshold_ns: i64,
    outlier_tolerance_percent: u64,
) -> SfVsyncRegressionResult {
    if timestamps.is_empty() || ideal_period <= 0 {
        return SfVsyncRegressionResult {
            slope: ideal_period,
            intercept: 0,
            status: VSYNC_REGRESSION_INVALID,
            _pad: [0; 7],
        };
    }

    if timestamps.len() <= STACK_CAP {
        let mut ts_arr = [0i64; STACK_CAP];
        let mut ord_arr = [0i64; STACK_CAP];
        let mut count = 0usize;
        let mut sum_ts = 0i64;
        let mut sum_ord = 0i64;

        for &raw_ts in timestamps {
            if current_timestamp - raw_ts > predictor_threshold_ns {
                continue;
            }
            let ts = raw_ts - oldest_ts;
            let ord = ((ts + ideal_period / 2) / ideal_period) * K_SCALING_FACTOR;
            ts_arr[count] = ts;
            ord_arr[count] = ord;
            sum_ts = sum_ts.wrapping_add(ts);
            sum_ord = sum_ord.wrapping_add(ord);
            count += 1;
        }
        return run_regression_buffers(
            &mut ts_arr[..count],
            &mut ord_arr[..count],
            sum_ts,
            sum_ord,
            ideal_period,
            outlier_tolerance_percent,
        );
    }

    let mut ts_vec = Vec::with_capacity(timestamps.len());
    let mut ord_vec = Vec::with_capacity(timestamps.len());
    let mut sum_ts = 0i64;
    let mut sum_ord = 0i64;

    for &raw_ts in timestamps {
        if current_timestamp - raw_ts > predictor_threshold_ns {
            continue;
        }
        let ts = raw_ts - oldest_ts;
        let ord = ((ts + ideal_period / 2) / ideal_period) * K_SCALING_FACTOR;
        ts_vec.push(ts);
        ord_vec.push(ord);
        sum_ts = sum_ts.wrapping_add(ts);
        sum_ord = sum_ord.wrapping_add(ord);
    }

    run_regression_buffers(
        &mut ts_vec,
        &mut ord_vec,
        sum_ts,
        sum_ord,
        ideal_period,
        outlier_tolerance_percent,
    )
}

/// Scalar oracle for HW vsync stability standard deviation.
pub fn vsync_stability_stddev_scalar(errors: &[i64]) -> i64 {
    if errors.is_empty() {
        return 0;
    }
    let n = errors.len() as f64;
    let mut sum = 0.0_f64;
    for &e in errors {
        sum += e as f64;
    }
    let mean = sum / n;
    let mut sum_sq = 0.0_f64;
    for &e in errors {
        let d = (e as f64) - mean;
        sum_sq += d * d;
    }
    (sum_sq / n).sqrt() as i64
}

/// NEON `f64x2`-accelerated HW vsync stability stddev (`VSyncPredictor.cpp:902-915`).
pub fn vsync_stability_stddev(errors: &[i64]) -> i64 {
    if errors.is_empty() {
        return 0;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon guaranteed by cfg.
        unsafe { vsync_stability_stddev_neon_aarch64(errors) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        vsync_stability_stddev_scalar(errors)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn vsync_stability_stddev_neon_aarch64(errors: &[i64]) -> i64 {
    use core::arch::aarch64::{
        vaddq_f64, vaddvq_f64, vcvtq_f64_s64, vdupq_n_f64, vfmaq_f64, vld1q_s64, vsubq_f64,
    };

    let n = errors.len();
    let ptr = errors.as_ptr();
    // SAFETY: Pointer offsets stay strictly within [0, n).
    unsafe {
        let mut vsum = vdupq_n_f64(0.0);
        let mut i = 0;
        while i + 2 <= n {
            let vi = vld1q_s64(ptr.add(i));
            let vf = vcvtq_f64_s64(vi);
            vsum = vaddq_f64(vsum, vf);
            i += 2;
        }
        let mut sum = vaddvq_f64(vsum);
        while i < n {
            sum += *ptr.add(i) as f64;
            i += 1;
        }

        let mean = sum / (n as f64);
        let vmean = vdupq_n_f64(mean);
        let mut vsq = vdupq_n_f64(0.0);
        let mut j = 0;
        while j + 2 <= n {
            let vi = vld1q_s64(ptr.add(j));
            let vf = vcvtq_f64_s64(vi);
            let diff = vsubq_f64(vf, vmean);
            vsq = vfmaq_f64(vsq, diff, diff);
            j += 2;
        }
        let mut sum_sq = vaddvq_f64(vsq);
        while j < n {
            let d = (*ptr.add(j) as f64) - mean;
            sum_sq += d * d;
            j += 1;
        }
        (sum_sq / (n as f64)).sqrt() as i64
    }
}
