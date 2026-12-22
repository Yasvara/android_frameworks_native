//! libinput 120–240Hz (up to 16kHz THP) touch pipeline hot-path kernels.
//! Rust Edition 2024, strictly baseline AArch64 NEON128 (0 SVE/SVE2).

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]
#![allow(missing_docs)]

// ===========================================================================
// NEON128 Primitives (baseline AArch64 NEON128, 0 SVE/SVE2)
// ===========================================================================

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn scalar_find_u32(slice: &[u32], target: u32) -> Option<usize> {
    let mut i = 0;
    while i < slice.len() {
        if slice[i] == target {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// 8-wide unrolled NEON128 forward search for `u32` (`vld1q_u32` + `vceqq_u32` + `vmaxvq_u32`).
#[inline]
pub fn neon_find_u32(slice: &[u32], target: u32) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { neon_find_u32_aarch64(slice, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_find_u32(slice, target)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn neon_find_u32_aarch64(slice: &[u32], target: u32) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u32, vdupq_n_u32, vld1q_u32, vmaxvq_u32, vorrq_u32};

    let n = slice.len();
    let ptr = slice.as_ptr();

    // SAFETY: All pointer offsets remain strictly < n.
    unsafe {
        let vt = vdupq_n_u32(target);
        let mut i = 0;

        while i + 8 <= n {
            let m0 = vceqq_u32(vld1q_u32(ptr.add(i)), vt);
            let m1 = vceqq_u32(vld1q_u32(ptr.add(i + 4)), vt);
            if vmaxvq_u32(vorrq_u32(m0, m1)) != 0 {
                for lane in 0..8 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 8;
        }

        while i + 4 <= n {
            let m0 = vceqq_u32(vld1q_u32(ptr.add(i)), vt);
            if vmaxvq_u32(m0) != 0 {
                for lane in 0..4 {
                    if *ptr.add(i + lane) == target {
                        return Some(i + lane);
                    }
                }
            }
            i += 4;
        }

        while i < n {
            if *ptr.add(i) == target {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

/// Reverse search for `u32` (matches `InputConsumer::sendFinishedSignal` LIFO scan semantics).
#[inline]
pub fn neon_rfind_u32(slice: &[u32], target: u32) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { neon_rfind_u32_aarch64(slice, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let mut i = slice.len();
        while i > 0 {
            i -= 1;
            if slice[i] == target {
                return Some(i);
            }
        }
        None
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn neon_rfind_u32_aarch64(slice: &[u32], target: u32) -> Option<usize> {
    use core::arch::aarch64::{vceqq_u32, vdupq_n_u32, vld1q_u32, vmaxvq_u32};

    let ptr = slice.as_ptr();
    let mut i = slice.len();

    // SAFETY: All pointer offsets remain within [0, slice.len()).
    unsafe {
        let vt = vdupq_n_u32(target);
        while i >= 4 {
            let base = i - 4;
            let m = vceqq_u32(vld1q_u32(ptr.add(base)), vt);
            if vmaxvq_u32(m) != 0 {
                for lane in (0..4).rev() {
                    if *ptr.add(base + lane) == target {
                        return Some(base + lane);
                    }
                }
            }
            i = base;
        }
        while i > 0 {
            i -= 1;
            if *ptr.add(i) == target {
                return Some(i);
            }
        }
        None
    }
}

// ===========================================================================
// 1. Flat NEON128 ConsumeTime Map (zero per-event heap node allocations)
// ===========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputConsumeTimeEntry {
    pub seq: u32,
    pub _pad: u32,
    pub consume_time_ns: i64,
}

pub struct InputConsumeTimeMap {
    seqs: Vec<u32>,
    times: Vec<i64>,
}

impl Default for InputConsumeTimeMap {
    fn default() -> Self {
        Self::new()
    }
}

impl InputConsumeTimeMap {
    #[inline]
    pub fn new() -> Self {
        Self {
            seqs: Vec::with_capacity(64),
            times: Vec::with_capacity(64),
        }
    }

    /// Inserts `(seq, consume_time_ns)` if `seq` is not already present (matches `emplace`).
    #[inline]
    pub fn insert(&mut self, seq: u32, consume_time_ns: i64) -> bool {
        if neon_find_u32(&self.seqs, seq).is_some() {
            return false;
        }
        self.seqs.push(seq);
        self.times.push(consume_time_ns);
        true
    }

    #[inline]
    pub fn get(&self, seq: u32) -> Option<i64> {
        neon_find_u32(&self.seqs, seq).map(|idx| self.times[idx])
    }

    #[inline]
    pub fn remove(&mut self, seq: u32) -> bool {
        if let Some(idx) = neon_find_u32(&self.seqs, seq) {
            self.seqs.swap_remove(idx);
            self.times.swap_remove(idx);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    #[inline]
    pub fn export(&self, out: &mut [InputConsumeTimeEntry]) -> usize {
        let count = self.seqs.len().min(out.len());
        let mut i = 0;
        while i < count {
            out[i] = InputConsumeTimeEntry {
                seq: self.seqs[i],
                _pad: 0,
                consume_time_ns: self.times[i],
            };
            i += 1;
        }
        count
    }
}

// ===========================================================================
// 2. Flat NEON128 SeqChain Table (O(1) swap_remove, single-call chain drain)
// ===========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputSeqChainEntry {
    pub seq: u32,
    pub chain: u32,
}

pub struct InputSeqChainTable {
    seqs: Vec<u32>,
    chains: Vec<u32>,
}

impl Default for InputSeqChainTable {
    fn default() -> Self {
        Self::new()
    }
}

impl InputSeqChainTable {
    #[inline]
    pub fn new() -> Self {
        Self {
            seqs: Vec::with_capacity(64),
            chains: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub fn push(&mut self, seq: u32, chain: u32) {
        self.seqs.push(seq);
        self.chains.push(chain);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    /// Follows and removes the batch sequence chain starting from `head_seq`, writing
    /// chained sequence numbers into `out` in reverse order (matching `InputConsumer::sendFinishedSignal`).
    #[inline]
    pub fn pop_chain(&mut self, head_seq: u32, out: &mut [u32]) -> usize {
        let mut current = head_seq;
        let mut count = 0usize;
        while count < out.len() {
            let Some(idx) = neon_rfind_u32(&self.seqs, current) else {
                break;
            };
            current = self.chains[idx];
            out[count] = current;
            count += 1;
            self.seqs.swap_remove(idx);
            self.chains.swap_remove(idx);
        }
        count
    }

    #[inline]
    pub fn export(&self, out: &mut [InputSeqChainEntry]) -> usize {
        let count = self.seqs.len().min(out.len());
        let mut i = 0;
        while i < count {
            out[i] = InputSeqChainEntry {
                seq: self.seqs[i],
                chain: self.chains[i],
            };
            i += 1;
        }
        count
    }
}

// ===========================================================================
// 3. NEON128 Batch Timestamp Split (`findSampleNoLaterThan`)
// ===========================================================================

/// Scalar oracle matching `InputConsumer::findSampleNoLaterThan`.
#[inline]
pub fn find_sample_no_later_than_scalar(timestamps: &[i64], target_time_ns: i64) -> i64 {
    let mut i = 0;
    while i < timestamps.len() && timestamps[i] <= target_time_ns {
        i += 1;
    }
    (i as i64) - 1
}

/// Handwritten AArch64 NEON128 4-wide `i64` scan (`vld1q_s64` + `vcgtq_s64`).
#[inline]
pub fn find_sample_no_later_than(timestamps: &[i64], target_time_ns: i64) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { find_sample_no_later_than_aarch64(timestamps, target_time_ns) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        find_sample_no_later_than_scalar(timestamps, target_time_ns)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn find_sample_no_later_than_aarch64(timestamps: &[i64], target_time_ns: i64) -> i64 {
    use core::arch::aarch64::{vcgtq_s64, vdupq_n_s64, vgetq_lane_u64, vld1q_s64, vorrq_u64};

    let n = timestamps.len();
    let ptr = timestamps.as_ptr();

    // SAFETY: All pointer offsets stay strictly < n.
    unsafe {
        let vt = vdupq_n_s64(target_time_ns);
        let mut i = 0;

        while i + 4 <= n {
            let gt0 = vcgtq_s64(vld1q_s64(ptr.add(i)), vt);
            let gt1 = vcgtq_s64(vld1q_s64(ptr.add(i + 2)), vt);
            let any = vorrq_u64(gt0, gt1);
            if (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) != 0 {
                for lane in 0..4 {
                    if *ptr.add(i + lane) > target_time_ns {
                        return ((i + lane) as i64) - 1;
                    }
                }
            }
            i += 4;
        }

        while i < n && *ptr.add(i) <= target_time_ns {
            i += 1;
        }
        (i as i64) - 1
    }
}

// ===========================================================================
// 4. NEON128 Multi-Pointer Touch Resampling (`vfmaq_f32`)
// ===========================================================================

/// Computes resampling `alpha` and clamped `sample_time_ns` (exact parity with `InputConsumer::resampleTouchState`).
#[inline]
pub fn compute_resample_alpha(
    current_time_ns: i64,
    other_time_ns: i64,
    mut sample_time_ns: i64,
    is_future: bool,
    min_delta_ns: i64,
    max_delta_ns: i64,
    max_prediction_ns: i64,
) -> Option<(i64, f32)> {
    let alpha = if is_future {
        let delta = other_time_ns.saturating_sub(current_time_ns);
        if delta < min_delta_ns {
            return None;
        }
        ((sample_time_ns - current_time_ns) as f32) / (delta as f32)
    } else {
        let delta = current_time_ns.saturating_sub(other_time_ns);
        if delta < min_delta_ns || delta > max_delta_ns {
            return None;
        }
        let max_predict = current_time_ns + (delta / 2).min(max_prediction_ns);
        if sample_time_ns > max_predict {
            sample_time_ns = max_predict;
        }
        ((current_time_ns - sample_time_ns) as f32) / (delta as f32)
    };

    if current_time_ns == sample_time_ns {
        return None;
    }
    Some((sample_time_ns, alpha))
}

/// Scalar oracle for batch XY interpolation `out[i] = cur[i] + alpha * (other[i] - cur[i])`.
#[inline]
pub fn resample_xy_batch_scalar(cur_xy: &[f32], other_xy: &[f32], out_xy: &mut [f32], alpha: f32) {
    let n = cur_xy.len().min(other_xy.len()).min(out_xy.len());
    let mut i = 0;
    while i < n {
        let a = cur_xy[i];
        out_xy[i] = a + alpha * (other_xy[i] - a);
        i += 1;
    }
}

/// Handwritten AArch64 NEON128 multi-pointer XY lerp (`vfmaq_f32`: 2 pointers = 4 floats per FMA).
#[inline]
pub fn resample_xy_batch(cur_xy: &[f32], other_xy: &[f32], out_xy: &mut [f32], alpha: f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: target_arch = aarch64 and target_feature = neon are guaranteed by cfg.
        unsafe { resample_xy_batch_aarch64(cur_xy, other_xy, out_xy, alpha) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        resample_xy_batch_scalar(cur_xy, other_xy, out_xy, alpha);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn resample_xy_batch_aarch64(
    cur_xy: &[f32],
    other_xy: &[f32],
    out_xy: &mut [f32],
    alpha: f32,
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32, vsubq_f32};

    let n = cur_xy.len().min(other_xy.len()).min(out_xy.len());
    let cp = cur_xy.as_ptr();
    let op = other_xy.as_ptr();
    let dst = out_xy.as_mut_ptr();

    // SAFETY: All pointer offsets remain strictly < n.
    unsafe {
        let va = vdupq_n_f32(alpha);
        let mut i = 0;

        // 8 floats = 4 touch pointers per unrolled iteration.
        while i + 8 <= n {
            let c0 = vld1q_f32(cp.add(i));
            let o0 = vld1q_f32(op.add(i));
            let c1 = vld1q_f32(cp.add(i + 4));
            let o1 = vld1q_f32(op.add(i + 4));
            vst1q_f32(dst.add(i), vfmaq_f32(c0, va, vsubq_f32(o0, c0)));
            vst1q_f32(dst.add(i + 4), vfmaq_f32(c1, va, vsubq_f32(o1, c1)));
            i += 8;
        }

        // 4 floats = 2 touch pointers.
        while i + 4 <= n {
            let c0 = vld1q_f32(cp.add(i));
            let o0 = vld1q_f32(op.add(i));
            vst1q_f32(dst.add(i), vfmaq_f32(c0, va, vsubq_f32(o0, c0)));
            i += 4;
        }

        while i < n {
            let a = *cp.add(i);
            *dst.add(i) = a + alpha * (*op.add(i) - a);
            i += 1;
        }
    }
}

// ===========================================================================
// C FFI Exports (Rust Edition 2024 `#[unsafe(no_mangle)]`)
// ===========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn input_rs_consume_times_new() -> *mut InputConsumeTimeMap {
    Box::into_raw(Box::new(InputConsumeTimeMap::new()))
}

/// # Safety
/// `ptr` must be null or previously returned by `input_rs_consume_times_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_free(ptr: *mut InputConsumeTimeMap) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers exclusive ownership.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// # Safety
/// `ptr` must be valid for mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_insert(
    ptr: *mut InputConsumeTimeMap,
    seq: u32,
    consume_time_ns: i64,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).insert(seq, consume_time_ns) }
}

/// # Safety
/// `ptr` must be valid for shared read; `out_consume_time_ns` must be writable if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_get(
    ptr: *const InputConsumeTimeMap,
    seq: u32,
    out_consume_time_ns: *mut i64,
) -> bool {
    if ptr.is_null() || out_consume_time_ns.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        if let Some(t) = (*ptr).get(seq) {
            *out_consume_time_ns = t;
            true
        } else {
            false
        }
    }
}

/// # Safety
/// `ptr` must be valid for mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_remove(
    ptr: *mut InputConsumeTimeMap,
    seq: u32,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees exclusive mutable access.
    unsafe { (*ptr).remove(seq) }
}

/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_len(ptr: *const InputConsumeTimeMap) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).len() }
}

/// # Safety
/// `ptr` must be valid for shared read; `out_ptr` must be writable for `max_len` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_consume_times_export(
    ptr: *const InputConsumeTimeMap,
    out_ptr: *mut InputConsumeTimeEntry,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).export(out)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn input_rs_seq_chains_new() -> *mut InputSeqChainTable {
    Box::into_raw(Box::new(InputSeqChainTable::new()))
}

/// # Safety
/// `ptr` must be null or previously returned by `input_rs_seq_chains_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_seq_chains_free(ptr: *mut InputSeqChainTable) {
    if !ptr.is_null() {
        // SAFETY: Caller transfers exclusive ownership.
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// # Safety
/// `ptr` must be valid for mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_seq_chains_push(
    ptr: *mut InputSeqChainTable,
    seq: u32,
    chain: u32,
) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees exclusive mutable access.
        unsafe {
            (*ptr).push(seq, chain);
        }
    }
}

/// # Safety
/// `ptr` must be null or valid for shared read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_seq_chains_len(ptr: *const InputSeqChainTable) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointer.
    unsafe { (*ptr).len() }
}

/// # Safety
/// `ptr` must be valid for mutable access; `out_ptr` must be writable for `max_len` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_seq_chains_pop_chain(
    ptr: *mut InputSeqChainTable,
    head_seq: u32,
    out_ptr: *mut u32,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).pop_chain(head_seq, out)
    }
}

/// # Safety
/// `ptr` must be valid for shared read; `out_ptr` must be writable for `max_len` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_seq_chains_export(
    ptr: *const InputSeqChainTable,
    out_ptr: *mut InputSeqChainEntry,
    max_len: usize,
) -> usize {
    if ptr.is_null() || out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out_ptr, max_len);
        (*ptr).export(out)
    }
}

/// # Safety
/// If `len > 0`, `timestamps_ptr` must be valid for `len` `i64` reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_find_sample_no_later_than(
    timestamps_ptr: *const i64,
    len: usize,
    target_time_ns: i64,
) -> i64 {
    if len == 0 || timestamps_ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees valid slice of length `len`.
    let ts = unsafe { core::slice::from_raw_parts(timestamps_ptr, len) };
    find_sample_no_later_than(ts, target_time_ns)
}

/// # Safety
/// `out_sample_time_ns` and `out_alpha` must be non-null and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_compute_resample_alpha(
    current_time_ns: i64,
    other_time_ns: i64,
    sample_time_ns: i64,
    is_future: bool,
    min_delta_ns: i64,
    max_delta_ns: i64,
    max_prediction_ns: i64,
    out_sample_time_ns: *mut i64,
    out_alpha: *mut f32,
) -> bool {
    if out_sample_time_ns.is_null() || out_alpha.is_null() {
        return false;
    }
    if let Some((clamped_time, alpha)) = compute_resample_alpha(
        current_time_ns,
        other_time_ns,
        sample_time_ns,
        is_future,
        min_delta_ns,
        max_delta_ns,
        max_prediction_ns,
    ) {
        // SAFETY: Caller guarantees valid writable pointers.
        unsafe {
            *out_sample_time_ns = clamped_time;
            *out_alpha = alpha;
        }
        true
    } else {
        false
    }
}

/// # Safety
/// If `pointer_count > 0`, all three float pointers must be valid for `pointer_count * 2` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn input_rs_resample_xy_batch(
    cur_xy_ptr: *const f32,
    other_xy_ptr: *const f32,
    out_xy_ptr: *mut f32,
    pointer_count: usize,
    alpha: f32,
) {
    if pointer_count == 0 || cur_xy_ptr.is_null() || other_xy_ptr.is_null() || out_xy_ptr.is_null()
    {
        return;
    }
    let floats = pointer_count.saturating_mul(2);
    // SAFETY: Caller guarantees valid buffers of `pointer_count * 2` floats.
    unsafe {
        let cur = core::slice::from_raw_parts(cur_xy_ptr, floats);
        let other = core::slice::from_raw_parts(other_xy_ptr, floats);
        let out = core::slice::from_raw_parts_mut(out_xy_ptr, floats);
        resample_xy_batch(cur, other, out, alpha);
    }
}

// ===========================================================================
// Host Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consume_time_map_crud_and_export() {
        let mut map = InputConsumeTimeMap::new();
        assert!(map.is_empty());
        for seq in 1u32..=20 {
            assert!(map.insert(seq, (seq as i64) * 1_000));
        }
        // Duplicate seq must fail (matching std::unordered_map::emplace)
        assert!(!map.insert(10, 999));
        assert_eq!(map.get(10), Some(10_000));
        assert_eq!(map.get(99), None);

        assert!(map.remove(10));
        assert!(!map.remove(10));
        assert_eq!(map.get(10), None);
        assert_eq!(map.len(), 19);

        let mut buf = [InputConsumeTimeEntry::default(); 32];
        assert_eq!(map.export(&mut buf), 19);
    }

    #[test]
    fn test_seq_chain_table_lifo_drain() {
        let mut tbl = InputSeqChainTable::new();
        // Batch chain: 10 -> 11 -> 12 -> 13
        tbl.push(11, 10);
        tbl.push(12, 11);
        tbl.push(13, 12);
        tbl.push(99, 98); // unrelated chain

        let mut out = [0u32; 8];
        let n = tbl.pop_chain(13, &mut out);
        assert_eq!(n, 3);
        assert_eq!(&out[..3], &[12, 11, 10]);
        assert_eq!(tbl.len(), 1);
    }

    #[test]
    fn test_find_sample_no_later_than_parity() {
        let ts = [100i64, 200, 300, 400, 500, 600, 700, 800, 900];
        for target in [50, 100, 250, 400, 850, 900, 1000] {
            assert_eq!(
                find_sample_no_later_than(&ts, target),
                find_sample_no_later_than_scalar(&ts, target)
            );
        }
        assert_eq!(find_sample_no_later_than(&ts, 50), -1);
        assert_eq!(find_sample_no_later_than(&ts, 400), 3);
        assert_eq!(find_sample_no_later_than(&ts, 1000), 8);
    }

    #[test]
    fn test_resample_alpha_and_xy_batch_parity() {
        // Interpolation
        let (t, a) = compute_resample_alpha(10_000_000, 14_000_000, 12_000_000, true, 500_000, 20_000_000, 4_000_000).unwrap();
        assert_eq!(t, 12_000_000);
        assert!((a - 0.5).abs() < 1e-6);

        // Extrapolation clamped to delta/2 = 2ms
        let (t2, a2) = compute_resample_alpha(14_000_000, 10_000_000, 20_000_000, false, 500_000, 20_000_000, 4_000_000).unwrap();
        assert_eq!(t2, 16_000_000);
        assert!((a2 - (-0.5)).abs() < 1e-6);

        // 5 pointers = 10 floats (exercises 8-wide NEON + 2-float scalar tail)
        let cur = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0];
        let other = [20.0f32, 40.0, 50.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0];
        let mut neon_out = [0.0f32; 10];
        let mut scalar_out = [0.0f32; 10];
        resample_xy_batch(&cur, &other, &mut neon_out, 0.25);
        resample_xy_batch_scalar(&cur, &other, &mut scalar_out, 0.25);
        for (x, y) in neon_out.iter().zip(scalar_out.iter()) {
            assert!((x - y).abs() < 1e-5, "neon={x} scalar={y}");
        }
    }
}
