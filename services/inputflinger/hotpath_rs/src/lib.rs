// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Rust Edition 2024 handwritten baseline AArch64 NEON128 hot-path kernels for
//! Android `services/inputflinger` (`libinputdispatcher` + `libinputreader`).
//!
//! 1. `InputFlingerAnrTable`: Flat SoA replacement for `AnrTracker`'s dual `std::multiset`
//!    red-black trees — eliminates 2 heap allocs + 2 frees per dispatched touch event with
//!    NEON128 2-wide `u64`/`i64` scanning and O(1) cached minimum.
//! 2. `inputflinger_rs_assign_pointer_ids_neon`: NEON128 4-wide exact `i64` squared
//!    Euclidean distance matrix (`vmull_s32`/`vmlal_s32`) + stack binary min-heap for
//!    `TouchInputMapper::assignPointerIds` at 240Hz–16kHz multi-touch.
//!
//! Strictly baseline AArch64 NEON128 (0 SVE/SVE2).

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use core::arch::aarch64::{
    vandq_u64, vceqq_s64, vceqq_u64, vdupq_n_s32, vdupq_n_s64, vdupq_n_u64, vget_low_s32,
    vgetq_lane_s64, vld1q_s32, vld1q_s64, vld1q_u64, vmaxvq_u32, vmlal_high_s32, vmlal_s32,
    vmull_high_s32, vmull_s32, vreinterpretq_u32_u64, vsubq_s32,
};

// ============================================================================
// 1. InputFlingerAnrTable (Flat SoA + NEON128 Scan + O(1) Cached Min)
// ============================================================================

pub struct InputFlingerAnrTable {
    timeouts: Vec<i64>,
    pre_anr_times: Vec<i64>,
    tokens: Vec<usize>,
    min_anr_idx: usize,

    pre_times: Vec<i64>,
    pre_tokens: Vec<usize>,
    min_pre_idx: usize,
}

impl InputFlingerAnrTable {
    fn new() -> Self {
        Self {
            timeouts: Vec::with_capacity(16),
            pre_anr_times: Vec::with_capacity(16),
            tokens: Vec::with_capacity(16),
            min_anr_idx: usize::MAX,
            pre_times: Vec::with_capacity(16),
            pre_tokens: Vec::with_capacity(16),
            min_pre_idx: usize::MAX,
        }
    }

    #[inline]
    fn recompute_min_anr(&mut self) {
        let len = self.timeouts.len();
        if len == 0 {
            self.min_anr_idx = usize::MAX;
            return;
        }
        let mut best_idx = 0usize;
        let mut best_t = self.timeouts[0];
        let mut best_tok = self.tokens[0];
        for i in 1..len {
            let t = self.timeouts[i];
            let tok = self.tokens[i];
            if t < best_t || (t == best_t && tok < best_tok) {
                best_idx = i;
                best_t = t;
                best_tok = tok;
            }
        }
        self.min_anr_idx = best_idx;
    }

    #[inline]
    fn recompute_min_pre(&mut self) {
        let len = self.pre_times.len();
        if len == 0 {
            self.min_pre_idx = usize::MAX;
            return;
        }
        let mut best_idx = 0usize;
        let mut best_t = self.pre_times[0];
        let mut best_tok = self.pre_tokens[0];
        for i in 1..len {
            let t = self.pre_times[i];
            let tok = self.pre_tokens[i];
            if t < best_t || (t == best_t && tok < best_tok) {
                best_idx = i;
                best_t = t;
                best_tok = tok;
            }
        }
        self.min_pre_idx = best_idx;
    }

    #[inline]
    fn find_pair_neon(times: &[i64], tokens: &[usize], target_time: i64, target_tok: usize) -> Option<usize> {
        let len = times.len();
        let mut i = 0usize;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: Baseline AArch64 NEON128 2-wide `i64`/`u64` simultaneous compare.
            unsafe {
                let vt = vdupq_n_s64(target_time);
                let vk = vdupq_n_u64(target_tok as u64);
                let t_ptr = times.as_ptr();
                let k_ptr = tokens.as_ptr() as *const u64;
                while i + 2 <= len {
                    let eq_t = vceqq_s64(vld1q_s64(t_ptr.add(i)), vt);
                    let eq_k = vceqq_u64(vld1q_u64(k_ptr.add(i)), vk);
                    let both = vandq_u64(eq_t, eq_k);
                    if vmaxvq_u32(vreinterpretq_u32_u64(both)) != 0 {
                        if times[i] == target_time && tokens[i] == target_tok {
                            return Some(i);
                        }
                        return Some(i + 1);
                    }
                    i += 2;
                }
            }
        }

        while i < len {
            if times[i] == target_time && tokens[i] == target_tok {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn insert(&mut self, timeout_ns: i64, pre_anr_ns: i64, token: usize) {
        let idx = self.timeouts.len();
        self.timeouts.push(timeout_ns);
        self.pre_anr_times.push(pre_anr_ns);
        self.tokens.push(token);
        if self.min_anr_idx == usize::MAX
            || timeout_ns < self.timeouts[self.min_anr_idx]
            || (timeout_ns == self.timeouts[self.min_anr_idx] && token < self.tokens[self.min_anr_idx])
        {
            self.min_anr_idx = idx;
        }

        let pidx = self.pre_times.len();
        self.pre_times.push(pre_anr_ns);
        self.pre_tokens.push(token);
        if self.min_pre_idx == usize::MAX
            || pre_anr_ns < self.pre_times[self.min_pre_idx]
            || (pre_anr_ns == self.pre_times[self.min_pre_idx] && token < self.pre_tokens[self.min_pre_idx])
        {
            self.min_pre_idx = pidx;
        }
    }

    fn erase(&mut self, timeout_ns: i64, token: usize) -> bool {
        let Some(idx) = Self::find_pair_neon(&self.timeouts, &self.tokens, timeout_ns, token) else {
            return false;
        };
        let pre_t = self.pre_anr_times[idx];
        let last = self.timeouts.len() - 1;
        self.timeouts.swap_remove(idx);
        self.pre_anr_times.swap_remove(idx);
        self.tokens.swap_remove(idx);

        if idx == self.min_anr_idx {
            self.recompute_min_anr();
        } else if self.min_anr_idx == last {
            self.min_anr_idx = idx;
        }

        if let Some(pidx) = Self::find_pair_neon(&self.pre_times, &self.pre_tokens, pre_t, token) {
            let plast = self.pre_times.len() - 1;
            self.pre_times.swap_remove(pidx);
            self.pre_tokens.swap_remove(pidx);
            if pidx == self.min_pre_idx {
                self.recompute_min_pre();
            } else if self.min_pre_idx == plast {
                self.min_pre_idx = pidx;
            }
        }
        true
    }

    fn erase_token(&mut self, token: usize) -> usize {
        let mut removed = 0usize;
        let mut i = 0usize;
        while i < self.tokens.len() {
            if self.tokens[i] == token {
                let pre_t = self.pre_anr_times[i];
                self.timeouts.swap_remove(i);
                self.pre_anr_times.swap_remove(i);
                self.tokens.swap_remove(i);
                removed += 1;
                if let Some(pidx) = Self::find_pair_neon(&self.pre_times, &self.pre_tokens, pre_t, token) {
                    self.pre_times.swap_remove(pidx);
                    self.pre_tokens.swap_remove(pidx);
                }
            } else {
                i += 1;
            }
        }
        if removed > 0 {
            self.recompute_min_anr();
            self.recompute_min_pre();
        }
        removed
    }

    fn clear(&mut self) {
        self.timeouts.clear();
        self.pre_anr_times.clear();
        self.tokens.clear();
        self.min_anr_idx = usize::MAX;
        self.pre_times.clear();
        self.pre_tokens.clear();
        self.min_pre_idx = usize::MAX;
    }

    fn pop_next_pre_anr(&mut self) -> usize {
        if self.min_pre_idx == usize::MAX || self.pre_times.is_empty() {
            return 0;
        }
        let token = self.pre_tokens[self.min_pre_idx];
        let mut i = 0usize;
        while i < self.pre_tokens.len() {
            if self.pre_tokens[i] == token {
                self.pre_times.swap_remove(i);
                self.pre_tokens.swap_remove(i);
            } else {
                i += 1;
            }
        }
        self.recompute_min_pre();
        token
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn inputflinger_rs_anr_new() -> *mut InputFlingerAnrTable {
    Box::into_raw(Box::new(InputFlingerAnrTable::new()))
}

/// # Safety
/// `table` must be null or a pointer returned by `inputflinger_rs_anr_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_free(table: *mut InputFlingerAnrTable) {
    if !table.is_null() {
        // SAFETY: Caller transfers ownership back to Rust.
        drop(unsafe { Box::from_raw(table) });
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_insert(
    table: *mut InputFlingerAnrTable,
    timeout_ns: i64,
    pre_anr_ns: i64,
    token: usize,
) {
    if let Some(t) = unsafe { table.as_mut() } {
        t.insert(timeout_ns, pre_anr_ns, token);
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_erase(
    table: *mut InputFlingerAnrTable,
    timeout_ns: i64,
    token: usize,
) -> bool {
    if let Some(t) = unsafe { table.as_mut() } {
        t.erase(timeout_ns, token)
    } else {
        false
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_erase_token(
    table: *mut InputFlingerAnrTable,
    token: usize,
) -> usize {
    if let Some(t) = unsafe { table.as_mut() } {
        t.erase_token(token)
    } else {
        0
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_clear(table: *mut InputFlingerAnrTable) {
    if let Some(t) = unsafe { table.as_mut() } {
        t.clear();
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_empty(table: *const InputFlingerAnrTable) -> bool {
    if let Some(t) = unsafe { table.as_ref() } {
        t.timeouts.is_empty()
    } else {
        true
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_first_timeout(
    table: *const InputFlingerAnrTable,
) -> i64 {
    if let Some(t) = unsafe { table.as_ref() } {
        if t.min_anr_idx == usize::MAX || t.timeouts.is_empty() {
            i64::MAX
        } else {
            t.timeouts[t.min_anr_idx]
        }
    } else {
        i64::MAX
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_first_token(
    table: *const InputFlingerAnrTable,
) -> usize {
    if let Some(t) = unsafe { table.as_ref() } {
        if t.min_anr_idx == usize::MAX || t.tokens.is_empty() {
            0
        } else {
            t.tokens[t.min_anr_idx]
        }
    } else {
        0
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_first_pre_anr_timeout(
    table: *const InputFlingerAnrTable,
) -> i64 {
    if let Some(t) = unsafe { table.as_ref() } {
        if t.min_pre_idx == usize::MAX || t.pre_times.is_empty() {
            i64::MAX
        } else {
            t.pre_times[t.min_pre_idx]
        }
    } else {
        i64::MAX
    }
}

/// # Safety
/// `table` must be a valid non-null pointer from `inputflinger_rs_anr_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_anr_pop_next_pre_anr(
    table: *mut InputFlingerAnrTable,
) -> usize {
    if let Some(t) = unsafe { table.as_mut() } {
        t.pop_next_pre_anr()
    } else {
        0
    }
}

// ============================================================================
// 2. Handwritten NEON128 Multi-Touch Pointer ID Assignment
// ============================================================================

const MAX_POINTERS: usize = 16;

#[derive(Clone, Copy, Default)]
struct HeapElem {
    dist_sq: u64,
    cur_idx: u8,
    last_idx: u8,
}

/// Computes pointer ID assignments matching `TouchInputMapper::assignPointerIds`
/// using handwritten AArch64 NEON128 4-wide exact `i64` squared Euclidean distance
/// (`vmull_s32` + `vmlal_s32`) and an in-place stack binary min-heap.
///
/// # Safety
/// `cur_x`, `cur_y`, `cur_tool`, `out_assigned_ids` must be valid for `cur_count` (`<= 16`).
/// `last_x`, `last_y`, `last_tool`, `last_id` must be valid for `last_count` (`<= 16`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inputflinger_rs_assign_pointer_ids_neon(
    cur_x: *const i32,
    cur_y: *const i32,
    cur_tool: *const i32,
    cur_count: u32,
    last_x: *const i32,
    last_y: *const i32,
    last_tool: *const i32,
    last_id: *const u32,
    last_count: u32,
    out_assigned_ids: *mut u32,
) {
    let cur_n = (cur_count as usize).min(MAX_POINTERS);
    let last_n = (last_count as usize).min(MAX_POINTERS);
    if cur_n == 0 || out_assigned_ids.is_null() {
        return;
    }

    // SAFETY: Caller guarantees slices are valid for `cur_n` and `last_n`.
    let out = unsafe { core::slice::from_raw_parts_mut(out_assigned_ids, cur_n) };

    if last_n == 0 {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = i as u32;
        }
        return;
    }

    let cx = unsafe { core::slice::from_raw_parts(cur_x, cur_n) };
    let cy = unsafe { core::slice::from_raw_parts(cur_y, cur_n) };
    let ct = unsafe { core::slice::from_raw_parts(cur_tool, cur_n) };
    let lx = unsafe { core::slice::from_raw_parts(last_x, last_n) };
    let ly = unsafe { core::slice::from_raw_parts(last_y, last_n) };
    let lt = unsafe { core::slice::from_raw_parts(last_tool, last_n) };
    let lid = unsafe { core::slice::from_raw_parts(last_id, last_n) };

    if cur_n == 1 && last_n == 1 && ct[0] == lt[0] {
        out[0] = lid[0];
        return;
    }

    let mut heap = [HeapElem::default(); MAX_POINTERS * MAX_POINTERS];
    let mut heap_size = 0usize;

    for ci in 0..cur_n {
        let x0 = cx[ci];
        let y0 = cy[ci];
        let t0 = ct[ci];
        let mut li = 0usize;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: Baseline AArch64 NEON128 4-wide exact i64 squared distance.
            unsafe {
                let vx0 = vdupq_n_s32(x0);
                let vy0 = vdupq_n_s32(y0);
                while li + 4 <= last_n {
                    let dx = vsubq_s32(vx0, vld1q_s32(lx.as_ptr().add(li)));
                    let dy = vsubq_s32(vy0, vld1q_s32(ly.as_ptr().add(li)));
                    let d_lo = vmlal_s32(
                        vmull_s32(vget_low_s32(dx), vget_low_s32(dx)),
                        vget_low_s32(dy),
                        vget_low_s32(dy),
                    );
                    let d_hi = vmlal_high_s32(vmull_high_s32(dx, dx), dy, dy);
                    let dists = [
                        vgetq_lane_s64(d_lo, 0) as u64,
                        vgetq_lane_s64(d_lo, 1) as u64,
                        vgetq_lane_s64(d_hi, 0) as u64,
                        vgetq_lane_s64(d_hi, 1) as u64,
                    ];
                    for k in 0..4 {
                        if t0 == lt[li + k] {
                            heap[heap_size] = HeapElem {
                                dist_sq: dists[k] & 0x0000_FFFF_FFFF_FFFF,
                                cur_idx: ci as u8,
                                last_idx: (li + k) as u8,
                            };
                            heap_size += 1;
                        }
                    }
                    li += 4;
                }
            }
        }

        while li < last_n {
            if t0 == lt[li] {
                let dx = (x0 as i64) - (lx[li] as i64);
                let dy = (y0 as i64) - (ly[li] as i64);
                let dist_sq = ((dx * dx + dy * dy) as u64) & 0x0000_FFFF_FFFF_FFFF;
                heap[heap_size] = HeapElem {
                    dist_sq,
                    cur_idx: ci as u8,
                    last_idx: li as u8,
                };
                heap_size += 1;
            }
            li += 1;
        }
    }

    // Build binary min-heap (Floyd's heapify).
    let mut start = heap_size / 2;
    while start != 0 {
        start -= 1;
        let mut parent = start;
        loop {
            let mut child = parent * 2 + 1;
            if child >= heap_size {
                break;
            }
            if child + 1 < heap_size && heap[child + 1].dist_sq < heap[child].dist_sq {
                child += 1;
            }
            if heap[parent].dist_sq <= heap[child].dist_sq {
                break;
            }
            heap.swap(parent, child);
            parent = child;
        }
    }

    let mut matched_last_mask: u32 = 0;
    let mut matched_cur_mask: u32 = 0;
    let mut used_id_mask: u32 = 0;
    let mut first = true;

    let max_matches = cur_n.min(last_n);
    for _ in 0..max_matches {
        while heap_size > 0 {
            if first {
                first = false;
            } else {
                heap[0] = heap[heap_size];
                let mut parent = 0usize;
                loop {
                    let mut child = parent * 2 + 1;
                    if child >= heap_size {
                        break;
                    }
                    if child + 1 < heap_size && heap[child + 1].dist_sq < heap[child].dist_sq {
                        child += 1;
                    }
                    if heap[parent].dist_sq <= heap[child].dist_sq {
                        break;
                    }
                    heap.swap(parent, child);
                    parent = child;
                }
            }
            heap_size -= 1;

            let ci = heap[0].cur_idx as usize;
            if (matched_cur_mask & (1u32 << ci)) != 0 {
                continue;
            }
            let li = heap[0].last_idx as usize;
            if (matched_last_mask & (1u32 << li)) != 0 {
                continue;
            }
            matched_cur_mask |= 1u32 << ci;
            matched_last_mask |= 1u32 << li;
            let id = lid[li];
            out[ci] = id;
            used_id_mask |= 1u32 << id;
            break;
        }
    }

    // Assign lowest unused IDs to remaining unmatched current pointers.
    let unmatched = cur_n - (matched_cur_mask.count_ones() as usize);
    for _ in 0..unmatched {
        let ci = (!matched_cur_mask).trailing_zeros() as usize;
        matched_cur_mask |= 1u32 << ci;
        let id = (!used_id_mask).trailing_zeros();
        used_id_mask |= 1u32 << id;
        out[ci] = id;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anr_table_full_lifecycle() {
        let t = inputflinger_rs_anr_new();
        // SAFETY: Valid pointer from `inputflinger_rs_anr_new`.
        unsafe {
            assert!(inputflinger_rs_anr_empty(t));
            assert_eq!(inputflinger_rs_anr_first_timeout(t), i64::MAX);
            assert_eq!(inputflinger_rs_anr_first_pre_anr_timeout(t), i64::MAX);

            inputflinger_rs_anr_insert(t, 500, 300, 0x2000);
            inputflinger_rs_anr_insert(t, 500, 250, 0x1000);
            inputflinger_rs_anr_insert(t, 200, 150, 0x3000);
            assert!(!inputflinger_rs_anr_empty(t));
            assert_eq!(inputflinger_rs_anr_first_timeout(t), 200);
            assert_eq!(inputflinger_rs_anr_first_token(t), 0x3000);
            assert_eq!(inputflinger_rs_anr_first_pre_anr_timeout(t), 150);

            assert!(inputflinger_rs_anr_erase(t, 200, 0x3000));
            // Identical timeout 500: smaller token 0x1000 must win!
            assert_eq!(inputflinger_rs_anr_first_timeout(t), 500);
            assert_eq!(inputflinger_rs_anr_first_token(t), 0x1000);

            // Pop pre-ANR removes all entries for winning token 0x1000.
            assert_eq!(inputflinger_rs_anr_pop_next_pre_anr(t), 0x1000);
            assert_eq!(inputflinger_rs_anr_first_pre_anr_timeout(t), 300);

            assert_eq!(inputflinger_rs_anr_erase_token(t, 0x1000), 1);
            assert_eq!(inputflinger_rs_anr_first_token(t), 0x2000);

            inputflinger_rs_anr_clear(t);
            assert!(inputflinger_rs_anr_empty(t));
            inputflinger_rs_anr_free(t);
        }
    }

    #[test]
    fn test_assign_pointer_ids_neon_multitouch() {
        // 5 fingers moved slightly + 1 new finger added; last had IDs [4, 2, 7, 1, 9].
        let last_x = [100, 500, 900, 200, 700];
        let last_y = [100, 500, 900, 800, 300];
        let last_tool = [1, 1, 1, 1, 1];
        let last_id = [4u32, 2, 7, 1, 9];

        // Shuffled order + 1 new finger at (1200, 1200)
        let cur_x = [905, 102, 1200, 503, 704, 198];
        let cur_y = [898, 104, 1200, 499, 301, 802];
        let cur_tool = [1, 1, 1, 1, 1, 1];
        let mut out = [99u32; 6];

        // SAFETY: Valid stack arrays.
        unsafe {
            inputflinger_rs_assign_pointer_ids_neon(
                cur_x.as_ptr(),
                cur_y.as_ptr(),
                cur_tool.as_ptr(),
                6,
                last_x.as_ptr(),
                last_y.as_ptr(),
                last_tool.as_ptr(),
                last_id.as_ptr(),
                5,
                out.as_mut_ptr(),
            );
        }
        // Index 2 is unmatched -> gets lowest unused ID = 0.
        assert_eq!(out, [7, 4, 0, 2, 9, 1]);
    }
}
