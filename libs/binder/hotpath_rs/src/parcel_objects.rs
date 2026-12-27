// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Parcel object validation, sorting, binary-searched range scans
//! (`hasBindersInRange`, `hasFileDescriptorsInRange`, `appendFrom`), and
//! NEON128 byte comparison (`compareData`, `compareDataInRange`).

use core::ptr;
use core::slice;
use core::sync::atomic::{Ordering, compiler_fence};

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8, vst1q_u8};

#[inline]
fn is_sorted_u64(arr: &[u64]) -> bool {
    if arr.len() <= 1 {
        return true;
    }
    let mut i = arr.len() - 1;
    while i > 0 {
        if arr[i - 1] > arr[i] {
            return false;
        }
        i -= 1;
    }
    true
}

#[inline]
fn insertion_sort_u64(arr: &mut [u64]) {
    let n = arr.len();
    for i in 1..n {
        let key = arr[i];
        let mut j = i;
        while j > 0 && arr[j - 1] > key {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = key;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_validate_read_data(
    objects: *mut u64,
    objects_size: usize,
    objects_sorted: *mut bool,
    next_object_hint: *mut usize,
    data_pos: usize,
    upper_bound: usize,
    flat_obj_size: usize,
    out_failed_idx: *mut usize,
    out_failed_offset: *mut u64,
) -> i32 {
    if objects_size == 0 || objects.is_null() || objects_sorted.is_null() || next_object_hint.is_null() {
        return 0;
    }

    // SAFETY: caller guarantees valid mutable pointers and slice length.
    let objs = unsafe { slice::from_raw_parts_mut(objects, objects_size) };
    let sorted = unsafe { &mut *objects_sorted };
    let hint = unsafe { &mut *next_object_hint };

    if !*sorted && objects_size > 1 {
        if !is_sorted_u64(objs) {
            insertion_sort_u64(objs);
            *hint = 0;
        }
        *sorted = true;
    }

    let ub = upper_bound as u64;
    let dp = data_pos as u64;
    let fsz = flat_obj_size as u64;

    if *hint < objects_size && ub > objs[*hint] {
        let mut next = *hint;
        while next < objects_size && ub > objs[next] {
            if dp < objs[next].saturating_add(fsz) {
                if !out_failed_idx.is_null() {
                    // SAFETY: non-null out pointer provided by caller.
                    unsafe { *out_failed_idx = next };
                }
                if !out_failed_offset.is_null() {
                    // SAFETY: non-null out pointer provided by caller.
                    unsafe { *out_failed_offset = objs[next] };
                }
                return -1;
            }
            next += 1;
        }
        *hint = next;
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_scan_objects_in_range(
    data: *const u8,
    objects: *const u64,
    objects_size: usize,
    objects_sorted: bool,
    offset: usize,
    len: usize,
    flat_obj_size: usize,
    type_a: u32,
    type_b: u32,
) -> bool {
    if objects_size == 0 || data.is_null() || objects.is_null() || len < flat_obj_size {
        return false;
    }

    // SAFETY: caller guarantees valid data and objects pointers.
    let objs = unsafe { slice::from_raw_parts(objects, objects_size) };
    let off_u64 = offset as u64;
    let end_u64 = (offset as u64).saturating_add(len as u64);
    let fsz_u64 = flat_obj_size as u64;

    let start_idx = if objects_sorted {
        objs.partition_point(|&pos| pos < off_u64)
    } else {
        0
    };

    for &pos in &objs[start_idx..] {
        if pos < off_u64 {
            continue;
        }
        if pos.saturating_add(fsz_u64) > end_u64 {
            if objects_sorted {
                break;
            }
            continue;
        }
        // Read binder_object_header.type (first u32 of flat_binder_object).
        // SAFETY: pos + flat_obj_size <= offset + len <= mDataSize.
        let hdr_type = unsafe { (data.add(pos as usize) as *const u32).read_unaligned() };
        if hdr_type == type_a || hdr_type == type_b {
            return true;
        }
    }
    false
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_count_objects_in_range(
    objects: *const u64,
    objects_size: usize,
    offset: usize,
    len: usize,
    flat_obj_size: usize,
) -> usize {
    if objects_size == 0 || objects.is_null() || len < flat_obj_size {
        return 0;
    }
    // SAFETY: caller guarantees valid objects slice.
    let objs = unsafe { slice::from_raw_parts(objects, objects_size) };
    let off_u64 = offset as u64;
    let max_pos = (offset as u64)
        .saturating_add(len as u64)
        .saturating_sub(flat_obj_size as u64);

    let mut count = 0usize;
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let lo_v = unsafe { vdupq_n_u64(off_u64) };
        let hi_v = unsafe { vdupq_n_u64(max_pos) };
        let mut acc = unsafe { vdupq_n_u64(0) };
        while i + 4 <= objects_size {
            // SAFETY: `i + 4 <= objects_size` verified above.
            unsafe {
                let v0 = vld1q_u64(objects.add(i));
                let v1 = vld1q_u64(objects.add(i + 2));
                let m0 = vandq_u64(vcgeq_u64(v0, lo_v), vcleq_u64(v0, hi_v));
                let m1 = vandq_u64(vcgeq_u64(v1, lo_v), vcleq_u64(v1, hi_v));
                acc = vsubq_u64(acc, m0);
                acc = vsubq_u64(acc, m1);
            }
            i += 4;
        }
        count += unsafe { (vgetq_lane_u64::<0>(acc) + vgetq_lane_u64::<1>(acc)) as usize };
    }

    for &pos in &objs[i..] {
        if pos >= off_u64 && pos <= max_pos {
            count += 1;
        }
    }
    count
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_compare_bytes(
    a: *const u8,
    b: *const u8,
    len: usize,
) -> i32 {
    if len == 0 || a == b {
        return 0;
    }
    if a.is_null() {
        return -1;
    }
    if b.is_null() {
        return 1;
    }

    // SAFETY: caller guarantees a and b are readable for len bytes.
    let sa = unsafe { slice::from_raw_parts(a, len) };
    let sb = unsafe { slice::from_raw_parts(b, len) };
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while i + 16 <= len {
            let va = unsafe { vld1q_u8(sa.as_ptr().add(i)) };
            let vb = unsafe { vld1q_u8(sb.as_ptr().add(i)) };
            let eq = unsafe { vceqq_u8(va, vb) };
            if unsafe { vminvq_u8(eq) } != 0xFF {
                for j in 0..16 {
                    let ca = sa[i + j];
                    let cb = sb[i + j];
                    if ca != cb {
                        return (ca as i32) - (cb as i32);
                    }
                }
            }
            i += 16;
        }
    }

    while i < len {
        let ca = sa[i];
        let cb = sb[i];
        if ca != cb {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_pad_size(s: usize) -> usize {
    if s > usize::MAX - 3 {
        return usize::MAX;
    }
    (s + 3) & !3usize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_scan_rpc_fds_in_range(
    data: *const u8,
    positions: *const u32,
    count: usize,
    offset: usize,
    limit: usize,
    fd_type: i32,
) -> bool {
    if count == 0 || data.is_null() || positions.is_null() {
        return false;
    }
    // SAFETY: caller guarantees valid slices.
    let pos_slice = unsafe { slice::from_raw_parts(positions, count) };
    for &p in pos_slice {
        let pu = p as usize;
        if offset <= pu && pu < limit {
            // SAFETY: pu < limit <= mDataSize.
            let ty = unsafe { (data.add(pu) as *const i32).read_unaligned() };
            if ty == fd_type {
                return true;
            }
        }
    }
    false
}

/// NEON128 64B-unrolled + 16B byte copy for Parcel read/write/append/realloc hotpaths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_copy_bytes(dst: *mut u8, src: *const u8, len: usize) {
    if len == 0 || dst.is_null() || src.is_null() || dst as *const u8 == src {
        return;
    }
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        while i + 64 <= len {
            // SAFETY: caller guarantees non-overlapping valid ranges of length `len`.
            unsafe {
                let v0 = vld1q_u8(src.add(i));
                let v1 = vld1q_u8(src.add(i + 16));
                let v2 = vld1q_u8(src.add(i + 32));
                let v3 = vld1q_u8(src.add(i + 48));
                vst1q_u8(dst.add(i), v0);
                vst1q_u8(dst.add(i + 16), v1);
                vst1q_u8(dst.add(i + 32), v2);
                vst1q_u8(dst.add(i + 48), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: i + 16 <= len.
            unsafe {
                let v = vld1q_u8(src.add(i));
                vst1q_u8(dst.add(i), v);
            }
            i += 16;
        }
    }
    if i < len {
        // SAFETY: remaining len - i bytes within valid bounds.
        unsafe { ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i) };
    }
}

/// NEON128 secure zeroing (with compiler fence against DSE) for `mDeallocZero` Parcels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_zero_memory(dst: *mut u8, len: usize) {
    if len == 0 || dst.is_null() {
        return;
    }
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        let zero = unsafe { vdupq_n_u8(0) };
        while i + 64 <= len {
            // SAFETY: i + 64 <= len.
            unsafe {
                vst1q_u8(dst.add(i), zero);
                vst1q_u8(dst.add(i + 16), zero);
                vst1q_u8(dst.add(i + 32), zero);
                vst1q_u8(dst.add(i + 48), zero);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: i + 16 <= len.
            unsafe { vst1q_u8(dst.add(i), zero) };
            i += 16;
        }
    }
    while i < len {
        // SAFETY: i < len.
        unsafe { ptr::write_volatile(dst.add(i), 0) };
        i += 1;
    }
    core::hint::black_box(dst);
    compiler_fence(Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: compiler-only memory barrier preventing DSE of NEON zero stores (no HW stall).
    unsafe {
        core::arch::asm!("/* {0} */", in(reg) dst, options(nostack, preserves_flags));
    }
}

/// Packs 12-byte kernel `Parcel::writeInterfaceToken` header in one shot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_interface_header(
    dst: *mut u8,
    strict_mode: i32,
    work_source: i32,
    header: i32,
) {
    if dst.is_null() {
        return;
    }
    // SAFETY: caller guarantees dst points to at least 12 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(dst, 12) };
    buf[0..4].copy_from_slice(&strict_mode.to_ne_bytes());
    buf[4..8].copy_from_slice(&work_source.to_ne_bytes());
    buf[8..12].copy_from_slice(&header.to_ne_bytes());
}

/// Overflow-safe vector allocation size check for `Parcel::readOutVectorSizeWithCheck`.
#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_check_vector_alloc_size(
    elm_size: usize,
    count: i32,
    max_alloc_size: i32,
) -> bool {
    if count < 0 {
        return true;
    }
    if elm_size > i32::MAX as usize {
        return false;
    }
    match (elm_size as i32).checked_mul(count) {
        Some(total) => total < max_alloc_size,
        None => false,
    }
}

/// Overflow-safe 3/2 capacity growth calculator for `Parcel::growData`.
/// Returns 0 on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_calc_grow_capacity(
    data_size: usize,
    add_len: usize,
    min_cap: usize,
) -> usize {
    let sum = match data_size.checked_add(add_len) {
        Some(v) => v,
        None => return 0,
    };
    if sum > usize::MAX / 3 {
        return 0;
    }
    let new_size = (sum * 3) / 2;
    if new_size <= data_size {
        return 0;
    }
    if new_size < min_cap { min_cap } else { new_size }
}

/// Binary-searches sorted `mObjects` to find how many objects fit within `desired` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_trim_objects_size(
    objects: *const u64,
    objects_size: usize,
    desired: usize,
    flat_obj_size: usize,
) -> usize {
    if objects_size == 0 || objects.is_null() || desired < flat_obj_size {
        return 0;
    }
    // SAFETY: caller guarantees objects points to objects_size sorted u64 offsets.
    let objs = unsafe { slice::from_raw_parts(objects, objects_size) };
    let max_start = (desired - flat_obj_size) as u64;
    objs.partition_point(|&pos| pos <= max_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_read_data_sort_and_overlap() {
        let mut objs = [64u64, 16, 128];
        let mut sorted = false;
        let mut hint = 0usize;
        let mut fail_idx = 0usize;
        let mut fail_off = 0u64;

        // Read [0, 16) -> OK, no overlap with object at 16 (size 24)
        let rc = unsafe {
            yasvara_binder_validate_read_data(
                objs.as_mut_ptr(),
                objs.len(),
                &mut sorted,
                &mut hint,
                0,
                16,
                24,
                &mut fail_idx,
                &mut fail_off,
            )
        };
        assert_eq!(rc, 0);
        assert!(sorted);
        assert_eq!(objs, [16, 64, 128]);
        assert_eq!(hint, 0);

        // Read [20, 28) -> overlaps object at 16..40
        let rc2 = unsafe {
            yasvara_binder_validate_read_data(
                objs.as_mut_ptr(),
                objs.len(),
                &mut sorted,
                &mut hint,
                20,
                28,
                24,
                &mut fail_idx,
                &mut fail_off,
            )
        };
        assert_eq!(rc2, -1);
        assert_eq!(fail_idx, 0);
        assert_eq!(fail_off, 16);

        // Read [40, 64) -> OK, advances hint past object 0
        let rc3 = unsafe {
            yasvara_binder_validate_read_data(
                objs.as_mut_ptr(),
                objs.len(),
                &mut sorted,
                &mut hint,
                40,
                64,
                24,
                &mut fail_idx,
                &mut fail_off,
            )
        };
        assert_eq!(rc3, 0);
        assert_eq!(hint, 1);
    }

    #[test]
    fn test_scan_objects_in_range_sorted_and_unsorted() {
        const TYPE_BINDER: u32 = 0x73622a85;
        const TYPE_FD: u32 = 0x66642a85;
        let mut buf = [0u8; 128];
        buf[16..20].copy_from_slice(&TYPE_BINDER.to_ne_bytes());
        buf[64..68].copy_from_slice(&TYPE_FD.to_ne_bytes());
        let objs = [16u64, 64u64];

        let has_fd_all = unsafe {
            yasvara_binder_scan_objects_in_range(
                buf.as_ptr(),
                objs.as_ptr(),
                objs.len(),
                true,
                0,
                128,
                24,
                TYPE_FD,
                TYPE_FD,
            )
        };
        assert!(has_fd_all);

        let has_fd_first_half = unsafe {
            yasvara_binder_scan_objects_in_range(
                buf.as_ptr(),
                objs.as_ptr(),
                objs.len(),
                true,
                0,
                64,
                24,
                TYPE_FD,
                TYPE_FD,
            )
        };
        assert!(!has_fd_first_half);
    }

    #[test]
    fn test_compare_bytes_and_pad_size() {
        let a = b"abcdefghijklmnopqrstuvwxyz012345";
        let mut b = *a;
        assert_eq!(unsafe { yasvara_binder_compare_bytes(a.as_ptr(), b.as_ptr(), a.len()) }, 0);
        b[20] = b'z';
        assert!(unsafe { yasvara_binder_compare_bytes(a.as_ptr(), b.as_ptr(), a.len()) } < 0);
        assert_eq!(yasvara_binder_pad_size(0), 0);
        assert_eq!(yasvara_binder_pad_size(1), 4);
        assert_eq!(yasvara_binder_pad_size(4), 4);
        assert_eq!(yasvara_binder_pad_size(5), 8);
    }

    #[test]
    fn test_copy_zero_header_and_math_helpers() {
        let src: Vec<u8> = (0..137u8).collect();
        let mut dst = vec![0xFFu8; 137];
        unsafe { yasvara_binder_copy_bytes(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
        assert_eq!(dst, src);

        unsafe { yasvara_binder_zero_memory(dst.as_mut_ptr(), dst.len()) };
        assert!(dst.iter().all(|&b| b == 0));

        let mut hdr = [0u8; 12];
        unsafe { yasvara_binder_pack_interface_header(hdr.as_mut_ptr(), 0x11, -1, 0x53595354) };
        assert_eq!(i32::from_ne_bytes(hdr[0..4].try_into().unwrap()), 0x11);
        assert_eq!(i32::from_ne_bytes(hdr[4..8].try_into().unwrap()), -1);
        assert_eq!(i32::from_ne_bytes(hdr[8..12].try_into().unwrap()), 0x53595354);

        assert!(yasvara_binder_check_vector_alloc_size(4, 1000, 1_000_000));
        assert!(!yasvara_binder_check_vector_alloc_size(4, 250_000, 1_000_000));
        assert!(!yasvara_binder_check_vector_alloc_size(1024, i32::MAX, 1_000_000));

        assert_eq!(yasvara_binder_calc_grow_capacity(16, 16, 128), 128);
        assert_eq!(yasvara_binder_calc_grow_capacity(100, 100, 128), 300);
        assert_eq!(yasvara_binder_calc_grow_capacity(usize::MAX, 1, 128), 0);

        let objs = [16u64, 48, 96, 160];
        assert_eq!(
            unsafe { yasvara_binder_trim_objects_size(objs.as_ptr(), objs.len(), 120, 24) },
            3
        );
        assert_eq!(
            unsafe { yasvara_binder_trim_objects_size(objs.as_ptr(), objs.len(), 20, 24) },
            0
        );
    }
}
