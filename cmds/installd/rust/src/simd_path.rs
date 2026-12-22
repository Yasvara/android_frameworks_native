// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// simd_path.rs — NEON-accelerated package/APK/subpath validation & dual-lane HW CRC32C path hash.
// Target: SM8735 (Cortex-A720 + X4, ARMv9.2 +neon,+crc,+lse).

use core::slice;

const MAX_PACKAGE_LEN: usize = 255;
const MAX_PATH_LEN: usize = 4096;

/// Allowed Android APK installation root prefixes.
const ALLOWED_APK_ROOTS: &[&[u8]] = &[
    b"/data/app/",
    b"/system/",
    b"/vendor/",
    b"/product/",
    b"/system_ext/",
    b"/oem/",
    b"/apex/",
    b"/mnt/expand/",
];

#[inline(always)]
fn is_ascii_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline(always)]
fn is_pkg_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Fast check that no byte in `bytes` is NUL or an ASCII control char (< 0x20 or 0x7f).
/// Uses AArch64 NEON 16-byte vectorized scan on SM8735.
#[inline]
pub fn has_no_control_or_nul(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        let len = bytes.len();
        unsafe {
            let v_low = vdupq_n_u8(0x20);
            let v_del = vdupq_n_u8(0x7f);
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let lt_space = vcltq_u8(chunk, v_low);
                let eq_del = vceqq_u8(chunk, v_del);
                let bad = vorrq_u8(lt_space, eq_del);
                if vmaxvq_u8(bad) != 0 {
                    return false;
                }
                i += 16;
            }
        }
        while i < len {
            let b = bytes[i];
            if b < 0x20 || b == 0x7f {
                return false;
            }
            i += 1;
        }
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        bytes.iter().all(|&b| b >= 0x20 && b != 0x7f)
    }
}

/// Validate an Android package name (100% faithful to AOSP `installd/utils.cpp` `is_valid_package_name`).
/// Rules:
/// - 1..=255 bytes
/// - Base segment(s) before optional `-` suffix: each dot-separated segment starts with `[A-Za-z]`
///   and continues with `[A-Za-z0-9_]` (supports single-segment `"android"` as well as dotted names)
/// - Optional `-` suffix (used by randomized `/data/app/~~.../com.pkg-abc123==`): `[A-Za-z0-9_\-=]*`
pub fn validate_package_name(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_PACKAGE_LEN {
        return false;
    }

    // NEON fast-reject for bytes outside `[b'-', b'z']` (covers `-`, `.`, `0-9`, `=`, `A-Z`, `_`, `a-z`).
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        let len = bytes.len();
        unsafe {
            let v_lo = vdupq_n_u8(b'-');
            let v_hi = vdupq_n_u8(b'z');
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let too_low = vcltq_u8(chunk, v_lo);
                let too_high = vcgtq_u8(chunk, v_hi);
                if vmaxvq_u8(vorrq_u8(too_low, too_high)) != 0 {
                    return false;
                }
                i += 16;
            }
        }
    }

    let mut front = true;
    let mut idx = 0usize;
    let len = bytes.len();

    while idx < len && bytes[idx] != b'-' {
        let b = bytes[idx];
        if is_ascii_alpha(b) {
            front = false;
        } else if !front && (b.is_ascii_digit() || b == b'_') {
            // valid continuation
        } else if b == b'.' {
            if front {
                return false;
            }
            front = true;
        } else {
            return false;
        }
        idx += 1;
    }

    if front {
        return false;
    }

    while idx < len {
        let b = bytes[idx];
        if !(is_pkg_char(b) || b == b'-' || b == b'=') {
            return false;
        }
        idx += 1;
    }

    true
}

/// Fast AArch64 NEON 16-byte NUL byte finder (ideal for `getdents64` `d_name` parsing).
#[inline]
pub fn find_nul_neon(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let len = bytes.len();
        let mut i = 0usize;
        unsafe {
            let v_nul = vdupq_n_u8(0);
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let eq = vceqq_u8(chunk, v_nul);
                let narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
                let mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
                if mask != 0 {
                    return Some(i + ((mask.trailing_zeros() as usize) >> 2));
                }
                i += 16;
            }
        }
        while i < len {
            if bytes[i] == 0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        bytes.iter().position(|&b| b == 0)
    }
}

/// Fast AArch64 NEON filename validator (non-empty, not `.` or `..`, no `'/'` or `'\0'`).
#[inline]
pub fn is_valid_filename_fast(bytes: &[u8]) -> bool {
    let len = bytes.len();
    if len == 0 || bytes == b"." || bytes == b".." {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        unsafe {
            let v_slash = vdupq_n_u8(b'/');
            let v_nul = vdupq_n_u8(0);
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let bad = vorrq_u8(vceqq_u8(chunk, v_slash), vceqq_u8(chunk, v_nul));
                if vmaxvq_u8(bad) != 0 {
                    return false;
                }
                i += 16;
            }
        }
        while i < len {
            let b = bytes[i];
            if b == b'/' || b == 0 {
                return false;
            }
            i += 1;
        }
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        !bytes.iter().any(|&b| b == b'/' || b == 0)
    }
}

/// Zero-allocation AArch64 NEON validator for Binder path arguments:
/// non-empty, starts with `'/'`, no `'\0'` or `'\n'`, and no `/../` or trailing `/..` traversal.
#[inline]
pub fn is_valid_path_arg_fast(bytes: &[u8]) -> bool {
    let len = bytes.len();
    if len == 0 || bytes[0] != b'/' {
        return false;
    }
    #[inline(always)]
    fn is_dotdot_at(bytes: &[u8], i: usize) -> bool {
        i > 0
            && bytes[i - 1] == b'/'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'.'
            && (i + 2 == bytes.len() || bytes[i + 2] == b'/')
    }

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        unsafe {
            let v_nul = vdupq_n_u8(0);
            let v_nl = vdupq_n_u8(b'\n');
            let v_dot = vdupq_n_u8(b'.');
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let bad = vorrq_u8(vceqq_u8(chunk, v_nul), vceqq_u8(chunk, v_nl));
                if vmaxvq_u8(bad) != 0 {
                    return false;
                }
                let eq_dot = vceqq_u8(chunk, v_dot);
                if vmaxvq_u8(eq_dot) != 0 {
                    for j in i..i + 16 {
                        if bytes[j] == b'.' && is_dotdot_at(bytes, j) {
                            return false;
                        }
                    }
                }
                i += 16;
            }
        }
        while i < len {
            let b = bytes[i];
            if b == 0 || b == b'\n' {
                return false;
            }
            if b == b'.' && is_dotdot_at(bytes, i) {
                return false;
            }
            i += 1;
        }
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 || b == b'\n' {
                return false;
            }
            if b == b'.' && is_dotdot_at(bytes, i) {
                return false;
            }
        }
        true
    }
}

/// Check that a path contains no `..`, `.` traversal segments or `//` double slashes.
/// Uses AArch64 NEON 16-byte slash scanning (`vceqq_u8` + `vshrn_n_u16` + `ctz >> 2`).
fn has_no_traversal(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        // Find next '/'
        let start = i;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let v_slash = vdupq_n_u8(b'/');
            while i + 16 <= len {
                let chunk = vld1q_u8(bytes.as_ptr().add(i));
                let eq = vceqq_u8(chunk, v_slash);
                let narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
                let mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
                if mask != 0 {
                    i += (mask.trailing_zeros() as usize) >> 2;
                    break;
                }
                i += 16;
            }
        }
        while i < len && bytes[i] != b'/' {
            i += 1;
        }
        let seg = &bytes[start..i];
        if seg.is_empty() {
            // Leading '/' is handled by caller; consecutive '//' or trailing '/' rejected.
            if start > 0 {
                return false;
            }
        } else if seg == b"." || seg == b".." {
            return false;
        }
        if i < len && bytes[i] == b'/' {
            i += 1;
            if i == len {
                // Trailing slash
                return false;
            }
        }
    }
    true
}

/// Validate an absolute APK path against traversal, control chars, and allowed Android roots.
pub fn validate_apk_path(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_PATH_LEN || bytes[0] != b'/' {
        return false;
    }
    if !has_no_control_or_nul(bytes) {
        return false;
    }
    if !ALLOWED_APK_ROOTS.iter().any(|prefix| bytes.starts_with(prefix)) {
        return false;
    }
    has_no_traversal(&bytes[1..])
}

/// Validate a relative subpath (no leading `/`, no `..`/`.` segments, no `//`, no control/NUL).
pub fn validate_subpath(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_PATH_LEN || bytes[0] == b'/' {
        return false;
    }
    if !has_no_control_or_nul(bytes) {
        return false;
    }
    has_no_traversal(bytes)
}

/// Dual-lane 64-bit hardware CRC32C hash on AArch64 SM8735 (with scalar Castagnoli fallback).
#[inline]
pub fn hash_path(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut h0: u32 = 0x811c_9dc5;
        let mut h1: u32 = 0x9e37_79b9 ^ (bytes.len() as u32);
        let mut i = 0usize;
        let len = bytes.len();
        unsafe {
            while i + 16 <= len {
                let lo = core::ptr::read_unaligned(bytes.as_ptr().add(i) as *const u64);
                let hi = core::ptr::read_unaligned(bytes.as_ptr().add(i + 8) as *const u64);
                h0 = __crc32cd(h0, lo);
                h1 = __crc32cd(h1, hi);
                i += 16;
            }
            if i + 8 <= len {
                let v = core::ptr::read_unaligned(bytes.as_ptr().add(i) as *const u64);
                h0 = __crc32cd(h0, v);
                i += 8;
            }
            while i < len {
                h1 = __crc32cb(h1, *bytes.get_unchecked(i));
                i += 1;
            }
            // Final avalanche mix via hardware CRC32C
            let mix0 = __crc32cd(h0, (h1 as u64) | ((len as u64) << 32));
            let mix1 = __crc32cd(h1, (mix0 as u64).rotate_left(17));
            ((mix1 as u64) << 32) | (mix0 as u64)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[inline(always)]
        fn crc32c_u8(mut crc: u32, b: u8) -> u32 {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0x82f6_3b78 & mask);
            }
            crc
        }
        #[inline(always)]
        fn crc32c_u64(mut crc: u32, v: u64) -> u32 {
            for b in v.to_le_bytes() {
                crc = crc32c_u8(crc, b);
            }
            crc
        }
        let mut h0: u32 = 0x811c_9dc5;
        let mut h1: u32 = 0x9e37_79b9 ^ (bytes.len() as u32);
        let mut i = 0usize;
        let len = bytes.len();
        while i + 16 <= len {
            let lo = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().unwrap());
            h0 = crc32c_u64(h0, lo);
            h1 = crc32c_u64(h1, hi);
            i += 16;
        }
        if i + 8 <= len {
            let v = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            h0 = crc32c_u64(h0, v);
            i += 8;
        }
        while i < len {
            h1 = crc32c_u8(h1, bytes[i]);
            i += 1;
        }
        let mix0 = crc32c_u64(h0, (h1 as u64) | ((len as u64) << 32));
        let mix1 = crc32c_u64(h1, (mix0 as u64).rotate_left(17));
        ((mix1 as u64) << 32) | (mix0 as u64)
    }
}

// ============================================================================
// C FFI Exports (matches installd_rs.h)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn installd_rs_validate_package_name(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    validate_package_name(bytes)
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_validate_apk_path(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    validate_apk_path(bytes)
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_validate_subpath(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    validate_subpath(bytes)
}

#[no_mangle]
pub unsafe extern "C" fn installd_rs_hash_path(ptr: *const u8, len: usize) -> u64 {
    if ptr.is_null() {
        return 0;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    hash_path(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_package_name_validation() {
        assert!(validate_package_name(b"com.yasvara.settings"));
        assert!(validate_package_name(b"com.example.app_v2.sub_pkg"));
        assert!(validate_package_name(b"com.example.app-AbC123_=="));
        assert!(validate_package_name(b"android"));
        assert!(validate_package_name(b"a.b"));
        assert!(!validate_package_name(b""));
        assert!(!validate_package_name(b".com.example"));
        assert!(!validate_package_name(b"com.example."));
        assert!(!validate_package_name(b"com..example"));
        assert!(!validate_package_name(b"com.123bad"));
        assert!(!validate_package_name(b"com.bad/slash"));
        assert!(!validate_package_name(b"com.bad\0nul"));
        assert!(!validate_package_name(b"-leadingdash"));
    }

    #[test]
    fn test_apk_path_validation() {
        assert!(validate_apk_path(b"/data/app/~~abc==/com.foo-123/base.apk"));
        assert!(validate_apk_path(b"/system/priv-app/Settings/Settings.apk"));
        assert!(validate_apk_path(b"/apex/com.android.art/javalib/core.jar"));
        assert!(!validate_apk_path(b""));
        assert!(!validate_apk_path(b"data/app/base.apk"));
        assert!(!validate_apk_path(b"/data/app/../system/base.apk"));
        assert!(!validate_apk_path(b"/data/app/./base.apk"));
        assert!(!validate_apk_path(b"/data/app//base.apk"));
        assert!(!validate_apk_path(b"/tmp/evil.apk"));
        assert!(!validate_apk_path(b"/data/app/evil\0.apk"));
    }

    #[test]
    fn test_subpath_validation() {
        assert!(validate_subpath(b"cache/http/v1"));
        assert!(validate_subpath(b"code_cache"));
        assert!(!validate_subpath(b""));
        assert!(!validate_subpath(b"/abs/path"));
        assert!(!validate_subpath(b"a/../b"));
        assert!(!validate_subpath(b"a/./b"));
        assert!(!validate_subpath(b"a//b"));
        assert!(!validate_subpath(b"a/b/"));
    }

    #[test]
    fn test_hash_path_deterministic() {
        let h1 = hash_path(b"/data/user/0/com.yasvara.settings/cache");
        let h2 = hash_path(b"/data/user/0/com.yasvara.settings/cache");
        let h3 = hash_path(b"/data/user/0/com.yasvara.settings/files");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn test_neon_filename_path_and_nul() {
        assert_eq!(find_nul_neon(b"abcdefghijklmnop\0tail"), Some(16));
        assert_eq!(find_nul_neon(b"abc\0def"), Some(3));
        assert_eq!(find_nul_neon(b"no_nul_anywhere_at_all_123456"), None);

        assert!(is_valid_filename_fast(b"com.yasvara.super_long_package_name"));
        assert!(!is_valid_filename_fast(b""));
        assert!(!is_valid_filename_fast(b"."));
        assert!(!is_valid_filename_fast(b".."));
        assert!(!is_valid_filename_fast(b"very_long_filename_with/slash"));
        assert!(!is_valid_filename_fast(b"very_long_filename_with\0nul"));

        assert!(is_valid_path_arg_fast(b"/data/user/0/com.yasvara.settings/files"));
        assert!(is_valid_path_arg_fast(b"/data/user/0/com.yasvara.settings/a..b"));
        assert!(!is_valid_path_arg_fast(b"relative/path"));
        assert!(!is_valid_path_arg_fast(b"/data/user/0/../evil"));
        assert!(!is_valid_path_arg_fast(b"/data/user/0/.."));
        assert!(!is_valid_path_arg_fast(b"/data/user/0/bad\npath"));
        assert!(!is_valid_path_arg_fast(b"/data/user/0/bad\0path"));
    }
}
