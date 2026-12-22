// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! NEON128-accelerated UTF-8 <-> UTF-16 length & transcoding, padded string
//! serialization, NUL scanning, and UTF-16 interface descriptor equality for
//! `Parcel.cpp`.

use core::ptr;
use core::slice;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vceqq_u16, vceqq_u8, vdupq_n_u8, vget_low_u8, vld1q_u16, vld1q_u8, vmaxvq_u16, vmaxvq_u8,
    vminvq_u16, vmovl_high_u8, vmovl_u8, vqmovn_u16, vst1_u8, vst1q_u16, vst1q_u8,
};

#[inline]
fn utf8_to_utf16_len_impl(bytes: &[u8]) -> isize {
    let n = bytes.len();
    let mut i = 0usize;
    let mut out_len = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while i + 16 <= n {
            // SAFETY: i + 16 <= n guarantees 16 readable bytes.
            let v = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
            let max_b = unsafe { vmaxvq_u8(v) };
            if max_b < 0x80 {
                out_len += 16;
                i += 16;
            } else {
                break;
            }
        }
    }

    while i < n {
        #[cfg(target_arch = "aarch64")]
        {
            if i + 16 <= n && bytes[i] < 0x80 {
                // SAFETY: i + 16 <= n guarantees 16 readable bytes.
                let v = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
                if unsafe { vmaxvq_u8(v) } < 0x80 {
                    out_len += 16;
                    i += 16;
                    continue;
                }
            }
        }

        let b0 = bytes[i];
        if b0 < 0x80 {
            out_len += 1;
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 {
            if i + 1 >= n {
                return -1;
            }
            let b1 = bytes[i + 1];
            if (b1 & 0xC0) != 0x80 {
                return -1;
            }
            let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            if cp < 0x80 {
                return -1;
            }
            out_len += 1;
            i += 2;
        } else if (b0 & 0xF0) == 0xE0 {
            if i + 2 >= n {
                return -1;
            }
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
                return -1;
            }
            let cp = (((b0 & 0x0F) as u32) << 12)
                | (((b1 & 0x3F) as u32) << 6)
                | ((b2 & 0x3F) as u32);
            if cp < 0x800 {
                return -1;
            }
            out_len += 1;
            i += 3;
        } else if (b0 & 0xF8) == 0xF0 {
            if i + 3 >= n {
                return -1;
            }
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            let b3 = bytes[i + 3];
            if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
                return -1;
            }
            let cp = (((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32);
            if cp < 0x10000 || cp > 0x10FFFF {
                return -1;
            }
            out_len += 2;
            i += 4;
        } else {
            return -1;
        }
    }

    if out_len > isize::MAX as usize {
        return -1;
    }
    out_len as isize
}

#[inline]
fn utf8_to_utf16_impl(src: &[u8], dst: &mut [u16]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let max_units = dst.len() - 1;
    let n = src.len();
    let mut i = 0usize;
    let mut o = 0usize;

    while i < n && o < max_units {
        #[cfg(target_arch = "aarch64")]
        {
            if i + 16 <= n && o + 16 <= max_units && src[i] < 0x80 {
                // SAFETY: i + 16 <= n and o + 16 <= max_units.
                let v = unsafe { vld1q_u8(src.as_ptr().add(i)) };
                if unsafe { vmaxvq_u8(v) } < 0x80 {
                    let lo = unsafe { vmovl_u8(vget_low_u8(v)) };
                    let hi = unsafe { vmovl_high_u8(v) };
                    unsafe {
                        vst1q_u16(dst.as_mut_ptr().add(o), lo);
                        vst1q_u16(dst.as_mut_ptr().add(o + 8), hi);
                    }
                    i += 16;
                    o += 16;
                    continue;
                }
            }
        }

        let b0 = src[i];
        if b0 < 0x80 {
            dst[o] = b0 as u16;
            i += 1;
            o += 1;
        } else if (b0 & 0xE0) == 0xC0 && i + 1 < n {
            let b1 = src[i + 1];
            let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            dst[o] = cp as u16;
            i += 2;
            o += 1;
        } else if (b0 & 0xF0) == 0xE0 && i + 2 < n {
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            let cp = (((b0 & 0x0F) as u32) << 12)
                | (((b1 & 0x3F) as u32) << 6)
                | ((b2 & 0x3F) as u32);
            dst[o] = cp as u16;
            i += 3;
            o += 1;
        } else if (b0 & 0xF8) == 0xF0 && i + 3 < n && o + 1 < max_units {
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            let b3 = src[i + 3];
            let cp = ((((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32))
                .saturating_sub(0x10000);
            dst[o] = (0xD800 + (cp >> 10)) as u16;
            dst[o + 1] = (0xDC00 + (cp & 0x3FF)) as u16;
            i += 4;
            o += 2;
        } else {
            break;
        }
    }

    dst[o] = 0;
    o
}

#[inline]
fn utf16_to_utf8_len_impl(src: &[u16]) -> isize {
    let n = src.len();
    let mut i = 0usize;
    let mut out_len = 0usize;

    while i < n {
        #[cfg(target_arch = "aarch64")]
        {
            if i + 8 <= n && src[i] < 0x80 {
                // SAFETY: i + 8 <= n guarantees 8 readable u16s.
                let v = unsafe { vld1q_u16(src.as_ptr().add(i)) };
                if unsafe { vmaxvq_u16(v) } < 0x80 {
                    out_len += 8;
                    i += 8;
                    continue;
                }
            }
        }

        let u = src[i];
        if u < 0x80 {
            out_len += 1;
            i += 1;
        } else if u < 0x800 {
            out_len += 2;
            i += 1;
        } else if (0xD800..=0xDBFF).contains(&u)
            && i + 1 < n
            && (0xDC00..=0xDFFF).contains(&src[i + 1])
        {
            out_len += 4;
            i += 2;
        } else {
            out_len += 3;
            i += 1;
        }
    }

    if out_len > isize::MAX as usize {
        return -1;
    }
    out_len as isize
}

#[inline]
fn utf16_to_utf8_impl(src: &[u16], dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let max_bytes = dst.len() - 1;
    let n = src.len();
    let mut i = 0usize;
    let mut o = 0usize;

    while i < n && o < max_bytes {
        #[cfg(target_arch = "aarch64")]
        {
            if i + 8 <= n && o + 8 <= max_bytes && src[i] < 0x80 {
                // SAFETY: i + 8 <= n and o + 8 <= max_bytes.
                let v = unsafe { vld1q_u16(src.as_ptr().add(i)) };
                if unsafe { vmaxvq_u16(v) } < 0x80 {
                    let narrowed = unsafe { vqmovn_u16(v) };
                    unsafe { vst1_u8(dst.as_mut_ptr().add(o), narrowed) };
                    i += 8;
                    o += 8;
                    continue;
                }
            }
        }

        let u = src[i];
        if u < 0x80 {
            dst[o] = u as u8;
            i += 1;
            o += 1;
        } else if u < 0x800 {
            if o + 2 > max_bytes {
                break;
            }
            dst[o] = (0xC0 | (u >> 6)) as u8;
            dst[o + 1] = (0x80 | (u & 0x3F)) as u8;
            i += 1;
            o += 2;
        } else if (0xD800..=0xDBFF).contains(&u)
            && i + 1 < n
            && (0xDC00..=0xDFFF).contains(&src[i + 1])
        {
            if o + 4 > max_bytes {
                break;
            }
            let hi = (u as u32) - 0xD800;
            let lo = (src[i + 1] as u32) - 0xDC00;
            let cp = 0x10000 + ((hi << 10) | lo);
            dst[o] = (0xF0 | (cp >> 18)) as u8;
            dst[o + 1] = (0x80 | ((cp >> 12) & 0x3F)) as u8;
            dst[o + 2] = (0x80 | ((cp >> 6) & 0x3F)) as u8;
            dst[o + 3] = (0x80 | (cp & 0x3F)) as u8;
            i += 2;
            o += 4;
        } else {
            if o + 3 > max_bytes {
                break;
            }
            dst[o] = (0xE0 | (u >> 12)) as u8;
            dst[o + 1] = (0x80 | ((u >> 6) & 0x3F)) as u8;
            dst[o + 2] = (0x80 | (u & 0x3F)) as u8;
            i += 1;
            o += 3;
        }
    }

    dst[o] = 0;
    o
}

#[inline]
unsafe fn copy_bytes_neon(dst: *mut u8, src: *const u8, len: usize) {
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        while i + 16 <= len {
            // SAFETY: caller guarantees dst and src are valid for len bytes and non-overlapping.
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_utf8_to_utf16_len(src: *const u8, len: usize) -> isize {
    if len == 0 {
        return 0;
    }
    if src.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees src points to len readable bytes.
    let bytes = unsafe { slice::from_raw_parts(src, len) };
    utf8_to_utf16_len_impl(bytes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_utf8_to_utf16(
    src: *const u8,
    src_len: usize,
    dst: *mut u16,
    dst_len: usize,
) -> usize {
    if dst.is_null() || dst_len == 0 {
        return 0;
    }
    if src.is_null() || src_len == 0 {
        // SAFETY: dst is non-null and dst_len >= 1.
        unsafe { *dst = 0 };
        return 0;
    }
    // SAFETY: caller guarantees valid slices.
    let s = unsafe { slice::from_raw_parts(src, src_len) };
    let d = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    utf8_to_utf16_impl(s, d)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_utf16_to_utf8_len(src: *const u16, len: usize) -> isize {
    if len == 0 {
        return 0;
    }
    if src.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees src points to len readable u16s.
    let units = unsafe { slice::from_raw_parts(src, len) };
    utf16_to_utf8_len_impl(units)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_utf16_to_utf8(
    src: *const u16,
    src_len: usize,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if dst.is_null() || dst_len == 0 {
        return 0;
    }
    if src.is_null() || src_len == 0 {
        // SAFETY: dst is non-null and dst_len >= 1.
        unsafe { *dst = 0 };
        return 0;
    }
    // SAFETY: caller guarantees valid slices.
    let s = unsafe { slice::from_raw_parts(src, src_len) };
    let d = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    utf16_to_utf8_impl(s, d)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_write_string8_padded(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    padded: usize,
) {
    if dst.is_null() {
        return;
    }
    if !src.is_null() && len > 0 {
        // SAFETY: caller guarantees dst has at least padded >= len + 1 bytes.
        unsafe { copy_bytes_neon(dst, src, len) };
    }
    // Zero-terminate and zero-pad tail bytes.
    if padded > len {
        // SAFETY: dst[len..padded] is within allocated writeInplace buffer.
        unsafe { ptr::write_bytes(dst.add(len), 0, padded - len) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_write_string16_padded(
    dst: *mut u8,
    src: *const u16,
    len_u16: usize,
    padded_bytes: usize,
) {
    if dst.is_null() {
        return;
    }
    let byte_len = len_u16.saturating_mul(2);
    if !src.is_null() && byte_len > 0 {
        // SAFETY: caller guarantees dst has at least padded_bytes >= byte_len + 2.
        unsafe { copy_bytes_neon(dst, src as *const u8, byte_len) };
    }
    if padded_bytes > byte_len {
        // SAFETY: dst[byte_len..padded_bytes] is within allocated writeInplace buffer.
        unsafe { ptr::write_bytes(dst.add(byte_len), 0, padded_bytes - byte_len) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_memchr_nul(src: *const u8, avail: usize) -> isize {
    if src.is_null() || avail == 0 {
        return -1;
    }
    // SAFETY: caller guarantees src is readable for avail bytes.
    let bytes = unsafe { slice::from_raw_parts(src, avail) };
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        let zero = unsafe { vdupq_n_u8(0) };
        while i + 16 <= avail {
            let v = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
            let eq = unsafe { vceqq_u8(v, zero) };
            if unsafe { vmaxvq_u8(eq) } != 0 {
                for j in 0..16 {
                    if bytes[i + j] == 0 {
                        return (i + j) as isize;
                    }
                }
            }
            i += 16;
        }
    }

    while i < avail {
        if bytes[i] == 0 {
            return i as isize;
        }
        i += 1;
    }
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_utf16_equal(
    a: *const u16,
    b: *const u16,
    len: usize,
) -> bool {
    if len == 0 {
        return true;
    }
    if a.is_null() || b.is_null() {
        return false;
    }
    // SAFETY: caller guarantees a and b are readable for len u16 elements.
    let sa = unsafe { slice::from_raw_parts(a, len) };
    let sb = unsafe { slice::from_raw_parts(b, len) };
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while i + 8 <= len {
            let va = unsafe { vld1q_u16(sa.as_ptr().add(i)) };
            let vb = unsafe { vld1q_u16(sb.as_ptr().add(i)) };
            let eq = unsafe { vceqq_u16(va, vb) };
            if unsafe { vminvq_u16(eq) } == 0 {
                return false;
            }
            i += 8;
        }
    }

    while i < len {
        if sa[i] != sb[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_utf16_ascii_and_unicode_roundtrip() {
        let s = "android.app.IActivityManager/héllo🌍世界!";
        let u16_len = utf8_to_utf16_len_impl(s.as_bytes());
        let expected_u16: Vec<u16> = s.encode_utf16().collect();
        assert_eq!(u16_len as usize, expected_u16.len());

        let mut u16_buf = vec![0u16; expected_u16.len() + 1];
        let written = utf8_to_utf16_impl(s.as_bytes(), &mut u16_buf);
        assert_eq!(written, expected_u16.len());
        assert_eq!(&u16_buf[..written], &expected_u16[..]);
        assert_eq!(u16_buf[written], 0);

        let u8_len = utf16_to_utf8_len_impl(&expected_u16);
        assert_eq!(u8_len as usize, s.len());

        let mut u8_buf = vec![0u8; s.len() + 1];
        let written8 = utf16_to_utf8_impl(&expected_u16, &mut u8_buf);
        assert_eq!(written8, s.len());
        assert_eq!(&u8_buf[..written8], s.as_bytes());
        assert_eq!(u8_buf[written8], 0);
    }

    #[test]
    fn test_invalid_utf8_rejected() {
        assert_eq!(utf8_to_utf16_len_impl(&[0xFF]), -1);
        assert_eq!(utf8_to_utf16_len_impl(&[0xC0, 0xAF]), -1); // overlong
        assert_eq!(utf8_to_utf16_len_impl(&[0xE2, 0x82]), -1); // truncated
        assert_eq!(utf8_to_utf16_len_impl(&[0xF4, 0x90, 0x80, 0x80]), -1); // > U+10FFFF
    }

    #[test]
    fn test_memchr_nul_and_utf16_equal() {
        let data = b"android.hardware.graphics.composer\0trailing";
        let pos = unsafe { yasvara_binder_memchr_nul(data.as_ptr(), data.len()) };
        assert_eq!(pos, 34);

        let a: Vec<u16> = "android.os.IServiceManager".encode_utf16().collect();
        let mut b = a.clone();
        assert!(unsafe { yasvara_binder_utf16_equal(a.as_ptr(), b.as_ptr(), a.len()) });
        b[12] = b'X' as u16;
        assert!(!unsafe { yasvara_binder_utf16_equal(a.as_ptr(), b.as_ptr(), a.len()) });
    }

    #[test]
    fn test_padded_string_writes() {
        let mut dst8 = [0xAAu8; 24];
        let src8 = b"hello_binder";
        unsafe { yasvara_binder_write_string8_padded(dst8.as_mut_ptr(), src8.as_ptr(), src8.len(), 16) };
        assert_eq!(&dst8[..12], src8);
        assert_eq!(&dst8[12..16], &[0, 0, 0, 0]);
        assert_eq!(dst8[16], 0xAA);

        let mut dst16 = [0xBBu8; 16];
        let src16 = [b'A' as u16, b'B' as u16, b'C' as u16];
        unsafe { yasvara_binder_write_string16_padded(dst16.as_mut_ptr(), src16.as_ptr(), 3, 8) };
        assert_eq!(&dst16[..6], &[b'A', 0, b'B', 0, b'C', 0]);
        assert_eq!(&dst16[6..8], &[0, 0]);
    }
}
