//! Pure `#![no_std]` Rust Edition 2024 + handwritten AArch64 NEON128 kernels for
//! `GraphicBuffer` flatten/unflatten header packing, bounds validation, and handle copy.

pub const GB_MAGIC_V1: i32 = i32::from_be_bytes(*b"GB01");
pub const GB_HEADER_WORDS: usize = 13;
pub const GB_MAX_NUMBER: usize = 4096;
pub const GB_MAX_INTS: usize = GB_MAX_NUMBER - GB_HEADER_WORDS;

pub const ERR_OK: i32 = 0;
pub const ERR_NO_MEMORY: i32 = -12;
pub const ERR_BAD_VALUE: i32 = -22;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiGraphicBufferHeader {
    pub magic: i32,
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: i32,
    pub layer_count: i32,
    pub usage_lo: i32,
    pub id_hi: i32,
    pub id_lo: i32,
    pub generation_number: i32,
    pub num_fds: i32,
    pub num_ints: i32,
    pub usage_hi: i32,
}

#[inline(always)]
const fn validate_handle_counts(num_fds: i32, num_ints: i32) -> Option<(usize, usize)> {
    if num_fds < 0 || num_ints < 0 {
        return None;
    }
    let fds = num_fds as usize;
    let ints = num_ints as usize;
    if fds >= GB_MAX_NUMBER || ints >= GB_MAX_INTS {
        return None;
    }
    Some((fds, ints))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_gb_pack_header(
    hdr: *const UiGraphicBufferHeader,
    dst_words: *mut i32,
    dst_cap_words: usize,
) -> bool {
    if hdr.is_null() || dst_words.is_null() || dst_cap_words < GB_HEADER_WORDS {
        return false;
    }

    let h = unsafe { *hdr };
    let Some((_num_fds, num_ints)) = validate_handle_counts(h.num_fds, h.num_ints) else {
        return false;
    };

    let Some(total_words) = GB_HEADER_WORDS.checked_add(num_ints) else {
        return false;
    };
    if dst_cap_words < total_words {
        return false;
    }
    if total_words.checked_mul(core::mem::size_of::<i32>()).is_none() {
        return false;
    }

    let words: [i32; GB_HEADER_WORDS] = [
        GB_MAGIC_V1,
        h.width,
        h.height,
        h.stride,
        h.format,
        h.layer_count,
        h.usage_lo,
        h.id_hi,
        h.id_lo,
        h.generation_number,
        h.num_fds,
        h.num_ints,
        h.usage_hi,
    ];

    unsafe {
        core::ptr::copy_nonoverlapping(words.as_ptr(), dst_words, GB_HEADER_WORDS);
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_gb_unpack_header(
    src_words: *const i32,
    src_len_words: usize,
    out_hdr: *mut UiGraphicBufferHeader,
) -> i32 {
    if src_words.is_null() || out_hdr.is_null() {
        return ERR_BAD_VALUE;
    }
    if src_len_words < 1 {
        return ERR_NO_MEMORY;
    }

    let magic = unsafe { *src_words };
    if magic != GB_MAGIC_V1 {
        return ERR_BAD_VALUE;
    }
    if src_len_words < GB_HEADER_WORDS {
        return ERR_NO_MEMORY;
    }

    let mut words = [0i32; GB_HEADER_WORDS];
    unsafe {
        core::ptr::copy_nonoverlapping(src_words, words.as_mut_ptr(), GB_HEADER_WORDS);
    }

    let num_fds = words[10];
    let num_ints = words[11];
    let Some((_fds, ints)) = validate_handle_counts(num_fds, num_ints) else {
        return ERR_BAD_VALUE;
    };

    let Some(total_words) = GB_HEADER_WORDS.checked_add(ints) else {
        return ERR_BAD_VALUE;
    };
    if total_words.checked_mul(core::mem::size_of::<i32>()).is_none() {
        return ERR_BAD_VALUE;
    }
    if src_len_words < total_words {
        return ERR_NO_MEMORY;
    }

    unsafe {
        *out_hdr = UiGraphicBufferHeader {
            magic: words[0],
            width: words[1],
            height: words[2],
            stride: words[3],
            format: words[4],
            layer_count: words[5],
            usage_lo: words[6],
            id_hi: words[7],
            id_lo: words[8],
            generation_number: words[9],
            num_fds,
            num_ints,
            usage_hi: words[12],
        };
    }

    ERR_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_ui_gb_copy_handle_ints_neon(
    src: *const i32,
    dst: *mut i32,
    count: usize,
) {
    if count == 0 || src.is_null() || dst.is_null() || core::ptr::eq(src, dst) {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vld1q_s32, vst1q_s32};

        let mut i = 0usize;
        while i + 8 <= count {
            unsafe {
                let v0 = vld1q_s32(src.add(i));
                let v1 = vld1q_s32(src.add(i + 4));
                vst1q_s32(dst.add(i), v0);
                vst1q_s32(dst.add(i + 4), v1);
            }
            i += 8;
        }
        if i + 4 <= count {
            unsafe {
                let v0 = vld1q_s32(src.add(i));
                vst1q_s32(dst.add(i), v0);
            }
            i += 4;
        }
        while i < count {
            unsafe {
                *dst.add(i) = *src.add(i);
            }
            i += 1;
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header(num_fds: i32, num_ints: i32) -> UiGraphicBufferHeader {
        UiGraphicBufferHeader {
            magic: GB_MAGIC_V1,
            width: 1080,
            height: 2400,
            stride: 1088,
            format: 1,
            layer_count: 2,
            usage_lo: 0x0000_0b00,
            id_hi: 0x1234_5678,
            id_lo: -0x7654_3211,
            generation_number: 42,
            num_fds,
            num_ints,
            usage_hi: 0x0001_0000,
        }
    }

    #[test]
    fn pack_unpack_roundtrip_and_copy() {
        let hdr = sample_header(2, 11);
        let mut buf = [0i32; GB_HEADER_WORDS + 11];
        assert!(unsafe { yasvara_ui_gb_pack_header(&hdr, buf.as_mut_ptr(), buf.len()) });
        let mut out = sample_header(0, 0);
        assert_eq!(unsafe { yasvara_ui_gb_unpack_header(buf.as_ptr(), buf.len(), &mut out) }, ERR_OK);
        assert_eq!(out, hdr);

        let src = [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let mut dst = [0i32; 11];
        unsafe { yasvara_ui_gb_copy_handle_ints_neon(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
        assert_eq!(dst, src);
    }

    #[test]
    fn reject_bad_magic_and_overflow() {
        let mut buf = [0i32; GB_HEADER_WORDS];
        let mut out = sample_header(0, 0);
        buf[0] = i32::from_be_bytes(*b"XXXX");
        assert_eq!(
            unsafe { yasvara_ui_gb_unpack_header(buf.as_ptr(), buf.len(), &mut out) },
            ERR_BAD_VALUE
        );
        let bad = sample_header(0, GB_MAX_INTS as i32);
        assert!(!unsafe { yasvara_ui_gb_pack_header(&bad, buf.as_mut_ptr(), buf.len()) });
    }
}
