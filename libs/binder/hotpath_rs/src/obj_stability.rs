// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! `Stability.cpp` level validation, `BufferedTextOutput.cpp` NEON128 newline
//! scanning, and `RpcWireFormat` header validation.

use core::slice;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8};

// Matches Stability::Level enum values in Stability.h.
const STABILITY_UNDECLARED: i32 = 0;
const STABILITY_VENDOR: i32 = 0b000011;
const STABILITY_SYSTEM: i32 = 0b001100;
const STABILITY_VINTF: i32 = 0b111111;

#[inline]
fn is_declared_level_impl(level: i32) -> bool {
    matches!(level, STABILITY_VENDOR | STABILITY_SYSTEM | STABILITY_VINTF)
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_stability_is_declared(level: i32) -> bool {
    is_declared_level_impl(level)
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_stability_check(provided: i16, required: i16) -> bool {
    let p = provided as i32;
    (p == STABILITY_UNDECLARED || is_declared_level_impl(p)) && (provided & required) == required
}

/// Finds the offset of the first `'\n'` in `txt[..len]`, or returns `len` if none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_find_first_newline(txt: *const u8, len: usize) -> usize {
    if txt.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees txt is readable for len bytes.
    let bytes = unsafe { slice::from_raw_parts(txt, len) };
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        let nl = unsafe { vdupq_n_u8(b'\n') };
        while i + 16 <= len {
            let v = unsafe { vld1q_u8(bytes.as_ptr().add(i)) };
            let eq = unsafe { vceqq_u8(v, nl) };
            if unsafe { vmaxvq_u8(eq) } != 0 {
                for j in 0..16 {
                    if bytes[i + j] == b'\n' {
                        return i + j;
                    }
                }
            }
            i += 16;
        }
    }

    while i < len {
        if bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    len
}

/// Finds the byte index immediately AFTER the last `'\n'` in `txt[..len]`,
/// or returns `-1` if no newline is present.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_find_last_newline(txt: *const u8, len: usize) -> isize {
    if txt.is_null() || len == 0 {
        return -1;
    }
    // SAFETY: caller guarantees txt is readable for len bytes.
    let bytes = unsafe { slice::from_raw_parts(txt, len) };
    let mut i = len;

    #[cfg(target_arch = "aarch64")]
    {
        let nl = unsafe { vdupq_n_u8(b'\n') };
        while i >= 16 {
            let base = i - 16;
            let v = unsafe { vld1q_u8(bytes.as_ptr().add(base)) };
            let eq = unsafe { vceqq_u8(v, nl) };
            if unsafe { vmaxvq_u8(eq) } != 0 {
                let mut j = 16usize;
                while j > 0 {
                    j -= 1;
                    if bytes[base + j] == b'\n' {
                        return (base + j + 1) as isize;
                    }
                }
            }
            i = base;
        }
    }

    while i > 0 {
        i -= 1;
        if bytes[i] == b'\n' {
            return (i + 1) as isize;
        }
    }
    -1
}

/// Validates an `RpcWireHeader` command opcode (0..=2) and body size bound.
#[unsafe(no_mangle)]
pub extern "C" fn yasvara_binder_rpc_validate_header(
    command: u32,
    body_size: u32,
    max_body_size: u32,
) -> bool {
    command <= 2 && body_size <= max_body_size
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stability() {
        assert!(yasvara_binder_stability_is_declared(STABILITY_VINTF));
        assert!(!yasvara_binder_stability_is_declared(STABILITY_UNDECLARED));
        assert!(!yasvara_binder_stability_is_declared(0b010101));
        assert!(yasvara_binder_stability_check(STABILITY_VINTF as i16, STABILITY_SYSTEM as i16));
        assert!(yasvara_binder_stability_check(STABILITY_VINTF as i16, STABILITY_VENDOR as i16));
        assert!(!yasvara_binder_stability_check(STABILITY_VENDOR as i16, STABILITY_SYSTEM as i16));
        assert!(yasvara_binder_stability_check(
            STABILITY_UNDECLARED as i16,
            STABILITY_UNDECLARED as i16
        ));
    }

    #[test]
    fn test_newlines() {
        let s = b"line one is long enough\nline two\nline three";
        let first = unsafe { yasvara_binder_find_first_newline(s.as_ptr(), s.len()) };
        assert_eq!(first, 23);
        let last = unsafe { yasvara_binder_find_last_newline(s.as_ptr(), s.len()) };
        assert_eq!(last, 33);

        let no_nl = b"no newline here at all in this text";
        assert_eq!(
            unsafe { yasvara_binder_find_first_newline(no_nl.as_ptr(), no_nl.len()) },
            no_nl.len()
        );
        assert_eq!(
            unsafe { yasvara_binder_find_last_newline(no_nl.as_ptr(), no_nl.len()) },
            -1
        );
    }
}
