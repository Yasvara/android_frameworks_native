// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! `IPCThreadState.cpp` command frame packing & `binder_write_read` preparation
//! hotpaths.

use core::slice;

/// Packs `[cmd: i32][binder_transaction_data: 64 bytes]` into `out_buf` (68 bytes).
/// Matches 64-bit Linux UAPI `struct binder_transaction_data` layout exactly
/// with zero uninitialized padding.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_transaction_cmd(
    out_buf: *mut u8,
    cmd: i32,
    binder_flags: u32,
    handle: i32,
    code: u32,
    data_ptr: u64,
    data_size: u64,
    offsets_ptr: u64,
    offsets_size: u64,
) {
    if out_buf.is_null() {
        return;
    }
    // SAFETY: caller guarantees out_buf points to at least 68 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, 68) };
    buf[0..4].copy_from_slice(&cmd.to_ne_bytes());
    // target.ptr = 0, then target.handle = handle (little-endian low 32 bits)
    let target_u64 = (handle as u32) as u64;
    buf[4..12].copy_from_slice(&target_u64.to_ne_bytes());
    // cookie = 0
    buf[12..20].copy_from_slice(&0u64.to_ne_bytes());
    // code, flags
    buf[20..24].copy_from_slice(&code.to_ne_bytes());
    buf[24..28].copy_from_slice(&binder_flags.to_ne_bytes());
    // sender_pid = 0, sender_euid = 0
    buf[28..36].copy_from_slice(&0u64.to_ne_bytes());
    // data_size, offsets_size
    buf[36..44].copy_from_slice(&data_size.to_ne_bytes());
    buf[44..52].copy_from_slice(&offsets_size.to_ne_bytes());
    // data.ptr.buffer, data.ptr.offsets
    buf[52..60].copy_from_slice(&data_ptr.to_ne_bytes());
    buf[60..68].copy_from_slice(&offsets_ptr.to_ne_bytes());
}

/// Packs `[cmd: i32][val: i32]` into `out_buf` (8 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_handle_cmd(
    out_buf: *mut u8,
    cmd: i32,
    val: i32,
) {
    if out_buf.is_null() {
        return;
    }
    // SAFETY: caller guarantees out_buf points to at least 8 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, 8) };
    buf[0..4].copy_from_slice(&cmd.to_ne_bytes());
    buf[4..8].copy_from_slice(&val.to_ne_bytes());
}

/// Packs `[cmd: i32][handle: i32][cookie: u64]` into `out_buf` (16 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_handle_cookie_cmd(
    out_buf: *mut u8,
    cmd: i32,
    handle: i32,
    cookie: u64,
) {
    if out_buf.is_null() {
        return;
    }
    // SAFETY: caller guarantees out_buf points to at least 16 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, 16) };
    buf[0..4].copy_from_slice(&cmd.to_ne_bytes());
    buf[4..8].copy_from_slice(&handle.to_ne_bytes());
    buf[8..16].copy_from_slice(&cookie.to_ne_bytes());
}

/// Packs `[cmd_free_buffer: i32][data_ptr: u64]` into `out_buf` (12 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_free_buffer_cmd(
    out_buf: *mut u8,
    cmd_free_buffer: i32,
    data_ptr: u64,
) {
    if out_buf.is_null() {
        return;
    }
    // SAFETY: caller guarantees out_buf points to at least 12 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, 12) };
    buf[0..4].copy_from_slice(&cmd_free_buffer.to_ne_bytes());
    buf[4..12].copy_from_slice(&data_ptr.to_ne_bytes());
}

/// Packs `[cmd: i32][refs: u64][obj: u64]` into `out_buf` (20 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_pack_ref_done_cmd(
    out_buf: *mut u8,
    cmd: i32,
    refs: u64,
    obj: u64,
) {
    if out_buf.is_null() {
        return;
    }
    // SAFETY: caller guarantees out_buf points to at least 20 writable bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, 20) };
    buf[0..4].copy_from_slice(&cmd.to_ne_bytes());
    buf[4..12].copy_from_slice(&refs.to_ne_bytes());
    buf[12..20].copy_from_slice(&obj.to_ne_bytes());
}

/// Prepares `binder_write_read` fields in one pass.
/// Returns `false` if both `write_size == 0` and `read_size == 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yasvara_binder_bwr_prepare(
    do_receive: bool,
    in_pos: usize,
    in_size: usize,
    in_cap: usize,
    in_data: u64,
    out_size: usize,
    out_data: u64,
    out_bwr_write_size: *mut u64,
    out_bwr_write_buf: *mut u64,
    out_bwr_read_size: *mut u64,
    out_bwr_read_buf: *mut u64,
) -> bool {
    let need_read = in_pos >= in_size;
    let out_avail = if !do_receive || need_read {
        out_size as u64
    } else {
        0u64
    };
    let (read_size, read_buf) = if do_receive && need_read {
        (in_cap as u64, in_data)
    } else {
        (0u64, 0u64)
    };

    if !out_bwr_write_size.is_null() {
        // SAFETY: non-null caller out pointer.
        unsafe { *out_bwr_write_size = out_avail };
    }
    if !out_bwr_write_buf.is_null() {
        // SAFETY: non-null caller out pointer.
        unsafe { *out_bwr_write_buf = out_data };
    }
    if !out_bwr_read_size.is_null() {
        // SAFETY: non-null caller out pointer.
        unsafe { *out_bwr_read_size = read_size };
    }
    if !out_bwr_read_buf.is_null() {
        // SAFETY: non-null caller out pointer.
        unsafe { *out_bwr_read_buf = read_buf };
    }

    !(out_avail == 0 && read_size == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_transaction_cmd() {
        let mut buf = [0xCCu8; 68];
        unsafe {
            yasvara_binder_pack_transaction_cmd(
                buf.as_mut_ptr(),
                0x40406300u32 as i32,
                0x11,
                42,
                7,
                0x1000_2000,
                128,
                0x3000_4000,
                16,
            );
        }
        assert_eq!(u32::from_ne_bytes(buf[0..4].try_into().unwrap()), 0x40406300);
        assert_eq!(u64::from_ne_bytes(buf[4..12].try_into().unwrap()), 42);
        assert_eq!(u64::from_ne_bytes(buf[12..20].try_into().unwrap()), 0);
        assert_eq!(u32::from_ne_bytes(buf[20..24].try_into().unwrap()), 7);
        assert_eq!(u32::from_ne_bytes(buf[24..28].try_into().unwrap()), 0x11);
        assert_eq!(u64::from_ne_bytes(buf[28..36].try_into().unwrap()), 0);
        assert_eq!(u64::from_ne_bytes(buf[36..44].try_into().unwrap()), 128);
        assert_eq!(u64::from_ne_bytes(buf[44..52].try_into().unwrap()), 16);
        assert_eq!(u64::from_ne_bytes(buf[52..60].try_into().unwrap()), 0x1000_2000);
        assert_eq!(u64::from_ne_bytes(buf[60..68].try_into().unwrap()), 0x3000_4000);
    }

    #[test]
    fn test_bwr_prepare() {
        let (mut ws, mut wb, mut rs, mut rb) = (0, 0, 0, 0);
        let active = unsafe {
            yasvara_binder_bwr_prepare(
                true, 0, 0, 256, 0xAAAA, 68, 0xBBBB, &mut ws, &mut wb, &mut rs, &mut rb,
            )
        };
        assert!(active);
        assert_eq!((ws, wb, rs, rb), (68, 0xBBBB, 256, 0xAAAA));

        let idle = unsafe {
            yasvara_binder_bwr_prepare(
                true, 4, 32, 256, 0xAAAA, 68, 0xBBBB, &mut ws, &mut wb, &mut rs, &mut rb,
            )
        };
        assert!(!idle);
        assert_eq!((ws, rs), (0, 0));
    }

    #[test]
    fn test_pack_handle_and_cookie_cmds() {
        let mut buf8 = [0u8; 8];
        unsafe { yasvara_binder_pack_handle_cmd(buf8.as_mut_ptr(), 0x40046305, 99) };
        assert_eq!(i32::from_ne_bytes(buf8[0..4].try_into().unwrap()), 0x40046305);
        assert_eq!(i32::from_ne_bytes(buf8[4..8].try_into().unwrap()), 99);

        let mut buf16 = [0u8; 16];
        unsafe {
            yasvara_binder_pack_handle_cookie_cmd(
                buf16.as_mut_ptr(),
                0x400c630e,
                7,
                0xDEAD_BEEF_1234_5678,
            );
        }
        assert_eq!(i32::from_ne_bytes(buf16[0..4].try_into().unwrap()), 0x400c630e);
        assert_eq!(i32::from_ne_bytes(buf16[4..8].try_into().unwrap()), 7);
        assert_eq!(
            u64::from_ne_bytes(buf16[8..16].try_into().unwrap()),
            0xDEAD_BEEF_1234_5678
        );
    }
}
