// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Parcel UTF-8 / UTF-16 & String Hotpaths (NEON128 accelerated) ----

ssize_t yasvara_binder_utf8_to_utf16_len(const uint8_t* src, size_t len);

size_t yasvara_binder_utf8_to_utf16(const uint8_t* src, size_t src_len,
                                    uint16_t* dst, size_t dst_len);

ssize_t yasvara_binder_utf16_to_utf8_len(const uint16_t* src, size_t len);

size_t yasvara_binder_utf16_to_utf8(const uint16_t* src, size_t src_len,
                                    uint8_t* dst, size_t dst_len);

void yasvara_binder_write_string8_padded(uint8_t* dst, const uint8_t* src,
                                         size_t len, size_t padded);

void yasvara_binder_write_string16_padded(uint8_t* dst, const uint16_t* src,
                                          size_t len_u16, size_t padded_bytes);

ssize_t yasvara_binder_memchr_nul(const uint8_t* src, size_t avail);

bool yasvara_binder_utf16_equal(const uint16_t* a, const uint16_t* b, size_t len);

// ---- Parcel Object Scan, Sort/Validate & Compare Hotpaths ----

// Returns 0 on OK, -1 on overlap (PERMISSION_DENIED) with failing index/offset.
int32_t yasvara_binder_validate_read_data(uint64_t* objects, size_t objects_size,
                                          bool* objects_sorted,
                                          size_t* next_object_hint,
                                          size_t data_pos, size_t upper_bound,
                                          size_t flat_obj_size,
                                          size_t* out_failed_idx,
                                          uint64_t* out_failed_offset);

bool yasvara_binder_scan_objects_in_range(const uint8_t* data,
                                          const uint64_t* objects,
                                          size_t objects_size,
                                          bool objects_sorted,
                                          size_t offset, size_t len,
                                          size_t flat_obj_size,
                                          uint32_t type_a, uint32_t type_b);

size_t yasvara_binder_count_objects_in_range(const uint64_t* objects,
                                             size_t objects_size,
                                             size_t offset, size_t len,
                                             size_t flat_obj_size);

int32_t yasvara_binder_compare_bytes(const uint8_t* a, const uint8_t* b,
                                     size_t len);

size_t yasvara_binder_pad_size(size_t s);

bool yasvara_binder_scan_rpc_fds_in_range(const uint8_t* data,
                                          const uint32_t* positions,
                                          size_t count, size_t offset,
                                          size_t limit, int32_t fd_type);

void yasvara_binder_copy_bytes(uint8_t* dst, const uint8_t* src, size_t len);

void yasvara_binder_zero_memory(uint8_t* dst, size_t len);

void yasvara_binder_pack_interface_header(uint8_t* dst, int32_t strict_mode,
                                          int32_t work_source, int32_t header);

bool yasvara_binder_check_vector_alloc_size(size_t elm_size, int32_t count,
                                            int32_t max_alloc_size);

size_t yasvara_binder_calc_grow_capacity(size_t data_size, size_t add_len,
                                         size_t min_cap);

size_t yasvara_binder_trim_objects_size(const uint64_t* objects,
                                        size_t objects_size, size_t desired,
                                        size_t flat_obj_size);

// ---- IPCThreadState Packing & BWR Preparation Hotpaths ----

// Packs 4-byte cmd + 64-byte binder_transaction_data (68 bytes total).
void yasvara_binder_pack_transaction_cmd(uint8_t* out_buf, int32_t cmd,
                                         uint32_t binder_flags, int32_t handle,
                                         uint32_t code, uint64_t data_ptr,
                                         uint64_t data_size,
                                         uint64_t offsets_ptr,
                                         uint64_t offsets_size);

// Packs 4-byte cmd + 4-byte handle/value (8 bytes total).
void yasvara_binder_pack_handle_cmd(uint8_t* out_buf, int32_t cmd, int32_t val);

// Packs 4-byte cmd + 4-byte handle + 8-byte cookie (16 bytes total).
void yasvara_binder_pack_handle_cookie_cmd(uint8_t* out_buf, int32_t cmd,
                                           int32_t handle, uint64_t cookie);

// Packs 4-byte cmd + 8-byte pointer/cookie (12 bytes total).
void yasvara_binder_pack_free_buffer_cmd(uint8_t* out_buf, int32_t cmd_free_buffer,
                                         uint64_t data_ptr);

// Packs 4-byte BC_ACQUIRE_DONE/BC_INCREFS_DONE + 8-byte refs + 8-byte obj (20 bytes total).
void yasvara_binder_pack_ref_done_cmd(uint8_t* out_buf, int32_t cmd,
                                      uint64_t refs, uint64_t obj);

// Computes binder_write_read fields; returns false if nothing to read or write.
bool yasvara_binder_bwr_prepare(bool do_receive, size_t in_pos, size_t in_size,
                                size_t in_cap, uint64_t in_data,
                                size_t out_size, uint64_t out_data,
                                uint64_t* out_bwr_write_size,
                                uint64_t* out_bwr_write_buf,
                                uint64_t* out_bwr_read_size,
                                uint64_t* out_bwr_read_buf);

// ---- Stability, BufferedTextOutput & RPC Wire Hotpaths ----

bool yasvara_binder_stability_is_declared(int32_t level);

bool yasvara_binder_stability_check(int16_t provided, int16_t required);

size_t yasvara_binder_find_first_newline(const uint8_t* txt, size_t len);

ssize_t yasvara_binder_find_last_newline(const uint8_t* txt, size_t len);

bool yasvara_binder_rpc_validate_header(uint32_t command, uint32_t body_size,
                                        uint32_t max_body_size);

#ifdef __cplusplus
}
#endif
