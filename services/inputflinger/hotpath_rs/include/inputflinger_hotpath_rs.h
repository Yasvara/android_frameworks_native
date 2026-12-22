// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#ifndef INPUTFLINGER_HOTPATH_RS_H_
#define INPUTFLINGER_HOTPATH_RS_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Flat SoA NEON128 AnrTracker Table (Zero Per-Event Alloc) ---- */
struct InputFlingerAnrTable;

struct InputFlingerAnrTable* inputflinger_rs_anr_new(void);
void inputflinger_rs_anr_free(struct InputFlingerAnrTable* table);
void inputflinger_rs_anr_insert(struct InputFlingerAnrTable* table, int64_t timeout_ns,
                                int64_t pre_anr_ns, uintptr_t token);
bool inputflinger_rs_anr_erase(struct InputFlingerAnrTable* table, int64_t timeout_ns,
                               uintptr_t token);
size_t inputflinger_rs_anr_erase_token(struct InputFlingerAnrTable* table, uintptr_t token);
void inputflinger_rs_anr_clear(struct InputFlingerAnrTable* table);
bool inputflinger_rs_anr_empty(const struct InputFlingerAnrTable* table);
int64_t inputflinger_rs_anr_first_timeout(const struct InputFlingerAnrTable* table);
uintptr_t inputflinger_rs_anr_first_token(const struct InputFlingerAnrTable* table);
int64_t inputflinger_rs_anr_first_pre_anr_timeout(const struct InputFlingerAnrTable* table);
uintptr_t inputflinger_rs_anr_pop_next_pre_anr(struct InputFlingerAnrTable* table);

/* ---- Handwritten NEON128 Multi-Touch Pointer ID Assignment ---- */
void inputflinger_rs_assign_pointer_ids_neon(const int32_t* cur_x, const int32_t* cur_y,
                                             const int32_t* cur_tool, uint32_t cur_count,
                                             const int32_t* last_x, const int32_t* last_y,
                                             const int32_t* last_tool, const uint32_t* last_id,
                                             uint32_t last_count, uint32_t* out_assigned_ids);

#ifdef __cplusplus
}
#endif

#endif  // INPUTFLINGER_HOTPATH_RS_H_
